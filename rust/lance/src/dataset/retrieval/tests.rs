// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::ops::Not;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Float64Array, Int32Array, RecordBatch,
    RecordBatchIterator, StringArray, StructArray, UInt64Array, record_batch,
    types::{Float32Type, Int32Type, UInt64Type},
};
use arrow_schema::{ArrowError, DataType, Field, Fields, Schema};
use datafusion_expr::{Expr, Operator as ComparisonOperator, col, expr::BinaryExpr, lit};
use futures::FutureExt;
#[cfg(feature = "geo")]
use geo_types::{Geometry, LineString, Polygon, wkt};
#[cfg(feature = "geo")]
use geoarrow_array::{GeoArrowArray, builder::WkbBuilder};
#[cfg(feature = "geo")]
use geoarrow_schema::WkbType;
#[cfg(feature = "geo")]
use lance_arrow::RecordBatchExt;
use lance_core::datatypes::OnMissing;
use lance_core::utils::address::RowAddress;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_datafusion::planner::Planner;
use lance_file::version::LanceFileVersion;
use lance_index::IndexType;
use lance_index::metrics::{LocalMetricsCollector, NoOpMetricsCollector};
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::inverted::query::{FtsSearchParams, Operator, try_collect_query_tokens};
use lance_index::scalar::inverted::{DocumentGranularity, InvertedIndexParams};
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::vector::bq::RQBuildParams;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_index::vector::{DEFAULT_QUERY_PARALLELISM, DIST_COL, Query};
use lance_linalg::distance::DistanceType;
use lance_select::result::IndexExprResultWireFormat;
use lance_select::{IndexExprResult, MaskDomain, RowAddrMask, RowSetOps};
use roaring::RoaringBitmap;
use rstest::rstest;
use uuid::Uuid;

use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::index::DatasetIndexRemapperOptions;
use crate::dataset::optimize::{CompactionOptions, CompactionTask, TaskData, commit_compaction};
use crate::dataset::transaction::Operation;
use crate::dataset::{WriteDestination, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;
use crate::io::exec::knn::QUERY_INDEX_COL;
use crate::{Dataset, Error};

use super::*;

// Small existing retrieval fixtures keep these tests focused on assignment
// semantics; the evaluator's search, visibility and mask algebra stay native.
async fn assigned_scalar_fixture(stable_row_ids: bool, index_type: IndexType) -> Arc<Dataset> {
    let mut ds = write_vector_dataset(4, 2, 4, stable_row_ids).await;
    for column in ["grp", "tag"] {
        ds.create_index(
            &[column],
            index_type,
            None,
            &ScalarIndexParams::new(index_type.to_string()),
            true,
        )
        .await
        .unwrap();
    }
    ds.append(batch_reader(vector_batch(4, 4, 2)), None)
        .await
        .unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let ds = Arc::new(ds);
    assert_eq!(ds.fragments().len(), 2);
    assert_eq!(ds.load_indices_by_name("grp_idx").await.unwrap().len(), 2);
    ds
}

fn assigned_mask_addresses(ds: &Dataset, mask: &RowAddrMask) -> Vec<u64> {
    ds.fragments()
        .iter()
        .flat_map(|fragment| {
            (0..fragment.physical_rows.unwrap() as u32).map(move |offset| {
                u64::from(RowAddress::new_from_parts(fragment.id as u32, offset))
            })
        })
        .filter(|address| mask.selected(*address))
        .collect()
}

fn assigned_transport_round_trip(result: &IndexExprResult, coverage: &RoaringBitmap) {
    let batch = result
        .serialize(coverage, IndexExprResultWireFormat::TwoMask)
        .unwrap();
    assert_eq!(batch.num_rows(), 2);
    let (decoded, decoded_coverage) = IndexExprResult::deserialize(&batch).unwrap();
    assert_eq!(decoded.lower, result.lower);
    assert_eq!(decoded.upper, result.upper);
    assert_eq!(decoded.domain, MaskDomain::RowAddress);
    assert_eq!(decoded.is_exact(), result.is_exact());
    assert_eq!(&decoded_coverage, coverage);
}

fn assert_assigned_unknown(
    ds: &Dataset,
    scope: &RoaringBitmap,
    result: &(IndexExprResult, RoaringBitmap),
) {
    let (bounds, coverage) = result;
    assert!(!scope.is_empty());
    assert!(!bounds.is_exact());
    assert_eq!(bounds.domain, MaskDomain::RowAddress);
    assert!(coverage.is_empty());
    assert!(assigned_mask_addresses(ds, &bounds.lower).is_empty());
    for address in assigned_mask_addresses(ds, &RowAddrMask::all_rows()) {
        assert_eq!(
            bounds.upper.selected(address),
            scope.contains(RowAddress::from(address).fragment_id())
        );
    }
    assigned_transport_round_trip(bounds, coverage);
}

#[rstest]
#[case::range("grp_idx", col("grp").gt_eq(lit(1i32)), "grp >= 1")]
#[case::no_matches("grp_idx", col("grp").eq(lit(99i32)), "grp = 99")]
#[case::nullable_not("tag_idx", col("tag").eq(lit(1i32)).not(), "NOT (tag = 1)")]
#[case::null("tag_idx", col("tag").is_null(), "tag IS NULL")]
#[tokio::test]
async fn assigned_scalar_workers(
    #[values(false, true)] stable_row_ids: bool,
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
    #[case] index_name: &str,
    #[case] expr: datafusion_expr::Expr,
    #[case] sql: &str,
) {
    let ds = assigned_scalar_fixture(stable_row_ids, index_type).await;
    let segments = ds.load_indices_by_name(index_name).await.unwrap();
    let assigned = segments
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();
    assert!(
        segments
            .iter()
            .any(|segment| segment.dataset_version < ds.version().version)
    );
    let scope = ds.fragment_bitmap().as_ref().clone();
    let (complete, coverage) =
        evaluate_assigned_scalar_filter(&ds, index_name, &expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(complete.is_exact());
    assert_eq!(coverage, scope);
    assert_eq!(complete.domain, MaskDomain::RowAddress);
    assigned_transport_round_trip(&complete, &coverage);
    let incomplete =
        evaluate_assigned_scalar_filter(&ds, index_name, &expr, &scope, &assigned[..1], &[])
            .await
            .unwrap();
    assert_assigned_unknown(&ds, &scope, &incomplete);

    let mut oracle = ds.scan();
    oracle
        .filter(sql)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .with_row_address()
        .use_scalar_index(false);
    let batch = oracle.try_into_batch().await.unwrap();
    let mut expected = batch[ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    expected.sort_unstable();
    assert_eq!(assigned_mask_addresses(&ds, &complete.lower), expected);
    assert_eq!(assigned_mask_addresses(&ds, &complete.upper), expected);

    let ExactScalarEval::Exact {
        mask: legacy,
        domain,
    } = evaluate_exact_scalar_filter(&ds, &expr, Some(&scope), &[])
        .await
        .unwrap()
    else {
        panic!("existing exact helper changed behavior");
    };
    assert_eq!(domain, complete.domain);
    assert_eq!(assigned_mask_addresses(&ds, &legacy), expected);

    let mut merged = RowAddrMask::allow_nothing();
    for fragment in ds.fragments().iter() {
        let fragment_id = fragment.id as u32;
        let worker_scope = RoaringBitmap::from_iter([fragment_id]);
        let worker_segments = segments
            .iter()
            .filter(|segment| {
                segment
                    .fragment_bitmap
                    .as_ref()
                    .unwrap()
                    .contains(fragment_id)
            })
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();
        assert_eq!(worker_segments.len(), 1);
        let (bounds, covered) = evaluate_assigned_scalar_filter(
            &ds,
            index_name,
            &expr,
            &worker_scope,
            &worker_segments,
            &[],
        )
        .await
        .unwrap();
        assert!(bounds.is_exact());
        assert_eq!(covered, worker_scope);
        assert_eq!(bounds.domain, MaskDomain::RowAddress);
        let expected_worker = expected
            .iter()
            .copied()
            .filter(|address| RowAddress::from(*address).fragment_id() == fragment_id)
            .collect::<Vec<_>>();
        assert_eq!(assigned_mask_addresses(&ds, &bounds.lower), expected_worker);
        assert_eq!(assigned_mask_addresses(&ds, &bounds.upper), expected_worker);
        merged = merged | bounds.lower;
    }
    assert_eq!(assigned_mask_addresses(&ds, &merged), expected);
}

#[rstest]
#[case::duplicate("duplicate", "duplicate")]
#[case::unknown_uuid("unknown_uuid", "UUID")]
#[case::foreign_uuid("foreign_uuid", "UUID")]
#[case::unknown_name("unknown_name", "not committed")]
#[case::empty_name("empty_name", "nonempty")]
#[case::unknown_fragment("unknown_fragment", "unknown fragment")]
#[tokio::test]
async fn assigned_scalar_invalid_assignment(
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
    #[case] invalid: &str,
    #[case] message: &str,
    #[values(false, true)] empty_scope: bool,
) {
    let ds = assigned_scalar_fixture(false, index_type).await;
    let segments = ds.load_indices_by_name("grp_idx").await.unwrap();
    let mut assigned = vec![segments[0].uuid];
    let mut scope = if empty_scope {
        RoaringBitmap::new()
    } else {
        RoaringBitmap::from_iter([0])
    };
    let mut name = "grp_idx";
    match invalid {
        "duplicate" => assigned.push(assigned[0]),
        "unknown_uuid" => assigned.push(Uuid::nil()),
        "foreign_uuid" => assigned.push(ds.load_indices_by_name("tag_idx").await.unwrap()[0].uuid),
        "unknown_name" => name = "absent_idx",
        "empty_name" => name = "",
        "unknown_fragment" => {
            scope.insert(u32::MAX);
        }
        _ => unreachable!(),
    }
    let error = evaluate_assigned_scalar_filter(
        &ds,
        name,
        &col("grp").eq(lit(1i32)),
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains(message), "{error}");
}

#[rstest]
#[tokio::test]
async fn assigned_scalar_empty_states(
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
    #[values(false, true)] empty_scope: bool,
    #[values(false, true)] empty_assignment: bool,
    #[values(false, true)] ignored_selected: bool,
) {
    let ds = assigned_scalar_fixture(false, index_type).await;
    // Keep an out-of-scope fragment to distinguish scoped unknown from all_rows.
    let scope = if empty_scope {
        RoaringBitmap::new()
    } else {
        RoaringBitmap::from_iter([0])
    };
    let assigned = if empty_assignment {
        vec![]
    } else {
        ds.load_indices_by_name("grp_idx")
            .await
            .unwrap()
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>()
    };
    let ignored = if ignored_selected {
        vec!["grp_idx".to_owned()]
    } else {
        vec!["tag_idx".to_owned()]
    };
    let result = evaluate_assigned_scalar_filter(
        &ds,
        "grp_idx",
        &col("grp").eq(lit(1i32)),
        &scope,
        &assigned,
        &ignored,
    )
    .await
    .unwrap();
    if empty_scope {
        assert!(result.0.is_exact());
        assert!(result.1.is_empty());
        assert!(assigned_mask_addresses(&ds, &result.0.lower).is_empty());
        assert!(assigned_mask_addresses(&ds, &result.0.upper).is_empty());
    } else if empty_assignment || ignored_selected {
        assert_assigned_unknown(&ds, &scope, &result);
    } else {
        assert!(result.0.is_exact());
        assert_eq!(result.1, scope);
        let expected = vec![u64::from(RowAddress::new_from_parts(0, 1))];
        assert_eq!(assigned_mask_addresses(&ds, &result.0.lower), expected);
        assert_eq!(assigned_mask_addresses(&ds, &result.0.upper), expected);
    }
    assigned_transport_round_trip(&result.0, &result.1);
}

#[rstest]
#[case::inverted(IndexType::Inverted, lance_index::scalar::BuiltinIndexType::Inverted)]
#[tokio::test]
async fn assigned_scalar_rejects_other_families(
    #[case] index_type: IndexType,
    #[case] builtin: lance_index::scalar::BuiltinIndexType,
    #[values(false, true)] empty_scope: bool,
) {
    let batch = record_batch!(("value", Utf8, ["alpha", "beta", "gamma", "delta"])).unwrap();
    let mut ds = Dataset::write(batch_reader(batch), "memory://", None)
        .await
        .unwrap();
    ds.create_index(
        &["value"],
        index_type,
        Some("unsupported_idx".into()),
        &ScalarIndexParams::for_builtin(builtin),
        true,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    let scope = if empty_scope {
        RoaringBitmap::new()
    } else {
        ds.fragment_bitmap().as_ref().clone()
    };
    let error = evaluate_assigned_scalar_filter(
        &ds,
        "unsupported_idx",
        &col("value").eq(lit("alpha")),
        &scope,
        &[],
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("only B-tree, Bitmap, LabelList, ZoneMap, BloomFilter, NGram, Fm, and RTree"),
        "{error}"
    );
}

#[tokio::test]
async fn assigned_scalar_isolates_selected_index() {
    let pinned = assigned_scalar_fixture(false, IndexType::BTree).await;
    let segments = pinned.load_indices_by_name("grp_idx").await.unwrap();
    let assigned = segments
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();
    let scope = pinned.fragment_bitmap().as_ref().clone();
    let mut ds = pinned.as_ref().clone();
    ds.create_index(
        &["grp"],
        IndexType::BTree,
        Some("grp_alias".into()),
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    let expr = col("grp").eq(lit(1i32));
    let (result, covered) =
        evaluate_assigned_scalar_filter(&ds, "grp_idx", &expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(result.is_exact());
    assert_eq!(covered, scope);
    let expected =
        evaluate_assigned_scalar_filter(&pinned, "grp_idx", &expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert_eq!(
        assigned_mask_addresses(&ds, &result.lower),
        assigned_mask_addresses(&pinned, &expected.0.lower)
    );

    let incomplete =
        evaluate_assigned_scalar_filter(&ds, "grp_idx", &expr, &scope, &assigned[..1], &[])
            .await
            .unwrap();
    assert_assigned_unknown(&ds, &scope, &incomplete);
    let alias = ds.load_indices_by_name("grp_alias").await.unwrap()[0].uuid;
    let error = evaluate_assigned_scalar_filter(&ds, "grp_idx", &expr, &scope, &[alias], &[])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("not committed under index 'grp_idx'"),
        "{error}"
    );
    let excluded = evaluate_assigned_scalar_filter(
        &ds,
        "grp_idx",
        &expr,
        &scope,
        &assigned,
        &["grp_idx".into()],
    )
    .await
    .unwrap();
    assert_assigned_unknown(&ds, &scope, &excluded);

    let mixed = evaluate_assigned_scalar_filter(
        &ds,
        "grp_idx",
        &expr.and(col("tag").eq(lit(1i32))),
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert_assigned_unknown(&ds, &scope, &mixed);
    assert_eq!(
        assigned,
        segments
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>()
    );
    assert_eq!(scope, pinned.fragment_bitmap().as_ref().clone());
}

#[rstest]
#[tokio::test]
async fn assigned_scalar_snapshot_membership(
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
) {
    let pinned = assigned_scalar_fixture(false, index_type).await;
    let old = pinned.load_indices_by_name("grp_idx").await.unwrap();
    let mut ds = pinned.as_ref().clone();
    ds.create_index(
        &["grp"],
        index_type,
        Some("grp_idx".into()),
        &ScalarIndexParams::new(index_type.to_string()),
        true,
    )
    .await
    .unwrap();
    let current = Arc::new(ds);
    let new = current.load_indices_by_name("grp_idx").await.unwrap();
    let expr = col("grp").eq(lit(1i32));
    for (dataset, foreign) in [(&current, old[0].uuid), (&pinned, new[0].uuid)] {
        let error = evaluate_assigned_scalar_filter(
            dataset,
            "grp_idx",
            &expr,
            &RoaringBitmap::new(),
            &[foreign],
            &[],
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("not committed under"), "{error}");
    }
}

#[rstest]
#[case::tail(false)]
#[case::overlay(true)]
#[tokio::test]
async fn assigned_scalar_coverage_and_overlay(
    #[case] overlay: bool,
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
) {
    let pinned = assigned_scalar_fixture(false, index_type).await;
    let assigned = pinned
        .load_indices_by_name("grp_idx")
        .await
        .unwrap()
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();
    let ds = if overlay {
        commit_overlay_row(pinned, 0, 0, "grp", Arc::new(Int32Array::from(vec![1]))).await
    } else {
        let mut ds = pinned.as_ref().clone();
        ds.append(batch_reader(vector_batch(8, 4, 2)), None)
            .await
            .unwrap();
        Arc::new(ds)
    };
    let scope = ds.fragment_bitmap().as_ref().clone();
    let result = evaluate_assigned_scalar_filter(
        &ds,
        "grp_idx",
        &col("grp").eq(lit(1i32)),
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert_assigned_unknown(&ds, &scope, &result);
    let legacy = evaluate_exact_scalar_filter(&ds, &col("grp").eq(lit(1i32)), Some(&scope), &[])
        .await
        .unwrap();
    assert!(
        matches!(legacy, ExactScalarEval::RequiresResidual { .. }),
        "{legacy:?}"
    );
}

#[rstest]
#[tokio::test]
async fn assigned_scalar_live_rows(
    #[values(false, true)] stable_row_ids: bool,
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
) {
    let pinned = assigned_scalar_fixture(stable_row_ids, index_type).await;
    let assigned = pinned
        .load_indices_by_name("grp_idx")
        .await
        .unwrap()
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();
    let mut ds = pinned.as_ref().clone();
    ds.delete("id = 1").await.unwrap();
    let ds = Arc::new(ds);
    let (bounds, coverage) = evaluate_assigned_scalar_filter(
        &ds,
        "grp_idx",
        &col("grp").eq(lit(1i32)),
        ds.fragment_bitmap().as_ref(),
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert!(bounds.is_exact());
    assert_eq!(coverage, ds.fragment_bitmap().as_ref().clone());
    assert_eq!(bounds.domain, MaskDomain::RowAddress);
    let expected = vec![u64::from(RowAddress::new_from_parts(1, 1))];
    assert_eq!(assigned_mask_addresses(&ds, &bounds.lower), expected);
    assert_eq!(assigned_mask_addresses(&ds, &bounds.upper), expected);
}

#[rstest]
#[case::mixed_source(false)]
#[case::fully_covered(true)]
#[tokio::test]
async fn assigned_scalar_compaction_coverage(
    #[case] fully_covered: bool,
    #[values(false, true)] stable_row_ids: bool,
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
) {
    let pinned = if fully_covered {
        let mut ds = write_vector_dataset(8, 2, 4, stable_row_ids).await;
        ds.create_index(
            &["grp"],
            index_type,
            Some("grp_idx".into()),
            &ScalarIndexParams::new(index_type.to_string()),
            true,
        )
        .await
        .unwrap();
        Arc::new(ds)
    } else {
        assigned_scalar_fixture(stable_row_ids, index_type).await
    };
    assert_eq!(pinned.fragments().len(), 2);
    let mut ds = pinned.as_ref().clone();
    // Drop a matching row before compaction so stable IDs and physical offsets
    // diverge and both the scan and take must exclude the deleted match.
    ds.delete("id = 1").await.unwrap();
    // Rewrite both sources together. A segment covering only one source must
    // not gain coverage of the destination's other, previously unindexed rows.
    let options = CompactionOptions {
        target_rows_per_fragment: 8,
        defer_index_remap: true,
        ..Default::default()
    };
    let rewritten = CompactionTask {
        task: TaskData::rewrite_fragments(ds.fragments().as_ref().clone()),
        read_version: ds.version().version,
        options: options.clone(),
    }
    .execute(&ds)
    .await
    .unwrap();
    commit_compaction(
        &mut ds,
        vec![rewritten],
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    assert_eq!(ds.fragments().len(), 1);
    let scope = ds.fragment_bitmap().as_ref().clone();
    let committed = ds.load_indices_by_name("grp_idx").await.unwrap();
    assert_eq!(committed.len(), if fully_covered { 1 } else { 2 });
    let assigned = committed.iter().map(|index| index.uuid).collect::<Vec<_>>();
    if !fully_covered {
        assert!(
            committed
                .iter()
                .all(|index| scope.is_disjoint(index.fragment_bitmap.as_ref().unwrap()))
        );
        // Even assigning every source segment cannot prove complete coverage
        // of a destination that each segment only partially contributed to.
        for assignment in [&assigned[..1], assigned.as_slice()] {
            let result = evaluate_assigned_scalar_filter(
                &ds,
                "grp_idx",
                &col("grp").eq(lit(1i32)),
                &scope,
                assignment,
                &[],
            )
            .await
            .unwrap();
            assert_assigned_unknown(&ds, &scope, &result);
        }
        assert!(matches!(
            evaluate_exact_scalar_filter(&ds, &col("grp").eq(lit(1i32)), Some(&scope), &[])
                .await
                .unwrap(),
            ExactScalarEval::RequiresResidual { .. }
        ));
        return;
    }
    assert!(scope.is_subset(committed[0].fragment_bitmap.as_ref().unwrap()));
    let (bounds, coverage) = evaluate_assigned_scalar_filter(
        &ds,
        "grp_idx",
        &col("grp").eq(lit(1i32)),
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert!(
        bounds.is_exact(),
        "complete compaction assignment must evaluate"
    );
    assert_eq!(coverage, scope);
    assert_eq!(bounds.domain, MaskDomain::RowAddress);

    let mut oracle = ds.scan();
    oracle
        .filter("grp = 1")
        .unwrap()
        .project(&["id"])
        .unwrap()
        .with_row_address()
        .with_row_id()
        .use_scalar_index(false);
    let expected = oracle.try_into_batch().await.unwrap();
    let addresses = expected[ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    let mut sorted = addresses.clone();
    sorted.sort_unstable();
    assert_eq!(assigned_mask_addresses(&ds, &bounds.lower), sorted);
    assert_eq!(assigned_mask_addresses(&ds, &bounds.upper), sorted);
    assert_eq!(expected.num_rows(), 1);
    assert_eq!(
        expected["id"]
            .as_primitive::<arrow_array::types::Int32Type>()
            .values(),
        &[5]
    );
    let projection = ds
        .empty_projection()
        .with_row_id()
        .union_column("id", OnMissing::Error)
        .unwrap();
    assert!(can_take_physical(&ds, &projection));
    let materialized = take_physical(
        &ds,
        TakeSelection::RowAddresses(&addresses),
        &projection,
        false,
        TakeOptions::default(),
        None,
    )
    .await
    .unwrap()
    .expect("matching live rows must materialize");
    assert_eq!(materialized.num_rows(), expected.num_rows());
    assert_eq!(&materialized["id"], &expected["id"]);
    assert_eq!(&materialized[ROW_ID], &expected[ROW_ID]);
    assigned_transport_round_trip(&bounds, &coverage);
}

#[rstest]
#[tokio::test]
async fn assigned_scalar_does_not_load_unassigned_payload(
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
) {
    let tmp = tempfile::tempdir().unwrap();
    let uri = tmp.path().to_str().unwrap();
    let mut ds = Dataset::write(batch_reader(vector_batch(0, 4, 2)), uri, None)
        .await
        .unwrap();
    ds.create_index(
        &["grp"],
        index_type,
        Some("grp_idx".into()),
        &ScalarIndexParams::new(index_type.to_string()),
        true,
    )
    .await
    .unwrap();
    ds.append(batch_reader(vector_batch(4, 4, 2)), None)
        .await
        .unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let segments = ds.load_indices_by_name("grp_idx").await.unwrap();
    assert_eq!(segments.len(), 2);
    assert!(segments.iter().all(|index| index.index_details.is_some()));
    let assigned = segments
        .iter()
        .find(|index| index.fragment_bitmap.as_ref().unwrap().contains(0))
        .unwrap()
        .uuid;
    let unassigned = segments
        .iter()
        .find(|index| index.uuid != assigned)
        .unwrap()
        .uuid;
    tokio::fs::remove_dir_all(tmp.path().join("_indices").join(unassigned.to_string()))
        .await
        .unwrap();
    // Reopen to avoid satisfying payload reads from the writer's index cache.
    let ds = Arc::new(Dataset::open(uri).await.unwrap());
    let scope = RoaringBitmap::from_iter([0]);
    let (bounds, coverage) = evaluate_assigned_scalar_filter(
        &ds,
        "grp_idx",
        &col("grp").eq(lit(1i32)),
        &scope,
        &[assigned],
        &[],
    )
    .await
    .unwrap();
    assert!(bounds.is_exact());
    assert_eq!(coverage, scope);
    let expected = vec![u64::from(RowAddress::new_from_parts(0, 1))];
    assert_eq!(assigned_mask_addresses(&ds, &bounds.lower), expected);
    assert_eq!(assigned_mask_addresses(&ds, &bounds.upper), expected);
    // The same missing payload must fail once it is actually assigned.
    let error = evaluate_assigned_scalar_filter(
        &ds,
        "grp_idx",
        &col("grp").eq(lit(1i32)),
        &RoaringBitmap::from_iter([1]),
        &[unassigned],
        &[],
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error.find_root(), Error::IO { .. } | Error::NotFound { .. }),
        "{error}"
    );
    let message = error.to_string().to_lowercase();
    assert!(
        message.contains("not found")
            || message.contains("notfound")
            || message.contains("no such file"),
        "{error}"
    );
}

#[tokio::test]
async fn assigned_scalar_propagates_io_without_fallback() {
    let tmp = tempfile::tempdir().unwrap();
    let uri = tmp.path().to_str().unwrap();
    let mut ds = Dataset::write(batch_reader(vector_batch(0, 4, 2)), uri, None)
        .await
        .unwrap();
    for name in ["selected_idx", "alternative_idx"] {
        ds.create_index(
            &["grp"],
            IndexType::BTree,
            Some(name.into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    }
    let uuid = ds.load_indices_by_name("selected_idx").await.unwrap()[0].uuid;
    tokio::fs::remove_dir_all(tmp.path().join("_indices").join(uuid.to_string()))
        .await
        .unwrap();
    let reopened = Arc::new(Dataset::open(uri).await.unwrap());
    let error = evaluate_assigned_scalar_filter(
        &reopened,
        "selected_idx",
        &col("grp").eq(lit(1i32)),
        reopened.fragment_bitmap().as_ref(),
        &[uuid],
        &[],
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error.find_root(), Error::IO { .. } | Error::NotFound { .. }),
        "{error}"
    );
    let message = error.to_string().to_lowercase();
    assert!(
        message.contains("not found")
            || message.contains("notfound")
            || message.contains("no such file"),
        "{error}"
    );
}

#[rstest]
#[case::exact(IndexExprResult::exact(RowAddrMask::from_allowed([1u64, 2].into_iter().collect())))]
#[case::at_most(IndexExprResult::at_most(RowAddrMask::from_allowed([1u64, 2].into_iter().collect())))]
#[case::at_least(IndexExprResult::at_least(RowAddrMask::from_allowed([1u64].into_iter().collect())))]
#[case::refined(IndexExprResult::new(
    RowAddrMask::from_allowed([1u64].into_iter().collect()),
    RowAddrMask::from_allowed([1u64, 2].into_iter().collect()),
))]
fn assigned_scalar_bound_transport(#[case] result: IndexExprResult) {
    // Representation tests only; these do not admit conservative index execution.
    assigned_transport_round_trip(&result, &RoaringBitmap::from_iter([0]));
}

#[rstest]
#[case::eq("value = 1", vec![0, 3])]
#[case::absent("value = 99", vec![])]
#[case::ne("value <> 1", vec![1, 4, 5])]
#[case::lt("value < 2", vec![0, 3])]
#[case::le("value <= 2", vec![0, 1, 3, 5])]
#[case::gt("value > 2", vec![4])]
#[case::ge("value >= 2", vec![1, 4, 5])]
#[case::between("value BETWEEN 1 AND 2", vec![0, 1, 3, 5])]
#[case::in_duplicates("value IN (1, 1, 3)", vec![0, 3, 4])]
#[case::not_in("value NOT IN (1, 3)", vec![1, 5])]
#[case::null("value IS NULL", vec![2])]
#[case::not_null("value IS NOT NULL", vec![0, 1, 3, 4, 5])]
#[case::not("NOT (value = 1)", vec![1, 4, 5])]
#[case::and("value >= 1 AND value < 3", vec![0, 1, 3, 5])]
#[case::or("value = 1 OR value = 3", vec![0, 3, 4])]
#[case::nested("NOT (value = 1 OR value = 3)", vec![1, 5])]
#[case::all("value >= 1 OR value IS NULL", vec![0, 1, 2, 3, 4, 5])]
#[tokio::test]
async fn assigned_bitmap_predicates(
    #[case] sql: &str,
    #[case] expected_ids: Vec<i32>,
    #[values(false, true)] stable_row_ids: bool,
) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5]),
        (
            "value",
            Int32,
            [Some(1), Some(2), None, Some(1), Some(3), Some(2)]
        )
    )
    .unwrap();
    assert_assigned_bitmap_batch(batch, sql, expected_ids, stable_row_ids).await;
}

#[rstest]
#[case::eq(ComparisonOperator::Eq, vec![1, 2])]
#[case::ne(ComparisonOperator::NotEq, vec![0, 3])]
#[case::lt(ComparisonOperator::Lt, vec![0])]
#[case::le(ComparisonOperator::LtEq, vec![0, 1, 2])]
#[case::gt(ComparisonOperator::Gt, vec![3])]
#[case::ge(ComparisonOperator::GtEq, vec![1, 2, 3])]
#[tokio::test]
async fn assigned_scalar_prepared_float_comparisons(
    #[case] operator: ComparisonOperator,
    #[case] expected_ids: Vec<i32>,
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
    #[values(false, true)] float32: bool,
    #[values(false, true)] negative_zero: bool,
) {
    let values: ArrayRef = if float32 {
        Arc::new(Float32Array::from(vec![
            Some(-1.0),
            Some(-0.0),
            Some(0.0),
            Some(1.0),
            None,
        ]))
    } else {
        Arc::new(Float64Array::from(vec![
            Some(-1.0),
            Some(-0.0),
            Some(0.0),
            Some(1.0),
            None,
        ]))
    };
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])) as ArrayRef,
        ),
        ("value", values),
    ])
    .unwrap();
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["value"],
        index_type,
        Some("value_idx".into()),
        &ScalarIndexParams::new(index_type.to_string()),
        true,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let scope = ds.fragment_bitmap().as_ref().clone();
    let zero = if negative_zero { -0.0f64 } else { 0.0f64 };
    let literal = if float32 { lit(zero as f32) } else { lit(zero) };
    let direct = Expr::BinaryExpr(BinaryExpr::new(
        Box::new(col("value")),
        operator,
        Box::new(literal),
    ));
    let planner = Planner::new(Arc::new(Schema::from(ds.schema())));
    let normalized = planner.optimize_expr(direct.clone()).unwrap();
    let mut scan = ds.scan();
    scan.filter(&format!("value {operator} {zero:?}"))
        .unwrap()
        .project(&["id"])
        .unwrap()
        .with_row_address()
        .use_scalar_index(false);
    let oracle = scan.try_into_batch().await.unwrap();
    let mut ids = oracle["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    assert_eq!(ids, expected_ids);
    let mut expected = oracle[ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    expected.sort_unstable();
    // The direct expression must reach the Rust boundary without optimization.
    // The normalized form also checks callers that already use the planner.
    for expr in [direct, normalized] {
        let (bounds, coverage) =
            evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &scope, &assigned, &[])
                .await
                .unwrap();
        assert!(bounds.is_exact(), "{expr}");
        assert_eq!(coverage, scope);
        assert_eq!(bounds.domain, MaskDomain::RowAddress);
        assert_eq!(assigned_mask_addresses(&ds, &bounds.lower), expected);
        assert_eq!(assigned_mask_addresses(&ds, &bounds.upper), expected);
        assigned_transport_round_trip(&bounds, &coverage);
    }
}

async fn assert_assigned_bitmap_batch(
    batch: RecordBatch,
    sql: &str,
    expected_ids: Vec<i32>,
    stable_row_ids: bool,
) {
    let fragment_count = batch.num_rows().div_ceil(2);
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragments = ds.fragment_bitmap().as_ref().clone();
    let mut staged = Vec::new();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(
                &["value"],
                IndexType::Bitmap,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
            )
            .fragments(vec![fragment])
            .execute_uncommitted()
            .await
            .unwrap(),
        );
    }
    ds.commit_existing_index_segments("value_idx", "value", staged)
        .await
        .unwrap();
    let ds = Arc::new(ds);
    let segments = ds.load_indices_by_name("value_idx").await.unwrap();
    assert_eq!(segments.len(), fragment_count);
    for segment in &segments {
        assert_eq!(segment.fragment_bitmap.as_ref().unwrap().len(), 1);
        assert_eq!(segment.index_version, i32::from(stable_row_ids));
        assert!(segment.index_details.is_some());
    }
    let planner = Planner::new(Arc::new(arrow_schema::Schema::from(ds.schema())));
    let expr = planner
        .optimize_expr(planner.parse_filter(sql).unwrap())
        .unwrap();
    let assigned = segments.iter().rev().map(|s| s.uuid).collect::<Vec<_>>();
    let (bounds, coverage) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &fragments, &assigned, &[])
            .await
            .unwrap();
    assert!(bounds.is_exact(), "{sql}");
    assert_eq!(coverage, fragments);
    assert_eq!(bounds.domain, MaskDomain::RowAddress);
    let mut oracle = ds.scan();
    oracle
        .filter(sql)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .with_row_address();
    if sql == "value = 1" {
        let plan = oracle.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ScalarIndexQuery") && plan.contains("value_idx"),
            "{plan}"
        );
    }
    let indexed = oracle.try_into_batch().await.unwrap();
    oracle.use_scalar_index(false);
    let unindexed = oracle.try_into_batch().await.unwrap();
    assert_eq!(&indexed["id"], &unindexed["id"]);
    assert_eq!(
        unindexed["id"]
            .as_primitive::<Int32Type>()
            .values()
            .as_ref(),
        expected_ids.as_slice()
    );
    let mut expected = unindexed[ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    expected.sort_unstable();
    assert_eq!(assigned_mask_addresses(&ds, &bounds.lower), expected);
    assert_eq!(assigned_mask_addresses(&ds, &bounds.upper), expected);
    assigned_transport_round_trip(&bounds, &coverage);
}

#[rstest]
#[case::bare("value", vec![2, 5])]
#[case::not("NOT value", vec![1, 4])]
#[case::is_true("value IS TRUE", vec![2, 5])]
#[case::is_false("value IS FALSE", vec![1, 4])]
#[case::is_not_true("value IS NOT TRUE", vec![0, 1, 3, 4])]
#[case::is_not_false("value IS NOT FALSE", vec![0, 2, 3, 5])]
#[case::not_is_true("NOT (value IS TRUE)", vec![0, 1, 3, 4])]
#[tokio::test]
async fn assigned_bitmap_boolean(
    #[case] sql: &str,
    #[case] expected_ids: Vec<i32>,
    #[values(false, true)] stable_row_ids: bool,
) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5]),
        (
            "value",
            Boolean,
            [None, Some(false), Some(true), None, Some(false), Some(true)]
        )
    )
    .unwrap();
    assert_assigned_bitmap_batch(batch, sql, expected_ids, stable_row_ids).await;
}

#[rstest]
#[case::signed("value >= 0", vec![2, 3], false)]
#[case::unsigned("value >= 9223372036854775808", vec![2, 3], true)]
#[tokio::test]
async fn assigned_bitmap_integer_boundaries(
    #[case] sql: &str,
    #[case] expected_ids: Vec<i32>,
    #[case] unsigned: bool,
) {
    let values: ArrayRef = if unsigned {
        Arc::new(UInt64Array::from(vec![
            None,
            Some(0),
            Some(1u64 << 63),
            Some(u64::MAX),
        ]))
    } else {
        Arc::new(arrow_array::Int64Array::from(vec![
            None,
            Some(i64::MIN),
            Some(0),
            Some(i64::MAX),
        ]))
    };
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
        ),
        ("value", values),
    ])
    .unwrap();
    assert_assigned_bitmap_batch(batch, sql, expected_ids, false).await;
}

#[rstest]
#[case::range("value >= 'a'", vec![2, 3])]
#[case::empty("value < ''", vec![])]
#[tokio::test]
async fn assigned_bitmap_strings(#[case] sql: &str, #[case] expected_ids: Vec<i32>) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("value", Utf8, [None, Some(""), Some("a"), Some("z")])
    )
    .unwrap();
    assert_assigned_bitmap_batch(batch, sql, expected_ids, false).await;
}

#[rstest]
#[case::constant_true("TRUE")]
#[case::constant_false("FALSE")]
#[case::null_in("tag IN (1, NULL)")]
#[case::null_not_in("tag NOT IN (1, NULL)")]
#[case::null_comparison("tag = NULL")]
#[case::computed("tag + 1 > 1")]
#[case::mixed_column("tag >= 0 AND id > 1")]
#[tokio::test]
async fn assigned_bitmap_unknown(#[case] sql: &str) {
    let ds = assigned_scalar_fixture(false, IndexType::Bitmap).await;
    let planner = Planner::new(Arc::new(arrow_schema::Schema::from(ds.schema())));
    let expr = planner
        .optimize_expr(planner.parse_filter(sql).unwrap())
        .unwrap();
    let assigned = ds
        .load_indices_by_name("tag_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let scope = ds.fragment_bitmap().as_ref().clone();
    let result = evaluate_assigned_scalar_filter(&ds, "tag_idx", &expr, &scope, &assigned, &[])
        .await
        .unwrap();
    assert_assigned_unknown(&ds, &scope, &result);
}

#[rstest]
#[tokio::test]
async fn exact_scalar_prepared_empty_range(
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
) {
    let ds = assigned_scalar_fixture(false, index_type).await;
    let assigned = ds
        .load_indices_by_name("grp_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    // The Rust API accepts a prepared Expr; this exercises native empty-range
    // handling without a SQL optimizer turning the whole predicate into FALSE.
    let expr = col("grp").gt(lit(1i32)).and(col("grp").lt(lit(1i32)));
    let scope = ds.fragment_bitmap().as_ref().clone();
    let (bounds, coverage) =
        evaluate_assigned_scalar_filter(&ds, "grp_idx", &expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(bounds.is_exact());
    assert_eq!(coverage, scope);
    assert!(assigned_mask_addresses(&ds, &bounds.lower).is_empty());
    assert!(assigned_mask_addresses(&ds, &bounds.upper).is_empty());
    assert_eq!(bounds.domain, MaskDomain::RowAddress);

    let selected = assigned.into_iter().collect();
    let scope = RoaringBitmap::from_iter([1]);
    assert!(can_evaluate_exact_scalar_filter(&ds, &expr).await.unwrap());
    for result in [
        evaluate_exact_scalar_filter(&ds, &expr, None, &[]).await,
        evaluate_scoped_exact_scalar_filter(&ds, &expr, Some(&scope), &[], Some(&selected)).await,
    ] {
        let result = result.unwrap();
        let ExactScalarEval::Exact { mask, domain } = result else {
            panic!("prepared empty range must remain exact: {result:?}");
        };
        assert_eq!(domain, MaskDomain::RowAddress);
        assert!(assigned_mask_addresses(&ds, mask.as_ref()).is_empty());
    }
}

fn string_list_batch(ids: &[i32], labels: Vec<Option<Vec<Option<&str>>>>) -> RecordBatch {
    let mut builder =
        arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
    for entry in labels {
        match entry {
            Some(items) => {
                for item in items {
                    builder.values().append_option(item);
                }
                builder.append(true);
            }
            None => builder.append(false),
        }
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "labels",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        ),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids.to_vec())),
            Arc::new(builder.finish()),
        ],
    )
    .unwrap()
}

fn large_string_list_batch(ids: &[i32], labels: Vec<Option<Vec<Option<&str>>>>) -> RecordBatch {
    let mut builder =
        arrow_array::builder::LargeListBuilder::new(arrow_array::builder::StringBuilder::new());
    for entry in labels {
        match entry {
            Some(items) => {
                for item in items {
                    builder.values().append_option(item);
                }
                builder.append(true);
            }
            None => builder.append(false),
        }
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "labels",
            DataType::LargeList(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        ),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids.to_vec())),
            Arc::new(builder.finish()),
        ],
    )
    .unwrap()
}

fn parse_assigned_expr(ds: &Dataset, sql: &str) -> datafusion_expr::Expr {
    let planner = lance_datafusion::planner::Planner::new(Arc::new(Schema::from(ds.schema())));
    planner
        .optimize_expr(planner.parse_filter(sql).unwrap())
        .unwrap()
}

async fn write_segmented_label_list(
    batch: RecordBatch,
    stable_row_ids: bool,
    max_rows_per_file: usize,
) -> Arc<Dataset> {
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragments = ds.fragment_bitmap().as_ref().clone();
    let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::LabelList);
    let mut staged = Vec::new();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(&["labels"], IndexType::LabelList, &params)
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("labels_idx", "labels", staged)
        .await
        .unwrap();
    let ds = Arc::new(ds);
    let segments = ds.load_indices_by_name("labels_idx").await.unwrap();
    assert_eq!(segments.len(), fragments.len() as usize);
    let expected_version = if stable_row_ids {
        lance_index::scalar::label_list::LABEL_LIST_ROW_ADDR_DOMAIN_VERSION as i32
    } else {
        lance_index::scalar::label_list::LABEL_LIST_ROW_ID_DOMAIN_VERSION as i32
    };
    assert!(segments.iter().all(|s| s.index_version == expected_version));
    ds
}

async fn assert_assigned_label_list_exact(
    ds: &Arc<Dataset>,
    sql: &str,
    expected_ids: &[i32],
    verify_plan: bool,
) {
    let fragments = ds.fragment_bitmap().as_ref().clone();
    let segments = ds.load_indices_by_name("labels_idx").await.unwrap();
    let assigned = segments.iter().rev().map(|s| s.uuid).collect::<Vec<_>>();
    let expr = parse_assigned_expr(ds, sql);
    let (bounds, coverage) =
        evaluate_assigned_scalar_filter(ds, "labels_idx", &expr, &fragments, &assigned, &[])
            .await
            .unwrap();
    assert!(bounds.is_exact(), "{sql}");
    assert_eq!(coverage, fragments, "{sql}");
    assert_eq!(bounds.domain, MaskDomain::RowAddress, "{sql}");
    let mut scan = ds.scan();
    scan.filter(sql)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .with_row_address();
    if verify_plan {
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ScalarIndexQuery") && plan.contains("labels_idx"),
            "{sql}: {plan}"
        );
    }
    let indexed = scan.try_into_batch().await.unwrap();
    scan.use_scalar_index(false);
    let unindexed = scan.try_into_batch().await.unwrap();
    assert_eq!(&indexed["id"], &unindexed["id"], "{sql}");
    assert_eq!(
        unindexed["id"]
            .as_primitive::<Int32Type>()
            .values()
            .as_ref(),
        expected_ids,
        "{sql}"
    );
    let mut expected_addrs = unindexed[ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    expected_addrs.sort_unstable();
    assert_eq!(
        assigned_mask_addresses(ds, &bounds.lower),
        expected_addrs,
        "{sql}"
    );
    assert_eq!(
        assigned_mask_addresses(ds, &bounds.upper),
        expected_addrs,
        "{sql}"
    );
    assigned_transport_round_trip(&bounds, &coverage);
}

#[rstest]
#[case::has("array_has(labels, 'a')", vec![0, 4, 6])]
#[case::contains_alias("array_contains(labels, 'a')", vec![0, 4, 6])]
#[case::has_absent("array_has(labels, 'missing')", vec![])]
#[case::has_any("array_has_any(labels, ['a', 'c'])", vec![0, 4, 6])]
#[case::has_any_dup("array_has_any(labels, ['a', 'a', 'b'])", vec![0, 1, 4, 6])]
#[case::has_all("array_has_all(labels, ['a', 'b'])", vec![0])]
#[case::has_all_dup("array_has_all(labels, ['a', 'a'])", vec![0, 4, 6])]
#[case::not_has("NOT array_has(labels, 'a')", vec![1, 2, 5])]
#[case::not_has_any("NOT array_has_any(labels, ['a', 'b'])", vec![2, 5])]
#[case::not_has_all("NOT array_has_all(labels, ['a', 'b'])", vec![1, 2, 4, 5, 6])]
#[case::and_expr("array_has(labels, 'a') AND array_has(labels, 'b')", vec![0])]
#[case::or_expr("array_has(labels, 'a') OR array_has(labels, 'b')", vec![0, 1, 4, 6])]
#[case::nested_not("NOT (array_has(labels, 'a') OR array_has(labels, 'b'))", vec![2, 5])]
#[tokio::test]
async fn assigned_label_list_predicates(
    #[case] sql: &str,
    #[case] expected_ids: Vec<i32>,
    #[values(false, true)] stable_row_ids: bool,
) {
    let batch = string_list_batch(
        &[0, 1, 2, 3, 4, 5, 6],
        vec![
            Some(vec![Some("a"), Some("b")]),
            Some(vec![Some("b")]),
            Some(vec![]),
            None,
            Some(vec![Some("a"), None]),
            Some(vec![None]),
            Some(vec![Some("a"), Some("a")]),
        ],
    );
    let ds = write_segmented_label_list(batch, stable_row_ids, 3).await;
    assert_assigned_label_list_exact(&ds, sql, &expected_ids, sql == "array_has(labels, 'a')")
        .await;
}

#[rstest]
#[tokio::test]
async fn assigned_label_list_all_null_column(#[values(false, true)] stable_row_ids: bool) {
    let batch = string_list_batch(&[0, 1, 2, 3], vec![None, None, None, None]);
    let ds = write_segmented_label_list(batch, stable_row_ids, 2).await;
    for sql in [
        "array_has(labels, 'a')",
        "NOT array_has(labels, 'a')",
        "array_has_any(labels, ['a', 'b'])",
        "NOT array_has_any(labels, ['a', 'b'])",
    ] {
        assert_assigned_label_list_exact(&ds, sql, &[], false).await;
    }
}

#[rstest]
#[tokio::test]
async fn assigned_label_list_integer_and_large_list(#[values(false, true)] stable_row_ids: bool) {
    let ints = arrow_array::ListArray::from_iter_primitive::<Int32Type, _, _>([
        Some(vec![Some(1), Some(2)]),
        Some(vec![Some(2), None]),
        Some(vec![]),
        None,
    ]);
    let int_batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
        ),
        ("labels", Arc::new(ints) as ArrayRef),
    ])
    .unwrap();
    let ds = write_segmented_label_list(int_batch, stable_row_ids, 2).await;
    assert_assigned_label_list_exact(&ds, "array_has_any(labels, [1, 2])", &[0, 1], true).await;
    assert_assigned_label_list_exact(&ds, "NOT array_has(labels, 1)", &[1, 2], false).await;

    let large_batch = large_string_list_batch(
        &[0, 1, 2, 3],
        vec![
            Some(vec![Some("a"), Some("b")]),
            Some(vec![Some("b"), None]),
            Some(vec![]),
            None,
        ],
    );
    let large_ds = write_segmented_label_list(large_batch, stable_row_ids, 2).await;
    assert_assigned_label_list_exact(&large_ds, "array_has_all(labels, ['a', 'b'])", &[0], true)
        .await;
    assert_assigned_label_list_exact(&large_ds, "NOT array_has(labels, 'a')", &[1, 2], false).await;
}

#[rstest]
#[case::null_needle("array_has(labels, NULL)")]
#[case::empty_any("array_has_any(labels, [])")]
#[case::empty_all("array_has_all(labels, [])")]
#[case::null_in_any("array_has_any(labels, ['a', NULL])")]
#[case::null_in_all("array_has_all(labels, ['a', NULL])")]
#[case::null_list_any("array_has_any(labels, NULL)")]
#[case::null_list_all("array_has_all(labels, NULL)")]
#[case::whole_list_eq("labels = ['a']")]
#[case::is_null("labels IS NULL")]
#[case::is_not_null("labels IS NOT NULL")]
#[case::mixed_unindexed("array_has(labels, 'a') AND id > 1")]
#[tokio::test]
async fn assigned_label_list_unknown(#[case] sql: &str) {
    let batch = string_list_batch(
        &[0, 1, 2, 3],
        vec![
            Some(vec![Some("a")]),
            Some(vec![Some("b"), None]),
            Some(vec![]),
            None,
        ],
    );
    let ds = write_segmented_label_list(batch, false, 2).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("labels_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let expr = parse_assigned_expr(&ds, sql);
    let result = evaluate_assigned_scalar_filter(&ds, "labels_idx", &expr, &scope, &assigned, &[])
        .await
        .unwrap();
    assert_assigned_unknown(&ds, &scope, &result);
}

#[rstest]
#[case::legacy_v0(0, false)]
#[case::legacy_v0_empty_scope(0, true)]
#[case::future_v3(3, false)]
#[tokio::test]
async fn assigned_label_list_rejects_unsupported_versions(
    #[case] version: i32,
    #[case] empty_scope: bool,
) {
    let batch = string_list_batch(
        &[0, 1, 2, 3],
        vec![
            Some(vec![Some("a")]),
            None,
            Some(vec![]),
            Some(vec![Some("b")]),
        ],
    );
    let ds = write_segmented_label_list(batch, false, 2).await;
    let mut indices = crate::index::loading::load_all_indices(&ds)
        .await
        .unwrap()
        .as_ref()
        .clone();
    indices[0].index_version = version;
    let mutated = ds.as_ref().clone();
    let mut manifest = mutated.manifest.as_ref().clone();
    manifest.version += 1;
    let loc = crate::dataset::write_manifest_file(
        &mutated.table_state.storage,
        mutated.table_state.commit_handler.as_ref(),
        &mutated.table_state.base,
        &mut manifest,
        Some(indices),
        &lance_table::format::ManifestBuildConfig::default(),
        mutated.table_state.manifest_location.naming_scheme,
        None,
        false,
    )
    .await
    .unwrap();
    let mutated = Arc::new(mutated.checkout_version(loc.version).await.unwrap());
    let scope = if empty_scope {
        RoaringBitmap::new()
    } else {
        mutated.fragment_bitmap().as_ref().clone()
    };
    let expr = parse_assigned_expr(&mutated, "NOT array_has(labels, 'a')");
    let err = evaluate_assigned_scalar_filter(&mutated, "labels_idx", &expr, &scope, &[], &[])
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(
        err.to_string().contains("unsupported format version"),
        "{err}"
    );
}

#[tokio::test]
async fn assigned_label_list_rejects_mixed_domains() {
    let batch = string_list_batch(
        &[0, 1, 2, 3],
        vec![
            Some(vec![Some("a")]),
            Some(vec![Some("b")]),
            None,
            Some(vec![]),
        ],
    );
    let ds = write_segmented_label_list(batch, true, 2).await;
    let mut indices = crate::index::loading::load_all_indices(&ds)
        .await
        .unwrap()
        .as_ref()
        .clone();
    // Flip one segment to row-ID domain (v1) while the other remains row-address (v2).
    indices[0].index_version =
        lance_index::scalar::label_list::LABEL_LIST_ROW_ID_DOMAIN_VERSION as i32;
    let uuids = indices.iter().map(|i| i.uuid).collect::<Vec<_>>();
    let mutated = ds.as_ref().clone();
    let mut manifest = mutated.manifest.as_ref().clone();
    manifest.version += 1;
    let loc = crate::dataset::write_manifest_file(
        &mutated.table_state.storage,
        mutated.table_state.commit_handler.as_ref(),
        &mutated.table_state.base,
        &mut manifest,
        Some(indices),
        &lance_table::format::ManifestBuildConfig::default(),
        mutated.table_state.manifest_location.naming_scheme,
        None,
        false,
    )
    .await
    .unwrap();
    let mutated = Arc::new(mutated.checkout_version(loc.version).await.unwrap());
    let expr = parse_assigned_expr(&mutated, "array_has(labels, 'a')");
    let err = evaluate_assigned_scalar_filter(
        &mutated,
        "labels_idx",
        &expr,
        mutated.fragment_bitmap().as_ref(),
        &uuids,
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("mixes row-ID"), "{err}");
}

#[tokio::test]
async fn assigned_label_list_workers_and_payload_isolation() {
    let tmp = tempfile::tempdir().unwrap();
    let uri = tmp.path().to_str().unwrap();
    let batch = string_list_batch(
        &[0, 1, 2, 3],
        vec![
            Some(vec![Some("a")]),
            Some(vec![Some("b")]),
            Some(vec![Some("a"), None]),
            None,
        ],
    );
    let mut ds = Dataset::write(
        batch_reader(batch),
        uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::LabelList);
    let mut staged = Vec::new();
    let fragments = ds.fragment_bitmap().as_ref().clone();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(&["labels"], IndexType::LabelList, &params)
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("labels_idx", "labels", staged)
        .await
        .unwrap();
    let segments = ds.load_indices_by_name("labels_idx").await.unwrap();
    assert_eq!(segments.len(), 2);
    let seg0 = segments
        .iter()
        .find(|s| s.fragment_bitmap.as_ref().unwrap().contains(0))
        .unwrap()
        .uuid;
    let seg1 = segments
        .iter()
        .find(|s| s.fragment_bitmap.as_ref().unwrap().contains(1))
        .unwrap()
        .uuid;
    let expr = parse_assigned_expr(&ds, "array_has(labels, 'a')");
    let full_scope = ds.fragment_bitmap().as_ref().clone();

    // Partial assignment over full scope must stay conservative unknown.
    let partial = evaluate_assigned_scalar_filter(
        &Arc::new(ds.clone()),
        "labels_idx",
        &expr,
        &full_scope,
        &[seg0],
        &[],
    )
    .await
    .unwrap();
    assert_assigned_unknown(&ds, &full_scope, &partial);

    // Duplicate and unknown UUIDs must fail.
    let dup = evaluate_assigned_scalar_filter(
        &Arc::new(ds.clone()),
        "labels_idx",
        &expr,
        &full_scope,
        &[seg0, seg0],
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(dup, Error::InvalidInput { .. }), "{dup}");
    let unknown = evaluate_assigned_scalar_filter(
        &Arc::new(ds.clone()),
        "labels_idx",
        &expr,
        &full_scope,
        &[Uuid::new_v4()],
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(unknown, Error::InvalidInput { .. }), "{unknown}");

    // Delete unassigned seg1 payload and reopen to bypass caches.
    tokio::fs::remove_dir_all(tmp.path().join("_indices").join(seg1.to_string()))
        .await
        .unwrap();
    let reopened = Arc::new(Dataset::open(uri).await.unwrap());
    let scope0 = RoaringBitmap::from_iter([0]);
    let (bounds, covered) =
        evaluate_assigned_scalar_filter(&reopened, "labels_idx", &expr, &scope0, &[seg0], &[])
            .await
            .unwrap();
    assert!(bounds.is_exact());
    assert_eq!(covered, scope0);
    assert_eq!(
        assigned_mask_addresses(&reopened, &bounds.lower),
        vec![u64::from(RowAddress::new_from_parts(0, 0))]
    );
}

#[rstest]
#[case::negative_zero(-0.0f64)]
#[case::positive_zero(0.0f64)]
#[tokio::test]
async fn assigned_label_list_float_zero_array_has(
    #[case] target: f64,
    #[values(false, true)] large_list: bool,
) {
    let rows = [
        Some(vec![Some(-0.0f64)]),
        Some(vec![Some(1.0f64)]),
        Some(vec![Some(0.0f64)]),
        None,
    ];
    let values: ArrayRef = if large_list {
        let mut builder = arrow_array::builder::LargeListBuilder::new(
            arrow_array::builder::Float64Builder::new(),
        );
        for entry in rows {
            match entry {
                Some(items) => {
                    for item in items {
                        builder.values().append_option(item);
                    }
                    builder.append(true);
                }
                None => builder.append(false),
            }
        }
        Arc::new(builder.finish())
    } else {
        let mut builder =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::Float64Builder::new());
        for entry in rows {
            match entry {
                Some(items) => {
                    for item in items {
                        builder.values().append_option(item);
                    }
                    builder.append(true);
                }
                None => builder.append(false),
            }
        }
        Arc::new(builder.finish())
    };
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
        ),
        ("labels", values),
    ])
    .unwrap();
    let ds = write_segmented_label_list(batch, false, 2).await;
    let fragments = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("labels_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    // Raw (unnormalized) DataFusion expression must match both -0.0 and 0.0.
    let raw = datafusion::functions_nested::expr_fn::array_has(col("labels"), lit(target));
    let (bounds, coverage) =
        evaluate_assigned_scalar_filter(&ds, "labels_idx", &raw, &fragments, &assigned, &[])
            .await
            .unwrap();
    assert!(bounds.is_exact());
    assert_eq!(coverage, fragments);
    assert_eq!(
        assigned_mask_addresses(&ds, &bounds.lower),
        vec![
            u64::from(RowAddress::new_from_parts(0, 0)),
            u64::from(RowAddress::new_from_parts(1, 0)),
        ]
    );
}

async fn write_segmented_zonemap(
    batch: RecordBatch,
    rows_per_zone: u64,
    store_null_bitmap: bool,
    max_rows_per_file: usize,
    stable_row_ids: bool,
) -> Arc<Dataset> {
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragments = ds.fragment_bitmap().as_ref().clone();
    let params =
        ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(&serde_json::json!({
            "rows_per_zone": rows_per_zone,
            "store_null_bitmap": store_null_bitmap,
        }));
    let mut staged = Vec::new();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(&["value"], IndexType::ZoneMap, &params)
                .name("value_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("value_idx", "value", staged)
        .await
        .unwrap();
    Arc::new(ds)
}

async fn oracle_addresses(ds: &Dataset, sql: &str) -> Vec<u64> {
    let mut scan = ds.scan();
    scan.filter(sql)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .with_row_address()
        .use_scalar_index(false);
    let batch = scan.try_into_batch().await.unwrap();
    let mut addrs = batch[ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    addrs.sort_unstable();
    addrs
}

#[rstest]
#[case::eq("value = 105", col("value").eq(lit(105i32)), 2)]
#[case::range("value >= 200 AND value < 250", col("value").gt_eq(lit(200i32)).and(col("value").lt(lit(250i32))), 2)]
#[case::empty_zone("value = 999", col("value").eq(lit(999i32)), 0)]
#[tokio::test]
async fn assigned_zonemap_pruning_ranges_and_eq(
    #[case] sql: &str,
    #[case] expr: datafusion_expr::Expr,
    #[case] expected_candidates: usize,
    #[values(false, true)] stable_row_ids: bool,
) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        ("value", Int32, [0, 5, 100, 105, 200, 205, 300, 305])
    )
    .unwrap();
    let ds = write_segmented_zonemap(batch, 2, true, 2, stable_row_ids).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let (bounds, covered) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(!bounds.is_exact(), "{sql}");
    assert_eq!(bounds.domain, MaskDomain::RowAddress);
    assert_eq!(covered, scope);
    assert!(assigned_mask_addresses(&ds, &bounds.lower).is_empty());
    let candidates = assigned_mask_addresses(&ds, &bounds.upper);
    assert_eq!(candidates.len(), expected_candidates, "{sql}");
    let oracle = oracle_addresses(&ds, sql).await;
    assert!(
        oracle.iter().all(|addr| candidates.contains(addr)),
        "{sql}: oracle={oracle:?} candidates={candidates:?}"
    );
    assigned_transport_round_trip(&bounds, &covered);
}

#[rstest]
#[tokio::test]
async fn assigned_zonemap_nulls_and_mixed_and(#[values(false, true)] store_null_bitmap: bool) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("value", Int32, [None, Some(10), Some(20), None])
    )
    .unwrap();
    let ds = write_segmented_zonemap(batch, 2, store_null_bitmap, 2, false).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();

    for (sql, expr) in [
        ("value IS NULL", col("value").is_null()),
        ("value IS NOT NULL", col("value").is_not_null()),
    ] {
        let (bounds, covered) =
            evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &scope, &assigned, &[])
                .await
                .unwrap();
        let oracle = oracle_addresses(&ds, sql).await;
        if store_null_bitmap {
            assert!(bounds.is_exact(), "{sql}");
            assert_eq!(covered, scope);
            assert_eq!(assigned_mask_addresses(&ds, &bounds.lower), oracle);
            assert_eq!(assigned_mask_addresses(&ds, &bounds.upper), oracle);
        } else if sql == "value IS NULL" {
            assert!(!bounds.is_exact(), "{sql}");
            assert_eq!(covered, scope);
            assert!(assigned_mask_addresses(&ds, &bounds.lower).is_empty());
            let candidates = assigned_mask_addresses(&ds, &bounds.upper);
            assert!(oracle.iter().all(|addr| candidates.contains(addr)));
        } else {
            // `NOT (IS NULL)` cannot be pushed when null positions are inexact.
            assert_assigned_unknown(&ds, &scope, &(bounds, covered));
        }
    }

    // Mixed conjuncts with an unindexed filter must clamp even exact IS NULL to AtMost.
    let mixed = col("value").is_null().and(col("id").gt(lit(1i32)));
    let (bounds, covered) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &mixed, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(!bounds.is_exact());
    assert_eq!(covered, scope);
    assert!(assigned_mask_addresses(&ds, &bounds.lower).is_empty());
    let oracle = oracle_addresses(&ds, "value IS NULL AND id > 1").await;
    let candidates = assigned_mask_addresses(&ds, &bounds.upper);
    assert!(oracle.iter().all(|addr| candidates.contains(addr)));
    assigned_transport_round_trip(&bounds, &covered);
}

#[rstest]
#[case::or_unindexed(col("value").eq(lit(5i32)).or(col("id").gt(lit(1i32))))]
#[case::not_eq(col("value").eq(lit(5i32)).not())]
#[tokio::test]
async fn assigned_zonemap_or_unindexed_and_not_unknown(#[case] expr: datafusion_expr::Expr) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("value", Int32, [Some(5), None, Some(10), Some(20)])
    )
    .unwrap();
    let ds = write_segmented_zonemap(batch, 2, true, 2, false).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let result = evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &scope, &assigned, &[])
        .await
        .unwrap();
    assert_assigned_unknown(&ds, &scope, &result);
}

#[tokio::test]
async fn assigned_zonemap_partial_assignment_and_isolation() {
    let tmp = tempfile::tempdir().unwrap();
    let uri = tmp.path().to_str().unwrap();
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("value", Int32, [0, 1, 100, 101])
    )
    .unwrap();
    let mut ds = Dataset::write(
        batch_reader(batch),
        uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&serde_json::json!({"rows_per_zone": 2}));
    let mut staged = Vec::new();
    let fragments = ds.fragment_bitmap().as_ref().clone();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(&["value"], IndexType::ZoneMap, &params)
                .name("value_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("value_idx", "value", staged)
        .await
        .unwrap();
    let segments = ds.load_indices_by_name("value_idx").await.unwrap();
    let seg0 = segments
        .iter()
        .find(|s| s.fragment_bitmap.as_ref().unwrap().contains(0))
        .unwrap()
        .uuid;
    let seg1 = segments
        .iter()
        .find(|s| s.fragment_bitmap.as_ref().unwrap().contains(1))
        .unwrap()
        .uuid;
    let expr = col("value").eq(lit(0i32));
    let full_scope = ds.fragment_bitmap().as_ref().clone();

    let partial = evaluate_assigned_scalar_filter(
        &Arc::new(ds.clone()),
        "value_idx",
        &expr,
        &full_scope,
        &[seg0],
        &[],
    )
    .await
    .unwrap();
    assert_assigned_unknown(&ds, &full_scope, &partial);

    // Hide unassigned seg1 payload and reopen to bypass caches.
    tokio::fs::remove_dir_all(tmp.path().join("_indices").join(seg1.to_string()))
        .await
        .unwrap();
    let reopened = Arc::new(Dataset::open(uri).await.unwrap());
    let scope0 = RoaringBitmap::from_iter([0]);
    let (bounds, covered) =
        evaluate_assigned_scalar_filter(&reopened, "value_idx", &expr, &scope0, &[seg0], &[])
            .await
            .unwrap();
    assert!(!bounds.is_exact());
    assert_eq!(covered, scope0);
    assert!(assigned_mask_addresses(&reopened, &bounds.lower).is_empty());
    assert_eq!(
        assigned_mask_addresses(&reopened, &bounds.upper),
        vec![
            u64::from(RowAddress::new_from_parts(0, 0)),
            u64::from(RowAddress::new_from_parts(0, 1)),
        ]
    );
}

#[rstest]
#[case::positive_zero(0.0f64)]
#[case::negative_zero(-0.0f64)]
#[tokio::test]
async fn assigned_zonemap_float_signed_zero(#[case] target: f64) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("value", Float64, [-0.0f64, 10.0f64, 0.0f64, 20.0f64])
    )
    .unwrap();
    let ds = write_segmented_zonemap(batch, 1, true, 2, false).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let (bounds, covered) = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &col("value").eq(lit(target)),
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert!(!bounds.is_exact());
    assert_eq!(covered, scope);
    let candidates = assigned_mask_addresses(&ds, &bounds.upper);
    assert_eq!(
        candidates,
        vec![
            u64::from(RowAddress::new_from_parts(0, 0)),
            u64::from(RowAddress::new_from_parts(1, 0)),
        ]
    );
}

#[tokio::test]
async fn assigned_zonemap_null_column_with_deletion() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("value", DataType::Null, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            Arc::new(arrow_array::NullArray::new(4)),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.delete("id = 1").await.unwrap();
    let fragments = ds.fragment_bitmap().as_ref().clone();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&serde_json::json!({"rows_per_zone": 2, "store_null_bitmap": true}));
    let mut staged = Vec::new();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(&["value"], IndexType::ZoneMap, &params)
                .name("value_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("value_idx", "value", staged)
        .await
        .unwrap();
    let ds = Arc::new(ds);
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let (bounds, covered) = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &col("value").is_null(),
        &fragments,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert!(bounds.is_exact());
    assert_eq!(covered, fragments);
    assert_eq!(
        assigned_mask_addresses(&ds, &bounds.lower),
        oracle_addresses(&ds, "value IS NULL").await
    );
    assert_eq!(assigned_mask_addresses(&ds, &bounds.lower).len(), 3);
}

async fn write_segmented_bloomfilter(
    batch: RecordBatch,
    max_rows_per_file: usize,
    stable_row_ids: bool,
) -> Arc<Dataset> {
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragments = ds.fragment_bitmap().as_ref().clone();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter).with_params(
        &serde_json::json!({
            "number_of_items": 8,
            "probability": 0.001,
        }),
    );
    let mut staged = Vec::new();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(&["value"], IndexType::BloomFilter, &params)
                .name("value_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("value_idx", "value", staged)
        .await
        .unwrap();
    Arc::new(ds)
}

#[rstest]
#[case::eq("value = 105", col("value").eq(lit(105i32)))]
#[case::in_list("value IN (5, 305)", col("value").in_list(vec![lit(5i32), lit(305i32)], false))]
#[case::absent("value = 999", col("value").eq(lit(999i32)))]
#[tokio::test]
async fn assigned_bloomfilter_pruning_eq_and_in(
    #[case] sql: &str,
    #[case] expr: datafusion_expr::Expr,
    #[values(false, true)] stable_row_ids: bool,
) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        ("value", Int32, [0, 5, 100, 105, 200, 205, 300, 305])
    )
    .unwrap();
    let ds = write_segmented_bloomfilter(batch, 2, stable_row_ids).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let (bounds, covered) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(!bounds.is_exact(), "{sql}");
    assert_eq!(bounds.domain, MaskDomain::RowAddress);
    assert_eq!(covered, scope);
    assert!(assigned_mask_addresses(&ds, &bounds.lower).is_empty());
    let candidates = assigned_mask_addresses(&ds, &bounds.upper);
    assert!(candidates.len() < 8, "{sql}: candidates={candidates:?}");
    let oracle = oracle_addresses(&ds, sql).await;
    assert!(
        oracle.iter().all(|addr| candidates.contains(addr)),
        "{sql}: oracle={oracle:?} candidates={candidates:?}"
    );
    assigned_transport_round_trip(&bounds, &covered);
}

#[tokio::test]
async fn assigned_bloomfilter_nulls_mixed_and_unsupported() {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("value", Int32, [None, Some(10), Some(20), None])
    )
    .unwrap();
    let ds = write_segmented_bloomfilter(batch, 2, false).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();

    // Standalone IS NULL with modern null bitmap is exact.
    let (null_bounds, null_covered) = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &col("value").is_null(),
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    let oracle_nulls = oracle_addresses(&ds, "value IS NULL").await;
    assert!(null_bounds.is_exact());
    assert_eq!(null_covered, scope);
    assert_eq!(
        assigned_mask_addresses(&ds, &null_bounds.lower),
        oracle_nulls
    );
    assert_eq!(
        assigned_mask_addresses(&ds, &null_bounds.upper),
        oracle_nulls
    );

    // Mixed conjunct with unindexed filter must clamp exact IS NULL to AtMost.
    let mixed = col("value").is_null().and(col("id").gt(lit(1i32)));
    let (mixed_bounds, mixed_covered) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &mixed, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(!mixed_bounds.is_exact());
    assert_eq!(mixed_covered, scope);
    assert!(assigned_mask_addresses(&ds, &mixed_bounds.lower).is_empty());
    let oracle_mixed = oracle_addresses(&ds, "value IS NULL AND id > 1").await;
    let mixed_candidates = assigned_mask_addresses(&ds, &mixed_bounds.upper);
    assert!(oracle_mixed.iter().all(|a| mixed_candidates.contains(a)));

    // Non-null mixed conjunct also stays pruned AtMost over the full scope.
    let mixed_eq = col("value").eq(lit(10i32)).and(col("id").gt(lit(0i32)));
    let (mixed_eq_bounds, mixed_eq_covered) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &mixed_eq, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(!mixed_eq_bounds.is_exact());
    assert_eq!(mixed_eq_covered, scope);
    assert!(assigned_mask_addresses(&ds, &mixed_eq_bounds.lower).is_empty());
    let oracle_mixed_eq = oracle_addresses(&ds, "value = 10 AND id > 0").await;
    let mixed_eq_candidates = assigned_mask_addresses(&ds, &mixed_eq_bounds.upper);
    assert!(mixed_eq_candidates.len() < 4);
    assert!(
        oracle_mixed_eq
            .iter()
            .all(|a| mixed_eq_candidates.contains(a))
    );

    // Unsupported predicates (range, NOT, IS NOT NULL, OR unindexed) remain unknown.
    for expr in [
        col("value").gt(lit(10i32)),
        col("value").not_eq(lit(10i32)),
        col("value").is_not_null(),
        col("value").eq(lit(10i32)).or(col("id").gt(lit(1i32))),
    ] {
        let result =
            evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &scope, &assigned, &[])
                .await
                .unwrap();
        assert_assigned_unknown(&ds, &scope, &result);
    }

    // Partial assignment remains unknown.
    let partial = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &col("value").eq(lit(10i32)),
        &scope,
        &assigned[..1],
        &[],
    )
    .await
    .unwrap();
    assert_assigned_unknown(&ds, &scope, &partial);
}

#[rstest]
#[case::pos_zero(0.0f64)]
#[case::neg_zero(-0.0f64)]
#[tokio::test]
async fn assigned_bloomfilter_float_signed_zero(#[case] probe: f64) {
    let values = Arc::new(Float64Array::from(vec![
        Some(-0.0),
        Some(1.0),
        Some(0.0),
        Some(2.0),
        None,
        Some(3.0),
    ])) as ArrayRef;
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from((0..6).collect::<Vec<_>>())) as ArrayRef,
        ),
        ("value", values),
    ])
    .unwrap();
    let ds = write_segmented_bloomfilter(batch, 2, false).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let expr = col("value").eq(lit(probe));
    let (bounds, covered) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(!bounds.is_exact());
    assert_eq!(covered, scope);
    let oracle = oracle_addresses(&ds, &format!("value = {probe:?}")).await;
    assert_eq!(oracle.len(), 2);
    let candidates = assigned_mask_addresses(&ds, &bounds.upper);
    assert!(
        oracle.iter().all(|a| candidates.contains(a)),
        "probe={probe:?}: oracle={oracle:?} candidates={candidates:?}"
    );
}

#[rstest]
#[case::eq("value = 'beta'", col("value").eq(lit("beta")))]
#[case::in_list(
    "value IN ('alpha', 'delta')",
    col("value").in_list(vec![lit("alpha"), lit("delta")], false)
)]
#[case::absent("value = 'missing'", col("value").eq(lit("missing")))]
#[tokio::test]
async fn assigned_bloomfilter_utf8_eq_and_in(
    #[case] sql: &str,
    #[case] expr: datafusion_expr::Expr,
) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5]),
        (
            "value",
            Utf8,
            ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        )
    )
    .unwrap();
    let ds = write_segmented_bloomfilter(batch, 2, false).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let (bounds, covered) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(!bounds.is_exact(), "{sql}");
    assert_eq!(bounds.domain, MaskDomain::RowAddress);
    assert_eq!(covered, scope);
    assert!(assigned_mask_addresses(&ds, &bounds.lower).is_empty());
    let candidates = assigned_mask_addresses(&ds, &bounds.upper);
    assert!(candidates.len() < 6, "{sql}: candidates={candidates:?}");
    let oracle = oracle_addresses(&ds, sql).await;
    assert!(
        oracle.iter().all(|addr| candidates.contains(addr)),
        "{sql}: oracle={oracle:?} candidates={candidates:?}"
    );
    assigned_transport_round_trip(&bounds, &covered);
}

#[tokio::test]
async fn assigned_bloomfilter_legacy_no_null_bitmap() {
    use lance_index::scalar::{
        IndexStore, bloomfilter::BLOOMFILTER_FILENAME, lance_format::LanceIndexStore,
    };
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("value", Int32, [None, Some(10), Some(20), Some(30)])
    )
    .unwrap();
    let ds = write_segmented_bloomfilter(batch, 2, false).await;
    let segments = ds.load_indices_by_name("value_idx").await.unwrap();
    for seg in &segments {
        let store = LanceIndexStore::new(
            ds.table_state.storage.clone(),
            ds.indices_dir().join(seg.uuid.to_string()),
            Arc::new(lance_core::cache::LanceCache::no_cache()),
        );
        let reader = store.open_index_file(BLOOMFILTER_FILENAME).await.unwrap();
        let rows = reader
            .read_record_batch(0, reader.num_rows() as u64)
            .await
            .unwrap();
        let mut legacy_schema = arrow_schema::Schema::from(reader.schema());
        drop(reader);
        assert!(legacy_schema.metadata.remove("null_bitmap").is_some());
        let mut writer = store
            .new_index_file(BLOOMFILTER_FILENAME, Arc::new(legacy_schema))
            .await
            .unwrap();
        writer.write_record_batch(rows).await.unwrap();
        writer.finish().await.unwrap();
    }
    // Clear stored file sizes so the reader does not seek using the old
    // pre-strip byte length (which included the removed null_bitmap buffer).
    let mut indices = crate::index::loading::load_all_indices(&ds)
        .await
        .unwrap()
        .as_ref()
        .clone();
    for index in &mut indices {
        if index.name == "value_idx" {
            index.files = None;
        }
    }
    let mut manifest = ds.manifest.as_ref().clone();
    manifest.version += 1;
    let loc = crate::dataset::write_manifest_file(
        &ds.table_state.storage,
        ds.table_state.commit_handler.as_ref(),
        &ds.table_state.base,
        &mut manifest,
        Some(indices),
        &lance_table::format::ManifestBuildConfig::default(),
        ds.table_state.manifest_location.naming_scheme,
        None,
        false,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds.checkout_version(loc.version).await.unwrap());
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = segments.iter().map(|s| s.uuid).collect::<Vec<_>>();
    let (bounds, covered) = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &col("value").is_null(),
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert!(!bounds.is_exact());
    assert_eq!(bounds.domain, MaskDomain::RowAddress);
    assert_eq!(covered, scope);
    assert!(assigned_mask_addresses(&ds, &bounds.lower).is_empty());
    let candidates = assigned_mask_addresses(&ds, &bounds.upper);
    let oracle = oracle_addresses(&ds, "value IS NULL").await;
    assert_eq!(oracle.len(), 1);
    assert!(oracle.iter().all(|a| candidates.contains(a)));
    assert!(candidates.len() < 4);
}

async fn write_segmented_ngram(
    batch: RecordBatch,
    max_rows_per_file: usize,
    stable_row_ids: bool,
) -> Arc<Dataset> {
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragments = ds.fragment_bitmap().as_ref().clone();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::NGram);
    let mut staged = Vec::new();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(&["value"], IndexType::NGram, &params)
                .name("value_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("value_idx", "value", staged)
        .await
        .unwrap();
    Arc::new(ds)
}

#[rstest]
#[tokio::test]
async fn assigned_ngram_contains_regex_and_exact_empty(
    #[values(false, true)] stable_row_ids: bool,
) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5]),
        (
            "value",
            Utf8,
            [
                Some("alpha one"),
                Some("beta two"),
                None,
                Some("delta four"),
                Some("epsilon five"),
                Some("zeta six")
            ]
        )
    )
    .unwrap();
    let ds = write_segmented_ngram(batch, 2, stable_row_ids).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();

    for sql in [
        "contains(value, 'alpha')",
        "regexp_like(value, '.*delta.*')",
        "contains(value, 'alpha') AND id > 0",
    ] {
        let expr = parse_assigned_expr(&ds, sql);
        let (bounds, covered) =
            evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &scope, &assigned, &[])
                .await
                .unwrap();
        assert!(!bounds.is_exact(), "{sql}");
        assert_eq!(bounds.domain, MaskDomain::RowAddress, "{sql}");
        assert_eq!(covered, scope, "{sql}");
        assert!(
            assigned_mask_addresses(&ds, &bounds.lower).is_empty(),
            "{sql}"
        );
        let candidates = assigned_mask_addresses(&ds, &bounds.upper);
        assert!(candidates.len() < 6, "{sql}: candidates={candidates:?}");
        let oracle = oracle_addresses(&ds, sql).await;
        assert!(
            oracle.iter().all(|addr| candidates.contains(addr)),
            "{sql}: oracle={oracle:?} candidates={candidates:?}"
        );
        assigned_transport_round_trip(&bounds, &covered);
    }

    // Absent trigram returns exact-empty over the full evaluated scope.
    let absent_expr = parse_assigned_expr(&ds, "contains(value, 'zzz')");
    let (absent_bounds, absent_covered) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &absent_expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(absent_bounds.is_exact());
    assert_eq!(absent_bounds.domain, MaskDomain::RowAddress);
    assert_eq!(absent_covered, scope);
    assert!(assigned_mask_addresses(&ds, &absent_bounds.lower).is_empty());
    assert!(assigned_mask_addresses(&ds, &absent_bounds.upper).is_empty());
    assigned_transport_round_trip(&absent_bounds, &absent_covered);

    // Mixed conjunct with absent trigram clamps exact-empty to AtMost(empty).
    let mixed_absent = parse_assigned_expr(&ds, "contains(value, 'zzz') AND id > 0");
    let (mixed_bounds, mixed_covered) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &mixed_absent, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(!mixed_bounds.is_exact());
    assert_eq!(mixed_covered, scope);
    assert!(assigned_mask_addresses(&ds, &mixed_bounds.lower).is_empty());
    assert!(assigned_mask_addresses(&ds, &mixed_bounds.upper).is_empty());
}

#[tokio::test]
async fn assigned_ngram_unsupported_and_partial() {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "value",
            Utf8,
            [Some("alpha"), Some("beta"), None, Some("gamma")]
        )
    )
    .unwrap();
    let ds = write_segmented_ngram(batch, 2, false).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();

    for sql in [
        "contains(value, 'a')",
        "contains(value, 'ab')",
        "contains(value, '日本')",
        "contains(value, '')",
        "regexp_like(value, 'a.b')",
        "NOT contains(value, 'alpha')",
        "value = 'alpha'",
        "value IS NULL",
        "contains(value, 'alpha') OR id > 1",
    ] {
        let expr = parse_assigned_expr(&ds, sql);
        let result =
            evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &scope, &assigned, &[])
                .await
                .unwrap();
        assert_assigned_unknown(&ds, &scope, &result);
    }

    // 3-char punctuation needle passes parser width check, yields zero tokens
    // under AlphaNumOnlyFilter, and returns AtLeast(empty) -> full live scope.
    let punct_expr = parse_assigned_expr(&ds, "contains(value, '---')");
    let (punct_bounds, punct_covered) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &punct_expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(!punct_bounds.is_exact());
    assert_eq!(punct_bounds.domain, MaskDomain::RowAddress);
    assert_eq!(punct_covered, scope);
    assert!(assigned_mask_addresses(&ds, &punct_bounds.lower).is_empty());
    assert_eq!(assigned_mask_addresses(&ds, &punct_bounds.upper).len(), 4);

    let partial = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &parse_assigned_expr(&ds, "contains(value, 'alpha')"),
        &scope,
        &assigned[..1],
        &[],
    )
    .await
    .unwrap();
    assert_assigned_unknown(&ds, &scope, &partial);
}

#[rstest]
#[tokio::test]
async fn assigned_ngram_adversarial_bounds(#[values(false, true)] stable_row_ids: bool) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        (
            "value",
            Utf8,
            [
                Some("abc---bcd"),
                Some("abcd"),
                Some("ABCD"),
                None,
                Some(""),
                Some("éxyz"),
                Some("日本語"),
                Some("aaaa")
            ]
        )
    )
    .unwrap();
    let ds = write_segmented_ngram(batch, 2, stable_row_ids).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    for sql in [
        "contains(value, 'abcd')",
        "contains(value, 'abc') AND contains(value, 'bcd')",
        "contains(value, 'abcd') OR contains(value, 'aaaa')",
        "contains(value, 'abcd') AND (id = 1 OR id = 2)",
        "regexp_like(value, '^abcd[0-9]?$')",
        "value LIKE '%abcd%'",
        "contains(value, 'éxy')",
        "contains(value, 'éxy')",
        "contains(value, '日本語')",
        "contains(value, 'aaaa')",
    ] {
        let (bounds, covered) = evaluate_assigned_scalar_filter(
            &ds,
            "value_idx",
            &parse_assigned_expr(&ds, sql),
            &scope,
            &assigned,
            &[],
        )
        .await
        .unwrap();
        let oracle = oracle_addresses(&ds, sql).await;
        let lower = assigned_mask_addresses(&ds, &bounds.lower);
        let upper = assigned_mask_addresses(&ds, &bounds.upper);
        assert_eq!(covered, scope, "{sql}");
        assert!(!bounds.is_exact(), "{sql}");
        assert!(
            lower.iter().all(|a| oracle.contains(a)),
            "{sql}: lower={lower:?}"
        );
        assert!(
            oracle.iter().all(|a| upper.contains(a)),
            "{sql}: oracle={oracle:?} upper={upper:?}"
        );
        if sql == "regexp_like(value, '^abcd[0-9]?$')" {
            assert_eq!(oracle.len(), 1);
        }
        if sql == "contains(value, 'abcd')" {
            // No positions are stored: these independent grams are a real false positive.
            let false_positive = u64::from(RowAddress::new_from_parts(scope.min().unwrap(), 0));
            assert!(upper.contains(&false_positive));
            assert!(!oracle.contains(&false_positive));
            assert_eq!(oracle.len(), 1);
        }
        assigned_transport_round_trip(&bounds, &covered);
    }
    // The optimizer rewrites an anchored literal regex to equality. NGram
    // cannot evaluate that predicate, so it must retain unknown bounds.
    let anchored_literal = parse_assigned_expr(&ds, "regexp_like(value, '^abcd$')");
    assert!(matches!(
        &anchored_literal,
        Expr::BinaryExpr(BinaryExpr {
            op: ComparisonOperator::Eq,
            ..
        })
    ));
    let fallback = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &anchored_literal,
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert_assigned_unknown(&ds, &scope, &fallback);
    let oracle = oracle_addresses(&ds, "regexp_like(value, '^abcd$')").await;
    assert_eq!(oracle.len(), 1);
    assert!(oracle.iter().all(|addr| fallback.0.upper.selected(*addr)));

    let deleted_address = oracle_addresses(&ds, "id = 1").await;
    assert_eq!(deleted_address.len(), 1);
    let mut ds = Arc::try_unwrap(ds).unwrap();
    ds.delete("id = 1").await.unwrap();
    let ds = Arc::new(ds);
    let (bounds, covered) = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &parse_assigned_expr(&ds, "contains(value, 'abcd')"),
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert_eq!(covered, scope);
    assert!(!bounds.is_exact());
    let candidates = assigned_mask_addresses(&ds, &bounds.upper);
    assert!(!candidates.contains(&deleted_address[0]));
    assert!(
        oracle_addresses(&ds, "contains(value, 'abcd')")
            .await
            .is_empty()
    );
}

#[rstest]
#[tokio::test]
async fn assigned_ngram_rejects_future_v2(#[values(false, true)] empty_scope: bool) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("value", Utf8, ["alpha", "beta", "gamma", "delta"])
    )
    .unwrap();
    let ds = write_segmented_ngram(batch, 2, false).await;
    let mut indices = crate::index::loading::load_all_indices(&ds)
        .await
        .unwrap()
        .as_ref()
        .clone();
    indices[0].index_version = 2;
    let mut manifest = ds.manifest.as_ref().clone();
    manifest.version += 1;
    let loc = crate::dataset::write_manifest_file(
        &ds.table_state.storage,
        ds.table_state.commit_handler.as_ref(),
        &ds.table_state.base,
        &mut manifest,
        Some(indices),
        &lance_table::format::ManifestBuildConfig::default(),
        ds.table_state.manifest_location.naming_scheme,
        None,
        false,
    )
    .await
    .unwrap();
    let mutated = Arc::new(ds.checkout_version(loc.version).await.unwrap());
    let scope = if empty_scope {
        RoaringBitmap::new()
    } else {
        mutated.fragment_bitmap().as_ref().clone()
    };
    let expr = parse_assigned_expr(&mutated, "contains(value, 'alpha')");
    let err = evaluate_assigned_scalar_filter(&mutated, "value_idx", &expr, &scope, &[], &[])
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
}

async fn assigned_fm_fixture(stable_row_ids: bool, large_utf8: bool) -> Arc<Dataset> {
    let values = vec![
        Some("alpha"),
        Some("xalpha"),
        None,
        Some(""),
        Some("a b"),
        Some("a\0b"),
        Some("日本語"),
        Some("aaaa"),
    ];
    let batch = if large_utf8 {
        record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
            ("value", LargeUtf8, values)
        )
    } else {
        record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
            ("value", Utf8, values)
        )
    }
    .unwrap();
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
    let fragments = ds.fragment_bitmap().as_ref().clone();
    let mut staged = Vec::new();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(&["value"], IndexType::Fm, &params)
                .name("value_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("value_idx", "value", staged)
        .await
        .unwrap();
    Arc::new(ds)
}

#[rstest]
#[case::substring("contains(value, 'alpha')", &[0, 1])]
#[case::short("contains(value, 'al')", &[0, 1])]
#[case::single_character("contains(value, 'a')", &[0, 1, 4, 5, 7])]
#[case::unicode("contains(value, '日本')", &[6])]
#[case::case_sensitive("contains(value, 'ALPHA')", &[])]
#[case::absent("contains(value, 'zzz')", &[])]
#[case::repeated("contains(value, 'aaa')", &[7])]
#[case::or("contains(value, 'alpha') OR contains(value, 'aaa')", &[0, 1, 7])]
#[tokio::test]
async fn assigned_fm_exact_predicates(
    #[case] sql: &str,
    #[case] expected_ids: &[i32],
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] large_utf8: bool,
) {
    let ds = assigned_fm_fixture(stable_row_ids, large_utf8).await;
    let segments = ds.load_indices_by_name("value_idx").await.unwrap();
    assert_eq!(segments.len(), 4);
    let assigned = segments.iter().map(|s| s.uuid).collect::<Vec<_>>();
    let scope = ds.fragment_bitmap().as_ref().clone();
    let (bounds, covered) = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &parse_assigned_expr(&ds, sql),
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert!(bounds.is_exact(), "{sql}");
    assert_eq!(bounds.domain, MaskDomain::RowAddress);
    assert_eq!(covered, scope);
    let oracle = oracle_addresses(&ds, sql).await;
    assert_eq!(assigned_mask_addresses(&ds, &bounds.lower), oracle, "{sql}");
    assert_eq!(assigned_mask_addresses(&ds, &bounds.upper), oracle, "{sql}");
    let mut scan = ds.scan();
    scan.filter(sql)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .use_scalar_index(false);
    let expected = scan.try_into_batch().await.unwrap();
    assert_eq!(
        expected["id"].as_primitive::<Int32Type>().values().as_ref(),
        expected_ids
    );
    if !oracle.is_empty() {
        let projection = ds
            .empty_projection()
            .union_column("id", OnMissing::Error)
            .unwrap();
        let materialized = take_physical(
            &ds,
            TakeSelection::RowAddresses(&oracle),
            &projection,
            false,
            TakeOptions::default(),
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(&materialized["id"], &expected["id"]);
    }
    assigned_transport_round_trip(&bounds, &covered);
}

#[rstest]
#[case::space("contains(value, 'a b')")]
#[case::absent_space("contains(value, 'z z')")]
#[case::residual("contains(value, 'alpha') AND id = 1")]
#[case::mixed_or("contains(value, 'alpha') OR contains(value, 'a b')")]
#[tokio::test]
async fn assigned_fm_conservative_bounds(
    #[case] sql: &str,
    #[values(false, true)] stable_row_ids: bool,
) {
    let ds = assigned_fm_fixture(stable_row_ids, false).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let (bounds, covered) = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &parse_assigned_expr(&ds, sql),
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert_eq!(covered, scope);
    assert!(!bounds.is_exact(), "{sql}");
    let oracle = oracle_addresses(&ds, sql).await;
    let lower = assigned_mask_addresses(&ds, &bounds.lower);
    let upper = assigned_mask_addresses(&ds, &bounds.upper);
    assert!(lower.iter().all(|a| oracle.contains(a)), "{sql}");
    assert!(oracle.iter().all(|a| upper.contains(a)), "{sql}");
    if sql == "contains(value, 'a b')" {
        let false_positive = oracle_addresses(&ds, "id = 5").await;
        assert_eq!(oracle.len(), 1);
        assert_eq!(upper.len(), 2);
        assert!(upper.contains(&false_positive[0]));
        assert!(!oracle.contains(&false_positive[0]));
    }
    if sql == "contains(value, 'z z')" {
        assert!(oracle.is_empty());
        assert!(lower.is_empty());
        assert!(upper.is_empty());
        // Empty candidates still require a residual; the round trip below
        // must preserve the nonexact classification asserted above.
    }
    if sql == "contains(value, 'alpha') OR contains(value, 'a b')" {
        let guaranteed = oracle_addresses(&ds, "contains(value, 'alpha')").await;
        assert!(!guaranteed.is_empty());
        assert!(guaranteed.iter().all(|address| lower.contains(address)));
    }
    assigned_transport_round_trip(&bounds, &covered);
}

#[rstest]
#[case::empty("contains(value, '')")]
#[case::nul("contains(value, 'a\0b')")]
#[case::null_pattern("contains(value, NULL)")]
#[case::not("NOT contains(value, 'alpha')")]
#[case::equality("value = 'alpha'")]
#[case::is_null("value IS NULL")]
#[case::is_not_null("value IS NOT NULL")]
#[case::regex("regexp_like(value, '^alpha[0-9]?$')")]
#[case::unindexed_or("contains(value, 'alpha') OR id = 6")]
#[tokio::test]
async fn assigned_fm_unsupported_predicates(#[case] sql: &str) {
    let ds = assigned_fm_fixture(false, false).await;
    let scope = ds.fragment_bitmap().as_ref().clone();
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let result = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &parse_assigned_expr(&ds, sql),
        &scope,
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert_assigned_unknown(&ds, &scope, &result);
    let oracle = oracle_addresses(&ds, sql).await;
    assert!(oracle.iter().all(|a| result.0.upper.selected(*a)), "{sql}");
    if sql.starts_with("NOT ") {
        let null = oracle_addresses(&ds, "id = 2").await;
        assert!(!oracle.contains(&null[0]));
    }
}

#[rstest]
#[tokio::test]
async fn assigned_fm_scope_deletion_and_assignment(#[values(false, true)] stable_row_ids: bool) {
    let pinned = assigned_fm_fixture(stable_row_ids, false).await;
    let segments = pinned.load_indices_by_name("value_idx").await.unwrap();
    let assigned = segments.iter().map(|s| s.uuid).collect::<Vec<_>>();
    let scope = pinned.fragment_bitmap().as_ref().clone();
    for sql in ["contains(value, 'alpha')", "contains(value, 'zzz')"] {
        let expr = parse_assigned_expr(&pinned, sql);
        for assignment in [&assigned[..1], &assigned[1..]] {
            let result = evaluate_assigned_scalar_filter(
                &pinned,
                "value_idx",
                &expr,
                &scope,
                assignment,
                &[],
            )
            .await
            .unwrap();
            assert_assigned_unknown(&pinned, &scope, &result);
        }
        // Segment ownership and output scope are independent. A worker can
        // evaluate exactly only where its complete contributor set covers scope.
        for segment in segments.iter() {
            let worker_scope = segment.fragment_bitmap.as_ref().unwrap();
            let (bounds, covered) = evaluate_assigned_scalar_filter(
                &pinned,
                "value_idx",
                &expr,
                worker_scope,
                &[segment.uuid],
                &[],
            )
            .await
            .unwrap();
            assert!(bounds.is_exact());
            assert_eq!(&covered, worker_scope);
            let oracle = oracle_addresses(&pinned, sql)
                .await
                .into_iter()
                .filter(|a| worker_scope.contains(RowAddress::from(*a).fragment_id()))
                .collect::<Vec<_>>();
            assert_eq!(assigned_mask_addresses(&pinned, &bounds.upper), oracle);
        }
    }
    let expr = parse_assigned_expr(&pinned, "contains(value, 'alpha')");
    for invalid in [vec![assigned[0], assigned[0]], vec![Uuid::new_v4()]] {
        let error = evaluate_assigned_scalar_filter(
            &pinned,
            "value_idx",
            &expr,
            &RoaringBitmap::new(),
            &invalid,
            &[],
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("duplicate UUID")
                || error.to_string().contains("not committed under"),
            "{error}"
        );
    }
    let error = evaluate_assigned_scalar_filter(
        &pinned,
        "value_idx",
        &expr,
        &RoaringBitmap::from_iter([u32::MAX]),
        &assigned,
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("unknown fragment ID"), "{error}");

    let deleted = oracle_addresses(&pinned, "id = 1").await;
    let mut ds = pinned.as_ref().clone();
    ds.delete("id = 1").await.unwrap();
    let ds = Arc::new(ds);
    let (bounds, covered) =
        evaluate_assigned_scalar_filter(&ds, "value_idx", &expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert!(bounds.is_exact());
    assert_eq!(covered, scope);
    let oracle = oracle_addresses(&ds, "contains(value, 'alpha')").await;
    assert_eq!(oracle.len(), 1);
    assert_eq!(assigned_mask_addresses(&ds, &bounds.lower), oracle);
    assert_eq!(assigned_mask_addresses(&ds, &bounds.upper), oracle);
    assert!(!bounds.upper.selected(deleted[0]));
    let pinned_result =
        evaluate_assigned_scalar_filter(&pinned, "value_idx", &expr, &scope, &assigned, &[])
            .await
            .unwrap();
    assert_eq!(
        assigned_mask_addresses(&pinned, &pinned_result.0.lower).len(),
        2
    );

    let mut replacement = ds.as_ref().clone();
    replacement
        .create_index(
            &["value"],
            IndexType::Fm,
            Some("value_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Fm),
            true,
        )
        .await
        .unwrap();
    let replacement = Arc::new(replacement);
    let error = evaluate_assigned_scalar_filter(
        &replacement,
        "value_idx",
        &expr,
        &RoaringBitmap::new(),
        &assigned,
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("not committed under"), "{error}");
}

#[tokio::test]
async fn assigned_fm_does_not_read_unassigned_payload() {
    let tmp = tempfile::tempdir().unwrap();
    let uri = tmp.path().to_str().unwrap();
    let batch = record_batch!(("value", Utf8, ["alpha", "beta"])).unwrap();
    let mut ds = Dataset::write(batch_reader(batch.clone()), uri, None)
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
    ds.create_index(
        &["value"],
        IndexType::Fm,
        Some("value_idx".into()),
        &params,
        true,
    )
    .await
    .unwrap();
    ds.append(batch_reader(batch), None).await.unwrap();
    let uncommitted = ds
        .create_index_builder(&["value"], IndexType::Fm, &params)
        .name("value_idx".into())
        .replace(true)
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    let first = ds.load_indices_by_name("value_idx").await.unwrap()[0].clone();
    // Commit both contributors explicitly, keeping their independent files.
    let new_uuid = uncommitted.uuid;
    ds.commit_existing_index_segments("value_idx", "value", vec![first.clone(), uncommitted])
        .await
        .unwrap();
    let indices = ds.load_indices_by_name("value_idx").await.unwrap();
    assert!(indices.iter().any(|s| s.uuid == first.uuid));
    assert_eq!(indices.len(), 2);
    tokio::fs::remove_dir_all(tmp.path().join("_indices").join(new_uuid.to_string()))
        .await
        .unwrap();
    let ds = Arc::new(Dataset::open(uri).await.unwrap());
    let expr = parse_assigned_expr(&ds, "contains(value, 'alpha')");
    let (bounds, covered) = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &expr,
        &RoaringBitmap::from_iter([0]),
        &[first.uuid],
        &[],
    )
    .await
    .unwrap();
    assert!(bounds.is_exact());
    assert_eq!(covered, RoaringBitmap::from_iter([0]));
    assert_eq!(assigned_mask_addresses(&ds, &bounds.lower), vec![0]);
    assert_eq!(assigned_mask_addresses(&ds, &bounds.upper), vec![0]);
    let error = evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &expr,
        &RoaringBitmap::from_iter([1]),
        &[new_uuid],
        &[],
    )
    .await
    .unwrap_err();
    // FM discovers partitions by listing the segment directory. Removing the
    // whole directory yields an empty listing, which its loader rejects.
    assert!(
        matches!(error.find_root(), Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("no FM-Index partition files found"),
        "{error}"
    );
}

#[rstest]
#[case::negative(-1)]
#[case::future(11)]
#[tokio::test]
async fn assigned_fm_rejects_unsupported_versions(
    #[case] version: i32,
    #[values(false, true)] empty_scope: bool,
) {
    let ds = assigned_fm_fixture(false, false).await;
    let mut indices = crate::index::loading::load_all_indices(&ds)
        .await
        .unwrap()
        .as_ref()
        .clone();
    indices[0].index_version = version;
    let mut manifest = ds.manifest.as_ref().clone();
    manifest.version += 1;
    let loc = crate::dataset::write_manifest_file(
        &ds.table_state.storage,
        ds.table_state.commit_handler.as_ref(),
        &ds.table_state.base,
        &mut manifest,
        Some(indices),
        &lance_table::format::ManifestBuildConfig::default(),
        ds.table_state.manifest_location.naming_scheme,
        None,
        false,
    )
    .await
    .unwrap();
    let mutated = Arc::new(ds.checkout_version(loc.version).await.unwrap());
    let scope = if empty_scope {
        RoaringBitmap::new()
    } else {
        mutated.fragment_bitmap().as_ref().clone()
    };
    let error = evaluate_assigned_scalar_filter(
        &mutated,
        "value_idx",
        &parse_assigned_expr(&mutated, "contains(value, 'alpha')"),
        &scope,
        &[],
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(
        error.to_string().contains("unsupported format version"),
        "{error}"
    );
}

#[cfg(feature = "geo")]
async fn assigned_rtree_fixture(uri: &str, stable: bool) -> Arc<Dataset> {
    let geometries: Vec<Option<Geometry>> = vec![
        Some(wkt!(POINT(1.0 1.0)).into()),
        Some(wkt!(POINT(0.0 1.0)).into()),
        Some(wkt!(POINT(5.0 5.0)).into()),
        Some(wkt!(LINESTRING(0.0 0.0, 2.0 2.0)).into()),
        None,
        None,
        Some(LineString::new(vec![]).into()),
        Some(Polygon::new(LineString::new(vec![]), vec![]).into()),
        Some(wkt!(LINESTRING(-1.0 1.0, 3.0 1.0)).into()),
        Some(wkt!(POLYGON((1.0 1.0, 3.0 1.0, 3.0 3.0, 1.0 3.0, 1.0 1.0))).into()),
    ];
    let geometry = WkbBuilder::<i32>::from_nullable_geometries(&geometries, WkbType::default())
        .unwrap()
        .finish();
    let batch = record_batch!(("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]))
        .unwrap()
        .try_with_column(
            geometry.data_type().to_field("geometry", true),
            geometry.to_array_ref(),
        )
        .unwrap();
    let mut ds = Dataset::write(
        batch_reader(batch),
        uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: stable,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::RTree);
    let fragments = ds.fragment_bitmap().as_ref().clone();
    let mut staged = Vec::new();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(&["geometry"], IndexType::RTree, &params)
                .name("geometry_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("geometry_idx", "geometry", staged)
        .await
        .unwrap();
    Arc::new(ds)
}

#[cfg(feature = "geo")]
#[rstest]
#[tokio::test]
async fn assigned_rtree_relations(
    #[values(false, true)] stable: bool,
    #[values(false, true)] literal_first: bool,
    #[values(
        "ST_Intersects",
        "ST_Contains",
        "ST_Within",
        "ST_Touches",
        "ST_Crosses",
        "ST_Overlaps",
        "ST_Covers",
        "ST_CoveredBy"
    )]
    relation: &str,
) {
    let ds = assigned_rtree_fixture("memory://", stable).await;
    let segments = ds.load_indices_by_name("geometry_idx").await.unwrap();
    assert_eq!(segments.len(), 5);
    assert!(
        segments
            .iter()
            .all(|s| s.index_version == i32::from(stable))
    );
    let assigned = segments.iter().map(|s| s.uuid).collect::<Vec<_>>();
    let region = "ST_GeomFromText('POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))')";
    let sql = if literal_first {
        format!("{relation}({region}, geometry)")
    } else {
        format!("{relation}(geometry, {region})")
    };
    let (bounds, covered) = evaluate_assigned_scalar_filter(
        &ds,
        "geometry_idx",
        &parse_assigned_expr(&ds, &sql),
        ds.fragment_bitmap(),
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert_eq!(&covered, ds.fragment_bitmap().as_ref());
    assert_eq!(bounds.domain, MaskDomain::RowAddress);
    assert!(!bounds.is_exact());
    assert_eq!(bounds.lower, RowAddrMask::allow_nothing());
    let truth = oracle_addresses(&ds, &sql).await;
    let upper = assigned_mask_addresses(&ds, &bounds.upper);
    assert!(truth.iter().all(|a| upper.contains(a)), "{sql}");
    // Both NULL-only and empty-only fragments are covered, but not spatial hits.
    for address in oracle_addresses(&ds, "id IN (4, 5, 6, 7)").await {
        assert!(!bounds.upper.selected(address));
    }
    if relation == "ST_Contains" && literal_first {
        assert!(truth.contains(&oracle_addresses(&ds, "id = 0").await[0]));
        assert!(!truth.contains(&oracle_addresses(&ds, "id = 1").await[0]));
    }
    if relation == "ST_Covers" && literal_first {
        assert!(truth.contains(&oracle_addresses(&ds, "id = 1").await[0]));
    }
    assigned_transport_round_trip(&bounds, &covered);
}

#[cfg(feature = "geo")]
#[rstest]
#[case::false_positive("POINT (0 2)", true)]
#[case::absent("POINT (100 100)", false)]
#[tokio::test]
async fn assigned_rtree_empty_and_false_positive(
    #[case] wkt: &str,
    #[case] has_candidate: bool,
    #[values(false, true)] stable: bool,
) {
    let ds = assigned_rtree_fixture("memory://", stable).await;
    let assigned = ds
        .load_indices_by_name("geometry_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let sql = format!("ST_Intersects(geometry, ST_GeomFromText('{wkt}'))");
    let (bounds, covered) = evaluate_assigned_scalar_filter(
        &ds,
        "geometry_idx",
        &parse_assigned_expr(&ds, &sql),
        ds.fragment_bitmap(),
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert_eq!(&covered, ds.fragment_bitmap().as_ref());
    assert!(!bounds.is_exact());
    assert!(oracle_addresses(&ds, &sql).await.is_empty());
    assert!(assigned_mask_addresses(&ds, &bounds.lower).is_empty());
    let upper = assigned_mask_addresses(&ds, &bounds.upper);
    if has_candidate {
        // The diagonal's bbox contains (0, 2); the line itself does not.
        assert_eq!(upper, oracle_addresses(&ds, "id = 3").await);
    } else {
        assert!(upper.is_empty());
    }
    assigned_transport_round_trip(&bounds, &covered);
}

#[cfg(feature = "geo")]
#[rstest]
#[case::null("geometry IS NULL", true)]
#[case::null_or(
    "geometry IS NULL OR ST_Intersects(geometry, ST_GeomFromText('POINT (0 2)'))",
    false
)]
#[case::and(
    "ST_Intersects(geometry, ST_GeomFromText('POINT (1 1)')) AND ST_Covers(ST_GeomFromText('POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))'), geometry)",
    false
)]
#[case::or(
    "ST_Intersects(geometry, ST_GeomFromText('POINT (1 1)')) OR ST_Intersects(geometry, ST_GeomFromText('POINT (5 5)'))",
    false
)]
#[case::residual(
    "ST_Intersects(geometry, ST_GeomFromText('POINT (1 1)')) AND id = 0",
    false
)]
#[case::null_residual("geometry IS NULL AND id = 4", false)]
#[tokio::test]
async fn assigned_rtree_boolean_bounds(
    #[case] sql: &str,
    #[case] exact: bool,
    #[values(false, true)] stable: bool,
) {
    let ds = assigned_rtree_fixture("memory://", stable).await;
    let assigned = ds
        .load_indices_by_name("geometry_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let (bounds, covered) = evaluate_assigned_scalar_filter(
        &ds,
        "geometry_idx",
        &parse_assigned_expr(&ds, sql),
        ds.fragment_bitmap(),
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert_eq!(&covered, ds.fragment_bitmap().as_ref());
    assert_eq!(bounds.domain, MaskDomain::RowAddress);
    assert_eq!(bounds.is_exact(), exact);
    let truth = oracle_addresses(&ds, sql).await;
    let lower = assigned_mask_addresses(&ds, &bounds.lower);
    let upper = assigned_mask_addresses(&ds, &bounds.upper);
    assert!(lower.iter().all(|a| truth.contains(a)));
    assert!(truth.iter().all(|a| upper.contains(a)));
    if exact {
        assert_eq!(truth, oracle_addresses(&ds, "id IN (4, 5)").await);
        assert_eq!(lower, truth);
        assert_eq!(upper, truth);
    }
    if sql.starts_with("geometry IS NULL OR") {
        let nulls = oracle_addresses(&ds, "id IN (4, 5)").await;
        assert_eq!(lower, nulls);
    }
    assigned_transport_round_trip(&bounds, &covered);
}

#[cfg(feature = "geo")]
#[rstest]
#[case::not("NOT ST_Intersects(geometry, ST_GeomFromText('POINT (1 1)'))")]
#[case::not_null("geometry IS NOT NULL")]
#[case::disjoint("ST_Disjoint(geometry, ST_GeomFromText('POINT (1 1)'))")]
#[case::equals("ST_Equals(geometry, ST_GeomFromText('POINT (1 1)'))")]
#[case::distance("ST_Distance(geometry, ST_GeomFromText('POINT (1 1)')) < 2")]
#[case::or("ST_Intersects(geometry, ST_GeomFromText('POINT (1 1)')) OR id = 2")]
#[tokio::test]
async fn assigned_rtree_unsupported(#[case] sql: &str) {
    let ds = assigned_rtree_fixture("memory://", false).await;
    let assigned = ds
        .load_indices_by_name("geometry_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let result = evaluate_assigned_scalar_filter(
        &ds,
        "geometry_idx",
        &parse_assigned_expr(&ds, sql),
        ds.fragment_bitmap(),
        &assigned,
        &[],
    )
    .await
    .unwrap();
    assert_assigned_unknown(&ds, ds.fragment_bitmap(), &result);
}

#[cfg(feature = "geo")]
#[rstest]
#[tokio::test]
async fn assigned_rtree_scope_snapshot_and_assignment(#[values(false, true)] stable: bool) {
    mock_instant::thread_local::MockClock::set_system_time(std::time::Duration::from_secs(
        1_700_000_000,
    ));
    let pinned = assigned_rtree_fixture("memory://", stable).await;
    let segments = pinned.load_indices_by_name("geometry_idx").await.unwrap();
    let assigned = segments.iter().map(|s| s.uuid).collect::<Vec<_>>();
    let scope = pinned.fragment_bitmap().as_ref().clone();
    for sql in [
        "geometry IS NULL",
        "ST_Intersects(geometry, ST_GeomFromText('POINT (100 100)'))",
    ] {
        let expr = parse_assigned_expr(&pinned, sql);
        for assignment in [&assigned[..1], &assigned[1..], &[]] {
            let result = evaluate_assigned_scalar_filter(
                &pinned,
                "geometry_idx",
                &expr,
                &scope,
                assignment,
                &[],
            )
            .await
            .unwrap();
            assert_assigned_unknown(&pinned, &scope, &result);
        }
        for segment in &segments {
            let own = segment.fragment_bitmap.as_ref().unwrap();
            let (bounds, covered) = evaluate_assigned_scalar_filter(
                &pinned,
                "geometry_idx",
                &expr,
                own,
                &[segment.uuid],
                &[],
            )
            .await
            .unwrap();
            assert_eq!(&covered, own);
            assert_eq!(bounds.is_exact(), sql == "geometry IS NULL");
            let expected = oracle_addresses(&pinned, sql)
                .await
                .into_iter()
                .filter(|a| own.contains(RowAddress::from(*a).fragment_id()))
                .collect::<Vec<_>>();
            assert_eq!(assigned_mask_addresses(&pinned, &bounds.upper), expected);
        }
    }
    let expr = parse_assigned_expr(&pinned, "geometry IS NULL");
    let empty = RoaringBitmap::new();
    let (bounds, covered) =
        evaluate_assigned_scalar_filter(&pinned, "geometry_idx", &expr, &empty, &assigned, &[])
            .await
            .unwrap();
    assert!(bounds.is_exact() && covered.is_empty());
    for assignment in [vec![assigned[0], assigned[0]], vec![Uuid::new_v4()]] {
        let error = evaluate_assigned_scalar_filter(
            &pinned,
            "geometry_idx",
            &expr,
            &empty,
            &assignment,
            &[],
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("duplicate UUID")
                || error.to_string().contains("not committed under"),
            "{error}"
        );
    }
    let error = evaluate_assigned_scalar_filter(
        &pinned,
        "geometry_idx",
        &expr,
        &RoaringBitmap::from_iter([u32::MAX]),
        &assigned,
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("unknown fragment ID"));

    let mut current = pinned.as_ref().clone();
    let deleted = oracle_addresses(&pinned, "id IN (0, 4)").await;
    current.delete("id IN (0, 4)").await.unwrap();
    let current = Arc::new(current);
    assert_ne!(current.snapshot_identity(), pinned.snapshot_identity());
    for sql in [
        "geometry IS NULL",
        "ST_Intersects(geometry, ST_GeomFromText('POINT (1 1)'))",
    ] {
        let (bounds, covered) = evaluate_assigned_scalar_filter(
            &current,
            "geometry_idx",
            &parse_assigned_expr(&current, sql),
            &scope,
            &assigned,
            &[],
        )
        .await
        .unwrap();
        assert_eq!(covered, scope);
        for address in &deleted {
            assert!(!bounds.lower.selected(*address) && !bounds.upper.selected(*address));
        }
        assert!(
            oracle_addresses(&current, sql)
                .await
                .iter()
                .all(|a| bounds.upper.selected(*a))
        );
    }
    assert_eq!(oracle_addresses(&pinned, "geometry IS NULL").await.len(), 2);
    assert_eq!(
        oracle_addresses(&current, "geometry IS NULL").await.len(),
        1
    );
    let mut replaced = current.as_ref().clone();
    replaced
        .create_index(
            &["geometry"],
            IndexType::RTree,
            Some("geometry_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::RTree),
            true,
        )
        .await
        .unwrap();
    let error = evaluate_assigned_scalar_filter(
        &Arc::new(replaced),
        "geometry_idx",
        &expr,
        &empty,
        &assigned,
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("not committed under"));
}

#[cfg(feature = "geo")]
#[tokio::test]
async fn assigned_rtree_payload_isolation() {
    let tmp = tempfile::tempdir().unwrap();
    let uri = tmp.path().to_str().unwrap();
    let ds = assigned_rtree_fixture(uri, false).await;
    let segments = ds.load_indices_by_name("geometry_idx").await.unwrap();
    let own = segments
        .iter()
        .find(|s| s.fragment_bitmap.as_ref().unwrap().contains(0))
        .unwrap();
    let missing = segments
        .iter()
        .find(|s| s.fragment_bitmap.as_ref().unwrap().contains(4))
        .unwrap();
    tokio::fs::remove_dir_all(tmp.path().join("_indices").join(missing.uuid.to_string()))
        .await
        .unwrap();
    let cold = Arc::new(Dataset::open(uri).await.unwrap());
    let expr = parse_assigned_expr(&cold, "geometry IS NULL");
    let (bounds, covered) = evaluate_assigned_scalar_filter(
        &cold,
        "geometry_idx",
        &expr,
        own.fragment_bitmap.as_ref().unwrap(),
        &[own.uuid],
        &[],
    )
    .await
    .unwrap();
    assert!(bounds.is_exact());
    assert_eq!(&covered, own.fragment_bitmap.as_ref().unwrap());
    let error = evaluate_assigned_scalar_filter(
        &cold,
        "geometry_idx",
        &expr,
        missing.fragment_bitmap.as_ref().unwrap(),
        &[missing.uuid],
        &[],
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error.find_root(), Error::IO { .. } | Error::NotFound { .. }),
        "{error}"
    );
    let message = error.to_string().to_lowercase();
    assert!(
        message.contains("not found")
            || message.contains("notfound")
            || message.contains("no such file"),
        "{error}"
    );
}

#[cfg(feature = "geo")]
#[tokio::test]
async fn assigned_rtree_historical_v0_materialization() {
    let dir = crate::utils::test::copy_test_data_to_tmp(
        "v14.0.2/rtree_row_id_domain/rtree_row_id_domain.lance",
    )
    .unwrap();
    let ds = Arc::new(Dataset::open(&dir.path_str()).await.unwrap());
    assert!(ds.manifest.uses_stable_row_ids());
    let segments = ds.load_indices_by_name("geometry_idx").await.unwrap();
    assert_eq!(segments.len(), 2);
    assert!(segments.iter().all(|s| s.index_version == 0));
    let assigned = segments.iter().map(|s| s.uuid).collect::<Vec<_>>();
    for (sql, ids, exact) in [
        ("geometry IS NULL", vec![3, 8, 13], true),
        (
            "ST_Intersects(geometry, ST_GeomFromText('POINT (12 12)'))",
            vec![12],
            false,
        ),
    ] {
        let (bounds, covered) = evaluate_assigned_scalar_filter(
            &ds,
            "geometry_idx",
            &parse_assigned_expr(&ds, sql),
            ds.fragment_bitmap(),
            &assigned,
            &[],
        )
        .await
        .unwrap();
        assert_eq!(bounds.domain, MaskDomain::RowAddress);
        assert_eq!(bounds.is_exact(), exact);
        assert_eq!(&covered, ds.fragment_bitmap().as_ref());
        let addresses = assigned_mask_addresses(&ds, &bounds.upper);
        assert_eq!(addresses, oracle_addresses(&ds, sql).await);
        assert!(addresses.iter().any(|a| *a > u32::MAX as u64));
        let projection = ds
            .empty_projection()
            .union_column("id", OnMissing::Error)
            .unwrap();
        let materialized = take_physical(
            &ds,
            TakeSelection::RowAddresses(&addresses),
            &projection,
            false,
            TakeOptions::default(),
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            materialized["id"]
                .as_primitive::<Int32Type>()
                .values()
                .as_ref(),
            ids.as_slice()
        );
        assigned_transport_round_trip(&bounds, &covered);
    }
}

#[cfg(feature = "geo")]
#[rstest]
#[case::negative(-1)]
#[case::future(2)]
#[case::mixed_domain(0)]
#[tokio::test]
async fn assigned_rtree_version_validation(
    #[case] version: i32,
    #[values(false, true)] empty_scope: bool,
    #[values(false, true)] empty_assignment: bool,
) {
    let ds = assigned_rtree_fixture("memory://", true).await;
    let mut indices = crate::index::loading::load_all_indices(&ds)
        .await
        .unwrap()
        .as_ref()
        .clone();
    indices[0].index_version = version;
    let assigned = if empty_assignment {
        vec![]
    } else {
        indices.iter().map(|s| s.uuid).collect::<Vec<_>>()
    };
    let mut manifest = ds.manifest.as_ref().clone();
    manifest.version += 1;
    let loc = crate::dataset::write_manifest_file(
        &ds.table_state.storage,
        ds.table_state.commit_handler.as_ref(),
        &ds.table_state.base,
        &mut manifest,
        Some(indices),
        &lance_table::format::ManifestBuildConfig::default(),
        ds.table_state.manifest_location.naming_scheme,
        None,
        false,
    )
    .await
    .unwrap();
    let mutated = Arc::new(ds.checkout_version(loc.version).await.unwrap());
    let scope = if empty_scope {
        RoaringBitmap::new()
    } else {
        mutated.fragment_bitmap().as_ref().clone()
    };
    let result = evaluate_assigned_scalar_filter(
        &mutated,
        "geometry_idx",
        &parse_assigned_expr(&mutated, "geometry IS NULL"),
        &scope,
        &assigned,
        &[],
    )
    .await;
    if version == 0 && empty_assignment {
        // Domain consistency concerns selected segments, not an empty assignment.
        let result = result.unwrap();
        if empty_scope {
            assert!(result.0.is_exact());
        } else {
            assert_assigned_unknown(&mutated, &scope, &result);
        }
    } else {
        let error = result.unwrap_err();
        if version == 0 {
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("mixes row-ID and row-address"));
        } else {
            assert!(matches!(error, Error::NotSupported { .. }));
            assert!(error.to_string().contains("unsupported format version"));
        }
    }
}

#[tokio::test]
async fn assigned_scalar_rejects_mixed_index_families() {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("value", Int32, [0, 5, 100, 105])
    )
    .unwrap();
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragments = ds.fragment_bitmap().as_ref().clone();
    assert_eq!(fragments.len(), 2);
    let btree_seg = ds
        .create_index_builder(
            &["value"],
            IndexType::BTree,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
        )
        .name("btree_idx".into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    ds.commit_existing_index_segments("btree_idx", "value", vec![btree_seg])
        .await
        .unwrap();
    let zonemap_seg = ds
        .create_index_builder(
            &["value"],
            IndexType::ZoneMap,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        )
        .name("zonemap_idx".into())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    ds.commit_existing_index_segments("zonemap_idx", "value", vec![zonemap_seg])
        .await
        .unwrap();

    let mut indices = crate::index::loading::load_all_indices(&ds)
        .await
        .unwrap()
        .as_ref()
        .clone();
    assert_eq!(indices.len(), 2);
    for index in &mut indices {
        if index.name == "zonemap_idx" {
            index.name = "btree_idx".to_string();
        }
    }
    let mut manifest = ds.manifest.as_ref().clone();
    manifest.version += 1;
    let loc = crate::dataset::write_manifest_file(
        &ds.table_state.storage,
        ds.table_state.commit_handler.as_ref(),
        &ds.table_state.base,
        &mut manifest,
        Some(indices),
        &lance_table::format::ManifestBuildConfig::default(),
        ds.table_state.manifest_location.naming_scheme,
        None,
        false,
    )
    .await
    .unwrap();
    let mutated = Arc::new(ds.checkout_version(loc.version).await.unwrap());
    let assigned = mutated
        .load_indices_by_name("btree_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    assert_eq!(assigned.len(), 2);
    let error = evaluate_assigned_scalar_filter(
        &mutated,
        "btree_idx",
        &col("value").eq(lit(5i32)),
        &fragments,
        &assigned,
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("uses incompatible index type"),
        "{error}"
    );
}

fn vector_batch(start: i32, count: i32, dim: i32) -> RecordBatch {
    let ids = Int32Array::from_iter_values(start..start + count);
    let groups = Int32Array::from_iter_values((start..start + count).map(|i| i % 4));
    let nullable_tags =
        Int32Array::from_iter((start..start + count).map(|i| (i % 3 != 0).then_some(i % 2)));
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        (start..start + count).map(|i| {
            Some((0..dim).map(move |d| {
                Some(if d == 0 {
                    (i as f32) + 1.0
                } else {
                    ((i + d) % 7) as f32 + 0.25
                })
            }))
        }),
        dim,
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("grp", DataType::Int32, false),
        Field::new("tag", DataType::Int32, true),
        Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            true,
        ),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(ids),
            Arc::new(groups),
            Arc::new(nullable_tags),
            Arc::new(vectors),
        ],
    )
    .unwrap()
}

fn batch_reader(
    batch: RecordBatch,
) -> RecordBatchIterator<std::vec::IntoIter<std::result::Result<RecordBatch, ArrowError>>> {
    let schema = batch.schema();
    RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema)
}

async fn commit_overlay_row(
    dataset: Arc<Dataset>,
    fragment_id: usize,
    row_offset: u32,
    column_name: &str,
    values: ArrayRef,
) -> Arc<Dataset> {
    let field_id = dataset.schema().field_id(column_name).unwrap();
    let overlay_schema = dataset.schema().project_by_ids(&[field_id], true);
    let mut writer = dataset
        .get_fragment(fragment_id)
        .unwrap()
        .write_overlay(&overlay_schema)
        .await
        .unwrap();
    let addr = u64::from(RowAddress::new_from_parts(fragment_id as u32, row_offset));
    let batch = RecordBatch::try_from_iter_with_nullable([
        (
            ROW_ADDR,
            Arc::new(UInt64Array::from(vec![addr])) as ArrayRef,
            true,
        ),
        (column_name, values, true),
    ])
    .unwrap();
    writer.write_batch(&batch).await.unwrap();
    let group = writer.finish().await.unwrap().unwrap();
    let read_version = dataset.version().version;
    Arc::new(
        Dataset::commit(
            WriteDestination::Dataset(dataset),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap(),
    )
}

async fn write_vector_dataset(
    count: i32,
    dim: i32,
    max_rows_per_file: usize,
    stable_row_ids: bool,
) -> Dataset {
    let batch = vector_batch(0, count, dim);
    Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

fn make_vector_query(key: Vec<f32>, k: usize, metric: DistanceType) -> Query {
    Query {
        column: "vec".to_string(),
        key: Arc::new(Float32Array::from(key)),
        k,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 4,
        maximum_nprobes: Some(8),
        ef: Some(64),
        refine_factor: None,
        metric_type: Some(metric),
        use_index: true,
        query_parallelism: DEFAULT_QUERY_PARALLELISM,
        dist_q_c: 0.0,
        search_effort: 0.5,
        approx_mode: Default::default(),
        segment_ef: Default::default(),
        rq_graph_scoring: Default::default(),
    }
}

#[test]
fn deterministic_top_k_bounds_and_score_domain() {
    let domain = ScoreDomain::ExactDistance {
        metric: DistanceType::L2,
    };
    let a = VectorCandidates {
        row_ids: vec![10, 5, 3, 2, 1],
        distances: vec![1.0, 0.5, f32::NAN, 0.5, 2.0],
        query_indices: None,
        coordinate_domain: MaskDomain::RowId,
        score_domain: domain,
    };
    let b = VectorCandidates {
        row_ids: vec![4, 9],
        distances: vec![0.5, 0.25],
        query_indices: None,
        coordinate_domain: MaskDomain::RowId,
        score_domain: domain,
    };
    // Half-open [0.5, 1.0) excludes 0.25 and 1.0 and NaN; equal distances tie-break by row_id ASC.
    let merged = merge_vector_candidates(vec![a, b], 3, Some(0.5), Some(1.0), domain).unwrap();
    assert_eq!(merged.row_ids, vec![2, 4, 5]);
    assert_eq!(merged.distances, vec![0.5, 0.5, 0.5]);
    assert_eq!(merged.coordinate_domain, MaskDomain::RowId);
    assert_eq!(merged.score_domain, domain);

    // Merging across mismatched score domains returns an invalid_input error.
    let wrong_domain = VectorCandidates {
        row_ids: vec![1],
        distances: vec![0.1],
        query_indices: None,
        coordinate_domain: MaskDomain::RowId,
        score_domain: ScoreDomain::IndexScaledDistance {
            metric: DistanceType::Cosine,
            scale: 2.0,
        },
    };
    let err = merge_vector_candidates(vec![wrong_domain], 1, None, None, domain).unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("score domains"),
        "unexpected error: {err}"
    );
}

#[rstest]
#[case::ivf_flat_l2(
    VectorIndexParams::ivf_flat(2, DistanceType::L2),
    DistanceType::L2,
    1.0,
    1.0
)]
#[case::ivf_sq_cosine(
    VectorIndexParams::with_ivf_sq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(2),
        SQBuildParams::default(),
    ),
    DistanceType::Cosine,
    2.0,
    0.5
)]
#[case::ivf_rq_cosine(
    VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(2),
        RQBuildParams::new(4),
    ),
    DistanceType::Cosine,
    2.0,
    0.5
)]
#[case::ivf_hnsw_sq_l2(
    VectorIndexParams::with_ivf_hnsw_sq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        HnswBuildParams::default(),
        SQBuildParams::default(),
    ),
    DistanceType::L2,
    1.0,
    1.0
)]
#[tokio::test]
async fn vector_segment_search_and_scoring_scales(
    #[case] params: VectorIndexParams,
    #[case] metric: DistanceType,
    #[case] expected_scale: f32,
    #[case] expected_output_scale: f32,
) {
    let mut ds = write_vector_dataset(48, 8, 24, true).await;
    ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    let target = ds
        .resolve_vector_target(&VectorTargetRequest {
            column: "vec".to_string(),
            requested_metric: Some(metric),
            index_segments: None,
            requested_fragments: None,
            fast_search: false,
        })
        .await
        .unwrap();
    assert_eq!(target.index_metric, metric);
    assert_eq!(target.distance_scale, expected_scale);
    assert_eq!(target.output_distance_scale, expected_output_scale);
    assert_eq!(target.row_id_mode, RowIdMode::StableRowId);
    assert_eq!(target.dimension, 8);
    assert!(!target.segments().is_empty());

    let query = make_vector_query(vec![5.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5], 5, metric);
    let mode = classify_vector_scoring(&target, &query, false, None, false).unwrap();
    assert!(matches!(mode, VectorScoringMode::QuantizedOnly { .. }));

    // A lower bound of zero does not apply to RQ scores, only to the exact
    // distances of a refined search.
    let index_bound =
        (target.segments()[0].index().index_type() != IndexType::IvfRq).then_some(0.0);
    let bounded = |refine_factor| {
        let query = Query {
            lower_bound: Some(0.0),
            refine_factor,
            ..query.clone()
        };
        classify_vector_scoring(&target, &query, false, None, false).unwrap()
    };
    let VectorScoringMode::QuantizedOnly {
        index_lower_bound, ..
    } = bounded(None)
    else {
        panic!("expected index scores");
    };
    assert_eq!(index_lower_bound, index_bound);
    let VectorScoringMode::SameColExact {
        coarse_lower_bound,
        final_lower_bound,
        ..
    } = bounded(Some(2))
    else {
        panic!("expected exact scores");
    };
    assert_eq!(coarse_lower_bound, index_bound);
    assert_eq!(final_lower_bound, Some(0.0));

    let prefilter = target
        .query_prefilter(None, MaskDomain::RowId)
        .await
        .unwrap();
    let metrics = Arc::new(LocalMetricsCollector::default());
    let mut per_segment = Vec::new();
    for segment in target.segments() {
        let hits =
            search_vector_segment(segment, &query, false, 1, None, &prefilter, metrics.clone())
                .await
                .unwrap();
        assert_eq!(hits.coordinate_domain, MaskDomain::RowId);
        assert_eq!(
            hits.score_domain,
            ScoreDomain::IndexScaledDistance {
                metric,
                scale: expected_scale,
            }
        );
        per_segment.push(hits);
    }
    let merged = merge_vector_candidates(
        per_segment,
        query.k,
        None,
        None,
        ScoreDomain::IndexScaledDistance {
            metric,
            scale: expected_scale,
        },
    )
    .unwrap();
    assert_eq!(merged.len(), 5);
    assert!(merged.distances.windows(2).all(|w| w[0] <= w[1]));

    // Exact refine produces ExactDistance scores in ascending order.
    let refined = refine_vector_candidates(
        &ds,
        "vec",
        metric,
        query.key.as_ref(),
        false,
        merged,
        5,
        None,
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(refined.len(), 5);
    assert_eq!(refined.score_domain, ScoreDomain::ExactDistance { metric });
    assert!(refined.distances.windows(2).all(|w| w[0] <= w[1]));
}

#[tokio::test]
async fn vector_empty_prefilter_short_circuits_with_zero_part_loads() {
    let mut ds = write_vector_dataset(48, 8, 24, true).await;
    let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
    ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    let target = ds
        .resolve_vector_target(&VectorTargetRequest {
            column: "vec".to_string(),
            requested_metric: Some(DistanceType::L2),
            ..Default::default()
        })
        .await
        .unwrap();

    let empty_mask = Arc::new(RowAddrMask::allow_nothing());
    let prefilter = target
        .query_prefilter(
            Some(futures::future::ready(Ok(empty_mask)).boxed()),
            MaskDomain::RowAddress,
        )
        .await
        .unwrap();
    let query = make_vector_query(vec![1.0; 8], 5, DistanceType::L2);
    let metrics = Arc::new(LocalMetricsCollector::default());
    for segment in target.segments() {
        let hits =
            search_vector_segment(segment, &query, false, 1, None, &prefilter, metrics.clone())
                .await
                .unwrap();
        assert!(hits.is_empty());
    }
    assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.comparisons.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn vector_segment_ownership_and_requested_fragment_scope() {
    let mut ds = write_vector_dataset(40, 8, 20, true).await;
    assert_eq!(ds.fragments().len(), 2);
    let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
    ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    // Restrict to fragment 0 ONLY with NO scalar filter: SegmentPreFilter::with_mask
    // must still honor requested_fragments instead of taking the ownership-only shortcut.
    let frag0_id = ds.fragments()[0].id as u32;
    let mut scope = RoaringBitmap::new();
    scope.insert(frag0_id);

    let target = ds
        .resolve_vector_target(&VectorTargetRequest {
            column: "vec".to_string(),
            requested_metric: Some(DistanceType::L2),
            index_segments: None,
            requested_fragments: Some(scope),
            fast_search: false,
        })
        .await
        .unwrap();

    let prefilter = target
        .query_prefilter(None, MaskDomain::RowId)
        .await
        .unwrap();
    // Query near row 35 (which lives in fragment 1) — fragment 0 scope must exclude it!
    let query = make_vector_query(
        vec![36.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.25],
        10,
        DistanceType::L2,
    );
    let metrics = Arc::new(NoOpMetricsCollector);
    let hits = search_vector_segment(
        &target.segments()[0],
        &query,
        false,
        1,
        None,
        &prefilter,
        metrics,
    )
    .await
    .unwrap();
    assert!(!hits.is_empty());
    // Fragment 0 holds rows 0..20 (stable row IDs 0..20).
    assert!(
        hits.row_ids.iter().all(|&id| id < 20),
        "expected only fragment 0 row IDs (< 20), got {:?}",
        hits.row_ids
    );
}

#[rstest]
#[case::single(false)]
#[case::batch(true)]
#[tokio::test]
async fn vector_mode_a_owner_local_refine_handles_deleted_and_null_rows(#[case] is_batch: bool) {
    let mut ds = write_vector_dataset(24, 4, 12, true).await;
    // Append a row with a NULL vector so refine must skip NULL distances cleanly.
    let null_vec =
        FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>([None::<[Option<f32>; 4]>], 4);
    let null_batch = RecordBatch::try_new(
        Arc::new(ds.schema().into()),
        vec![
            Arc::new(Int32Array::from(vec![999])),
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int32Array::from(vec![Some(0)])),
            Arc::new(null_vec),
        ],
    )
    .unwrap();
    ds.append(batch_reader(null_batch), None).await.unwrap();
    // Delete row id 1 so Mode A refine encounters a deleted candidate.
    ds.delete("id = 1").await.unwrap();

    let (query_vec, candidates): (ArrayRef, VectorCandidates) = if is_batch {
        (
            Arc::new(Float32Array::from(vec![
                1.0, 0.25, 1.25, 2.25, // query 0 -> closest to id 0
                20.0, 0.25, 1.25, 2.25, // query 1 -> closest to id 19
            ])),
            VectorCandidates {
                // Include live rows (0, 2, 19), deleted row (1), absent row (99999), and NULL-vector row (24).
                row_ids: vec![0, 1, 2, 24, 99999, 19, 0],
                distances: vec![99.0; 7],
                query_indices: Some(vec![0, 0, 0, 0, 0, 1, 1]),
                coordinate_domain: MaskDomain::RowId,
                score_domain: ScoreDomain::IndexScaledDistance {
                    metric: DistanceType::L2,
                    scale: 1.0,
                },
            },
        )
    } else {
        (
            Arc::new(Float32Array::from(vec![1.0, 0.25, 1.25, 2.25])),
            VectorCandidates {
                row_ids: vec![0, 1, 2, 24, 99999],
                distances: vec![99.0; 5],
                query_indices: None,
                coordinate_domain: MaskDomain::RowId,
                score_domain: ScoreDomain::IndexScaledDistance {
                    metric: DistanceType::L2,
                    scale: 1.0,
                },
            },
        )
    };

    // Mode A owner-local refine keeps all surviving rows (k = candidates.len(), unbounded).
    let refined = refine_vector_candidates(
        &ds,
        "vec",
        DistanceType::L2,
        query_vec.as_ref(),
        is_batch,
        candidates.clone(),
        candidates.len(),
        None,
        None,
        None,
    )
    .await
    .unwrap();

    assert_eq!(
        refined.score_domain,
        ScoreDomain::ExactDistance {
            metric: DistanceType::L2
        }
    );
    if is_batch {
        assert_eq!(refined.query_indices.as_deref(), Some(&[0, 0, 1, 1][..]));
        assert_eq!(refined.row_ids, vec![0, 2, 19, 0]);
        assert!(refined.distances[0] < refined.distances[1]);
        assert!(refined.distances[2] < refined.distances[3]);
    } else {
        assert!(refined.query_indices.is_none());
        assert_eq!(refined.row_ids, vec![0, 2]);
        assert!(refined.distances[0] < refined.distances[1]);
    }
}

#[rstest]
#[case::cosine_underflow(DistanceType::Cosine, 1e-30, 1)]
#[case::l2_overflow(DistanceType::L2, f32::MAX, 2)]
#[tokio::test]
async fn vector_exact_refine_skips_non_finite_distances(
    #[case] metric: DistanceType,
    #[case] first_value: f32,
    #[case] k: usize,
) {
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        [[first_value, 0.0], [1.0, 0.0]].map(|vector| Some(vector.map(Some))),
        2,
    );
    let batch = RecordBatch::try_from_iter([("vec", Arc::new(vectors) as ArrayRef)]).unwrap();
    let dataset = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            max_rows_per_group: 1,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let candidates = VectorCandidates {
        row_ids: vec![0, 1],
        distances: vec![0.0; 2],
        query_indices: Some(vec![0; 2]),
        coordinate_domain: MaskDomain::RowId,
        score_domain: ScoreDomain::IndexScaledDistance { metric, scale: 1.0 },
    };

    // The first row would win at k = 1 with a cosine distance of -Inf and
    // occupy the spare slot at k = 2 with an L2 distance of +Inf.
    let refined = refine_vector_candidates(
        &dataset,
        "vec",
        metric,
        &Float32Array::from(vec![1.0, 0.0]),
        true,
        candidates,
        k,
        None,
        None,
        None,
    )
    .await
    .unwrap();

    assert_eq!(refined.row_ids, vec![1]);
    assert_eq!(refined.distances, vec![0.0]);
    assert_eq!(refined.query_indices, Some(vec![0]));
}

#[tokio::test]
async fn vector_stale_overlay_blocked_and_replayed_flat() {
    let mut ds = write_vector_dataset(40, 4, 20, true).await;
    let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
    ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    // Update row id=35 (fragment 1, offset 15) via data overlay so its indexed vector
    // becomes stale and its new vector is an exact match for [1000.0; 4].
    let update_vec = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        [Some([
            Some(1000.0),
            Some(1000.0),
            Some(1000.0),
            Some(1000.0),
        ])],
        4,
    );
    let updated_ds = commit_overlay_row(Arc::new(ds), 1, 15, "vec", Arc::new(update_vec)).await;

    let target = updated_ds
        .resolve_vector_target(&VectorTargetRequest {
            column: "vec".to_string(),
            requested_metric: Some(DistanceType::L2),
            ..Default::default()
        })
        .await
        .unwrap();
    let stale_addrs = target
        .coverage()
        .stale_overlay_addrs()
        .expect("overlay update must produce stale_overlay_addrs");
    assert_eq!(stale_addrs.len(), Some(1));

    let query = make_vector_query(vec![1000.0; 4], 3, DistanceType::L2);
    let prefilter = target
        .query_prefilter(None, MaskDomain::RowId)
        .await
        .unwrap();
    let mut ann_hits = Vec::new();
    for segment in target.segments() {
        ann_hits.push(
            search_vector_segment(
                segment,
                &query,
                false,
                1,
                None,
                &prefilter,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap(),
        );
    }
    let ann_merged = merge_vector_candidates(
        ann_hits,
        3,
        None,
        None,
        ScoreDomain::IndexScaledDistance {
            metric: DistanceType::L2,
            scale: 1.0,
        },
    )
    .unwrap();
    // Stale row 35 must be blocked from ANN results!
    assert!(
        !ann_merged.row_ids.contains(&35),
        "stale row 35 should be excluded from ANN hits: {:?}",
        ann_merged.row_ids
    );

    // Replay stale overlay addresses flat -> row 35 is returned with distance 0.0.
    let flat_hits = flat_search_fragments(
        &updated_ds,
        target.coverage().fallback_fragments(),
        Some(stale_addrs.as_ref()),
        &query,
        false,
        1,
        1.0,
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(flat_hits.row_ids, vec![35]);
    assert_eq!(flat_hits.distances, vec![0.0]);
    assert_eq!(
        flat_hits.score_domain,
        ScoreDomain::ExactDistance {
            metric: DistanceType::L2
        }
    );
}

#[tokio::test]
async fn exact_scalar_addresses_feed_stable_row_id_vector_search() {
    let mut ds = write_vector_dataset(48, 4, 24, true).await;
    ds.create_index(
        &["grp"],
        IndexType::Scalar,
        None,
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        None,
        &VectorIndexParams::ivf_flat(2, DistanceType::L2),
        true,
    )
    .await
    .unwrap();

    let ds = Arc::new(ds);
    let expr = col("grp").eq(lit(2i32));
    assert!(can_evaluate_exact_scalar_filter(&ds, &expr).await.unwrap());
    let ExactScalarEval::Exact { mask, domain } =
        evaluate_exact_scalar_filter(&ds, &expr, None, &[])
            .await
            .unwrap()
    else {
        panic!("expected exact scalar evaluation");
    };
    assert_eq!(domain, MaskDomain::RowAddress);

    let target = ds
        .resolve_vector_target(&VectorTargetRequest {
            column: "vec".to_string(),
            requested_metric: Some(DistanceType::L2),
            ..Default::default()
        })
        .await
        .unwrap();
    // Pass the RowAddress mask directly to query_prefilter; it translates to RowId for ANN.
    let prefilter = target
        .query_prefilter(
            Some(futures::future::ready(Ok(mask.clone())).boxed()),
            domain,
        )
        .await
        .unwrap();
    let query = make_vector_query(vec![10.0, 1.0, 2.0, 3.0], 5, DistanceType::L2);
    let mut hits = Vec::new();
    for segment in target.segments() {
        hits.push(
            search_vector_segment(
                segment,
                &query,
                false,
                1,
                None,
                &prefilter,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap(),
        );
    }
    let merged = merge_vector_candidates(
        hits,
        5,
        None,
        None,
        ScoreDomain::IndexScaledDistance {
            metric: DistanceType::L2,
            scale: 1.0,
        },
    )
    .unwrap();
    assert_eq!(merged.len(), 5);
    // All returned rows must have id % 4 == 2 (and stable row IDs equal initial id).
    assert!(
        merged.row_ids.iter().all(|&id| id % 4 == 2),
        "expected only grp=2 rows, got {:?}",
        merged.row_ids
    );

    // Also verify flat_search_fragments accepts the RowAddress mask directly on a stable-row-ID dataset.
    let flat = flat_search_fragments(
        &ds,
        ds.fragments(),
        None,
        &query,
        false,
        1,
        1.0,
        Some((mask.as_ref(), domain)),
        None,
    )
    .await
    .unwrap();
    assert_eq!(flat.len(), 5);
    assert!(flat.row_ids.iter().all(|&id| id % 4 == 2));
}

#[tokio::test]
async fn fts_segment_search_and_stale_overlay_replay() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])),
            Arc::new(StringArray::from(vec![
                "alpha beta rocket",
                "gamma delta",
                "alpha rocket boost",
            ])),
        ],
    )
    .unwrap();
    let batch2 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![3, 4])),
            Arc::new(StringArray::from(vec![
                "rocket launch alpha",
                "omega silence",
            ])),
        ],
    )
    .unwrap();

    let mut ds = Dataset::write(
        batch_reader(batch1),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        None,
        &InvertedIndexParams::default(),
        true,
    )
    .await
    .unwrap();

    // Append a second fragment and index it as a second delta segment.
    ds.append(batch_reader(batch2), None).await.unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let ds = Arc::new(ds);
    let target = resolve_fts_target(
        &ds,
        "text",
        DocumentGranularity::Row,
        None,
        None,
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    assert_eq!(target.segments.len(), 2);
    assert_eq!(target.row_id_mode, RowIdMode::StableRowId);
    assert!(target.uncovered_fragments.is_empty());
    assert!(target.stale_overlay_addrs.is_none());

    let mut tokenizer = target.segments[0].index.tokenizer();
    let tokens = try_collect_query_tokens("rocket", &mut tokenizer).unwrap();
    let hits = search_fts_segments(
        &target,
        tokens.clone(),
        FtsSearchParams::default().with_limit(Some(10)),
        Operator::Or,
        None,
        MaskDomain::RowId,
        None,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();
    assert_eq!(hits.coordinate_domain, MaskDomain::RowId);
    assert_eq!(hits.score_domain, ScoreDomain::Score);
    let mut hit_ids = hits.row_ids.clone();
    hit_ids.sort_unstable();
    assert_eq!(hit_ids, vec![0, 2, 3]);

    // Empty prefilter short-circuits cleanly.
    let empty_hits = search_fts_segments(
        &target,
        tokens.clone(),
        FtsSearchParams::default().with_limit(Some(10)),
        Operator::Or,
        Some(futures::future::ready(Ok(Arc::new(RowAddrMask::allow_nothing()))).boxed()),
        MaskDomain::RowAddress,
        None,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();
    assert!(empty_hits.is_empty());

    // Update row id=0 (fragment 0, offset 0) via data overlay so "rocket" is replaced by "submarine".
    let updated_ds = commit_overlay_row(
        ds,
        0,
        0,
        "text",
        Arc::new(StringArray::from(vec!["submarine silent water"])),
    )
    .await;

    let updated_target = resolve_fts_target(
        &updated_ds,
        "text",
        DocumentGranularity::Row,
        None,
        None,
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let stale_addrs = updated_target
        .stale_overlay_addrs
        .as_ref()
        .expect("overlay update must mark row 0 stale for FTS");
    assert_eq!(stale_addrs.len(), Some(1));

    // Indexed FTS search must exclude stale row 0 for the old term "rocket".
    let updated_hits = search_fts_segments(
        &updated_target,
        tokens,
        FtsSearchParams::default().with_limit(Some(10)),
        Operator::Or,
        None,
        MaskDomain::RowId,
        None,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();
    let mut updated_ids = updated_hits.row_ids.clone();
    updated_ids.sort_unstable();
    assert_eq!(updated_ids, vec![2, 3]);

    // Reading stale physical addresses via take_physical yields the fresh overlaid text.
    let addrs: Vec<u64> = stale_addrs.row_addrs().unwrap().map(u64::from).collect();
    let proj = updated_ds
        .empty_projection()
        .with_row_id()
        .union_column("text", OnMissing::Error)
        .unwrap();
    let replayed = take_physical(
        &updated_ds,
        TakeSelection::RowAddresses(&addrs),
        &proj,
        false,
        TakeOptions::default(),
        None,
    )
    .await
    .unwrap()
    .expect("stale row should materialize");
    let texts = replayed["text"]
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(texts.value(0), "submarine silent water");
}

#[rstest]
#[tokio::test]
async fn exact_scalar_nan_comparisons(
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
    #[values(false, true)] float32: bool,
) {
    let (batch, nan) = if float32 {
        (
            record_batch!(("value", Float32, [1.0, -f32::NAN, f32::NAN])).unwrap(),
            lit(f32::NAN),
        )
    } else {
        (
            record_batch!(("value", Float64, [1.0, -f64::NAN, f64::NAN])).unwrap(),
            lit(f64::NAN),
        )
    };
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["value"],
        index_type,
        Some("value_idx".into()),
        &ScalarIndexParams::new(index_type.to_string()),
        true,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    let segments = ds.load_indices_by_name("value_idx").await.unwrap();
    let selected = segments.iter().map(|segment| segment.uuid).collect();
    let scope = RoaringBitmap::from_iter([1]);
    let planner = Planner::new(Arc::new(Schema::from(ds.schema())));
    let equality = col("value").eq(nan.clone());
    let negative_nan = u64::from(RowAddress::new_from_parts(1, 0));
    let positive_nan = u64::from(RowAddress::new_from_parts(2, 0));
    for expr in [equality.clone(), planner.optimize_expr(equality).unwrap()] {
        assert!(can_evaluate_exact_scalar_filter(&ds, &expr).await.unwrap());
        for (result, expected) in [
            (
                evaluate_exact_scalar_filter(&ds, &expr, None, &[]).await,
                vec![negative_nan, positive_nan],
            ),
            (
                evaluate_scoped_exact_scalar_filter(&ds, &expr, Some(&scope), &[], Some(&selected))
                    .await,
                vec![negative_nan],
            ),
        ] {
            let ExactScalarEval::Exact { mask, domain } = result.unwrap() else {
                panic!("expected exact evaluation for {expr}");
            };
            assert_eq!(domain, MaskDomain::RowAddress);
            assert_eq!(assigned_mask_addresses(&ds, &mask), expected);
        }
    }

    // Ordering against NaN needs the planner's comparison UDF.
    let range = col("value").lt(nan);
    for expr in [range.clone(), planner.optimize_expr(range).unwrap()] {
        assert!(!can_evaluate_exact_scalar_filter(&ds, &expr).await.unwrap());
        for result in [
            evaluate_exact_scalar_filter(&ds, &expr, None, &[]).await,
            evaluate_scoped_exact_scalar_filter(&ds, &expr, Some(&scope), &[], Some(&selected))
                .await,
        ] {
            assert!(matches!(
                result.unwrap(),
                ExactScalarEval::RequiresResidual { .. }
            ));
        }
    }
}

#[tokio::test]
async fn exact_scalar_system_column_requires_residual() {
    let mut ds = write_vector_dataset(4, 2, 4, false).await;
    ds.create_index(
        &["grp"],
        IndexType::BTree,
        Some("grp_idx".into()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    let selected = ds
        .load_indices_by_name("grp_idx")
        .await
        .unwrap()
        .iter()
        .map(|segment| segment.uuid)
        .collect::<HashSet<_>>();
    let expr = col("grp").eq(lit(1i32)).and(col(ROW_ID).gt(lit(0u64)));
    assert!(!can_evaluate_exact_scalar_filter(&ds, &expr).await.unwrap());
    for result in [
        evaluate_exact_scalar_filter(&ds, &expr, None, &[]).await,
        evaluate_scoped_exact_scalar_filter(&ds, &expr, None, &[], Some(&selected)).await,
    ] {
        assert!(matches!(
            result.unwrap(),
            ExactScalarEval::RequiresResidual { .. }
        ));
    }
}

#[rstest]
#[case::eq(ComparisonOperator::Eq, vec![1, 2, 5, 6])]
#[case::ne(ComparisonOperator::NotEq, vec![0, 3, 7, 8, 9])]
#[case::lt(ComparisonOperator::Lt, vec![0])]
#[case::le(ComparisonOperator::LtEq, vec![0, 1, 2, 5, 6])]
#[case::gt(ComparisonOperator::Gt, vec![3, 7, 8, 9])]
#[case::ge(ComparisonOperator::GtEq, vec![1, 2, 3, 5, 6, 7, 8, 9])]
#[tokio::test]
async fn exact_scalar_prepared_float_comparisons(
    #[case] operator: ComparisonOperator,
    #[case] expected_ids: Vec<i32>,
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
    #[values(false, true)] float32: bool,
    #[values(false, true)] negative_zero: bool,
) {
    let values: ArrayRef = if float32 {
        Arc::new(Float32Array::from(vec![
            Some(-1.0),
            Some(-0.0),
            Some(0.0),
            Some(1.0),
            None,
            Some(-0.0),
            Some(0.0),
            Some(2.0),
            Some(-f32::NAN),
            Some(f32::NAN),
        ]))
    } else {
        Arc::new(Float64Array::from(vec![
            Some(-1.0),
            Some(-0.0),
            Some(0.0),
            Some(1.0),
            None,
            Some(-0.0),
            Some(0.0),
            Some(2.0),
            Some(-f64::NAN),
            Some(f64::NAN),
        ]))
    };
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from((0..10).collect::<Vec<_>>())) as ArrayRef,
        ),
        ("value", values),
    ])
    .unwrap();
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["value"],
        index_type,
        Some("value_idx".into()),
        &ScalarIndexParams::new(index_type.to_string()),
        true,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    assert_eq!(ds.fragments().len(), 5);
    let selected = ds
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .iter()
        .map(|s| s.uuid)
        .collect::<HashSet<_>>();
    let scope = ds
        .fragment_bitmap()
        .iter()
        .filter(|&fragment| fragment != 3)
        .collect::<RoaringBitmap>();
    let zero = if negative_zero { -0.0f64 } else { 0.0f64 };
    let literal = if float32 { lit(zero as f32) } else { lit(zero) };
    let direct = Expr::BinaryExpr(BinaryExpr::new(
        Box::new(col("value")),
        operator,
        Box::new(literal),
    ));
    let planner = lance_datafusion::planner::Planner::new(Arc::new(Schema::from(ds.schema())));
    let normalized = planner.optimize_expr(direct.clone()).unwrap();
    let mut scan = ds.scan();
    scan.filter(&format!("value {operator} {zero:?}"))
        .unwrap()
        .project(&["id"])
        .unwrap()
        .with_row_address()
        .use_scalar_index(false);
    let oracle = scan.try_into_batch().await.unwrap();
    let mut ids = oracle["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    assert_eq!(ids, expected_ids);
    let mut expected = oracle[ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    expected.sort_unstable();
    let scoped_expected = expected
        .iter()
        .copied()
        .filter(|address| scope.contains(RowAddress::from(*address).fragment_id()))
        .collect::<Vec<_>>();
    // Exercise the raw expression first, then callers that already normalize.
    for expr in [direct, normalized] {
        assert!(can_evaluate_exact_scalar_filter(&ds, &expr).await.unwrap());
        let full = evaluate_exact_scalar_filter(&ds, &expr, None, &[])
            .await
            .unwrap();
        let ExactScalarEval::Exact { mask, domain } = full else {
            panic!("expected exact full evaluation: {full:?}");
        };
        assert_eq!(domain, MaskDomain::RowAddress);
        assert_eq!(assigned_mask_addresses(&ds, mask.as_ref()), expected);
        let scoped =
            evaluate_scoped_exact_scalar_filter(&ds, &expr, Some(&scope), &[], Some(&selected))
                .await
                .unwrap();
        let ExactScalarEval::Exact { mask, domain } = scoped else {
            panic!("expected exact scoped evaluation: {scoped:?}");
        };
        assert_eq!(domain, MaskDomain::RowAddress);
        assert_eq!(assigned_mask_addresses(&ds, mask.as_ref()), scoped_expected);
    }
}

#[tokio::test]
async fn scoped_exact_scalar_filter_multi_segment_and_residuals() {
    let mut ds = write_vector_dataset(10, 4, 10, true).await;
    ds.create_index(
        &["grp"],
        IndexType::Scalar,
        None,
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    ds.create_index(
        &["tag"],
        IndexType::Scalar,
        None,
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();

    // Append fragment 1 and create a second delta segment for both scalar indices.
    ds.append(batch_reader(vector_batch(10, 10, 4)), None)
        .await
        .unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let ds = Arc::new(ds);
    assert_eq!(ds.fragments().len(), 2);
    let grp_segments = ds.load_indices_by_name("grp_idx").await.unwrap();
    assert_eq!(grp_segments.len(), 2);
    let seg0 = grp_segments
        .iter()
        .find(|s| s.fragment_bitmap.as_ref().is_some_and(|b| b.contains(0)))
        .unwrap();

    let expr = col("grp").eq(lit(1i32));

    // Scoped to fragment 0 with only seg0 -> Exact!
    let frag0_scope: RoaringBitmap = [0u32].into_iter().collect();
    let only_seg0: HashSet<Uuid> = [seg0.uuid].into_iter().collect();
    let eval =
        evaluate_scoped_exact_scalar_filter(&ds, &expr, Some(&frag0_scope), &[], Some(&only_seg0))
            .await
            .unwrap();
    let ExactScalarEval::Exact { mask, domain } = eval else {
        panic!("expected Exact evaluation for fragment 0 with seg0, got {eval:?}");
    };
    assert_eq!(domain, MaskDomain::RowAddress);
    // Rows 1, 5, 9 in fragment 0 have grp == 1; row 13 in fragment 1 is excluded by scope.
    assert!(mask.selected(1));
    assert!(mask.selected(5));
    assert!(mask.selected(9));
    assert!(!mask.selected((1u64 << 32) | 3));

    // Scoped to fragments {0, 1} with only seg0 (omitting seg1) -> RequiresResidual!
    let both_scope: RoaringBitmap = [0u32, 1u32].into_iter().collect();
    let incomplete =
        evaluate_scoped_exact_scalar_filter(&ds, &expr, Some(&both_scope), &[], Some(&only_seg0))
            .await
            .unwrap();
    assert!(
        matches!(incomplete, ExactScalarEval::RequiresResidual { .. }),
        "omitting overlapping segment must require residual, got {incomplete:?}"
    );

    // Nullable 3-valued logic: NOT (tag = 1) must exclude NULLs (ids 0, 3, 6, 9).
    let not_expr = col("tag").eq(lit(1i32)).not();
    let ExactScalarEval::Exact { mask: not_mask, .. } =
        evaluate_exact_scalar_filter(&ds, &not_expr, Some(&frag0_scope), &[])
            .await
            .unwrap()
    else {
        panic!("expected Exact evaluation for nullable NOT");
    };
    assert!(
        !not_mask.selected(0),
        "NULL tag must not match NOT(tag = 1)"
    );
    assert!(!not_mask.selected(1), "tag=1 must not match NOT(tag = 1)");
    assert!(not_mask.selected(2), "tag=0 must match NOT(tag = 1)");

    // Unindexed fragment in scope -> RequiresResidual.
    let mut ds_with_tail = (*ds).clone();
    ds_with_tail
        .append(batch_reader(vector_batch(20, 5, 4)), None)
        .await
        .unwrap();
    let ds_with_tail = Arc::new(ds_with_tail);
    let tail_eval = evaluate_exact_scalar_filter(&ds_with_tail, &expr, None, &[])
        .await
        .unwrap();
    assert!(
        matches!(tail_eval, ExactScalarEval::RequiresResidual { reason } if reason.contains("coverage")),
        "unindexed fragment must require residual, got {tail_eval:?}"
    );

    // Overlay-stale scalar column in scope -> RequiresResidual.
    let overlaid_ds =
        commit_overlay_row(ds, 0, 0, "grp", Arc::new(Int32Array::from(vec![1]))).await;
    let stale_eval = evaluate_exact_scalar_filter(&overlaid_ds, &expr, Some(&frag0_scope), &[])
        .await
        .unwrap();
    assert!(
        matches!(stale_eval, ExactScalarEval::RequiresResidual { reason } if reason.contains("overlay-stale")),
        "overlay-stale scalar index must require residual, got {stale_eval:?}"
    );
}

#[tokio::test]
async fn take_physical_projection_boundary_and_backfill() {
    // 1. Blob column must be rejected by can_take_physical.
    let mut blobs = BlobArrayBuilder::new(2);
    blobs.push_bytes(b"hello").unwrap();
    blobs.push_bytes(b"world").unwrap();
    let blob_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        blob_field("payload", true),
    ]));
    let blob_batch = RecordBatch::try_new(
        blob_schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            blobs.finish().unwrap(),
        ],
    )
    .unwrap();
    let blob_ds = Dataset::write(batch_reader(blob_batch), "memory://", None)
        .await
        .unwrap();
    let blob_proj = Arc::new(blob_ds.clone())
        .empty_projection()
        .union_column("payload", OnMissing::Error)
        .unwrap();
    assert!(!can_take_physical(&blob_ds, &blob_proj));
    let id_only_proj = Arc::new(blob_ds.clone())
        .empty_projection()
        .union_column("id", OnMissing::Error)
        .unwrap();
    assert!(can_take_physical(&blob_ds, &id_only_proj));

    // 2. Legacy V1 data files must be rejected by can_take_physical.
    let v1_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)])),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
    )
    .unwrap();
    let v1_ds = Dataset::write(
        batch_reader(v1_batch),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let v1_proj = Arc::new(v1_ds.clone())
        .empty_projection()
        .union_column("id", OnMissing::Error)
        .unwrap();
    assert!(!can_take_physical(&v1_ds, &v1_proj));

    // 3. Single-file nested struct is accepted, and cross-file nested struct is rejected.
    let struct_fields = Fields::from(vec![Field::new("a", DataType::Int32, false)]);
    let struct_arr = StructArray::new(
        struct_fields.clone(),
        vec![Arc::new(Int32Array::from(vec![10, 20, 30]))],
        None,
    );
    let struct_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("s", DataType::Struct(struct_fields), false),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])),
            Arc::new(struct_arr),
        ],
    )
    .unwrap();
    let mut struct_ds = Dataset::write(
        batch_reader(struct_batch),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let struct_proj = Arc::new(struct_ds.clone())
        .empty_projection()
        .with_row_id()
        .union_columns(["id", "s"], OnMissing::Error)
        .unwrap();
    assert!(can_take_physical(&struct_ds, &struct_proj));

    // 4. Missing-row policy (Skip vs Error) and backfill_batch_candidates with duplicates.
    struct_ds.delete("id = 1").await.unwrap();
    let taken_skip = take_physical(
        &struct_ds,
        TakeSelection::RowIds(&[0, 1, 2]),
        &struct_proj,
        false,
        TakeOptions::default(),
        None,
    )
    .await
    .unwrap()
    .expect("surviving rows should materialize");
    let row_ids = taken_skip[ROW_ID]
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(row_ids.values(), &[0, 2]);

    // All-deleted selection under Skip returns Ok(None) for both RowIds and RowAddresses.
    let none_taken = take_physical(
        &struct_ds,
        TakeSelection::RowIds(&[1]),
        &struct_proj,
        false,
        TakeOptions::default(),
        None,
    )
    .await
    .unwrap();
    assert!(none_taken.is_none());

    let none_taken_addrs = take_physical(
        &struct_ds,
        TakeSelection::RowAddresses(&[1]),
        &struct_proj,
        false,
        TakeOptions::default(),
        None,
    )
    .await
    .unwrap();
    assert!(none_taken_addrs.is_none());

    // Under MissingRowPolicy::Error, requesting a deleted row returns InvalidInput.
    let err = take_physical(
        &struct_ds,
        TakeSelection::RowIds(&[0, 1]),
        &struct_proj,
        false,
        TakeOptions {
            missing_row_policy: MissingRowPolicy::Error,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("deleted"),
        "unexpected error: {err}"
    );

    // Backfill preserves duplicate row IDs across batch queries and omits deleted row 1.
    let candidates = VectorCandidates {
        row_ids: vec![2, 1, 0, 2],
        distances: vec![0.1, 0.2, 0.3, 0.4],
        query_indices: Some(vec![0, 0, 1, 1]),
        coordinate_domain: MaskDomain::RowId,
        score_domain: ScoreDomain::ExactDistance {
            metric: DistanceType::L2,
        },
    };
    let backfilled = backfill_batch_candidates(&candidates, &taken_skip).unwrap();
    assert_eq!(backfilled.num_rows(), 3);
    assert_eq!(
        backfilled[ROW_ID]
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values(),
        &[2, 0, 2]
    );
    assert_eq!(
        backfilled[DIST_COL]
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .values(),
        &[0.1, 0.3, 0.4]
    );
    assert_eq!(
        backfilled[QUERY_INDEX_COL]
            .as_any()
            .downcast_ref::<arrow_array::Int32Array>()
            .unwrap()
            .values(),
        &[0, 1, 1]
    );

    // Add a nested struct subfield via schema evolution -> spans two files -> rejected!
    let added_fields = Fields::from(vec![Field::new("b", DataType::Int32, false)]);
    let added_schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        DataType::Struct(added_fields.clone()),
        false,
    )]));
    let udf_schema = added_schema.clone();
    struct_ds
        .add_columns(
            crate::dataset::NewColumnTransform::BatchUDF(crate::dataset::BatchUDF {
                mapper: Box::new(move |batch: &RecordBatch| {
                    let ids = batch["id"].as_any().downcast_ref::<Int32Array>().unwrap();
                    let b = Int32Array::from_iter_values(ids.values().iter().map(|v| v + 100));
                    let s = StructArray::new(added_fields.clone(), vec![Arc::new(b)], None);
                    Ok(RecordBatch::try_new(udf_schema.clone(), vec![Arc::new(s)])?)
                }),
                output_schema: added_schema,
                result_checkpoint: None,
            }),
            Some(vec!["id".to_string()]),
            None,
        )
        .await
        .unwrap();
    let cross_file_proj = Arc::new(struct_ds.clone())
        .empty_projection()
        .union_column("s", OnMissing::Error)
        .unwrap();
    assert!(!can_take_physical(&struct_ds, &cross_file_proj));
}

/// The rows returned by `take_physical` follow the selection order, but the
/// schema must not: reordering an unsorted selection must not add `_rowaddr`
/// when the projection did not ask for it.
#[rstest]
#[case::addresses_without_row_addr(false, false)]
#[case::addresses_with_row_addr(false, true)]
#[case::stable_row_ids_without_row_addr(true, false)]
#[case::stable_row_ids_with_row_addr(true, true)]
#[tokio::test]
async fn take_physical_schema_does_not_depend_on_selection_order(
    #[case] is_row_id_selection: bool,
    #[case] has_row_addr: bool,
) {
    let batch = record_batch!(("id", Int32, [0, 1, 2, 3])).unwrap();
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: is_row_id_selection,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if is_row_id_selection {
        // Move row id 0 into a new fragment so ascending row ids resolve to
        // descending addresses.
        ds = crate::dataset::UpdateBuilder::new(Arc::new(ds))
            .update_where("id = 0")
            .unwrap()
            .set("id", "10")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
    }
    let mut projection = Arc::new(ds.clone())
        .empty_projection()
        .union_column("id", OnMissing::Error)
        .unwrap();
    if has_row_addr {
        projection = projection.with_row_addr();
    }
    let second_fragment = u64::from(RowAddress::new_from_parts(1, 0));
    let third_fragment = u64::from(RowAddress::new_from_parts(2, 0));
    // One order of each pair goes through the sorted path and the other through
    // the unsorted reorder: by row id, `[0, 2]` resolves to descending addresses.
    let cases: [(Vec<u64>, [i32; 2]); 2] = if is_row_id_selection {
        [(vec![0, 2], [10, 2]), (vec![2, 0], [2, 10])]
    } else {
        [
            (vec![0, second_fragment], [0, 2]),
            (vec![second_fragment, 0], [2, 0]),
        ]
    };

    let mut schemas = Vec::new();
    for (selection_values, expected_ids) in &cases {
        let selection = if is_row_id_selection {
            TakeSelection::RowIds(selection_values)
        } else {
            TakeSelection::RowAddresses(selection_values)
        };
        let batch = take_physical(
            &ds,
            selection,
            &projection,
            false,
            TakeOptions::default(),
            None,
        )
        .await
        .unwrap()
        .unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>().values();
        assert_eq!(ids, expected_ids, "take {selection_values:?}");
        if has_row_addr {
            let addrs = batch[ROW_ADDR].as_primitive::<UInt64Type>().values();
            let expected_addrs: Vec<u64> = ids
                .iter()
                .map(|id| match id {
                    10 => third_fragment,
                    2 => second_fragment,
                    _ => 0,
                })
                .collect();
            assert_eq!(addrs, &expected_addrs, "take {selection_values:?}");
        }
        schemas.push(batch.schema());
    }
    assert_eq!(schemas[0], schemas[1]);
    assert_eq!(
        schemas[1].column_with_name(ROW_ADDR).is_some(),
        has_row_addr,
        "{:?}",
        schemas[1].fields()
    );
}

#[tokio::test]
async fn vector_explicit_segment_only_preselected_and_target_mismatch() {
    let mut ds = write_vector_dataset(40, 4, 20, true).await;
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        None,
        &VectorIndexParams::ivf_flat(2, DistanceType::L2),
        true,
    )
    .await
    .unwrap();
    // Append an unindexed tail fragment.
    ds.append(batch_reader(vector_batch(40, 10, 4)), None)
        .await
        .unwrap();
    let seg_uuid = ds.load_indices_by_name("vec_idx").await.unwrap()[0].uuid;

    // Explicit segment-only target omits unindexed tail fragments.
    let target = ds
        .resolve_vector_target(&VectorTargetRequest {
            column: "vec".to_string(),
            requested_metric: Some(DistanceType::L2),
            index_segments: Some(vec![seg_uuid]),
            requested_fragments: None,
            fast_search: false,
        })
        .await
        .unwrap();
    assert!(matches!(
        target.coverage(),
        QueryCoverageScope::ExplicitSegmentsOnly { .. }
    ));
    assert!(target.coverage().fallback_fragments().is_empty());

    // Preselected partition search works and rejects out-of-range partition IDs.
    let prefilter = target
        .query_prefilter(None, MaskDomain::RowId)
        .await
        .unwrap();
    let query = make_vector_query(vec![1.0, 0.25, 1.25, 2.25], 3, DistanceType::L2);
    let hits = search_vector_segment(
        &target.segments()[0],
        &query,
        false,
        1,
        Some(&[(&[0u32][..], &[0.0f32][..])]),
        &prefilter,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();
    assert!(hits.len() <= 3);

    let bad_part = target.segments()[0].index().total_partitions() as u32 + 1;
    let err = search_vector_segment(
        &target.segments()[0],
        &query,
        false,
        1,
        Some(&[(&[bad_part][..], &[0.0f32][..])]),
        &prefilter,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("preselected"),
        "unexpected error: {err}"
    );

    // Intersecting a prefilter from another resolved target is rejected.
    let other_target = ds
        .resolve_vector_target(&VectorTargetRequest {
            column: "vec".to_string(),
            requested_metric: Some(DistanceType::L2),
            ..Default::default()
        })
        .await
        .unwrap();
    let other_prefilter = other_target
        .query_prefilter(None, MaskDomain::RowId)
        .await
        .unwrap();
    let Err(err) = intersect_segment_ownership(&other_prefilter, &target.segments()[0]) else {
        panic!("expected mismatched target error");
    };
    assert!(
        matches!(err, Error::InvalidInput { .. })
            && err.to_string().contains("same resolved target"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn fts_explicit_segment_subset_and_fuzzy_scorer_guard() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1])),
            Arc::new(StringArray::from(vec!["rocket alpha", "plain text"])),
        ],
    )
    .unwrap();
    let batch2 = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![2, 3])),
            Arc::new(StringArray::from(vec!["rocket beta", "quiet night"])),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        batch_reader(batch1),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        None,
        &InvertedIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    ds.append(batch_reader(batch2), None).await.unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let ds = Arc::new(ds);
    let segments = ds.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(segments.len(), 2);
    let seg0 = segments
        .iter()
        .find(|s| s.fragment_bitmap.as_ref().is_some_and(|b| b.contains(0)))
        .unwrap();

    // Segment-only FTS target restricts hits to seg0 only.
    let target = resolve_fts_target(
        &ds,
        "text",
        DocumentGranularity::Row,
        None,
        Some(&[seg0.uuid]),
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    assert_eq!(target.segments.len(), 1);
    assert!(target.uncovered_fragments.is_empty());

    let mut tokenizer = target.segments[0].index.tokenizer();
    let tokens = try_collect_query_tokens("rocket", &mut tokenizer).unwrap();
    let prepared = Arc::new(
        target
            .prepare_query(
                tokens.clone(),
                &FtsSearchParams::default().with_limit(Some(5)),
                Operator::Or,
                None,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap(),
    );
    let hits = search_prepared_fts_segments(
        &target,
        prepared,
        FtsSearchParams::default().with_limit(Some(5)),
        Operator::Or,
        None,
        MaskDomain::RowId,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();
    assert_eq!(hits.row_ids, vec![0]);

    // Scorer-only override with fuzzy expansion must be rejected.
    let dummy_scorer = Arc::new(lance_index::scalar::inverted::MemBM25Scorer::new(
        10,
        4,
        std::collections::HashMap::from([("rocket".to_string(), 2)]),
    ));
    let fuzzy_params = FtsSearchParams::default().with_fuzziness(Some(1));
    let prefix_params = FtsSearchParams::default().with_last_as_prefix(true);
    for params in [fuzzy_params, prefix_params] {
        let err = target
            .prepare_query(
                tokens.clone(),
                &params,
                Operator::Or,
                Some(dummy_scorer.clone()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("fuzzy"),
            "unexpected error: {err}"
        );
    }
}

#[tokio::test]
async fn test_batch_ivf_rq_preselected_partitions_preserve_per_query_centroid_distances() {
    let dim = 8;
    let mut ds = Dataset::write(
        batch_reader(vector_batch(0, 64, dim)),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        RQBuildParams::new(1),
    );
    ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let ds = Arc::new(ds);
    let target = ds
        .resolve_vector_target(&VectorTargetRequest {
            column: "vec".to_string(),
            requested_metric: Some(DistanceType::L2),
            ..Default::default()
        })
        .await
        .unwrap();
    let segment = &target.segments()[0];
    let prefilter = target
        .query_prefilter(None, MaskDomain::RowId)
        .await
        .unwrap();

    let q0_vec: Vec<f32> = (0..dim).map(|d| (d as f32) * 0.5 + 1.0).collect();
    let q1_vec: Vec<f32> = (0..dim).map(|d| 40.0 + (d as f32) * 1.5).collect();
    let q0 = make_vector_query(q0_vec.clone(), 5, DistanceType::L2);
    let q1 = make_vector_query(q1_vec.clone(), 5, DistanceType::L2);

    let (p0, d0) = find_partitions_on_cpu(segment.index().clone(), q0.clone())
        .await
        .unwrap();
    let (p1, d1) = find_partitions_on_cpu(segment.index().clone(), q1.clone())
        .await
        .unwrap();
    assert!(
        (d0.value(0) - d1.value(0)).abs() > 1e-2,
        "test queries must have distinct centroid distances"
    );

    let single0 = search_vector_segment(
        segment,
        &q0,
        false,
        1,
        Some(&[(p0.values(), d0.values())]),
        &prefilter,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();
    let single1 = search_vector_segment(
        segment,
        &q1,
        false,
        1,
        Some(&[(p1.values(), d1.values())]),
        &prefilter,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();

    let mut batch_key = Vec::with_capacity(q0_vec.len() + q1_vec.len());
    batch_key.extend_from_slice(&q0_vec);
    batch_key.extend_from_slice(&q1_vec);
    let batch_query = make_vector_query(batch_key, 5, DistanceType::L2);

    // Passing only one preselected slice for a 2-query batch must be rejected.
    let err = search_vector_segment(
        segment,
        &batch_query,
        true,
        2,
        Some(&[(p0.values(), d0.values())]),
        &prefilter,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("query_count"),
        "unexpected error: {err}"
    );

    let batch_hits = search_vector_segment(
        segment,
        &batch_query,
        true,
        2,
        Some(&[(p0.values(), d0.values()), (p1.values(), d1.values())]),
        &prefilter,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();
    let q_indices = batch_hits.query_indices.as_ref().unwrap();
    let batch_q0: Vec<(u64, f32)> = batch_hits
        .row_ids
        .iter()
        .zip(&batch_hits.distances)
        .zip(q_indices)
        .filter_map(|((&rid, &dist), &qi)| (qi == 0).then_some((rid, dist)))
        .collect();
    let batch_q1: Vec<(u64, f32)> = batch_hits
        .row_ids
        .iter()
        .zip(&batch_hits.distances)
        .zip(q_indices)
        .filter_map(|((&rid, &dist), &qi)| (qi == 1).then_some((rid, dist)))
        .collect();
    let single0_pairs: Vec<(u64, f32)> = single0
        .row_ids
        .iter()
        .copied()
        .zip(single0.distances.iter().copied())
        .collect();
    let single1_pairs: Vec<(u64, f32)> = single1
        .row_ids
        .iter()
        .copied()
        .zip(single1.distances.iter().copied())
        .collect();
    assert_eq!(batch_q0, single0_pairs);
    assert_eq!(batch_q1, single1_pairs);
}

#[rstest]
#[tokio::test]
async fn test_fts_cutoff_tie_matches_scanner_when_stable_row_id_moves_later(
    #[values(false, true)] covering: bool,
) {
    use lance_index::scalar::FullTextSearchQuery;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1])),
            Arc::new(Int32Array::from(vec![0, 0])),
            Arc::new(StringArray::from(vec!["rocket launch", "rocket launch"])),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        batch_reader(batch),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Update id = 0 so its stable row ID (0) moves to a later physical fragment
    // while id = 1 (stable row ID 1) stays at an earlier physical address.
    ds = crate::dataset::UpdateBuilder::new(Arc::new(ds))
        .update_where("id = 0")
        .unwrap()
        .set("tag", "1")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    let mut params = InvertedIndexParams::default();
    if covering {
        params = params.with_covering_columns(vec!["id".into()]);
    }
    ds.create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    let ds = Arc::new(ds);
    let mut scanner = ds.scan();
    scanner
        .full_text_search(
            FullTextSearchQuery::new("rocket".to_string())
                .with_column("text".into())
                .unwrap()
                .limit(Some(1)),
        )
        .unwrap()
        .project(&["id", "_score"])
        .unwrap()
        .with_row_id();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert_eq!(plan.contains("FtsCoveringExec"), covering, "{plan}");
    let scanner_batch = scanner.try_into_batch().await.unwrap();
    let payload = scanner_batch["id"]
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(payload.values().as_ref(), &[1]);
    let scores = scanner_batch["_score"]
        .as_any()
        .downcast_ref::<Float32Array>()
        .unwrap();
    let scanner_row_ids: Vec<u64> = scanner_batch[ROW_ID]
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .values()
        .to_vec();
    assert_eq!(scanner_row_ids, vec![1]);

    let target = resolve_fts_target(
        &ds,
        "text",
        DocumentGranularity::Row,
        None,
        None,
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let mut tokenizer = target.segments[0].index.tokenizer();
    let tokens = try_collect_query_tokens("rocket", &mut tokenizer).unwrap();
    let hits = search_fts_segments(
        &target,
        tokens,
        FtsSearchParams::default().with_limit(Some(1)),
        Operator::Or,
        None,
        MaskDomain::RowId,
        None,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();
    assert_eq!(
        hits.row_ids, scanner_row_ids,
        "retrieval FTS tie cutoff must match Scanner physical-address tie-breaking"
    );

    assert_eq!(hits.scores[0].to_bits(), scores.value(0).to_bits());

    // Same-row ListElement tie order must remain stable (matching `MatchQueryExec`
    // rather than re-sorting by `doc_index`).
    let mut element_docs = vec![
        lance_index::scalar::inverted::builder::ScoredDoc::with_doc_index(10, vec![1], 1.5),
        lance_index::scalar::inverted::builder::ScoredDoc::with_doc_index(10, vec![0], 1.5),
        lance_index::scalar::inverted::builder::ScoredDoc::with_doc_index(5, vec![2], 1.5),
    ];
    crate::io::exec::fts::matches::rerank_scored_documents(&mut element_docs, true, Some(2));
    assert_eq!(element_docs.len(), 2);
    assert_eq!(element_docs[0].row_id, 5);
    assert_eq!(element_docs[0].doc_index, vec![2]);
    assert_eq!(element_docs[1].row_id, 10);
    assert_eq!(
        element_docs[1].doc_index,
        vec![1],
        "same-row tied ListElement hits must preserve incoming index order"
    );
}

#[tokio::test]
async fn test_scoped_exact_scalar_filter_empty_fragment_scope_returns_allow_nothing() {
    let mut ds = Dataset::write(
        batch_reader(vector_batch(0, 16, 4)),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["grp"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    let empty_scope = RoaringBitmap::new();
    let eval = evaluate_scoped_exact_scalar_filter(
        &ds,
        &col("grp").eq(lit(1i32)),
        Some(&empty_scope),
        &[],
        None,
    )
    .await
    .unwrap();
    match eval {
        ExactScalarEval::Exact { mask, domain } => {
            assert_eq!(domain, MaskDomain::RowAddress);
            assert_eq!(mask.as_ref(), &RowAddrMask::allow_nothing());
        }
        other => panic!("expected empty Exact mask, got {other:?}"),
    }
}

/// The retrieval kernel's documented contract is that `VectorCandidates`
/// carries logical row ids ([`MaskDomain::RowId`]). An address-domain segment
/// ranks and reports the identifier its partitions store, so the kernel
/// translates its surviving hits — and builds the mask it pushes into the
/// index's own search in that same stored domain, which is what the deletion
/// below exercises.
///
/// Every fragment past the first is where a row id and a row address diverge,
/// so this queries near a row in the last one. Untranslated, the hit comes
/// back as `frag << 32 | offset`, far outside the dataset's row ids, and the
/// take in `refine_vector_candidates` finds nothing.
#[tokio::test]
async fn vector_hits_cross_fragments_are_reported_as_row_ids() {
    const ROWS: i32 = 40;
    const PER_FRAGMENT: usize = 10;
    let mut ds = write_vector_dataset(ROWS, 8, PER_FRAGMENT, true).await;
    ds.update_config([(
        crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
        "true",
    )])
    .await
    .unwrap();
    assert!(ds.manifest().uses_stable_row_ids());
    assert_eq!(ds.fragments().len(), 4);
    let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
    ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let segments = ds.load_indices().await.unwrap();
    assert!(
        segments
            .iter()
            .all(|segment| segment.results_are_row_addrs()),
        "this test is only meaningful over address-domain segments"
    );

    // Delete a row in the last fragment, so the deletion mask the prefilter
    // builds is consulted against stored addresses too.
    let deleted_row_id = (ROWS - 2) as u64;
    ds.delete(&format!("id = {}", ROWS - 2)).await.unwrap();

    let live: HashSet<u64> = ds
        .scan()
        .with_row_id()
        .project::<&str>(&[])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()[ROW_ID]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .collect();
    assert!(!live.contains(&deleted_row_id));

    let target = ds
        .resolve_vector_target(&VectorTargetRequest {
            column: "vec".to_string(),
            requested_metric: Some(DistanceType::L2),
            index_segments: None,
            requested_fragments: None,
            fast_search: false,
        })
        .await
        .unwrap();
    assert!(target.address_domain);
    let prefilter = target
        .query_prefilter(None, MaskDomain::RowId)
        .await
        .unwrap();

    // Nearest the last fragment's rows, which sit furthest from their ids.
    let last = (ROWS - 1) as f32;
    let query = make_vector_query(
        vec![last, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.25],
        PER_FRAGMENT,
        DistanceType::L2,
    );
    let hits = search_vector_segment(
        &target.segments()[0],
        &query,
        false,
        1,
        None,
        &prefilter,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();

    assert_eq!(hits.coordinate_domain, MaskDomain::RowId);
    assert!(!hits.is_empty());
    for row_id in &hits.row_ids {
        assert!(
            live.contains(row_id),
            "hit {row_id} is not a live logical row id; \
             row addresses in the last fragment would be >= {}",
            3u64 << 32
        );
    }
    assert!(
        hits.row_ids.contains(&((ROWS - 1) as u64)),
        "the row nearest the query must come back, got {:?}",
        hits.row_ids
    );
    assert!(
        !hits.row_ids.contains(&deleted_row_id),
        "the deleted row must be masked out, got {:?}",
        hits.row_ids
    );
}

/// A predicate mask reaches the index's own search, where it is consulted
/// against the identifiers a partition stores. It therefore has to arrive in
/// the segment's domain whichever domain the caller supplied it in -- a row id
/// compared with a stored address selects whatever happens to collide, which
/// for every row past the first fragment is nothing.
#[tokio::test]
async fn vector_predicate_is_translated_into_the_segment_domain() {
    let mut ds = write_vector_dataset(40, 8, 10, true).await;
    ds.update_config([(
        crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
        "true",
    )])
    .await
    .unwrap();
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        None,
        &VectorIndexParams::ivf_flat(2, DistanceType::L2),
        true,
    )
    .await
    .unwrap();
    let target = ds
        .resolve_vector_target(&VectorTargetRequest {
            column: "vec".into(),
            requested_metric: Some(DistanceType::L2),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(target.address_domain);

    let mut query = make_vector_query(
        vec![40.0, 5.25, 6.25, 0.25, 1.25, 2.25, 3.25, 4.25],
        5,
        DistanceType::L2,
    );
    // Probe every partition, so the assertion is about the mask and not recall.
    query.minimum_nprobes = 2;
    // Row 39 lives in the last fragment, where its id and its address are
    // furthest apart. Either spelling of "only row 39" must select it.
    for (domain, selected) in [
        (MaskDomain::RowAddress, (3u64 << 32) | 9),
        (MaskDomain::RowId, 39u64),
    ] {
        let mask = Arc::new(RowAddrMask::from_allowed(
            lance_select::RowAddrTreeMap::from_iter([selected]),
        ));
        let filter = target
            .query_prefilter(Some(futures::future::ready(Ok(mask)).boxed()), domain)
            .await
            .unwrap();
        let hits = search_vector_segment(
            &target.segments()[0],
            &query,
            false,
            1,
            None,
            &filter,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
        assert_eq!(hits.row_ids, vec![39], "predicate domain {domain:?}");
    }
}

/// The fewer-than-k shortcut returns allowed rows probing never reached,
/// after dropping those whose vector is null. It reads those vectors by the
/// identifier the segment stores, so an address-domain segment is taken by
/// address: resolving a stored address as a row id finds no row, which is
/// indistinguishable from a null vector and would drop every allowed row
/// outside the first fragment.
#[rstest]
#[tokio::test]
async fn vector_late_search_returns_allowed_rows_it_never_probed(
    #[values(false, true)] is_batch: bool,
) {
    let mut ds = write_vector_dataset(40, 8, 10, true).await;
    ds.update_config([(
        crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
        "true",
    )])
    .await
    .unwrap();
    let batch = vector_batch(0, 40, 8);
    let vectors = batch["vec"].as_fixed_size_list();
    // Two centroids at opposite ends, so row 39 is not in row 0's partition.
    let first = vectors.slice(0, 1);
    let last = vectors.slice(39, 1);
    let centers = arrow::compute::concat(&[&first, &last]).unwrap();
    let mut params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
    let crate::index::vector::StageParams::Ivf(ivf) = &mut params.stages[0] else {
        unreachable!()
    };
    ivf.centroids = Some(Arc::new(centers.as_fixed_size_list().clone()));
    ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let segments = ds.load_indices().await.unwrap();
    assert!(segments.iter().all(|s| s.results_are_row_addrs()));

    let key: ArrayRef = if is_batch {
        Arc::new(vectors.slice(0, 2))
    } else {
        vectors.value(0)
    };
    let run = async |max_nprobes| {
        ds.scan()
            .nearest("vec", key.as_ref(), 10)
            .unwrap()
            .minimum_nprobes(1)
            .maximum_nprobes(max_nprobes)
            .search_effort(0.0)
            .unwrap()
            .prefilter(true)
            .filter("id = 39")
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap()
    };
    let initial = run(1).await;
    assert_eq!(
        initial.num_rows(),
        0,
        "row 39 must be outside the first partition for this to test anything"
    );
    let result = run(2).await;
    assert_eq!(
        result.num_rows(),
        if is_batch { 2 } else { 1 },
        "late search must return the one allowed non-null row per query"
    );
    assert!(
        result[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .all(|id| *id == 39)
    );
}

#[tokio::test]
async fn test_search_vector_segment_cosine_zero_query() {
    let mut ds = Box::pin(write_vector_dataset(64, 8, 64, true)).await;
    let p = VectorIndexParams::with_ivf_sq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(2),
        SQBuildParams::default(),
    );
    Box::pin(ds.create_index(&["vec"], IndexType::Vector, None, &p, true))
        .await
        .unwrap();
    let req = VectorTargetRequest {
        column: "vec".to_string(),
        requested_metric: Some(DistanceType::Cosine),
        ..Default::default()
    };
    let target = ds.resolve_vector_target(&req).await.unwrap();
    let (seg, pf) = (
        &target.segments()[0],
        target
            .query_prefilter(None, MaskDomain::RowId)
            .await
            .unwrap(),
    );
    let run = async |key: Vec<f32>, batch: bool, n: usize| {
        let q = make_vector_query(key, 5, DistanceType::Cosine);
        search_vector_segment(seg, &q, batch, n, None, &pf, Arc::new(NoOpMetricsCollector))
            .await
            .unwrap()
    };
    assert!(run(vec![0.0; 8], false, 1).await.is_empty());
    assert!(run(vec![0.0; 16], true, 2).await.is_empty());
    let valid: Vec<f32> = (1..=8).map(|d| d as f32).collect();
    let single = run(valid.clone(), false, 1).await;
    let mixed = run([0.0; 8].into_iter().chain(valid).collect(), true, 2).await;
    assert_eq!(mixed.query_indices.as_deref(), Some(&[1; 5][..]));
    assert_eq!(mixed.row_ids, single.row_ids);
}
