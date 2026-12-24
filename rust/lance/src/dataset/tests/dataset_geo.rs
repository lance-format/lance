// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;
use std::vec;

use crate::Dataset;
use crate::dataset::FeatureChange;
use crate::dataset::index::LanceIndexStoreExt;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::tests::dataset_transactions::execute_sql;
use crate::dataset::transaction::{Operation, Transaction, UpdateMode};
use crate::dataset::{
    ColumnAlteration, MergeInsertBuilder, UpdateBuilder, WhenMatched, WhenNotMatched,
    WhenNotMatchedBySource, WriteParams,
};
use lance_table::feature_flags::Feature;

use crate::index::DatasetIndexExt;
use crate::utils::test::{copy_test_data_to_tmp, geo};
use arrow_array::RecordBatch;
use arrow_array::RecordBatchIterator;
use arrow_array::UInt32Array;
use arrow_array::cast::AsArray;
use arrow_array::record_batch;
use arrow_array::types::{Float64Type, Int32Type, Int64Type, UInt32Type};
use arrow_array::{Float64Array, Int64Array, StringArray};
use arrow_schema::{DataType, Field, Schema};
use datafusion::common::{assert_contains, assert_not_contains};
use geo_types::{Rect, coord, line_string};
use geoarrow_array::{
    GeoArrowArray,
    builder::{LineStringBuilder, PointBuilder, PolygonBuilder},
};
use geoarrow_schema::{Dimension, LineStringType, PointType, PolygonType};
use itertools::Itertools;
use lance_arrow::{ARROW_EXT_NAME_KEY, RecordBatchExt};
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::registry::IndexPluginRegistry;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::{IndexStore, ScalarIndexParams};
use roaring::RoaringBitmap;
use rstest::rstest;

#[tokio::test]
async fn test_geo_types() {
    // 1. Creates arrow table with spatial data.
    let point_type = PointType::new(Dimension::XY, Default::default());
    let line_string_type = LineStringType::new(Dimension::XY, Default::default());
    let polygon_type = PolygonType::new(Dimension::XY, Default::default());

    let schema = arrow_schema::Schema::new(vec![
        point_type.clone().to_field("point", true),
        line_string_type.clone().to_field("linestring", true),
        polygon_type.clone().to_field("polygon", true),
    ]);
    let schema = Arc::new(schema) as arrow_schema::SchemaRef;

    let mut point_builder = PointBuilder::new(point_type.clone());
    point_builder.push_point(Some(&geo_types::point!(x: -72.1235, y: 42.3521)));
    let point_arr = point_builder.finish();

    let mut line_string_builder = LineStringBuilder::new(line_string_type.clone());
    line_string_builder
        .push_line_string(Some(&line_string![
        (x: -72.1260, y: 42.45),
        (x: -72.123, y: 42.1546),
        (x: -73.123, y: 43.1546),
        ]))
        .unwrap();
    let line_arr = line_string_builder.finish();

    let mut polygon_builder = PolygonBuilder::new(polygon_type.clone());
    let rect = Rect::new(
        coord! { x: -72.123, y: 42.146 },
        coord! { x: -72.126, y: 42.45 },
    );
    polygon_builder.push_rect(Some(&rect)).unwrap();
    let polygon_arr = polygon_builder.finish();

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            point_arr.to_array_ref(),
            line_arr.to_array_ref(),
            polygon_arr.to_array_ref(),
        ],
    )
    .unwrap();

    // 2. Write to lance
    let lance_path = TempStrDir::default();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write(reader, &lance_path, Some(Default::default()))
        .await
        .unwrap();

    // 3. Verifies that the schema fields and extension metadata are preserved
    assert_eq!(dataset.schema().fields.len(), 3);
    let fields = &dataset.schema().fields;
    assert_eq!(
        fields.first().unwrap().metadata.get("ARROW:extension:name"),
        Some(&"geoarrow.point".to_owned())
    );
    assert_eq!(
        fields.get(1).unwrap().metadata.get("ARROW:extension:name"),
        Some(&"geoarrow.linestring".to_owned())
    );
    assert_eq!(
        fields.get(2).unwrap().metadata.get("ARROW:extension:name"),
        Some(&"geoarrow.polygon".to_owned())
    );
}

#[tokio::test]
async fn test_geo_sql() {
    // 1. Creates arrow table with point and linestring spatial data
    let point_type = PointType::new(Dimension::XY, Default::default());
    let line_string_type = LineStringType::new(Dimension::XY, Default::default());

    let schema = arrow_schema::Schema::new(vec![
        point_type.clone().to_field("point", true),
        line_string_type.clone().to_field("linestring", true),
    ]);
    let schema = Arc::new(schema) as arrow_schema::SchemaRef;

    let mut point_builder = PointBuilder::new(point_type.clone());
    point_builder.push_point(Some(&geo_types::point!(x: -72.1235, y: 42.3521)));
    let point_arr = point_builder.finish();

    let mut line_string_builder = LineStringBuilder::new(line_string_type.clone());
    line_string_builder
        .push_line_string(Some(&line_string![
        (x: -72.1260, y: 42.45),
        (x: -72.123, y: 42.1546),
        (x: -73.123, y: 43.1546),
        ]))
        .unwrap();
    let line_arr = line_string_builder.finish();

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![point_arr.to_array_ref(), line_arr.to_array_ref()],
    )
    .unwrap();

    // 2. Write to lance
    let lance_path = TempStrDir::default();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write(reader, &lance_path, Some(Default::default()))
        .await
        .unwrap();

    // 3. Executes a SQL query with St_Distance function
    let batches = execute_sql(
        "SELECT ST_Distance(point, linestring) AS dist FROM dataset",
        "dataset".to_owned(),
        Arc::new(dataset.clone()),
    )
    .await
    .unwrap();
    assert_eq!(batches.len(), 1);
    let batch = batches.first().unwrap();
    assert_eq!(batch.num_columns(), 1);
    assert_eq!(batch.num_rows(), 1);
    approx::assert_relative_eq!(
        batch.column(0).as_primitive::<Float64Type>().value(0),
        0.0015056772638228177
    );
}

#[tokio::test]
async fn test_geo_rtree_index() {
    // 1. Creates arrow table linestring spatial data
    let line_string_type = LineStringType::new(Dimension::XY, Default::default());

    let schema =
        arrow_schema::Schema::new(vec![line_string_type.clone().to_field("linestring", true)]);
    let schema = Arc::new(schema) as arrow_schema::SchemaRef;

    let num_rows = 10000;
    let mut line_string_builder = LineStringBuilder::new(line_string_type.clone());
    for i in 0..num_rows {
        let i = i as f64;
        line_string_builder
            .push_line_string(Some(&line_string![
                (x: i, y: i),
                (x: i + 1.0, y: i + 1.0)
            ]))
            .unwrap();
    }
    let line_arr = line_string_builder.finish();

    let batch = RecordBatch::try_new(schema.clone(), vec![line_arr.to_array_ref()]).unwrap();

    // 2. Write to lance
    let lance_path = TempStrDir::default();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(reader, &lance_path, Some(Default::default()))
        .await
        .unwrap();

    async fn assert_intersects_sql(dataset: &mut Dataset, has_index: bool) {
        // Executes a SQL query with St_Distance function
        let sql = "SELECT linestring from dataset where St_Intersects(linestring, ST_GeomFromText('LINESTRING ( 2 0, 0 2 )'))";
        let batches = dataset
            .sql(sql)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();

        let mut num_rows = 0;
        for b in batches {
            num_rows += b.num_rows();
        }
        assert_eq!(2, num_rows);

        let batches = dataset
            .sql(&format!("Explain {}", sql))
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let plan = format!("{:?}", batches);
        if has_index {
            assert_contains!(&plan, "ScalarIndexQuery");
        } else {
            assert_not_contains!(&plan, "ScalarIndexQuery");
        }
    }

    assert_intersects_sql(&mut dataset, false).await;

    dataset
        .create_index(
            &["linestring"],
            IndexType::RTree,
            Some("rtree_index".to_string()),
            &ScalarIndexParams::new("RTree".to_string()),
            true,
        )
        .await
        .unwrap();

    assert_intersects_sql(&mut dataset, true).await;
    let stats = dataset
        .index_scan_statistics(
            "rtree_index",
            crate::index::IndexScanStatisticsOptions::default().with_scalar_stats(true),
        )
        .await
        .unwrap();
    let count = stats.index_entry_count.unwrap();
    assert_eq!(count.unit, crate::index::IndexScanEntryUnit::RTreeItem);
    assert_eq!(count.count, num_rows as u64);
    let tree = stats.segments[0].scalar.as_ref().unwrap();
    assert_eq!(tree.num_pages, Some(4));
    assert_eq!(tree.bbox_min, Some([0.0, 0.0]));
    assert_eq!(tree.bbox_max, Some([num_rows as f64, num_rows as f64]));
}

/// Any code can build a default registry before the first index operation, as a
/// directory namespace does when it rewrites its manifest, and that freezes plugin
/// registration. The R-tree index must not depend on coming first.
#[tokio::test]
async fn test_rtree_index_after_a_default_registry_froze_registration() {
    let frozen = IndexPluginRegistry::with_default_plugins();
    let err = frozen.get_plugin_by_name("rtree").unwrap_err();
    assert!(matches!(err, crate::Error::InvalidInput { .. }));
    assert_contains!(err.to_string(), "No scalar index plugin found");

    let (dataset, _) = geo::dataset_with_committed_rtree_index("memory://", 10, 3).await;

    // This line crosses the diagonal where the last row of the first fragment
    // meets the first row of the second one.
    let sql = "SELECT id FROM dataset \
               WHERE St_Intersects(geometry, ST_GeomFromText('LINESTRING ( 11 9, 9 11 )'))";
    let batches = dataset
        .sql(sql)
        .build()
        .await
        .unwrap()
        .into_batch_records()
        .await
        .unwrap();
    let mut ids = batches
        .iter()
        .flat_map(|batch| batch["id"].as_primitive::<Int32Type>().values().to_vec())
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert_eq!(ids, vec![9, 10]);

    let plan = dataset
        .sql(&format!("Explain {sql}"))
        .build()
        .await
        .unwrap()
        .into_batch_records()
        .await
        .unwrap();
    assert_contains!(format!("{plan:?}"), "ScalarIndexQuery");
}

#[rstest]
#[case::without_crs(None, false)]
#[case::crs_at_build(Some(r#"{"crs":"OGC:CRS84"}"#), true)]
#[case::crs_added_before_refresh(Some(r#"{"crs":"OGC:CRS84"}"#), false)]
#[tokio::test]
async fn test_rtree_crs(#[case] crs_metadata: Option<&str>, #[case] has_crs_at_build: bool) {
    let point_type = PointType::new(Dimension::XY, Default::default());
    let mut points = PointBuilder::new(point_type.clone());
    for x in [Some(1.0), None, Some(10.0), None, Some(2.0), None] {
        points.push_point(x.map(|x| geo_types::point!(x: x, y: x)).as_ref());
    }
    let mut point_field = point_type.to_field("point", true);
    if has_crs_at_build {
        point_field.metadata_mut().insert(
            "ARROW:extension:metadata".to_string(),
            crs_metadata.unwrap().to_string(),
        );
    }
    let batch = record_batch!(("id", Int32, [0, 1, 2, 3, 4, 5]))
        .unwrap()
        .try_with_column(point_field, points.finish().to_array_ref())
        .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.slice(0, 4))], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    dataset
        .create_index(
            &["point"],
            IndexType::RTree,
            Some("point_idx".to_string()),
            &ScalarIndexParams::new("RTree".to_string()),
            true,
        )
        .await
        .unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.slice(4, 2))], batch.schema()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    if let Some(metadata) = crs_metadata {
        dataset
            .update_field_metadata()
            .update("point", [("ARROW:extension:metadata", metadata)])
            .unwrap()
            .await
            .unwrap();
    }
    dataset
        .optimize_indices(&OptimizeOptions::merge(1))
        .await
        .unwrap();
    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("point_idx").await.unwrap()).unwrap();
    assert_eq!(stats["num_unindexed_rows"], 0);
    if let Some(metadata) = crs_metadata {
        assert_eq!(
            dataset.schema().field("point").unwrap().metadata["ARROW:extension:metadata"],
            metadata
        );
    }
    for (predicate, expected) in [
        (
            "ST_Intersects(point, ST_GeomFromText('POLYGON ((0 0, 3 0, 3 3, 0 3, 0 0))'))",
            vec![0, 4],
        ),
        ("point IS NULL", vec![1, 3, 5]),
    ] {
        let mut scan = dataset.scan();
        scan.project(&["id"]).unwrap().filter(predicate).unwrap();
        assert_contains!(scan.explain_plan(false).await.unwrap(), "ScalarIndexQuery");
        let result = scan.try_into_batch().await.unwrap();
        let mut ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, expected, "predicate: {predicate}");
    }
}

#[rstest]
#[case::stale_unspecified(false, None)]
#[case::latest_unspecified(true, None)]
#[case::stale_rewrite_columns(false, Some(UpdateMode::RewriteColumns))]
#[case::latest_rewrite_columns(true, Some(UpdateMode::RewriteColumns))]
#[tokio::test]
async fn test_staged_rtree_after_rewrite_columns(
    #[case] checkout_latest: bool,
    #[case] update_mode: Option<UpdateMode>,
    #[values(false, true)] from_stream: bool,
) {
    let point_type = PointType::new(Dimension::XY, Default::default());
    let mut points = PointBuilder::new(point_type.clone());
    for point in [
        Some(geo_types::point!(x: 0.0, y: 0.0)),
        Some(geo_types::point!(x: 1.0, y: 1.0)),
        None,
        Some(geo_types::point!(x: 10.0, y: 10.0)),
    ] {
        points.push_point(point.as_ref());
    }
    let batch = record_batch!(("id", Int32, [0, 1, 2, 3]))
        .unwrap()
        .try_with_column(
            point_type.to_field("point", true),
            points.finish().to_array_ref(),
        )
        .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let segment = dataset
        .create_index_builder(
            &["point"],
            IndexType::RTree,
            &ScalarIndexParams::new("RTree".to_string()),
        )
        .name("point_rtree".to_string())
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await
        .unwrap();

    // Row 0 moves to (10 10). The stream form supplies every live row of the
    // fragment, so row 1 is written back unchanged.
    let mut points = PointBuilder::new(point_type.clone());
    points.push_point(Some(&geo_types::point!(x: 10.0, y: 10.0)));
    if from_stream {
        points.push_point(Some(&geo_types::point!(x: 1.0, y: 1.0)));
    }
    let points = points.finish().to_array_ref();
    let mut fragment = dataset.get_fragment(0).unwrap();
    let (fragment, fields_modified) = if from_stream {
        let update = record_batch!((ROW_ADDR, UInt64, [0, 1]))
            .unwrap()
            .try_with_column(point_type.to_field("point", true), points)
            .unwrap();
        let update_schema = update.schema();
        let result = fragment
            .update_columns_from_stream(RecordBatchIterator::new([Ok(update)], update_schema), None)
            .await
            .unwrap();
        (result.fragment, result.fields_modified)
    } else {
        let update = record_batch!((ROW_ID, UInt64, [0]))
            .unwrap()
            .try_with_column(point_type.to_field("point", true), points)
            .unwrap();
        let update_schema = update.schema();
        fragment
            .update_columns(
                RecordBatchIterator::new([Ok(update)], update_schema),
                ROW_ID,
                ROW_ID,
            )
            .await
            .unwrap()
    };
    let point_field_id = dataset.schema().field("point").unwrap().id as u32;
    let id_field_id = dataset.schema().field("id").unwrap().id as u32;
    assert!(fields_modified.contains(&point_field_id));
    assert!(!fields_modified.contains(&id_field_id));
    let mut updated = dataset.clone();
    updated
        .apply_commit(
            Transaction::new(
                dataset.version().version,
                Operation::Update {
                    updated_fragments: vec![fragment],
                    fields_modified,
                    removed_fragment_ids: vec![],
                    new_fragments: vec![],
                    mem_wal_dir_id: None,
                    compacted_sstables: vec![],
                    fields_for_preserving_frag_bitmap: vec![],
                    update_mode,
                    inserted_rows_filter: None,
                    updated_fragment_offsets: None,
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    if checkout_latest {
        dataset = updated;
    }
    dataset
        .commit_existing_index_segments("point_rtree", "point", vec![segment])
        .await
        .unwrap();

    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    assert_eq!(
        indices[0].fragment_bitmap.as_ref().unwrap(),
        &roaring::RoaringBitmap::from_iter([1]),
    );
    for (filter, expected) in [
        (
            "ST_Intersects(point, ST_GeomFromText('POINT (10 10)'))",
            vec![0, 3],
        ),
        (
            "ST_Intersects(point, ST_GeomFromText('POINT (0 0)'))",
            vec![],
        ),
        (
            "ST_Intersects(point, ST_GeomFromText('POINT (1 1)'))",
            vec![1],
        ),
        ("point IS NULL", vec![2]),
    ] {
        for use_scalar_index in [false, true] {
            let mut scanner = dataset.scan();
            scanner
                .project(&["id"])
                .unwrap()
                .filter(filter)
                .unwrap()
                .use_scalar_index(use_scalar_index);
            if use_scalar_index && filter.starts_with("ST_Intersects") {
                assert_contains!(
                    scanner.explain_plan(false).await.unwrap(),
                    "ScalarIndexQuery"
                );
            }
            let batch = scanner.try_into_batch().await.unwrap();
            let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
            ids.sort_unstable();
            assert_eq!(
                ids, expected,
                "{filter}, use_scalar_index={use_scalar_index}"
            );
        }
        let batches = dataset
            .sql(&format!(
                "SELECT id FROM dataset WHERE {filter} ORDER BY id"
            ))
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let ids = batches
            .iter()
            .flat_map(|batch| batch["id"].as_primitive::<Int32Type>().values().to_vec())
            .collect::<Vec<_>>();
        assert_eq!(ids, expected, "SQL: {filter}");
    }
}

/// The square `(0 0)-(4 4)` as a constant geometry.
const REGION: &str = "ST_GeomFromText('POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))')";
const NULL_GEOMETRY: &str = "ST_GeomFromText(CAST(NULL AS VARCHAR))";

/// Point coordinates of rows 0..=6: inside [`REGION`] (0, 1), on its boundary
/// (2, 3), outside it (4, 5), and a NULL geometry (6) whose `x`/`y` lie outside.
const POINTS: [(f64, f64); 7] = [
    (1.0, 1.0),
    (2.0, 3.0),
    (0.0, 2.0),
    (4.0, 4.0),
    (5.0, 5.0),
    (-1.0, 2.0),
    (10.0, 10.0),
];
const NULL_GEOMETRY_ID: usize = 6;

/// Rows with a point `geom`, the same coordinates as plain `x`/`y` columns, and a
/// `label` for update tests, written over several fragments.
async fn points_around_region(has_index: bool) -> Dataset {
    let point_type = PointType::new(Dimension::XY, Default::default());
    let mut geom_builder = PointBuilder::new(point_type.clone());
    for (id, (x, y)) in POINTS.iter().enumerate() {
        let point = (id != NULL_GEOMETRY_ID).then(|| geo_types::point!(x: *x, y: *y));
        geom_builder.push_point(point.as_ref());
    }
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
        point_type.to_field("geom", true),
        Field::new("label", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(0..POINTS.len() as i64)),
            Arc::new(Float64Array::from_iter_values(POINTS.iter().map(|p| p.0))),
            Arc::new(Float64Array::from_iter_values(POINTS.iter().map(|p| p.1))),
            geom_builder.finish().to_array_ref(),
            Arc::new(StringArray::from(vec!["original"; POINTS.len()])),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let params = WriteParams {
        max_rows_per_file: 3,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, "memory://", Some(params))
        .await
        .unwrap();
    assert!(dataset.get_fragments().len() > 1);
    if has_index {
        dataset
            .create_index(
                &["geom"],
                IndexType::RTree,
                None,
                &ScalarIndexParams::new("RTree".to_string()),
                true,
            )
            .await
            .unwrap();
    }
    dataset
}

async fn ids(dataset: &Dataset, filter: &str) -> Vec<i64> {
    let batch = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = batch["id"].as_primitive::<Int64Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

fn sql_ids(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|batch| batch["id"].as_primitive::<Int64Type>().values().to_vec())
        .collect()
}

/// Every spatial predicate must select the same rows with the constant first as
/// its column-first converse does, through the scanner filter, `Dataset::sql`,
/// and a DataFusion session built with `register_functions`.
#[rstest]
#[case::contains("ST_Contains({c}, geom)", "ST_Within(geom, {c})", vec![0, 1], true)]
#[case::within("ST_Within({c}, geom)", "ST_Contains(geom, {c})", vec![], true)]
#[case::covers("ST_Covers({c}, geom)", "ST_CoveredBy(geom, {c})", vec![0, 1, 2, 3], true)]
#[case::covered_by("ST_CoveredBy({c}, geom)", "ST_Covers(geom, {c})", vec![], true)]
#[case::intersects(
    "ST_Intersects({c}, geom)",
    "ST_Intersects(geom, {c})",
    vec![0, 1, 2, 3],
    true
)]
#[case::touches("ST_Touches({c}, geom)", "ST_Touches(geom, {c})", vec![2, 3], true)]
#[case::disjoint("ST_Disjoint({c}, geom)", "ST_Disjoint(geom, {c})", vec![4, 5], false)]
#[case::expression_argument(
    "ST_Contains({c}, ST_Point(x, y))",
    "ST_Within(ST_Point(x, y), {c})",
    vec![0, 1],
    false
)]
#[tokio::test]
async fn test_geo_constant_first_predicates(
    #[case] constant_first: &str,
    #[case] column_first: &str,
    #[case] expected: Vec<i64>,
    #[case] is_indexable: bool,
    #[values(false, true)] has_index: bool,
) {
    let dataset = points_around_region(has_index).await;
    let constant_first = constant_first.replace("{c}", REGION);
    let column_first = column_first.replace("{c}", REGION);
    assert_eq!(ids(&dataset, &constant_first).await, expected);
    assert_eq!(ids(&dataset, &column_first).await, expected);

    let sql = format!("SELECT id FROM dataset WHERE {constant_first} ORDER BY id");
    let batches = dataset
        .sql(&sql)
        .build()
        .await
        .unwrap()
        .into_batch_records()
        .await
        .unwrap();
    assert_eq!(sql_ids(&batches), expected);
    let batches = execute_sql(&sql, "dataset".to_owned(), Arc::new(dataset.clone()))
        .await
        .unwrap();
    assert_eq!(sql_ids(&batches), expected);

    let plan = dataset
        .scan()
        .filter(&constant_first)
        .unwrap()
        .explain_plan(true)
        .await
        .unwrap();
    if has_index && is_indexable {
        assert_contains!(&plan, "ScalarIndexQuery");
    } else {
        assert_not_contains!(&plan, "ScalarIndexQuery");
    }
}

/// A NULL constant geometry makes every predicate NULL instead of panicking.
#[rstest]
#[tokio::test]
async fn test_geo_null_constant_geometry(#[values(false, true)] has_index: bool) {
    let mut dataset = points_around_region(has_index).await;
    for filter in [
        format!("ST_Contains({NULL_GEOMETRY}, geom)"),
        format!("ST_Within(geom, {NULL_GEOMETRY})"),
        format!("NOT ST_Contains({NULL_GEOMETRY}, geom)"),
        format!("ST_Intersects({NULL_GEOMETRY}, geom)"),
    ] {
        assert_eq!(ids(&dataset, &filter).await, Vec::<i64>::new(), "{filter}");
    }
    dataset
        .delete(&format!("NOT ST_Contains({NULL_GEOMETRY}, geom)"))
        .await
        .unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), POINTS.len());
}

/// Wrong-row mutation regression: deleting with a constant-first predicate must
/// remove exactly the rows the predicate selects. Under the argument reversal,
/// `NOT ST_Contains(<region>, geom)` deleted the points inside the region too.
#[rstest]
#[case::not_contains("NOT ST_Contains({c}, geom)", vec![0, 1, 6])]
#[case::contains("ST_Contains({c}, geom)", vec![2, 3, 4, 5, 6])]
#[case::not_covers("NOT ST_Covers({c}, geom)", vec![0, 1, 2, 3, 6])]
#[case::not_within("NOT ST_Within({c}, geom)", vec![6])]
#[case::not_covered_by("NOT ST_CoveredBy({c}, geom)", vec![6])]
#[tokio::test]
async fn test_geo_constant_first_delete(
    #[case] predicate: &str,
    #[case] surviving_ids: Vec<i64>,
    #[values(false, true)] has_index: bool,
) {
    let mut dataset = points_around_region(has_index).await;
    let predicate = predicate.replace("{c}", REGION);
    dataset.delete(&predicate).await.unwrap();
    assert_eq!(ids(&dataset, "true").await, surviving_ids, "{predicate}");
}

/// Updating with a constant-first predicate must change exactly the rows the
/// predicate selects.
#[rstest]
#[case::contains("ST_Contains({c}, geom)", vec![0, 1])]
#[case::not_contains("NOT ST_Contains({c}, geom)", vec![2, 3, 4, 5])]
#[case::covers("ST_Covers({c}, geom)", vec![0, 1, 2, 3])]
#[case::not_within("NOT ST_Within({c}, geom)", vec![0, 1, 2, 3, 4, 5])]
#[tokio::test]
async fn test_geo_constant_first_update(
    #[case] predicate: &str,
    #[case] updated_ids: Vec<i64>,
    #[values(false, true)] has_index: bool,
) {
    let dataset = points_around_region(has_index).await;
    let predicate = predicate.replace("{c}", REGION);
    let result = UpdateBuilder::new(Arc::new(dataset))
        .update_where(&predicate)
        .unwrap()
        .set("label", "'updated'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(result.rows_updated, updated_ids.len() as u64, "{predicate}");
    assert_eq!(
        ids(&result.new_dataset, "label = 'updated'").await,
        updated_ids,
        "{predicate}"
    );
}

/// `merge_insert` conditions are spatial filters too: replacing the rows inside a
/// region must delete only unmatched rows inside it.
#[rstest]
#[tokio::test]
async fn test_geo_constant_first_merge_insert_delete_if(#[values(false, true)] has_index: bool) {
    let dataset = Arc::new(points_around_region(has_index).await);
    // The source re-inserts row 0 only, so row 1 is the one unmatched row inside the region.
    let source = dataset
        .scan()
        .filter("id = 0")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let delete_if =
        WhenNotMatchedBySource::delete_if(&dataset, &format!("ST_Contains({REGION}, geom)"))
            .unwrap();
    let (merged, stats) = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .when_not_matched_by_source(delete_if)
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new(
            vec![Ok(source.clone())],
            source.schema(),
        ))
        .await
        .unwrap();
    assert_eq!(stats.num_deleted_rows, 1);
    assert_eq!(ids(&merged, "true").await, vec![0, 2, 3, 4, 5, 6]);
}

#[rstest::rstest]
#[case::row_addresses(false, false, None)]
#[case::stable_row_ids(true, false, None)]
#[case::fragment_reuse(false, true, None)]
#[case::split_row_addresses(false, false, Some(4))]
#[case::split_stable_row_ids(true, false, Some(4))]
#[case::split_fragment_reuse(false, true, Some(4))]
#[tokio::test]
async fn test_rtree_optimize_drops_rewritten_rows(
    #[case] enable_stable_row_ids: bool,
    #[case] compact: bool,
    #[case] task_rows: Option<u64>,
) {
    let point_type = PointType::new(Dimension::XY, Default::default());
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        point_type.clone().to_field("point", true),
        point_type.clone().to_field("replacement", true),
    ]));
    let mut points = PointBuilder::new(point_type.clone());
    let mut replacements = PointBuilder::new(point_type);
    for id in 0..8 {
        if id % 2 == 0 {
            points.push_null();
            replacements.push_point(Some(&geo_types::point!(x: 10.0, y: 10.0)));
        } else {
            points.push_point(Some(&geo_types::point!(x: 1.0, y: 1.0)));
            replacements.push_null();
        }
    }
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from_iter_values(0..8)),
            points.finish().to_array_ref(),
            replacements.finish().to_array_ref(),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    dataset
        .create_index(
            &["point"],
            IndexType::RTree,
            Some("rtree_index".to_string()),
            &ScalarIndexParams::new("RTree".to_string()),
            true,
        )
        .await
        .unwrap();
    if compact {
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
        assert_eq!(dataset.get_fragments().len(), 1);
    }
    // Keep other rows in the source fragment live while replacing a NULL with
    // a point and a point with a NULL. Stable IDs are reused by the replacements.
    dataset = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id < 2")
        .unwrap()
        .set("point", "replacement")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    dataset
        .optimize_indices(&OptimizeOptions::merge(1).max_rows_per_task(task_rows))
        .await
        .unwrap();
    let indices = dataset.load_indices_by_name("rtree_index").await.unwrap();
    // Bounded optimize preserves a source with pending remapping, as it does for
    // other scalar indices, and builds only the new fragments.
    assert_eq!(
        indices.len(),
        if compact && task_rows.is_some() { 2 } else { 1 }
    );

    for (predicate, expected) in [
        ("point IS NULL", vec![1, 2, 4, 6]),
        (
            "ST_Intersects(point, ST_GeomFromText('POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))'))",
            vec![3, 5, 7],
        ),
        (
            "ST_Intersects(point, ST_GeomFromText('POLYGON ((9 9, 11 9, 11 11, 9 11, 9 9))'))",
            vec![0],
        ),
    ] {
        let mut indexed = dataset.scan();
        indexed.project(&["id"]).unwrap().filter(predicate).unwrap();
        assert_contains!(
            indexed.explain_plan(false).await.unwrap(),
            "ScalarIndexQuery"
        );
        let indexed = indexed.try_into_batch().await.unwrap();
        let scanned = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .filter(predicate)
            .unwrap()
            .use_scalar_index(false)
            .try_into_batch()
            .await
            .unwrap();
        let mut indexed_ids = indexed["id"].as_primitive::<UInt32Type>().values().to_vec();
        let mut scanned_ids = scanned["id"].as_primitive::<UInt32Type>().values().to_vec();
        indexed_ids.sort_unstable();
        scanned_ids.sort_unstable();
        assert_eq!(indexed_ids, expected, "indexed predicate: {predicate}");
        assert_eq!(indexed_ids, scanned_ids, "predicate: {predicate}");
    }
}

/// An eager compaction remaps the RTree onto the fragments it writes, so the
/// index keeps covering them and drops the deleted rows, on datasets with and
/// without stable row ids.
#[rstest]
#[tokio::test]
async fn test_rtree_eager_compaction_keeps_coverage(
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    let point_type = PointType::new(Dimension::XY, Default::default());
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        point_type.clone().to_field("point", true),
    ]));
    let mut points = PointBuilder::new(point_type);
    for id in 0..12 {
        if id % 3 == 0 {
            points.push_null();
        } else {
            let xy = id as f64;
            points.push_point(Some(&geo_types::point!(x: xy, y: xy)));
        }
    }
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from_iter_values(0..12)),
            points.finish().to_array_ref(),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    dataset
        .create_index(
            &["point"],
            IndexType::RTree,
            Some("rtree_index".to_string()),
            &ScalarIndexParams::new("RTree".to_string()),
            true,
        )
        .await
        .unwrap();
    // Delete one indexed point and one NULL, so the remap must drop both.
    dataset.delete("id IN (3, 4)").await.unwrap();

    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);

    let live_fragments: RoaringBitmap = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect();
    let index = dataset
        .load_indices_by_name("rtree_index")
        .await
        .unwrap()
        .into_iter()
        .exactly_one()
        .unwrap();
    assert_eq!(
        index.effective_fragment_bitmap(&live_fragments),
        Some(live_fragments),
        "the RTree must keep covering the rewritten fragments"
    );

    for (predicate, expected) in [
        ("point IS NULL", vec![0, 6, 9]),
        (
            "ST_Intersects(point, ST_GeomFromText('POLYGON ((0 0, 20 0, 20 20, 0 20, 0 0))'))",
            vec![1, 2, 5, 7, 8, 10, 11],
        ),
        (
            "ST_Intersects(point, ST_GeomFromText('POLYGON ((3.5 3.5, 7.5 3.5, 7.5 7.5, 3.5 7.5, 3.5 3.5))'))",
            vec![5, 7],
        ),
    ] {
        let mut indexed = dataset.scan();
        indexed.project(&["id"]).unwrap().filter(predicate).unwrap();
        assert_contains!(
            indexed.explain_plan(false).await.unwrap(),
            "ScalarIndexQuery"
        );
        let indexed = indexed.try_into_batch().await.unwrap();
        let mut indexed_ids = indexed["id"].as_primitive::<UInt32Type>().values().to_vec();
        indexed_ids.sort_unstable();
        assert_eq!(indexed_ids, expected, "predicate: {predicate}");
    }
}

#[rstest]
#[case::task_merge(false, 8, None)]
#[case::task_merge_stable_ids(true, 8, None)]
#[case::driver_merge(false, 4, None)]
#[case::driver_merge_stable_ids(true, 4, None)]
#[case::bounded_segments(false, 4, Some(8))]
#[tokio::test]
async fn test_rtree_distributed_optimize(
    #[case] enable_stable_row_ids: bool,
    #[case] task_rows: u64,
    #[case] segment_rows: Option<u64>,
) {
    let geometry_type = geo::line_string_type();
    let mut geometries = LineStringBuilder::new(geometry_type.clone());
    for id in 0..20 {
        if (12..16).contains(&id) || id % 4 == 1 {
            geometries
                .push_line_string(None::<&geo_types::LineString>)
                .unwrap();
        } else if id % 4 == 2 {
            geometries.push_empty();
        } else {
            let x = id as f64;
            geometries
                .push_line_string(Some(&line_string![(x: x, y: x), (x: x + 0.5, y: x + 0.5)]))
                .unwrap();
        }
    }
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            geometry_type.to_field("geometry", true),
        ])),
        vec![
            Arc::new(arrow_array::Int32Array::from_iter_values(0..20)),
            geometries.finish().to_array_ref(),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.slice(0, 12))], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let old_paths = dataset
        .get_fragments()
        .iter()
        .flat_map(|fragment| {
            fragment
                .metadata()
                .files
                .iter()
                .map(|file| file.path.clone())
        })
        .collect::<Vec<_>>();
    let mut sources = Vec::new();
    for fragment in 0..3 {
        // Page sizes are layout choices, not constraints on combining leaf entries.
        let params = ScalarIndexParams::new("RTree".to_string())
            .with_params(&serde_json::json!({"page_size": 2 + fragment}));
        sources.push(
            dataset
                .create_index_builder(&["geometry"], IndexType::RTree, &params)
                .name("geometry_idx".to_string())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("geometry_idx", "geometry", sources.clone())
        .await
        .unwrap();
    dataset.delete("id < 6").await.unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.slice(12, 8))], batch.schema()),
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    let options = OptimizeOptions::merge(3)
        .max_rows_per_task(Some(task_rows))
        .max_rows_per_segment(segment_rows);
    let plan = crate::index::optimize::plan_optimize_indices(&dataset, &options)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), (8 / task_rows) as usize);
    assert_eq!(
        plan.merges.len(),
        if segment_rows.is_some() { 2 } else { 1 }
    );
    if task_rows == 8 {
        assert_eq!(plan.tasks[0].old_segments.len(), 2);
    } else {
        assert!(plan.tasks.iter().all(|task| task.old_segments.is_empty()));
        assert_eq!(
            plan.merges
                .iter()
                .map(|merge| merge.old_segments.len())
                .sum::<usize>(),
            2
        );
    }

    dataset.table_state.object_store.io_stats_incremental();
    let mut built = Vec::new();
    for task in &plan.tasks {
        built.push(task.execute(&dataset).await.unwrap().unwrap());
    }
    let mut merged = Vec::new();
    for merge in &plan.merges {
        merged.push(merge.execute(&dataset, &built).await.unwrap().unwrap());
    }
    let io = dataset.table_state.object_store.io_stats_incremental();
    assert!(
        io.requests
            .iter()
            .any(|request| request.path.prefix_matches(&dataset.data_dir()))
    );
    assert!(
        io.requests.iter().all(|request| {
            !old_paths
                .iter()
                .any(|path| request.path.as_ref().ends_with(path))
        }),
        "maintenance must reuse old bounding boxes without reading old data files"
    );
    crate::index::optimize::commit_optimize_indices(&mut dataset, merged, &options)
        .await
        .unwrap();
    let segments = dataset.load_indices_by_name("geometry_idx").await.unwrap();
    assert!(
        segments
            .iter()
            .all(|segment| !sources.iter().any(|old| old.uuid == segment.uuid))
    );
    let mut coverage = segments
        .iter()
        .map(|segment| {
            segment
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    coverage.sort();
    assert_eq!(
        coverage,
        if segment_rows.is_some() {
            vec![vec![1, 2], vec![3, 4]]
        } else {
            vec![vec![1, 2, 3, 4]]
        }
    );

    for (predicate, expected) in [
        ("geometry IS NULL", vec![9, 12, 13, 14, 15, 17]),
        (
            "ST_Intersects(geometry, ST_GeomFromText('POLYGON ((0 0, 20 0, 20 20, 0 20, 0 0))'))",
            vec![7, 8, 11, 16, 19],
        ),
        (
            "ST_Intersects(geometry, ST_GeomFromText('POINT (7 7)'))",
            vec![7],
        ),
    ] {
        for use_index in [true, false] {
            let mut scan = dataset.scan();
            scan.project(&["id"])
                .unwrap()
                .filter(predicate)
                .unwrap()
                .use_scalar_index(use_index);
            if use_index {
                assert_contains!(scan.explain_plan(false).await.unwrap(), "ScalarIndexQuery");
            }
            let result = scan.try_into_batch().await.unwrap();
            let mut ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
            ids.sort_unstable();
            assert_eq!(
                ids, expected,
                "predicate: {predicate}, use_index: {use_index}"
            );
        }
    }
}

/// Little-endian WKB for a 2D point, the layout geoarrow infers for a plain
/// binary column.
fn wkb_point(x: f64, y: f64) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(21);
    bytes.push(1);
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&x.to_le_bytes());
    bytes.extend_from_slice(&y.to_le_bytes());
    bytes
}

#[rstest]
#[case::single_page(10, 5, 2, &["num_items"], Some(10))]
#[case::partial_last_leaf(3, 5, 2, &["num_items", "num_pages"], Some(3))]
#[case::unique_page_size(2, 1, 3, &["page_size"], Some(2))]
#[case::ambiguous_page_size(3, 1, 5, &["page_size"], None)]
#[tokio::test]
async fn test_rtree_missing_layout_metadata(
    #[case] page_size: u32,
    #[case] rows_per_fragment: i32,
    #[case] fragments: i32,
    #[case] omitted: &[&str],
    #[case] expected_page_size: Option<u64>,
) {
    let dir = TempStrDir::default();
    let (schema, batches) = geo::batches(rows_per_fragment, fragments);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        &dir,
        Some(WriteParams {
            max_rows_per_file: rows_per_fragment as usize,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::new("RTree".to_string())
        .with_params(&serde_json::json!({"page_size": page_size}));
    let segment = dataset
        .create_index_builder(&["geometry"], IndexType::RTree, &params)
        .name("geometry_idx".to_string())
        .execute_uncommitted()
        .await
        .unwrap();

    // Preserve the packed tuples while omitting optional schema keys before publication.
    let store = LanceIndexStore::from_dataset_for_new(&dataset, &segment.uuid).unwrap();
    let pages = store.open_index_file("page_data.lance").await.unwrap();
    let batch = pages.read_range(0..pages.num_rows(), None).await.unwrap();
    let mut schema = Schema::from(pages.schema());
    for key in omitted {
        assert!(schema.metadata.remove(*key).is_some());
    }
    let mut writer = store
        .new_index_file("page_data.lance", Arc::new(schema))
        .await
        .unwrap();
    writer.write_record_batch(batch).await.unwrap();
    writer.finish().await.unwrap();
    dataset
        .commit_existing_index_segments("geometry_idx", "geometry", vec![segment])
        .await
        .unwrap();

    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    let last = rows_per_fragment * fragments - 1;
    assert_rtree_scan_rows(
        &reopened,
        &format!("ST_Intersects(geometry, ST_GeomFromText('POINT ({last} {last})'))"),
        vec![last - 1, last],
    )
    .await;
    let stats = reopened
        .index_scan_statistics(
            "geometry_idx",
            crate::index::IndexScanStatisticsOptions::default().with_scalar_stats(true),
        )
        .await
        .unwrap();
    assert_eq!(stats.index_entry_count.unwrap().count, (last + 1) as u64);
    assert_eq!(
        stats.segments[0].scalar.as_ref().unwrap().page_size,
        expected_page_size
    );
}

/// The fixture's rows, with NULLs where `id % 5 == 3`.
fn rtree_fixture_append_batch(
    schema: arrow_schema::SchemaRef,
    first_id: i32,
    count: i32,
) -> RecordBatch {
    let ids: Vec<i32> = (first_id..first_id + count).collect();
    let geometries: Vec<Option<Vec<u8>>> = ids
        .iter()
        .map(|id| (*id % 5 != 3).then(|| wkb_point(*id as f64, *id as f64)))
        .collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(arrow_array::Int32Array::from(ids)),
            Arc::new(arrow_array::BinaryArray::from_iter(
                geometries.iter().map(|geometry| geometry.as_deref()),
            )),
        ],
    )
    .unwrap()
}

/// Bounded optimize must migrate a released RTree cohort as a whole.
///
/// Lance 14.0.2, a stable release from before RTree moved to the row-address
/// domain, wrote format version 0, whose segments store logical row IDs. A
/// split plan rebuilds only the segments it absorbs, so with the default
/// `num_indices_to_merge` the older v0 segment would survive beside the
/// address-domain result and the commit is rejected for mixing domains.
/// The single-process migration folds every v0 segment into one rebuild;
/// bounded optimize has to fall back to it, and must split normally once the
/// index is migrated.
#[tokio::test]
async fn test_rtree_bounded_optimize_migrates_whole_legacy_cohort() {
    let dir =
        copy_test_data_to_tmp("v14.0.2/rtree_row_id_domain/rtree_row_id_domain.lance").unwrap();
    let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
    assert!(dataset.manifest.uses_stable_row_ids());
    let legacy = dataset.load_indices_by_name("geometry_idx").await.unwrap();
    assert_eq!(legacy.len(), 2);
    assert!(
        legacy
            .iter()
            .all(|segment| segment.index_version == 0 && !segment.results_are_row_addrs()),
        "the fixture must be a released row-ID-domain cohort: {legacy:?}"
    );

    let schema = Arc::new(arrow_schema::Schema::from(dataset.schema()));
    assert_eq!(
        schema.fields().len(),
        2,
        "fixture schema changed: {schema:?}"
    );
    let appended = rtree_fixture_append_batch(schema.clone(), 16, 8);
    dataset
        .append(
            RecordBatchIterator::new([Ok(appended)], schema.clone()),
            Some(WriteParams {
                max_rows_per_file: 8,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);

    // Default `num_indices_to_merge` selects the trailing segment only; the
    // single-process plan absorbs the whole legacy cohort into one rebuild.
    let options = OptimizeOptions::default().max_rows_per_task(Some(4));
    dataset
        .update_features(&FeatureChange::enabling([Feature::RowAddrIndices]))
        .await
        .unwrap();
    let plan = crate::index::optimize::plan_optimize_indices(&dataset, &options)
        .await
        .unwrap();
    assert_eq!(
        plan.tasks.len(),
        1,
        "legacy cohort must rebuild in one task"
    );
    assert_eq!(plan.tasks[0].old_segments.len(), 2, "all v0 segments join");
    let mut built = Vec::new();
    for task in &plan.tasks {
        built.push(task.execute(&dataset).await.unwrap().unwrap());
    }
    let mut merged = Vec::new();
    for merge in &plan.merges {
        merged.push(merge.execute(&dataset, &built).await.unwrap().unwrap());
    }
    crate::index::optimize::commit_optimize_indices(&mut dataset, merged, &options)
        .await
        .unwrap();
    dataset.validate().await.unwrap();

    let committed = dataset.load_indices_by_name("geometry_idx").await.unwrap();
    assert_eq!(committed.len(), 1, "{committed:?}");
    assert!(committed[0].results_are_row_addrs());
    assert_eq!(
        committed[0].index_version,
        lance_geo::rtree::RTREE_ROW_ADDR_DOMAIN_VERSION as i32
    );
    assert_eq!(committed[0].fragment_bitmap.as_ref().unwrap().len(), 3);

    assert_rtree_scan_rows(&dataset, "geometry IS NULL", vec![3, 8, 13, 18, 23]).await;
    assert_rtree_scan_rows(
        &dataset,
        "ST_Intersects(geometry, ST_GeomFromText('POLYGON ((0 0, 20 0, 20 20, 0 20, 0 0))'))",
        vec![0, 1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 19, 20],
    )
    .await;
    assert_rtree_scan_rows(
        &dataset,
        "ST_Intersects(geometry, ST_GeomFromText('POINT (20 20)'))",
        vec![20],
    )
    .await;

    // The migrated index is address-domain, so a later bounded optimize splits
    // again instead of rebuilding everything in one task.
    let appended = rtree_fixture_append_batch(schema.clone(), 24, 8);
    dataset
        .append(
            RecordBatchIterator::new([Ok(appended)], schema),
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 5);
    let plan = crate::index::optimize::plan_optimize_indices(&dataset, &options)
        .await
        .unwrap();
    assert_eq!(
        plan.tasks.len(),
        2,
        "address-domain cohort splits: {plan:?}"
    );
    assert_eq!(plan.merges.len(), 1);
    let mut built = Vec::new();
    for task in &plan.tasks {
        built.push(task.execute(&dataset).await.unwrap().unwrap());
    }
    let mut merged = Vec::new();
    for merge in &plan.merges {
        merged.push(merge.execute(&dataset, &built).await.unwrap().unwrap());
    }
    crate::index::optimize::commit_optimize_indices(&mut dataset, merged, &options)
        .await
        .unwrap();
    dataset.validate().await.unwrap();
    let committed = dataset.load_indices_by_name("geometry_idx").await.unwrap();
    assert_eq!(committed.len(), 1, "{committed:?}");
    assert_eq!(committed[0].fragment_bitmap.as_ref().unwrap().len(), 5);
    assert_rtree_scan_rows(&dataset, "geometry IS NULL", vec![3, 8, 13, 18, 23, 28]).await;
    assert_rtree_scan_rows(
        &dataset,
        "ST_Intersects(geometry, ST_GeomFromText('POINT (30 30)'))",
        vec![30],
    )
    .await;
}

/// Run `predicate` with and without the scalar index and compare both to the
/// fixture rows, asserting the indexed plan really used the index.
async fn assert_rtree_scan_rows(dataset: &Dataset, predicate: &str, expected: Vec<i32>) {
    for use_index in [true, false] {
        let mut scan = dataset.scan();
        scan.project(&["id"])
            .unwrap()
            .filter(predicate)
            .unwrap()
            .use_scalar_index(use_index);
        if use_index {
            assert_contains!(scan.explain_plan(false).await.unwrap(), "ScalarIndexQuery");
        }
        let result = scan.try_into_batch().await.unwrap();
        let mut ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(
            ids, expected,
            "predicate: {predicate}, use_index: {use_index}"
        );
    }
}

/// Dropping or renaming a coordinate child of a `geoarrow.point` column would
/// leave the column with an invalid storage schema under `ARROW:extension:name`
/// while keeping its RTree index attached. Both operations must be rejected,
/// while renaming or dropping the whole geometry column remains supported.
#[tokio::test]
async fn test_geo_drop_and_rename_extension_child_rejected() {
    let point_type = PointType::new(Dimension::XY, Default::default());
    let mut points = PointBuilder::new(point_type.clone());
    for coord in [Some(1.0), None, Some(50.0)] {
        points.push_point(coord.map(|v| geo_types::point!(x: v, y: v)).as_ref());
    }
    let batch = record_batch!(("id", Int32, [0, 1, 2]))
        .unwrap()
        .try_with_column(
            point_type.to_field("point", true),
            points.finish().to_array_ref(),
        )
        .unwrap();

    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    dataset
        .create_index(
            &["point"],
            IndexType::RTree,
            Some("point_idx".to_string()),
            &ScalarIndexParams::new("RTree".to_string()),
            true,
        )
        .await
        .unwrap();

    let version_before = dataset.version().version;
    let schema_before = dataset.schema().clone();

    let plan_err = dataset.plan_drop_columns(&["point.x"]).unwrap_err();
    assert!(
        matches!(plan_err, crate::Error::InvalidInput { .. }),
        "{plan_err}"
    );
    assert_contains!(plan_err.to_string(), "Cannot drop column \"point.x\"");
    assert_contains!(plan_err.to_string(), ARROW_EXT_NAME_KEY);

    let drop_err = dataset.drop_columns(&["point.x"]).await.unwrap_err();
    assert!(
        matches!(drop_err, crate::Error::InvalidInput { .. }),
        "{drop_err}"
    );
    assert_eq!(drop_err.to_string(), plan_err.to_string());

    let rename_err = dataset
        .alter_columns(&[ColumnAlteration::new("point.x".into()).rename("lon".into())])
        .await
        .unwrap_err();
    assert!(
        matches!(rename_err, crate::Error::InvalidInput { .. }),
        "{rename_err}"
    );
    assert_contains!(rename_err.to_string(), "Cannot rename column \"point.x\"");
    assert_contains!(rename_err.to_string(), ARROW_EXT_NAME_KEY);

    assert_eq!(dataset.version().version, version_before);
    assert_eq!(dataset.schema(), &schema_before);
    assert_eq!(
        dataset
            .load_indices_by_name("point_idx")
            .await
            .unwrap()
            .len(),
        1
    );
    assert_rtree_scan_rows(&dataset, "point IS NULL", vec![1]).await;
    assert_rtree_scan_rows(
        &dataset,
        "ST_Intersects(point, ST_GeomFromText('POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))'))",
        vec![0],
    )
    .await;

    // Renaming or dropping the whole geometry column remains supported.
    dataset
        .alter_columns(&[ColumnAlteration::new("point".into()).rename("loc".into())])
        .await
        .unwrap();
    assert_rtree_scan_rows(
        &dataset,
        "ST_Intersects(loc, ST_GeomFromText('POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))'))",
        vec![0],
    )
    .await;

    // Dropping every coordinate drops the geometry column and its index too.
    dataset.drop_columns(&["loc.x", "loc.y"]).await.unwrap();
    assert!(dataset.schema().field("loc").is_none());
    assert!(
        dataset
            .load_indices_by_name("point_idx")
            .await
            .unwrap()
            .is_empty()
    );
}
