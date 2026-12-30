// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Filters and ordered reads through the real scanner, on tables where some
//! rows are not indexed and some indexed rows are gone.

mod common;

use common::{Counted, assert_filter, open_with, table};
use lance::dataset::scanner::{ColumnOrdering, OrderedIndexMode};
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_index_plugins::{BTreePlugin, RTreePlugin};
use rstest::rstest;

#[rstest]
#[case::integers("key", &[
    "key = 12", "key != 12", "key > 40", "key <= 7", "key >= 10 AND key < 20",
    "key BETWEEN 10 AND 20", "key IN (3, 4, 49)", "key NOT IN (3, 4, 49)", "key IS NULL",
    "key IS NOT NULL", "key < 5 OR key > 45", "NOT (key > 5)", "key > 40 AND id < 120",
])]
#[case::strings("text", &[
    "text = 'k12'", "text >= 'k40' AND text < 'l'", "text IN ('k01', 'moved')", "text IS NULL",
])]
#[tokio::test]
async fn btree_filters(
    #[case] column: &str,
    #[case] filters: &[&str],
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    table(
        &dir,
        column,
        IndexType::BTree,
        &ScalarIndexParams::new("btree".to_string()),
        stable_row_ids,
    )
    .await;
    let plugin = Counted::new(BTreePlugin::default());
    let dataset = open_with(&dir, plugin.clone()).await;
    for filter in filters {
        assert_filter(&dataset, &plugin, filter).await;
    }
}

/// The table has one index segment, so the number of searches is the number of
/// pieces the filter was split into.
#[rstest]
#[case::range("key >= 10 AND key < 20", 1)]
#[case::redundant_bounds("key > 5 AND key >= 10 AND key < 30 AND key < 20", 1)]
#[case::points("key = 3 OR key = 12 OR key IN (4, 49)", 1)]
#[case::not_a_range("key < 5 OR key > 45", 2)]
// The bounds still meet, although the plugin declines the condition between.
#[case::declined_term("key >= 10 AND key != 12 AND key < 20", 2)]
#[case::nested("(key >= 10 AND key < 20) OR (key > 30 AND key <= 40)", 2)]
#[case::negated("NOT (key >= 10 AND key < 20)", 2)]
#[case::another_column("key >= 10 AND id > 20 AND key < 20", 1)]
#[tokio::test]
async fn btree_combines_terms(#[case] filter: &str, #[case] searches: usize) {
    let dir = TempStrDir::default();
    let params = ScalarIndexParams::new("btree".to_string());
    table(&dir, "key", IndexType::BTree, &params, false).await;
    let plugin = Counted::new(BTreePlugin::default());
    let dataset = open_with(&dir, plugin.clone()).await;
    assert_eq!(assert_filter(&dataset, &plugin, filter).await, searches);
}

#[rstest]
#[tokio::test]
async fn rtree_filters(#[values(false, true)] stable_row_ids: bool) {
    let dir = TempStrDir::default();
    table(
        &dir,
        "geom",
        IndexType::RTree,
        &ScalarIndexParams::new("rtree".to_string()),
        stable_row_ids,
    )
    .await;
    let plugin = Counted::new(RTreePlugin::default());
    let dataset = open_with(&dir, plugin.clone()).await;
    // A triangle, so that some points match its bounding box but not the shape.
    let shape = "ST_GeomFromText('POLYGON ((0 0, 6 0, 0 6, 0 0))')";
    for filter in [
        format!("ST_Intersects(geom, {shape})"),
        format!("ST_Within(geom, {shape})"),
        format!("ST_Contains({shape}, geom)"),
        format!("ST_Touches(geom, {shape}) AND id > 20"),
        "geom IS NULL".to_string(),
    ] {
        assert_filter(&dataset, &plugin, &filter).await;
    }
}

#[rstest]
#[case::ascending(ColumnOrdering::asc_nulls_last("key".into()), None)]
#[case::nulls_first(ColumnOrdering::asc_nulls_first("key".into()), None)]
#[case::descending(ColumnOrdering::desc_nulls_last("key".into()), None)]
#[case::filtered(ColumnOrdering::desc_nulls_last("key".into()), Some("key < 30"))]
#[tokio::test]
async fn btree_ordered(#[case] order: ColumnOrdering, #[case] filter: Option<&str>) {
    let dir = TempStrDir::default();
    // Lance itself reads a partial or filtered index in order only without
    // stable row IDs.
    let params = ScalarIndexParams::new("btree".to_string());
    table(&dir, "key", IndexType::BTree, &params, false).await;
    let plugin = Counted::new(BTreePlugin::default());
    let dataset = open_with(&dir, plugin.clone()).await;
    let read = |mode| {
        let mut scan = dataset.scan();
        scan.ordered_index(mode);
        scan.order_by(Some(vec![order.clone()])).unwrap();
        scan.project(&["key"]).unwrap();
        scan.limit(Some(20), Some(3)).unwrap();
        if let Some(filter) = filter {
            scan.filter(filter).unwrap();
        }
        async move { scan.try_into_batch().await.unwrap() }
    };
    let expected = read(OrderedIndexMode::Off).await;
    plugin.take_searches();
    assert_eq!(read(OrderedIndexMode::Required).await, expected);
    assert!(plugin.take_searches() > 0);
}
