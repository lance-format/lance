// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Builds whose tasks travel as JSON to workers that share only the storage.

mod common;

use std::sync::Arc;

use common::{
    Counted, Search, assert_filter, assert_hits, match_all, open_with, rows, vector, write,
};
use lance::Dataset;
use lance::index::DatasetIndexExt;
use lance::index::plugin::build::{BuildTask, StagedBuild, TaskOutput, run_task};
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::scalar::InvertedIndexParams;
use lance_index_api::IndexPlugin;
use lance_index_plugins::{BTreePlugin, FtsPlugin, IvfRqPlugin, RTreePlugin};
use lance_linalg::distance::DistanceType;
use rstest::rstest;

const IVF_RQ_PARAMS: &str = r#"{"metric": "l2", "num_partitions": 2}"#;

/// Run a task in a session that shares nothing with the coordinator.
async fn on_a_worker(uri: &str, plugin: &Arc<Counted>, task: &BuildTask) -> TaskOutput {
    let sent = serde_json::to_string(task).unwrap();
    let dataset = open_with(uri, plugin.clone()).await;
    let task: BuildTask = serde_json::from_str(&sent).unwrap();
    let output = run_task(&dataset, &task).await.unwrap();
    serde_json::from_str(&serde_json::to_string(&output).unwrap()).unwrap()
}

/// Build over four fragments, two per task. Returns the number of tasks of
/// each stage.
async fn build(
    uri: &str,
    plugin: &Arc<Counted>,
    column: &str,
    params: &str,
) -> Vec<(String, usize)> {
    let mut dataset = open_with(uri, plugin.clone()).await;
    let name = lance_index_api::IndexStorage::descriptor(plugin.as_ref()).name;
    let mut build = StagedBuild::try_new(&dataset, &name, column, params)
        .await
        .unwrap()
        .with_fragments_per_task(2)
        .unwrap();
    // Rows that arrive during the build are not part of it.
    write(uri, rows(100..150), false).await;
    let mut stages = vec![];
    loop {
        // The coordinator restarts between stages.
        let saved = serde_json::to_string(&build).unwrap();
        build = serde_json::from_str(&saved).unwrap();
        let tasks = build.next_tasks(&dataset).unwrap();
        let Some(first) = tasks.first() else {
            break;
        };
        stages.push((first.stage().to_string(), tasks.len()));
        // The first attempt at a task is lost, and the others finish out of order.
        on_a_worker(uri, plugin, first).await;
        let mut outputs = vec![];
        for task in tasks.iter().rev() {
            outputs.push(on_a_worker(uri, plugin, task).await);
        }
        build.finish_stage(&dataset, outputs).unwrap();
    }
    dataset.checkout_latest().await.unwrap();
    build.commit(&mut dataset, "built").await.unwrap();
    let segments = dataset.load_indices_by_name("built").await.unwrap();
    assert_eq!(segments.len(), 2);
    stages
}

fn one_stage() -> Vec<(String, usize)> {
    vec![("build".to_string(), 2)]
}

#[rstest]
#[case::btree(BTreePlugin::default(), "key", &["key = 12", "key > 40", "key IS NULL"])]
#[case::rtree(RTreePlugin::default(), "geom", &[
    "ST_Intersects(geom, ST_GeomFromText('POLYGON ((0 0, 6 0, 0 6, 0 0))'))",
])]
#[tokio::test]
async fn staged_scalar_build(
    #[case] plugin: impl IndexPlugin + 'static,
    #[case] column: &str,
    #[case] filters: &[&str],
) {
    let dir = TempStrDir::default();
    write(&dir, rows(0..100), false).await;
    let plugin = Counted::new(plugin);
    assert_eq!(build(&dir, &plugin, column, "{}").await, one_stage());
    let dataset = open_with(&dir, plugin.clone()).await;
    let built_in = Dataset::open(&dir).await.unwrap();
    for filter in filters {
        assert_filter(&dataset, &plugin, filter).await;
        // Lance without the plugin reads the same files.
        let mut scan = built_in.scan();
        scan.filter(filter).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        assert_eq!(
            built_in.count_rows(Some(filter.to_string())).await.unwrap(),
            dataset.count_rows(Some(filter.to_string())).await.unwrap(),
        );
        plugin.take_searches();
    }
}

#[tokio::test]
async fn staged_fts_build() {
    let (dir, whole) = (TempStrDir::default(), TempStrDir::default());
    write(&dir, rows(0..100), false).await;
    let plugin = Counted::new(FtsPlugin::default());
    let params = InvertedIndexParams::default();
    let json = params.to_training_json().unwrap().to_string();
    assert_eq!(build(&dir, &plugin, "body", &json).await, one_stage());

    let mut reference = write(&whole, rows(0..150), false).await;
    reference
        .create_index(&["body"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();
    let dataset = open_with(&dir, plugin.clone()).await;
    for terms in ["banana", "apple cherry", "filler date"] {
        let expected = match_all(&reference, terms, None, None).await;
        let actual = match_all(&dataset, terms, None, None).await;
        assert!(plugin.take_searches() > 0);
        assert_hits(&actual, &expected, terms);
    }
}

#[tokio::test]
async fn staged_ivf_rq_build() {
    let dir = TempStrDir::default();
    write(&dir, rows(0..100), false).await;
    let plugin = Counted::new(IvfRqPlugin);
    assert_eq!(
        build(&dir, &plugin, "vector", IVF_RQ_PARAMS).await,
        [
            ("centroids".to_string(), 1),
            ("rotation".to_string(), 1),
            ("encode".to_string(), 2),
        ]
    );
    let dataset = open_with(&dir, plugin.clone()).await;
    let built_in = Dataset::open(&dir).await.unwrap();
    let search = Search {
        metric: DistanceType::L2,
        k: 10,
        filter: None,
        refine: None,
        effort: None,
        use_index: true,
    };
    // Lance without the plugin finds the same rows in the same files.
    for seed in 0..5 {
        let query = vector(6000 + seed);
        let expected = search.run(&built_in, &query).await;
        assert_hits(&search.run(&dataset, &query).await, &expected, "staged");
    }
    assert!(plugin.take_searches() > 0);
    let recall = search.recall(&dataset).await;
    assert!(recall >= 0.5, "recall is {recall}");
}

/// Two builds can share one set of centroids.
#[tokio::test]
async fn supplied_stage_is_not_run() {
    let dir = TempStrDir::default();
    write(&dir, rows(0..100), false).await;
    let plugin = Counted::new(IvfRqPlugin);
    let dataset = open_with(&dir, plugin.clone()).await;
    let new_build = || StagedBuild::try_new(&dataset, "IVF_RQ", "vector", IVF_RQ_PARAMS);

    let mut first = new_build().await.unwrap();
    let centroids = first.next_tasks(&dataset).unwrap();
    let output = on_a_worker(&dir, &plugin, &centroids[0]).await;
    first.finish_stage(&dataset, vec![output]).unwrap();
    let centroids = first.stage_file(&dataset, "centroids", 0, "centroids");
    let centroids = centroids.await.unwrap();

    let mut second = new_build().await.unwrap();
    let files = [("centroids".to_string(), centroids)];
    let early = second.supply_stage(&dataset, "rotation", files.clone());
    assert!(
        early
            .await
            .unwrap_err()
            .to_string()
            .contains("next stage is")
    );
    second
        .supply_stage(&dataset, "centroids", files)
        .await
        .unwrap();
    assert_eq!(second.next_tasks(&dataset).unwrap()[0].stage(), "rotation");
    second.run(&dataset, 2).await.unwrap();
    assert!(second.next_tasks(&dataset).unwrap().is_empty());
}

#[tokio::test]
async fn bad_parameters_fail_before_any_work() {
    let dir = TempStrDir::default();
    write(&dir, rows(0..100), false).await;
    let dataset = open_with(&dir, Counted::new(IvfRqPlugin)).await;
    let params = r#"{"metric": "hamming", "num_partitions": 2}"#;
    let build = StagedBuild::try_new(&dataset, "IVF_RQ", "vector", params);
    let error = build.await.unwrap().next_tasks(&dataset).unwrap_err();
    assert!(
        error.to_string().contains("unknown metric 'hamming'"),
        "{error}"
    );
}
