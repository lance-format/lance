// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! JSON target-type recovery, query-domain and scan-fallback tests.

use super::super::dataset_overlay_index_masking::commit_overlay;
use super::json_filter_ids;
use super::*;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::index::frag_reuse_reader::tests::persist_fixture;
use crate::index::optimize::tests::execute_plan;
use crate::index::optimize::{OptimizeIndicesPlan, commit_optimize_indices, plan_optimize_indices};
use crate::index::{CreateIndexBuilder, IndexScanStatistics, IndexScanStatisticsOptions};
use lance_arrow::json::JsonArray;
use lance_index::pb::JsonIndexDetails;
use lance_index::pb::JsonTargetDataType;
use lance_index::scalar::json::JSON_ROW_ID_DOMAIN_VERSION;
use lance_table::format::overlay::OverlayCoverage;
use lance_table::format::{IndexDetailsType, IndexMetadata};
use prost::Message;

/// [`json_batch`] plus an `id` column that identifies a row across
/// `max_rows_per_file = 1`, so tests can compare ids instead of whole rows.
fn json_id_batch(values: Vec<&str>) -> RecordBatch {
    let mut metadata = HashMap::new();
    metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::UInt64, false),
        ArrowField::new("json", DataType::Utf8, false).with_metadata(metadata),
    ]));
    let ids = UInt64Array::from_iter_values(0..values.len() as u64);
    RecordBatch::try_new(
        schema,
        vec![Arc::new(ids), Arc::new(StringArray::from(values))],
    )
    .unwrap()
}

/// Rewrite every segment of a JSON index to the details a writer that predates
/// `target_data_type` left behind: `Unspecified` and nothing else changed, so
/// the target index files still hold the type it was trained on.
pub(super) async fn forget_json_index_target_type(dataset: &mut Dataset, name: &str) {
    use lance_index::pb::{JsonIndexDetails, JsonTargetDataType};
    use lance_table::format::IndexMetadata;
    use prost::Message;

    let forgotten = dataset
        .load_indices_by_name(name)
        .await
        .unwrap()
        .into_iter()
        .map(|segment| {
            let details =
                JsonIndexDetails::decode(segment.index_details.as_ref().unwrap().value.as_slice())
                    .unwrap();
            assert_ne!(
                details.target_data_type,
                JsonTargetDataType::Unspecified as i32,
                "the current writer must record the type this helper then removes"
            );
            let details = JsonIndexDetails {
                target_data_type: JsonTargetDataType::Unspecified as i32,
                ..details
            };
            IndexMetadata {
                index_details: Some(Arc::new(prost_types::Any::from_msg(&details).unwrap())),
                ..segment
            }
        })
        .collect::<Vec<_>>();
    dataset
        .commit_existing_index_segments(name, "json", forgotten)
        .await
        .unwrap();
}

/// One JSON index over path `p` whose details record `target_data_type` while
/// its target index files stay exactly as the writer built them.
///
/// `Unspecified` reproduces an index written before the field existed, and any
/// value this build does not know reproduces one written by a later build. Both
/// are indistinguishable in the details alone, so they are worth testing
/// separately.
async fn json_index_with_recorded_type(
    test_uri: &str,
    data_storage_version: LanceFileVersion,
    target_index_type: &str,
    target_data_type: i32,
) -> Dataset {
    json_index_with_recorded_docs(
        test_uri,
        data_storage_version,
        target_index_type,
        target_data_type,
        // `json_get_int` makes "many" null, `json_get_string` does not.
        &[r#"{"p":"many"}"#, r#"{"p":null}"#, r#"{}"#, r#"{"p":"7"}"#],
        1,
    )
    .await
}

/// [`json_index_with_recorded_type`] over caller-chosen rows and fragment
/// layout, so a test can give a target one zone that holds both matching and
/// non-matching rows.
async fn json_index_with_recorded_docs(
    test_uri: &str,
    data_storage_version: LanceFileVersion,
    target_index_type: &str,
    target_data_type: i32,
    docs: &[&str],
    rows_per_file: usize,
) -> Dataset {
    use lance_index::pb::JsonIndexDetails;
    use lance_table::format::IndexMetadata;
    use prost::Message;

    let mut metadata = HashMap::new();
    metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::UInt64, false),
        ArrowField::new("json", DataType::Utf8, false).with_metadata(metadata),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from_iter_values(0..docs.len() as u64)),
            Arc::new(StringArray::from(docs.to_vec())),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            max_rows_per_file: rows_per_file,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let params = ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
        "target_index_type": target_index_type,
        "target_data_type": "Utf8",
        "path": "p",
    }));
    let segment = dataset
        .create_index_builder(&["json"], IndexType::Scalar, &params)
        .name("json_p_idx".to_string())
        .execute_uncommitted()
        .await
        .unwrap();

    let mut details =
        JsonIndexDetails::decode(segment.index_details.as_ref().unwrap().value.as_slice()).unwrap();
    details.target_data_type = target_data_type;
    let rewritten = IndexMetadata {
        index_details: Some(Arc::new(prost_types::Any::from_msg(&details).unwrap())),
        ..segment
    };
    dataset
        .commit_existing_index_segments("json_p_idx", "json", vec![rewritten])
        .await
        .unwrap();
    dataset
}

/// A JSON index whose details omit the target type still answers the accessors
/// its target was trained for, because the target index's own files record that
/// type. The strict accessor/target type match is unchanged: the type that
/// routing compares is the recovered one, not the query literal's.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_unrecorded_btree_target_type_recovers(
    #[case] data_storage_version: LanceFileVersion,
) {
    use lance_index::pb::JsonTargetDataType;

    let test_uri = TempStrDir::default();
    let dataset = json_index_with_recorded_type(
        &test_uri,
        data_storage_version,
        "btree",
        JsonTargetDataType::Unspecified as i32,
    )
    .await;

    for (filter, expected_ids, used_index) in [
        // The recovered Utf8 type is exactly what this accessor reads, so the
        // index answers it again.
        ("json_get_string(json, 'p') IS NULL", vec![1, 2], true),
        // Answering from the index's Utf8 keys would drop every row whose value
        // the accessor cannot read as an integer: the recovered type declines
        // this accessor just like a recorded Utf8 type would.
        ("json_get_int(json, 'p') IS NULL", vec![0, 1, 2], false),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        let full = json_filter_ids(&dataset, filter, false).await;
        assert_eq!(full, expected_ids, "full-scan oracle: {filter}");

        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        if used_index {
            assert!(
                plan.contains("json_p_idx"),
                "a recoverable target type must be routed: {plan}"
            );
        } else {
            assert!(
                !plan.contains("json_p_idx"),
                "a mismatched accessor must not be routed to a recovered Utf8 target: {plan}"
            );
        }
    }
}

/// A genuine 0.36 index is the oldest layout the compatibility matrix still
/// creates, and it stores its key type only in the lookup file's schema. Reading
/// that schema is enough to answer a wrapper whose details omit the type, and it
/// must not read the index's page data.
#[tokio::test]
async fn test_legacy_btree_index_reports_key_type_from_metadata() {
    use crate::dataset::index::LanceIndexStoreExt;
    use crate::index::scalar::IndexDetails;
    use lance_index::scalar::lance_format::LanceIndexStore;
    use lance_io::assert_io_eq;

    let test_dir = copy_test_data_to_tmp("0.36.0/btree_in_index_pkg.lance").unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let index = indices.last().unwrap().clone();
    let details = index.index_details.clone().unwrap();
    let index_details = IndexDetails(details.clone());
    let plugin = index_details.get_plugin().unwrap();
    assert_eq!(plugin.name(), "BTree");

    let io = dataset.table_state.storage.as_ref().io_tracker().clone();
    let store = Arc::new(
        LanceIndexStore::from_dataset_for_existing(&dataset, &index)
            .await
            .unwrap(),
    );
    io.incremental_stats();
    let recovered = plugin
        .recover_query_domain("x_idx".to_string(), &details, 0, store)
        .await
        .unwrap();
    let stats = io.incremental_stats();

    let (_, domain) = recovered.expect("a 0.36 BTree lookup records its key type");
    assert_eq!(domain.data_type, DataType::Int64);
    // This lookup file is under one kilobyte, so its footer and its rows share a
    // block and a byte assertion would not separate them. What must not happen is
    // a read of the index's page data or a load of the index itself.
    assert!(
        stats
            .requests
            .iter()
            .all(|request| !request.path.as_ref().ends_with("page_data.lance")),
        "reading the key type must not touch page data: {:?}",
        stats.requests
    );
    // A 0.36 index records no file size, so opening it probes the size with a
    // HEAD before reading. The read itself covers the whole file only because
    // all 991 bytes fit in one block; that is a property of this fixture, not of
    // recovery, which asks for the schema and never for a data range.
    assert_io_eq!(
        stats,
        read_iops,
        2,
        "one size probe and one lookup file read, nothing else: {:?}",
        stats.requests
    );
    assert_eq!(
        stats
            .requests
            .iter()
            .filter(|request| request.method == "head")
            .count(),
        1,
        "an index with no recorded file size probes it once: {:?}",
        stats.requests
    );
}

/// How one fixture builds the segment covering one fragment.
struct JsonSegmentSpec<'a> {
    target_index_type: &'a str,
    target_data_type: &'a str,
    path: &'a str,
    target_index_parameters: Option<serde_json::Value>,
    recorded_target_data_type: Option<i32>,
}

impl<'a> JsonSegmentSpec<'a> {
    fn new(target_index_type: &'a str, target_data_type: &'a str, path: &'a str) -> Self {
        Self {
            target_index_type,
            target_data_type,
            path,
            target_index_parameters: None,
            recorded_target_data_type: None,
        }
    }

    fn with_target_index_parameters(mut self, parameters: serde_json::Value) -> Self {
        self.target_index_parameters = Some(parameters);
        self
    }

    /// Record `recorded` in the wrapper details instead of the type the writer
    /// derived, leaving the target's files untouched.
    fn with_recorded_target_data_type(mut self, recorded: i32) -> Self {
        self.recorded_target_data_type = Some(recorded);
        self
    }
}

/// One JSON index segment per fragment, so a name has several segments whose
/// coverage does not overlap. Execution opens all of them for a planned search,
/// which is why planning decides per name.
///
/// Each spec controls its segment's target, path and recorded details, so a
/// test can build the mixes `commit_existing_index_segments` still accepts.
async fn json_index_segment_per_fragment(
    dataset: &mut Dataset,
    name: &str,
    specs: &[JsonSegmentSpec<'_>],
) -> Vec<lance_table::format::IndexMetadata> {
    use lance_index::pb::JsonIndexDetails;
    use lance_table::format::IndexMetadata;
    use prost::Message;

    let fragment_ids = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();
    assert_eq!(fragment_ids.len(), specs.len());
    let mut segments = Vec::new();
    for (fragment_id, spec) in fragment_ids.iter().zip(specs) {
        let mut params = serde_json::json!({
            "target_index_type": spec.target_index_type,
            "target_data_type": spec.target_data_type,
            "path": spec.path,
        });
        if let Some(target_index_parameters) = &spec.target_index_parameters {
            params["target_index_parameters"] =
                serde_json::Value::String(serde_json::to_string(target_index_parameters).unwrap());
        }
        let params = ScalarIndexParams::new("json".to_string()).with_params(&params);
        let segment = CreateIndexBuilder::new(dataset, &["json"], IndexType::Scalar, &params)
            .name(name.to_string())
            .fragments(vec![*fragment_id])
            .execute_uncommitted()
            .await
            .unwrap();
        let Some(recorded) = spec.recorded_target_data_type else {
            segments.push(segment);
            continue;
        };
        let details =
            JsonIndexDetails::decode(segment.index_details.as_ref().unwrap().value.as_slice())
                .unwrap();
        let details = JsonIndexDetails {
            target_data_type: recorded,
            ..details
        };
        segments.push(IndexMetadata {
            index_details: Some(Arc::new(prost_types::Any::from_msg(&details).unwrap())),
            ..segment
        });
    }
    segments
}

/// Older Utf8 writers indexed JSON numbers as strings when a path also
/// contained strings. A key hit for `2` can represent either `2` or `"2"`.
#[tokio::test]
async fn test_json_extract_rechecks_legacy_utf8_keys() {
    let batch = json_id_batch(vec![
        r#"{"p":"2","old_key":"2"}"#,
        r#"{"p":2,"old_key":"2"}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    // Build the keys the old writer produced and attach its original path.
    let name = "json_p_idx";
    let spec = JsonSegmentSpec::new("btree", "Utf8", "old_key")
        .with_recorded_target_data_type(JsonTargetDataType::Unspecified as i32);
    let mut segments = json_index_segment_per_fragment(&mut dataset, name, &[spec]).await;
    let mut details: JsonIndexDetails = segments[0]
        .index_details
        .as_ref()
        .unwrap()
        .to_msg()
        .unwrap();
    details.path = "p".to_owned();
    segments[0].index_details = Some(Arc::new(prost_types::Any::from_msg(&details).unwrap()));
    dataset
        .commit_existing_index_segments(name, "json", segments)
        .await
        .unwrap();

    let predicate = r#"json_extract(json, 'p') = '"2"'"#;
    let plan = dataset
        .scan()
        .filter(predicate)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(plan.contains(name), "{plan}");
    assert_eq!(json_filter_ids(&dataset, predicate, true).await, vec![0]);
    assert_eq!(json_filter_ids(&dataset, predicate, false).await, vec![0]);
}

/// Let each segment infer its own type, leaving unlisted fragments unindexed.
async fn segmented_json_dataset(
    values: Vec<&str>,
    stable: bool,
    target: &str,
    groups: &[(&str, &[u32])],
) -> crate::Result<Dataset> {
    let batch = json_id_batch(values);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            enable_stable_row_ids: stable,
            ..Default::default()
        }),
    )
    .await?;
    let mut segments = Vec::new();
    for &(path, fragments) in groups {
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": path,
        }));
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["json"], IndexType::Scalar, &params)
                .name("json_idx".into())
                .fragments(fragments.to_vec())
                .execute_uncommitted()
                .await?,
        );
    }
    dataset
        .commit_existing_index_segments("json_idx", "json", segments)
        .await?;
    Ok(dataset)
}

async fn assert_json_index_ids(
    dataset: &Dataset,
    filter: &str,
    expected: &[u64],
) -> crate::Result<()> {
    let plan = dataset.scan().filter(filter)?.explain_plan(false).await?;
    assert!(plan.contains("json_idx"), "{plan}");
    assert_eq!(json_filter_ids(dataset, filter, true).await, expected);
    assert_eq!(json_filter_ids(dataset, filter, false).await, expected);
    Ok(())
}

#[rstest]
#[case::single(None, true)]
#[case::wide(Some(8), true)]
#[case::separate(Some(1), true)]
#[case::local_separate(Some(1), false)]
#[tokio::test]
async fn test_json_repair_null_only_sibling(
    #[case] limit: Option<u64>,
    #[case] distributed: bool,
) -> crate::Result<()> {
    // Independent builders inferred Int64 and the null-only Utf8 fallback.
    let mut dataset = segmented_json_dataset(
        vec![r#"{"x":1}"#, "{}", r#"{"x":2}"#],
        false,
        "btree",
        &[("x", &[0]), ("x", &[1])],
    )
    .await?;
    let options = OptimizeOptions::merge(1).max_rows_per_segment(limit);
    if distributed {
        let plan = plan_optimize_indices(&dataset, &options).await?;
        let mut plan: OptimizeIndicesPlan =
            serde_json::from_slice(&serde_json::to_vec(&plan).unwrap()).unwrap();
        assert!(
            plan.tasks
                .iter()
                .all(|task| task.rebuild && task.old_segments.is_empty())
        );
        assert!(plan.merges.iter().all(|merge| merge.replaces.len() == 2));
        // Completion order must not affect the inferred type.
        plan.tasks.reverse();
        let results = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, results, &options).await?;
    } else {
        dataset.optimize_indices(&options).await?;
    }
    dataset.validate().await?;
    let segments = dataset.load_indices_by_name("json_idx").await?;
    assert_eq!(segments.len(), if limit == Some(1) { 3 } else { 1 });
    for segment in &segments {
        let details: JsonIndexDetails = segment.index_details.as_ref().unwrap().to_msg().unwrap();
        assert_eq!(details.target_data_type(), JsonTargetDataType::Int64);
    }
    assert_json_index_ids(&dataset, "json_get_int(json, 'x') >= 1", &[0, 2]).await
}

#[tokio::test]
async fn test_json_optimize_validates_original_paths() -> crate::Result<()> {
    let mut dataset = segmented_json_dataset(
        vec![r#"{"x":"hello","y":"world"}"#; 3],
        false,
        "ngram",
        &[("x", &[0, 1]), ("y", &[2])],
    )
    .await?;
    // A physical NGram merge would rebuild the first source, concealing
    // its original path if validation happened after that rebuild.
    dataset.delete("id = 1").await?;
    let version = dataset.version_id();
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(1));
    let planning = plan_optimize_indices(&dataset, &options).await.unwrap_err();
    let local = dataset.optimize_indices(&options).await.unwrap_err();
    for err in [planning, local] {
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("must share a path"), "{err}");
    }
    assert_eq!(dataset.version_id(), version);
    Ok(())
}

#[rstest]
#[case::unbounded(None, 1)]
#[case::split(Some(1), 1)]
#[case::split_with_sibling(Some(1), 2)]
#[tokio::test]
async fn test_json_ngram_optimize_with_retired_fragment(
    #[case] task_limit: Option<u64>,
    #[case] merge_count: usize,
    #[values(false, true)] stable: bool,
) -> crate::Result<()> {
    let hit = r#"{"x":"hello"}"#;
    let mut dataset = segmented_json_dataset(
        vec![hit, hit, hit, hit, r#"{"x":"other"}"#],
        stable,
        "ngram",
        &[("x", &[0]), ("x", &[1, 2])],
    )
    .await?;
    let retired = dataset
        .load_indices_by_name("json_idx")
        .await?
        .iter()
        .find(|s| s.fragment_bitmap.as_ref().unwrap().contains(1))
        .unwrap()
        .uuid;
    dataset.delete("id = 1").await?;

    let options = OptimizeOptions::merge(merge_count).max_rows_per_task(task_limit);
    let plan = plan_optimize_indices(&dataset, &options).await?;
    if task_limit == Some(1) {
        // Rebuild only the surviving fragment of the affected owner and the
        // unindexed rows. The older sibling can still supply its postings.
        assert_eq!(
            plan.tasks
                .iter()
                .map(|t| t.fragments.clone())
                .collect::<Vec<_>>(),
            [vec![2], vec![3], vec![4]]
        );
        assert_eq!(plan.merges[0].replaces, [retired]);
        assert_eq!(plan.merges[0].old_segments.len(), merge_count - 1);
    } else {
        assert_eq!(plan.tasks.len(), 1);
        assert_eq!(plan.tasks[0].fragments, [3, 4]);
        assert!(plan.tasks[0].old_segments.iter().any(|s| s.uuid == retired));
        assert!(plan.merges[0].old_segments.is_empty());
    }
    dataset.optimize_indices(&options).await?;
    let segments = dataset.load_indices_by_name("json_idx").await?;
    assert_eq!(segments.len(), 3 - merge_count);
    assert!(segments.iter().all(|s| s.uuid != retired));
    assert_json_index_ids(
        &dataset,
        "contains(json_get_string(json, 'x'), 'hello')",
        &[0, 2, 3],
    )
    .await
}

#[rstest]
#[case::single(None, None, false)]
#[case::shared_merge(Some(1), None, false)]
#[case::separate_segments(None, Some(1), false)]
#[case::overlay_outside_window(Some(3), None, true)]
#[tokio::test]
async fn test_json_optimize_keeps_one_type_across_fragments(
    #[case] task_limit: Option<u64>,
    #[case] segment_limit: Option<u64>,
    #[case] overlay: bool,
) {
    let mut dataset = json_btree_dataset(vec!["{}"], "x").await;
    // The first value confirms the fallback type. A worker seeing only the
    // integer must not switch the index to Int64 and claim old rows.
    let text = r#"{"x":"a"}"#;
    let append = async |dataset: &mut Dataset, value: &str| {
        let batch = json_batch(vec![value]);
        let schema = batch.schema();
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
    };
    if overlay {
        // The default merge selects only the newer all-null sibling.
        append(&mut dataset, "{}").await;
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        dataset = commit_overlay(
            dataset,
            "typed_sibling",
            0,
            &[0],
            OverlayCoverage::dense([0].into_iter().collect()),
            vec![Arc::new(
                JsonArray::try_from_iter([Some(text)]).unwrap().into_inner(),
            )],
        )
        .await;
    } else {
        append(&mut dataset, text).await;
    }
    append(&mut dataset, r#"{"x":2}"#).await;
    let version = dataset.manifest.version;
    let options = OptimizeOptions::default()
        .max_rows_per_task(task_limit)
        .max_rows_per_segment(segment_limit);
    let error = dataset.optimize_indices(&options).await.unwrap_err();
    assert!(
        matches!(error, lance_core::Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("expected Utf8"), "{error}");
    assert_eq!(dataset.manifest.version, version);
}

#[rstest]
#[case::first_value("{}")]
#[case::already_typed(r#"{"x":1}"#)]
#[tokio::test]
async fn test_json_optimize_reads_overlay_for_type_inference(
    #[case] initial: &str,
    #[values(false, true)] append: bool,
    #[values(None, Some(1))] task_limit: Option<u64>,
) {
    let dataset = json_btree_dataset(vec![initial, "{}"], "x").await;
    let mut dataset = commit_overlay(
        dataset,
        "json_value",
        0,
        &[0],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![Arc::new(
            JsonArray::try_from_iter([Some(r#"{"x":2}"#)])
                .unwrap()
                .into_inner(),
        )],
    )
    .await;
    if append {
        // Trigger optimization without providing a type in the appended fragment.
        let batch = json_batch(vec!["{}"]);
        let schema = batch.schema();
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
    }
    let options = OptimizeOptions::default().max_rows_per_task(task_limit);
    if task_limit.is_some() {
        let plan = crate::index::optimize::plan_optimize_indices(&dataset, &options)
            .await
            .unwrap();
        if initial == "{}" {
            assert_eq!(plan.tasks.len(), dataset.fragments().len());
            assert!(plan.tasks.iter().all(|task| task.rebuild));
        } else if !append {
            assert!(plan.tasks.is_empty());
        }
        assert_eq!(plan.merges.len(), 1);
    }
    let version = dataset.manifest.version;
    dataset.optimize_indices(&options).await.unwrap();

    let segments = dataset.load_indices_by_name("json_idx").await.unwrap();
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].dataset_version, version);
    assert_eq!(segments[0].index_version, JSON_ROW_ID_DOMAIN_VERSION as i32);
    let details =
        JsonIndexDetails::decode(segments[0].index_details.as_ref().unwrap().value.as_slice())
            .unwrap();
    assert_eq!(details.target_data_type, JsonTargetDataType::Int64 as i32);
    let mut scan = dataset.scan();
    scan.filter("json_get_int(json, 'x') = 2").unwrap();
    assert!(
        scan.explain_plan(false)
            .await
            .unwrap()
            .contains("ScalarIndex")
    );
    assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 1);
}

#[rstest]
#[case::uncovered_overlay(false, 0)]
#[case::covered_overlay(true, 1)]
#[tokio::test]
async fn test_index_scan_statistics_legacy_json_overlay_scope(
    #[case] overlay_covered_fragment: bool,
    #[case] stale_slots: u64,
) {
    let batch = json_id_batch(vec![r#"{"p":1}"#, r#"{"p":2}"#]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let name = "json_overlay";
    let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
        "target_index_type": "zonemap",
        "target_data_type": "Int64",
        "path": "p",
    }));
    let mut segment = dataset
        .create_index_builder(&["json"], IndexType::Scalar, &params)
        .name(name.into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    assert_eq!(segment.fragment_bitmap, Some([0].into_iter().collect()));
    let keyed_fields = segment.fields.clone();
    let overlay_json = Arc::new(
        JsonArray::try_from_iter([Some(r#"{"p":3}"#)])
            .unwrap()
            .into_inner(),
    );
    for fragment_id in if overlay_covered_fragment {
        &[1, 0][..]
    } else {
        &[1][..]
    } {
        dataset = commit_overlay(
            dataset,
            &format!("json-{fragment_id}"),
            *fragment_id,
            &keyed_fields,
            OverlayCoverage::Shared(Arc::new([0].into_iter().collect())),
            vec![overlay_json.clone()],
        )
        .await;
    }
    segment.index_version = JSON_ROW_ID_DOMAIN_VERSION as i32;
    segment.fragment_bitmap = Some([0, 1].into_iter().collect());
    assert!(segment.legacy_json_coverage_requires_verification());
    persist_fixture(&mut dataset, vec![segment]).await;

    let stats = dataset
        .index_scan_statistics(
            name,
            IndexScanStatisticsOptions::default().with_segment_stats(true),
        )
        .await
        .unwrap();
    assert_eq!(
        stats.segments[0].covered_fragment_ids,
        Some([0].into_iter().collect())
    );
    let coverage = stats.coverage.unwrap();
    assert_eq!(coverage.covered_fragment_live_rows, Some(1));
    assert_eq!(coverage.uncovered_fragment_ids, [1].into_iter().collect());
    assert_eq!(coverage.uncovered_fragment_live_rows, Some(1));
    assert_eq!(coverage.overlay_stale_row_slots, stale_slots);
}

#[rstest]
#[case::different_path_verified_empty("q", Some(2), false)]
#[case::same_path_verified_empty("p", Some(2), true)]
#[case::different_path_declared_empty("q", None, true)]
#[tokio::test]
async fn test_index_scan_statistics_legacy_json_domain_before_verification(
    #[case] first_path: &str,
    #[case] declared_fragment: Option<u32>,
    #[case] uses_index: bool,
) {
    let batch = json_id_batch(vec![
        r#"{"p":0,"q":10}"#,
        r#"{"p":0,"q":11}"#,
        r#"{"p":7,"q":12}"#,
        r#"{"p":0,"q":13}"#,
        r#"{"p":7,"q":14}"#,
        r#"{"p":0,"q":15}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let name = "json_legacy_domain";
    let mut segments = Vec::new();
    for (fragment, path) in [(0, first_path), (1, "p")] {
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": "zonemap",
            "target_data_type": "Int64",
            "path": path,
        }));
        let mut segment = dataset
            .create_index_builder(&["json"], IndexType::Scalar, &params)
            .name(name.into())
            .fragments(vec![fragment])
            .execute_uncommitted()
            .await
            .unwrap();
        assert_eq!(
            segment.fragment_bitmap,
            Some([fragment].into_iter().collect())
        );
        segment.index_version = JSON_ROW_ID_DOMAIN_VERSION as i32;
        assert!(segment.legacy_json_coverage_requires_verification());
        segments.push(segment);
    }
    segments[0].fragment_bitmap = Some(declared_fragment.into_iter().collect());
    let first_uuid = segments[0].uuid;
    let second_uuid = segments[1].uuid;
    persist_fixture(&mut dataset, segments).await;

    let stats = dataset
        .index_scan_statistics(
            name,
            IndexScanStatisticsOptions::default().with_segment_stats(true),
        )
        .await
        .unwrap();
    let first = stats
        .segments
        .iter()
        .find(|s| s.uuid == first_uuid)
        .unwrap();
    assert_eq!(first.covered_fragment_ids, Some(Default::default()));
    assert_eq!(first.covered_fragment_live_rows, Some(0));
    let second = stats
        .segments
        .iter()
        .find(|s| s.uuid == second_uuid)
        .unwrap();
    assert_eq!(second.covered_fragment_ids, Some([1].into_iter().collect()));
    assert_eq!(second.covered_fragment_live_rows, Some(2));
    assert_eq!(stats.coverage.is_some(), uses_index);
    if let Some(coverage) = stats.coverage {
        assert_eq!(coverage.covered_fragment_live_rows, Some(2));
        assert_eq!(coverage.uncovered_fragment_live_rows, Some(4));
        assert_eq!(
            coverage.uncovered_fragment_ids,
            [0, 2].into_iter().collect()
        );
    }

    let filter = "json_get_int(json, 'p') = 7";
    let plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert_eq!(plan.contains(name), uses_index, "{plan}");
    assert_eq!(json_filter_ids(&dataset, filter, true).await, vec![2, 4]);
    assert_eq!(json_filter_ids(&dataset, filter, false).await, vec![2, 4]);
}

async fn assert_json_scan_coverage(
    dataset: &Dataset,
    name: &str,
    rows_per_segment: Option<u64>,
    has_logical_coverage: bool,
) {
    let recorded = dataset.load_indices_by_name(name).await.unwrap();
    let cold = DatasetBuilder::from_uri(dataset.uri())
        .with_version(dataset.manifest().version)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    assert_eq!(cold.manifest().version, dataset.manifest().version);
    let io = cold.table_state.storage.io_tracker();
    let options = IndexScanStatisticsOptions::default();
    let mut cold_stats: Option<IndexScanStatistics> = None;
    for (warm, detail) in [(false, false), (true, false), (true, true)] {
        if warm {
            cold.load_indices().await.unwrap();
        } else {
            cold.table_view().to_table().index_cache().clear().await;
        }
        io.incremental_stats();
        let stats = cold
            .index_scan_statistics(name, options.with_segment_stats(detail))
            .await
            .unwrap();
        let storage = io.incremental_stats();
        assert_eq!(storage.write_iops, 0);
        if !warm {
            assert!(storage.read_iops > 0);
            assert!(!storage.requests.is_empty());
            assert!(
                storage.requests.iter().all(|request| {
                    request.path == cold.manifest_location().path
                        && !request.method.starts_with("list")
                }),
                "{:?}",
                storage.requests
            );
        } else if !detail {
            assert_eq!(storage.read_iops, 0);
            assert!(storage.requests.is_empty(), "{:?}", storage.requests);
            let baseline = cold_stats.as_ref().unwrap();
            assert_eq!(stats.coverage, baseline.coverage);
            assert_eq!(stats.index_type, baseline.index_type);
            assert_eq!(stats.type_url, baseline.type_url);
            assert_eq!(stats.details, baseline.details);
            for (segment, cold_segment) in stats.segments.iter().zip(&baseline.segments) {
                assert_eq!(segment.uuid, cold_segment.uuid);
                assert_eq!(segment.index_type, cold_segment.index_type);
                assert_eq!(segment.details, cold_segment.details);
                assert_eq!(
                    segment.covered_fragment_ids,
                    cold_segment.covered_fragment_ids
                );
                assert_eq!(
                    segment.covered_fragment_live_rows,
                    cold_segment.covered_fragment_live_rows
                );
                assert_eq!(
                    segment.covered_fragment_deleted_rows,
                    cold_segment.covered_fragment_deleted_rows
                );
            }
        }
        assert_eq!(stats.segments.len(), recorded.len());
        let mut all_covered = true;
        for metadata in &recorded {
            let segment = stats
                .segments
                .iter()
                .find(|segment| segment.uuid == metadata.uuid)
                .unwrap();
            let wrapper =
                JsonIndexDetails::decode(metadata.index_details.as_ref().unwrap().value.as_slice())
                    .unwrap();
            let target = wrapper.target_details.as_ref().unwrap();
            let type_needs_recovery = wrapper.target_data_type
                == JsonTargetDataType::Unspecified as i32
                && !target.type_url.ends_with("NGramIndexDetails");
            let expected = rows_per_segment.filter(|_| detail || !type_needs_recovery);
            all_covered &= expected.is_some();
            assert_eq!(
                segment.covered_fragment_ids.as_ref(),
                expected.and(metadata.fragment_bitmap.as_ref())
            );
            assert_eq!(segment.covered_fragment_live_rows, expected);
            assert!(segment.details.is_some());
            assert_eq!(segment.size_bytes, metadata.total_size_bytes());
        }
        assert_eq!(
            stats.coverage.is_some(),
            has_logical_coverage && all_covered
        );
        if let Some(coverage) = &stats.coverage {
            assert_eq!(coverage.covered_fragment_live_rows, stats.live_rows);
            assert_eq!(coverage.covered_live_row_ratio, Some(1.0));
            assert_eq!(coverage.uncovered_fragment_live_rows, Some(0));
            assert_eq!(coverage.uncovered_data_bytes, Some(0));
        }
        if !warm {
            cold_stats = Some(stats);
        }
    }
}

/// Recovering a type is an optimization, so a target whose files cannot be read
/// must not fail the query. Planning keeps working and the predicate is left to
/// the scan, which is how this index behaved before recovery existed.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_unreadable_target_type_falls_back_to_scan(
    #[case] data_storage_version: LanceFileVersion,
) {
    use lance_index::pb::JsonTargetDataType;

    let test_uri = TempStrDir::default();
    let dataset = json_index_with_recorded_type(
        &test_uri,
        data_storage_version,
        "btree",
        JsonTargetDataType::Unspecified as i32,
    )
    .await;
    let index = dataset
        .load_indices_by_name("json_p_idx")
        .await
        .unwrap()
        .pop()
        .unwrap();
    let lookup_path = dataset
        .indice_files_dir(&index)
        .unwrap()
        .join(index.uuid.to_string())
        .join("page_lookup.lance");
    dataset
        .table_state
        .storage
        .delete(&lookup_path)
        .await
        .unwrap();

    // A fresh session, so nothing cached from the build hides the missing file.
    let dataset = Dataset::open(test_uri.as_str()).await.unwrap();
    for (filter, expected_ids) in [
        ("json_get_string(json, 'p') IS NULL", vec![1, 2]),
        ("json_get_int(json, 'p') IS NULL", vec![0, 1, 2]),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        let full = json_filter_ids(&dataset, filter, false).await;
        assert_eq!(full, expected_ids, "full-scan oracle: {filter}");

        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            !plan.contains("json_p_idx"),
            "an unreadable target must leave the predicate to the scan: {plan}"
        );
    }
}

/// A planned search opens every segment registered under the index name it
/// reports, so a name is only routable when all of its segments hold the same
/// value domain. That has to hold across recorded and recovered types, and a
/// name whose segments disagree has to be declined as a whole rather than
/// segment by segment.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_multi_segment_routing_requires_one_domain(
    #[case] data_storage_version: LanceFileVersion,
) {
    use lance_index::pb::JsonTargetDataType;

    // Agreeing segments: two recorded Int64, two recovered from the target.
    let test_uri = TempStrDir::default();
    let batch = json_id_batch(vec![
        r#"{"v": 0}"#,
        r#"{"v": 1}"#,
        r#"{"v": 2}"#,
        r#"{"v": 3}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let unspecified = JsonTargetDataType::Unspecified as i32;
    let segments = json_index_segment_per_fragment(
        &mut dataset,
        "json_v_idx",
        &[
            JsonSegmentSpec::new("btree", "Int64", "v"),
            JsonSegmentSpec::new("btree", "Int64", "v").with_recorded_target_data_type(unspecified),
            JsonSegmentSpec::new("btree", "Int64", "v").with_recorded_target_data_type(unspecified),
            JsonSegmentSpec::new("btree", "Int64", "v"),
        ],
    )
    .await;
    dataset
        .commit_existing_index_segments("json_v_idx", "json", segments)
        .await
        .unwrap();
    assert_eq!(
        dataset
            .load_indices_by_name("json_v_idx")
            .await
            .unwrap()
            .len(),
        4,
        "the fixture must exercise several segments under one name"
    );

    assert_json_scan_coverage(&dataset, "json_v_idx", Some(1), true).await;

    // Rows 1 and 2 come from recovered segments and row 3 from a recorded one,
    // so answering all three requires both to have established the same domain.
    for (filter, expected_ids) in [
        ("json_get_int(json, 'v') >= 1", vec![1, 2, 3]),
        ("json_get_int(json, 'v') IS NULL", Vec::new()),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        let full = json_filter_ids(&dataset, filter, false).await;
        assert_eq!(full, expected_ids, "full-scan oracle: {filter}");

        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            plan.contains("json_v_idx"),
            "segments that agree on the value domain must be routed: {plan}"
        );
    }

    // Disagreeing segments: the writer accepts one Int64 and one Utf8 target
    // under one name, and each is valid for its own fragment. A search would
    // open both, so neither may answer.
    let conflict_uri = TempStrDir::default();
    let batch = json_id_batch(vec![r#"{"v": 1}"#, r#"{"v": "one"}"#]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &conflict_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let segments = json_index_segment_per_fragment(
        &mut dataset,
        "json_v_idx",
        &[
            JsonSegmentSpec::new("btree", "Int64", "v"),
            JsonSegmentSpec::new("btree", "Utf8", "v"),
        ],
    )
    .await;
    dataset
        .commit_existing_index_segments("json_v_idx", "json", segments)
        .await
        .unwrap();

    for (filter, expected_ids) in [
        // "one" is unreadable as an integer, so this row is the only null one.
        ("json_get_int(json, 'v') IS NULL", vec![1]),
        // The accessor renders `1` as text, so it matches the integer row.
        ("json_get_string(json, 'v') = '1'", vec![0]),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        let full = json_filter_ids(&dataset, filter, false).await;
        assert_eq!(full, expected_ids, "full-scan oracle: {filter}");

        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            !plan.contains("json_v_idx"),
            "a name whose segments hold different domains must be declined: {plan}"
        );
    }
}

/// A planned search opens every segment registered under the name it reports,
/// so a name whose segments extract the same value type from different JSON
/// paths cannot answer one query: the predicate planned from one segment's path
/// is handed to the others' keys. That holds whether the conflicting segment
/// recorded its type or the planner recovered it from the target.
#[rstest]
#[case::legacy_recorded(LanceFileVersion::Legacy, false, false)]
#[case::legacy_mixed(LanceFileVersion::Legacy, true, false)]
#[case::stable_recorded(LanceFileVersion::Stable, false, false)]
#[case::stable_mixed(LanceFileVersion::Stable, true, false)]
#[case::stable_row_ids_mixed(LanceFileVersion::Stable, true, true)]
#[tokio::test]
async fn test_json_multi_segment_same_type_different_path_is_not_routed(
    #[case] data_storage_version: LanceFileVersion,
    #[case] recover_second_path: bool,
    #[case] enable_stable_row_ids: bool,
) {
    use lance_index::pb::JsonIndexDetails;
    use lance_index::pb::JsonTargetDataType;
    use prost::Message;

    let test_uri = TempStrDir::default();
    // Two fragments of two rows. Segment 0 indexes `a` over fragment 0 and
    // segment 1 indexes `b` over fragment 1, so a query on `a` that reaches
    // segment 1 answers from the wrong keys (and misses rows in fragment 1).
    let batch = json_id_batch(vec![
        r#"{"a": 1, "b": 10}"#,
        r#"{"a": 2, "b": 1}"#,
        r#"{"a": 3}"#,
        r#"{"b": 1}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            max_rows_per_file: 2,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let second = JsonSegmentSpec::new("btree", "Int64", "b");
    let second = if recover_second_path {
        second.with_recorded_target_data_type(JsonTargetDataType::Unspecified as i32)
    } else {
        second
    };
    let segments = json_index_segment_per_fragment(
        &mut dataset,
        "json_mixed_path_idx",
        &[JsonSegmentSpec::new("btree", "Int64", "a"), second],
    )
    .await;
    dataset
        .commit_existing_index_segments("json_mixed_path_idx", "json", segments)
        .await
        .unwrap();

    let committed = dataset
        .load_indices_by_name("json_mixed_path_idx")
        .await
        .unwrap();
    assert_eq!(committed.len(), 2);
    let paths = committed
        .iter()
        .map(|segment| {
            JsonIndexDetails::decode(segment.index_details.as_ref().unwrap().value.as_slice())
                .unwrap()
                .path
        })
        .collect::<Vec<_>>();
    assert_eq!(paths, vec!["a", "b"]);
    assert_json_scan_coverage(&dataset, "json_mixed_path_idx", Some(2), false).await;

    // Rows 1 and 3 are the ones a name-wide search gets wrong: `a = 1` matches
    // `b = 1` in segment 1's fragment, `a = 3` has no key in either segment's
    // first fragment, and the AND/OR cases combine the two bad answers.
    for (filter, expected_ids) in [
        ("json_get_int(json, 'a') = 1", vec![0]),
        ("json_get_int(json, 'a') = 3", vec![2]),
        ("json_get_int(json, 'a') IS NULL", vec![3]),
        (
            "json_get_int(json, 'a') = 1 AND json_get_int(json, 'b') = 1",
            vec![],
        ),
        (
            "json_get_int(json, 'a') = 1 OR json_get_int(json, 'b') = 40",
            vec![0],
        ),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        let full = json_filter_ids(&dataset, filter, false).await;
        assert_eq!(full, expected_ids, "full-scan oracle: {filter}");

        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            !plan.contains("json_mixed_path_idx"),
            "segments that extract different paths must not answer together: {plan}"
        );
    }
}

/// One value type is not enough when the segments were built by different
/// targets either: an exact target's planner can answer a predicate the other
/// target only narrows to a zone, and both policies are baked into the query
/// before execution opens every segment.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy, "zonemap", true)]
#[case::stable(LanceFileVersion::Stable, "zonemap", true)]
#[case::recorded_bitmap(LanceFileVersion::Stable, "bitmap", false)]
#[tokio::test]
async fn test_json_multi_segment_requires_one_target_kind_and_config(
    #[case] data_storage_version: LanceFileVersion,
    #[case] second_target: &str,
    #[case] recover_type: bool,
) {
    use lance_index::pb::JsonIndexDetails;
    use prost::Message;

    // Different target kinds with the same Utf8 domain: a B-tree over fragment
    // 0 and a zone map over fragment 1. The planned equality needs no recheck
    // from the B-tree, while the zone map returns all of its zone, so routing
    // both would add row 3.
    let test_uri = TempStrDir::default();
    let batch = json_id_batch(vec![
        r#"{"v": "needle"}"#,
        r#"{"v": "hay"}"#,
        r#"{"v": "needle"}"#,
        r#"{"v": "hay"}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let unspecified = lance_index::pb::JsonTargetDataType::Unspecified as i32;
    let specs = ["btree", second_target].map(|target| {
        let spec = JsonSegmentSpec::new(target, "Utf8", "v");
        if recover_type {
            spec.with_recorded_target_data_type(unspecified)
        } else {
            spec
        }
    });
    let segments = json_index_segment_per_fragment(&mut dataset, "json_v_idx", &specs).await;
    dataset
        .commit_existing_index_segments("json_v_idx", "json", segments)
        .await
        .unwrap();
    let committed = dataset.load_indices_by_name("json_v_idx").await.unwrap();
    let target_types = committed
        .iter()
        .map(|segment| {
            JsonIndexDetails::decode(segment.index_details.as_ref().unwrap().value.as_slice())
                .unwrap()
                .target_details
                .unwrap()
                .type_url
        })
        .collect::<Vec<_>>();
    assert_eq!(target_types.len(), 2);
    assert_ne!(target_types[0], target_types[1]);
    assert_json_scan_coverage(&dataset, "json_v_idx", Some(2), false).await;
    for (filter, expected_ids) in [
        ("json_get_string(json, 'v') = 'needle'", vec![0, 2]),
        ("json_get_string(json, 'v') IS NULL", vec![]),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        let full = json_filter_ids(&dataset, filter, false).await;
        assert_eq!(full, expected_ids, "full-scan oracle: {filter}");

        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            !plan.contains("json_v_idx"),
            "segments built by different targets must not answer together: {plan}"
        );
    }
}

/// The same target kind with one configuration difference is not one logical
/// query domain either. Here fragment 0's zone map keeps the exact null bitmap
/// and fragment 1's does not: a query planned from fragment 0 is exact for
/// `IS NULL`, while fragment 1 can only return its whole zone.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_multi_segment_requires_one_target_config(
    #[case] data_storage_version: LanceFileVersion,
) {
    use lance_index::pb::JsonIndexDetails;
    use lance_index::pb::JsonTargetDataType;
    use prost::Message;

    let unspecified = JsonTargetDataType::Unspecified as i32;
    let config_uri = TempStrDir::default();
    let batch = json_id_batch(vec![
        r#"{"v": null}"#,
        r#"{"v": "a"}"#,
        r#"{"v": null}"#,
        r#"{"v": "b"}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &config_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let segments = json_index_segment_per_fragment(
        &mut dataset,
        "json_v_idx",
        &[
            JsonSegmentSpec::new("zonemap", "Utf8", "v")
                .with_recorded_target_data_type(unspecified),
            JsonSegmentSpec::new("zonemap", "Utf8", "v")
                .with_recorded_target_data_type(unspecified)
                .with_target_index_parameters(serde_json::json!({"store_null_bitmap": false})),
        ],
    )
    .await;
    dataset
        .commit_existing_index_segments("json_v_idx", "json", segments)
        .await
        .unwrap();
    let null_policies = dataset
        .load_indices_by_name("json_v_idx")
        .await
        .unwrap()
        .iter()
        .map(|segment| {
            let details =
                JsonIndexDetails::decode(segment.index_details.as_ref().unwrap().value.as_slice())
                    .unwrap();
            details
                .target_details
                .unwrap()
                .to_msg::<lance_index::pbold::ZoneMapIndexDetails>()
                .unwrap()
                .has_null_bitmap
                .unwrap_or(false)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        null_policies,
        vec![true, false],
        "the fixture needs one exact and one approximate null policy"
    );
    assert_json_scan_coverage(&dataset, "json_v_idx", Some(2), false).await;

    let filter = "json_get_string(json, 'v') IS NULL";
    let indexed = json_filter_ids(&dataset, filter, true).await;
    assert_eq!(indexed, vec![0, 2], "indexed scan: {filter}");
    let full = json_filter_ids(&dataset, filter, false).await;
    assert_eq!(full, vec![0, 2], "full-scan oracle: {filter}");
    let plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(
        !plan.contains("json_v_idx"),
        "segments with different null-tracking policies must not answer together: {plan}"
    );
}

/// A zone map persists the type of its min/max columns, so a JSON wrapper that
/// omitted the target type can still recover it from the index file itself.
/// The target stays inexact: the index can only narrow a predicate to a zone,
/// and the original predicate has to recheck the rows in it.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_unrecorded_zonemap_target_type_recovers_and_rechecks(
    #[case] data_storage_version: LanceFileVersion,
) {
    use lance_index::pb::JsonTargetDataType;

    let test_uri = TempStrDir::default();
    // One fragment, so the zone map's one zone holds a matching row and three
    // non-matching ones. Without the recheck the whole zone would be returned.
    let dataset = json_index_with_recorded_docs(
        &test_uri,
        data_storage_version,
        "zonemap",
        JsonTargetDataType::Unspecified as i32,
        &[
            r#"{"p":"hay"}"#,
            r#"{"p":"needle"}"#,
            r#"{"p":"hay"}"#,
            r#"{}"#,
        ],
        4,
    )
    .await;

    for (filter, expected_ids, needs_recheck) in [
        // The zone map only proves the zone may contain this value, so the
        // original predicate has to reject the other rows in it.
        ("json_get_string(json, 'p') = 'needle'", vec![1], true),
        // The persisted null bitmap makes this one exact: no recheck needed.
        ("json_get_string(json, 'p') IS NULL", vec![3], false),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        let full = json_filter_ids(&dataset, filter, false).await;
        assert_eq!(full, expected_ids, "full-scan oracle: {filter}");

        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            plan.contains("json_p_idx"),
            "a recoverable zone map type must be routed: {plan}"
        );
        if needs_recheck {
            assert!(
                plan.contains("json_get_string"),
                "the original predicate must recheck the inexact zone map: {plan}"
            );
        }
    }
}

/// The NGram postings store trigrams, not the values' type, but the wrapper's
/// own training path fixes that type: it decodes a JSON string to `Utf8`, and
/// NGram's trainer accepts only `Utf8` or `LargeUtf8`. Recovery must still open
/// the postings file so an unreadable target keeps the scan fallback.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_unrecorded_ngram_target_type_recovers(
    #[case] data_storage_version: LanceFileVersion,
) {
    use lance_index::pb::JsonTargetDataType;

    let test_uri = TempStrDir::default();
    let dataset = json_index_with_recorded_type(
        &test_uri,
        data_storage_version,
        "ngram",
        JsonTargetDataType::Unspecified as i32,
    )
    .await;
    let filters = [
        ("contains(json_get_string(json, 'p'), 'man')", vec![0], true),
        ("json_get_int(json, 'p') IS NULL", vec![0, 1, 2], false),
    ];
    for (filter, expected_ids, uses_index) in &filters {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, *expected_ids, "indexed scan: {filter}");
        let full = json_filter_ids(&dataset, filter, false).await;
        assert_eq!(full, *expected_ids, "full-scan oracle: {filter}");

        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        if *uses_index {
            assert!(
                plan.contains("json_p_idx"),
                "a recoverable ngram type must be routed: {plan}"
            );
        } else {
            assert!(
                !plan.contains("json_p_idx"),
                "a mismatched accessor must not reach a recovered Utf8 ngram target: {plan}"
            );
        }
    }

    // Remove the target after the successful checks: recovery's postings probe
    // must turn the same predicate back into a scan instead of a query failure.
    let index = dataset
        .load_indices_by_name("json_p_idx")
        .await
        .unwrap()
        .pop()
        .unwrap();
    let postings_path = dataset
        .indice_files_dir(&index)
        .unwrap()
        .join(index.uuid.to_string())
        .join(lance_index::scalar::ngram::POSTINGS_FILENAME);
    dataset
        .table_state
        .storage
        .delete(&postings_path)
        .await
        .unwrap();

    let dataset = Dataset::open(test_uri.as_str()).await.unwrap();
    for (filter, expected_ids, _) in &filters {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, *expected_ids, "indexed scan: {filter}");
        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            !plan.contains("json_p_idx"),
            "an unreadable ngram target must leave the predicate to the scan: {plan}"
        );
    }
}

/// Details that cannot be decoded, a missing target and a target this build has
/// no plugin for all reach `new_query_parser` before recovery runs. None may
/// panic, and none may stop the scan from answering the predicate.
#[rstest]
#[case::legacy_undecodable(LanceFileVersion::Legacy, "undecodable")]
#[case::legacy_missing_target(LanceFileVersion::Legacy, "missing_target")]
#[case::legacy_unknown_plugin(LanceFileVersion::Legacy, "unknown_plugin")]
#[case::stable_undecodable(LanceFileVersion::Stable, "undecodable")]
#[case::stable_missing_target(LanceFileVersion::Stable, "missing_target")]
#[case::stable_unknown_plugin(LanceFileVersion::Stable, "unknown_plugin")]
#[tokio::test]
async fn test_json_malformed_details_fall_back_to_scan_without_panicking(
    #[case] data_storage_version: LanceFileVersion,
    #[case] variant: &str,
) {
    use lance_index::pb::{JsonIndexDetails, JsonTargetDataType};
    use lance_table::format::IndexMetadata;
    use prost::Message;

    let test_uri = TempStrDir::default();
    let mut dataset = json_index_with_recorded_type(
        &test_uri,
        data_storage_version,
        "btree",
        JsonTargetDataType::Utf8 as i32,
    )
    .await;
    let mut segment = dataset
        .load_indices_by_name("json_p_idx")
        .await
        .unwrap()
        .pop()
        .unwrap();
    let details =
        JsonIndexDetails::decode(segment.index_details.as_ref().unwrap().value.as_slice()).unwrap();
    let rewritten = match variant {
        "undecodable" => prost_types::Any {
            type_url: segment.index_details.as_ref().unwrap().type_url.clone(),
            value: b"not a protobuf message".to_vec(),
        },
        "missing_target" => {
            let details = JsonIndexDetails {
                target_details: None,
                ..details
            };
            prost_types::Any::from_msg(&details).unwrap()
        }
        "unknown_plugin" => {
            let mut target_details = details.target_details.unwrap();
            target_details.type_url = "/lance.index.pb.NoSuchTargetDetails".to_string();
            let details = JsonIndexDetails {
                target_details: Some(target_details),
                ..details
            };
            prost_types::Any::from_msg(&details).unwrap()
        }
        other => panic!("unknown fixture variant {other}"),
    };
    segment = IndexMetadata {
        index_details: Some(Arc::new(rewritten)),
        ..segment
    };
    dataset
        .commit_existing_index_segments("json_p_idx", "json", vec![segment])
        .await
        .unwrap();

    // A fresh session, so no cached parser hides the rewritten details.
    let dataset = Dataset::open(test_uri.as_str()).await.unwrap();
    let filter = "json_get_string(json, 'p') IS NULL";
    let indexed = json_filter_ids(&dataset, filter, true).await;
    assert_eq!(indexed, vec![1, 2], "indexed scan: {filter}");
    let full = json_filter_ids(&dataset, filter, false).await;
    assert_eq!(full, vec![1, 2], "full-scan oracle: {filter}");
    let plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(
        !plan.contains("json_p_idx"),
        "unusable details must leave the predicate to the scan: {plan}"
    );
}

/// Recovery makes a formerly inert segment routable, so a segment that fails
/// recovery beside a recorded sibling must still decline the whole name: the
/// recorded segment alone would answer only its own fragments and silently drop
/// the other's rows.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_missing_segment_with_recorded_sibling_declines_name(
    #[case] data_storage_version: LanceFileVersion,
) {
    use lance_index::pb::JsonTargetDataType;

    let test_uri = TempStrDir::default();
    let batch = json_id_batch(vec![r#"{"v": 1}"#, r#"{"v": 2}"#]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let segments = json_index_segment_per_fragment(
        &mut dataset,
        "json_v_idx",
        &[
            JsonSegmentSpec::new("btree", "Int64", "v"),
            JsonSegmentSpec::new("btree", "Int64", "v")
                .with_recorded_target_data_type(JsonTargetDataType::Unspecified as i32),
        ],
    )
    .await;
    dataset
        .commit_existing_index_segments("json_v_idx", "json", segments)
        .await
        .unwrap();
    let unrecoverable = dataset
        .load_indices_by_name("json_v_idx")
        .await
        .unwrap()
        .into_iter()
        .find(|segment| segment.fragment_bitmap.as_ref().unwrap().contains(1))
        .unwrap();
    let lookup_path = dataset
        .indice_files_dir(&unrecoverable)
        .unwrap()
        .join(unrecoverable.uuid.to_string())
        .join("page_lookup.lance");
    dataset
        .table_state
        .storage
        .delete(&lookup_path)
        .await
        .unwrap();

    let dataset = Dataset::open(test_uri.as_str()).await.unwrap();
    for (filter, expected_ids) in [
        ("json_get_int(json, 'v') = 1", vec![0]),
        ("json_get_int(json, 'v') = 2", vec![1]),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        let full = json_filter_ids(&dataset, filter, false).await;
        assert_eq!(full, expected_ids, "full-scan oracle: {filter}");
        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            !plan.contains("json_v_idx"),
            "one unreadable segment must decline the whole name: {plan}"
        );
    }
}

/// Recovering a target type must cost index metadata, not index data.
///
/// The same dataset with a recorded type is the baseline: planning reads nothing
/// for it. With the type removed, cold planning opens each affected target's
/// lookup file, a second planning call on the same dataset reads nothing, and
/// only executing the query pays for the lookup rows.
///
/// On this fixture (2000 pages) cold planning is one request for one 4 KiB
/// block, against a lookup file of 48,736 bytes with the legacy index file
/// format and 9,195 bytes with the stable one, whose footer shares that block
/// with the last of the data. Executing the query reads 48,000 bytes of lookup
/// rows in the first case. That gap is the whole point: the same bytes are read
/// either way, but only when a query actually runs.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_type_recovery_planning_reads_only_index_metadata(
    #[case] data_storage_version: LanceFileVersion,
) {
    use lance_io::assert_io_eq;
    use lance_io::utils::tracking_store::IoStats;

    const ROWS: i64 = 2000;

    let test_uri = TempStrDir::default();
    let docs = (0..ROWS)
        .map(|v| format!(r#"{{"v": {v}}}"#))
        .collect::<Vec<_>>();
    let batch = json_id_batch(docs.iter().map(String::as_str).collect());
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // A zone per row keeps the lookup file large enough that reading its rows
    // is distinguishable from reading its metadata.
    let params = ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
        "target_index_type": "btree",
        "target_data_type": "Int64",
        "target_index_parameters": serde_json::to_string(&serde_json::json!({
            "zone_size": 1,
        })).unwrap(),
        "path": "v",
    }));
    dataset
        .create_index(
            &["json"],
            IndexType::Scalar,
            Some("json_v_idx".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    // The baseline: the same index with its type recorded reads nothing at
    // planning time.
    let recorded = Dataset::open(test_uri.as_str()).await.unwrap();
    let io = recorded.table_state.storage.as_ref().io_tracker().clone();
    io.incremental_stats();
    recorded.scalar_index_info().await.unwrap();
    let recorded_planning = io.incremental_stats();
    assert_io_eq!(
        recorded_planning,
        read_iops,
        0,
        "a recorded type must not read any index file, got {:?}",
        recorded_planning.requests
    );

    forget_json_index_target_type(&mut dataset, "json_v_idx").await;

    let index = dataset
        .load_indices_by_name("json_v_idx")
        .await
        .unwrap()
        .pop()
        .unwrap();
    let lookup_path = dataset
        .indice_files_dir(&index)
        .unwrap()
        .join(index.uuid.to_string())
        .join("page_lookup.lance");
    let lookup_size = dataset
        .table_state
        .storage
        .size(&lookup_path)
        .await
        .unwrap();
    assert!(
        lookup_size > 8 * 1024,
        "the fixture needs a lookup file whose rows are distinguishable from its metadata, \
         got {lookup_size} bytes at {lookup_path} for index {}",
        index.uuid
    );

    if data_storage_version == LanceFileVersion::Stable {
        use crate::dataset::scanner::{IndexSplitPolicy, SplitOptions};

        // Sizing cannot open the lookup file to recover the missing JSON type.
        let cold = Dataset::open(test_uri.as_str()).await.unwrap();
        let store = cold.storage(None).await.unwrap();
        let mut scan = cold.scan();
        scan.filter("json_get_int(json, 'v') = 7").unwrap();
        let policy = IndexSplitPolicy::default().with_unindexed_max_rows(1_000);
        store.io_stats_incremental();
        let splits = scan
            .plan_splits_by_index(&SplitOptions::default(), &policy)
            .await
            .unwrap();
        assert_eq!(splits.len(), 2);
        assert_eq!(store.io_stats_incremental().read_iops, 0);
    }

    // A fresh session, so planning starts with no cached index metadata.
    let dataset = Dataset::open(test_uri.as_str()).await.unwrap();
    let io = dataset.table_state.storage.as_ref().io_tracker().clone();
    io.incremental_stats();
    dataset.scalar_index_info().await.unwrap();
    let cold = io.incremental_stats();
    dataset.scalar_index_info().await.unwrap();
    let warm = io.incremental_stats();

    let ids = json_filter_ids(&dataset, "json_get_int(json, 'v') = 7", true).await;
    assert_eq!(ids, vec![7]);
    let execute = io.incremental_stats();

    let lookup_bytes = |stats: &IoStats| -> u64 {
        stats
            .requests
            .iter()
            .filter(|request| request.path.as_ref().ends_with("page_lookup.lance"))
            .map(|request| {
                request
                    .range
                    .as_ref()
                    .map_or(0, |range| range.end - range.start)
            })
            .sum()
    };

    assert_eq!(
        cold.read_iops, 1,
        "cold planning opens the target's lookup file exactly once, got {:?}",
        cold.requests
    );
    assert!(
        cold.read_bytes < lookup_size,
        "cold planning must read part of the lookup file, not all of it: {} of {} bytes",
        cold.read_bytes,
        lookup_size
    );
    assert!(
        cold.requests
            .iter()
            .all(|request| request.path.as_ref().ends_with("page_lookup.lance")),
        "cold planning must not touch the target's page data: {:?}",
        cold.requests
    );
    assert_eq!(
        warm.read_iops, 0,
        "a second planning call on the same dataset reads nothing, got {:?}",
        warm.requests
    );
    assert!(
        lookup_bytes(&execute) > cold.read_bytes,
        "execution has to read the lookup rows planning skipped: {} vs {} bytes",
        lookup_bytes(&execute),
        cold.read_bytes
    );

    // Each segment that needs a type pays one open, so the cold cost is linear
    // in the number of legacy segments rather than in their size.
    let multi_uri = TempStrDir::default();
    let batch = json_id_batch(vec![r#"{"v": 1}"#, r#"{"v": 2}"#]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &multi_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let unspecified = lance_index::pb::JsonTargetDataType::Unspecified as i32;
    let segments = json_index_segment_per_fragment(
        &mut dataset,
        "json_v_idx",
        &[
            JsonSegmentSpec::new("btree", "Int64", "v").with_recorded_target_data_type(unspecified),
            JsonSegmentSpec::new("btree", "Int64", "v").with_recorded_target_data_type(unspecified),
        ],
    )
    .await;
    dataset
        .commit_existing_index_segments("json_v_idx", "json", segments)
        .await
        .unwrap();
    assert_eq!(
        dataset
            .load_indices_by_name("json_v_idx")
            .await
            .unwrap()
            .len(),
        2
    );

    let dataset = Dataset::open(multi_uri.as_str()).await.unwrap();
    let io = dataset.table_state.storage.as_ref().io_tracker().clone();
    io.incremental_stats();
    dataset.scalar_index_info().await.unwrap();
    let multi_cold = io.incremental_stats();
    dataset.scalar_index_info().await.unwrap();
    let multi_warm = io.incremental_stats();
    assert_eq!(
        multi_cold.read_iops, 2,
        "one open per segment without a type, got {:?}",
        multi_cold.requests
    );
    assert!(
        multi_cold
            .requests
            .iter()
            .all(|request| request.path.as_ref().ends_with("page_lookup.lance")),
        "recovering several segments still reads no page data: {:?}",
        multi_cold.requests
    );
    assert_eq!(
        multi_warm.read_iops, 0,
        "the second planning call reads nothing, got {:?}",
        multi_warm.requests
    );
}

/// The newly recoverable zone map costs one index-metadata open per segment
/// without a recorded type, like the B-tree path: a recorded type reads
/// nothing, cold planning reads one block of `zonemap.lance`, and repeated
/// planning on the same session reads nothing. Only executing the query reads
/// the zone rows.
///
/// The numbers are this fixture's: 512 single-row zones, with a zonemap file
/// well over one block. They say nothing about a file that fits in one block or
/// about a remote store.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_zonemap_type_recovery_planning_reads_only_metadata(
    #[case] data_storage_version: LanceFileVersion,
) {
    const ROWS: i64 = 2048;

    let test_uri = TempStrDir::default();
    let docs = (0..ROWS)
        .map(|v| format!(r#"{{"v": {v}}}"#))
        .collect::<Vec<_>>();
    let batch = json_id_batch(docs.iter().map(String::as_str).collect());
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
        "target_index_type": "zonemap",
        "target_data_type": "Int64",
        "target_index_parameters": serde_json::to_string(&serde_json::json!({
            "rows_per_zone": 1,
        })).unwrap(),
        "path": "v",
    }));
    dataset
        .create_index(
            &["json"],
            IndexType::Scalar,
            Some("json_v_idx".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    let recorded = Dataset::open(test_uri.as_str()).await.unwrap();
    let io = recorded.table_state.storage.as_ref().io_tracker().clone();
    io.incremental_stats();
    recorded.scalar_index_info().await.unwrap();
    let recorded_planning = io.incremental_stats();
    assert_eq!(
        recorded_planning.read_iops, 0,
        "a recorded type must not read any index file, got {:?}",
        recorded_planning.requests
    );

    forget_json_index_target_type(&mut dataset, "json_v_idx").await;

    let index = dataset
        .load_indices_by_name("json_v_idx")
        .await
        .unwrap()
        .pop()
        .unwrap();
    let zonemap_path = dataset
        .indice_files_dir(&index)
        .unwrap()
        .join(index.uuid.to_string())
        .join("zonemap.lance");
    let zonemap_size = dataset
        .table_state
        .storage
        .size(&zonemap_path)
        .await
        .unwrap();
    assert!(
        zonemap_size > 8 * 1024,
        "the fixture needs a zonemap file larger than one read block, got \
         {zonemap_size} bytes at {zonemap_path}"
    );

    let dataset = Dataset::open(test_uri.as_str()).await.unwrap();
    let io = dataset.table_state.storage.as_ref().io_tracker().clone();
    io.incremental_stats();
    dataset.scalar_index_info().await.unwrap();
    let cold = io.incremental_stats();
    dataset.scalar_index_info().await.unwrap();
    let warm = io.incremental_stats();
    dataset.scalar_index_info().await.unwrap();
    let repeated = io.incremental_stats();

    let ids = json_filter_ids(&dataset, "json_get_int(json, 'v') = 7", true).await;
    assert_eq!(ids, vec![7]);
    let execute = io.incremental_stats();

    let zonemap_bytes = |stats: &lance_io::utils::tracking_store::IoStats| -> u64 {
        stats
            .requests
            .iter()
            .filter(|request| request.path.as_ref().ends_with("zonemap.lance"))
            .map(|request| {
                request
                    .range
                    .as_ref()
                    .map_or(0, |range| range.end - range.start)
            })
            .sum()
    };

    assert_eq!(
        cold.read_iops, 1,
        "cold planning opens the target's zonemap file exactly once, got {:?}",
        cold.requests
    );
    assert!(
        cold.read_bytes < zonemap_size,
        "cold planning must read part of the zonemap file, not all of it: {} of {} bytes",
        cold.read_bytes,
        zonemap_size
    );
    assert!(
        cold.requests
            .iter()
            .all(|request| request.path.as_ref().ends_with("zonemap.lance")),
        "cold planning must not touch the target's other files: {:?}",
        cold.requests
    );
    assert_eq!(
        warm.read_iops, 0,
        "a second planning call on the same dataset reads nothing, got {:?}",
        warm.requests
    );
    assert_eq!(
        repeated.read_iops, 0,
        "repeated planning on the same dataset reads nothing, got {:?}",
        repeated.requests
    );
    assert!(
        zonemap_bytes(&execute) > cold.read_bytes,
        "execution has to read the zone rows planning skipped: {} vs {} bytes",
        zonemap_bytes(&execute),
        cold.read_bytes
    );
}

/// A value this build does not know was written by a later build, and its
/// meaning must not be read out of the target's files: only `Unspecified`
/// licenses asking the target. The files here can answer, so routing would
/// succeed if the raw value were reinterpreted.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_unknown_target_data_type_is_not_reinterpreted(
    #[case] data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();
    let dataset =
        json_index_with_recorded_type(&test_uri, data_storage_version, "btree", 999).await;

    for (filter, expected_ids) in [
        ("json_get_string(json, 'p') IS NULL", vec![1, 2]),
        ("json_get_int(json, 'p') IS NULL", vec![0, 1, 2]),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        let full = json_filter_ids(&dataset, filter, false).await;
        assert_eq!(full, expected_ids, "full-scan oracle: {filter}");

        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            !plan.contains("json_p_idx"),
            "an unknown target data type must not be routed: {plan}"
        );
    }
}

/// Each JSON target is recovered from what it actually persists: targets with
/// a typed key or bound column report that type from the index file, NGram's
/// domain follows from the wrapper's training path, and a target that records
/// no key type (BloomFilter) leaves the predicate to the scan.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_unrecorded_target_type_boundaries(
    #[case] data_storage_version: LanceFileVersion,
) {
    use lance_index::pb::JsonTargetDataType;

    let test_uri = TempStrDir::default();
    let dataset = json_index_with_recorded_type(
        &test_uri,
        data_storage_version,
        "bitmap",
        JsonTargetDataType::Unspecified as i32,
    )
    .await;
    assert_json_scan_coverage(&dataset, "json_p_idx", Some(4), true).await;
    // A bitmap target stores its keys in the lookup file's `keys` column with
    // the type it was trained on, so the same recovery applies.
    for (filter, expected_ids) in [
        ("json_get_string(json, 'p') IS NULL", vec![1, 2]),
        ("json_get_int(json, 'p') IS NULL", vec![0, 1, 2]),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        assert_eq!(indexed, json_filter_ids(&dataset, filter, false).await);
        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        if filter.contains("json_get_string") {
            assert!(
                plan.contains("json_p_idx"),
                "a recoverable bitmap target type must be routed: {plan}"
            );
        } else {
            assert!(
                !plan.contains("json_p_idx"),
                "a mismatched accessor must not reach a recovered Utf8 bitmap target: {plan}"
            );
        }
    }

    // A zone map's `min` column is typed by the values it was trained on, so
    // the same schema-only recovery applies and the inexact target keeps its
    // recheck (covered with multi-row zones in
    // `test_json_unrecorded_zonemap_target_type_recovers_and_rechecks`).
    let zone_map_uri = TempStrDir::default();
    let dataset = json_index_with_recorded_type(
        &zone_map_uri,
        data_storage_version,
        "zonemap",
        JsonTargetDataType::Unspecified as i32,
    )
    .await;
    assert_json_scan_coverage(&dataset, "json_p_idx", Some(4), true).await;
    for (filter, expected_ids) in [
        ("json_get_string(json, 'p') IS NULL", vec![1, 2]),
        ("json_get_int(json, 'p') IS NULL", vec![0, 1, 2]),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        assert_eq!(indexed, json_filter_ids(&dataset, filter, false).await);
        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        if filter.contains("json_get_string") {
            assert!(
                plan.contains("json_p_idx"),
                "a recoverable zone map target type must be routed: {plan}"
            );
        } else {
            assert!(
                !plan.contains("json_p_idx"),
                "a mismatched accessor must not reach a recovered Utf8 zone map target: {plan}"
            );
        }
    }

    // NGram stores trigrams, not values, but the wrapper's training path fixes
    // the domain to Utf8 (see `test_json_unrecorded_ngram_target_type_recovers`).
    let ngram_uri = TempStrDir::default();
    let dataset = json_index_with_recorded_type(
        &ngram_uri,
        data_storage_version,
        "ngram",
        JsonTargetDataType::Unspecified as i32,
    )
    .await;
    assert_json_scan_coverage(&dataset, "json_p_idx", Some(4), true).await;
    for (filter, expected_ids, uses_index) in [
        ("contains(json_get_string(json, 'p'), 'man')", vec![0], true),
        ("json_get_int(json, 'p') IS NULL", vec![0, 1, 2], false),
    ] {
        let indexed = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(indexed, expected_ids, "indexed scan: {filter}");
        assert_eq!(indexed, json_filter_ids(&dataset, filter, false).await);
        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        if uses_index {
            assert!(
                plan.contains("json_p_idx"),
                "a recoverable ngram target type must be routed: {plan}"
            );
        } else {
            assert!(
                !plan.contains("json_p_idx"),
                "a mismatched accessor must not reach a recovered Utf8 ngram target: {plan}"
            );
        }
    }
}

#[rstest]
#[case::legacy_bloom("bloomfilter", JsonTargetDataType::Unspecified, false, false)]
#[case::nested_legacy_bloom("bloomfilter", JsonTargetDataType::Unspecified, false, true)]
#[case::typed_bloom("bloomfilter", JsonTargetDataType::Utf8, true, false)]
#[case::typed_minhash("minhashlsh", JsonTargetDataType::Utf8, false, false)]
#[case::legacy_btree("btree", JsonTargetDataType::Unspecified, true, false)]
#[tokio::test]
async fn test_json_backing_query_eligibility(
    #[case] target: &str,
    #[case] target_type: JsonTargetDataType,
    #[case] routes: bool,
    #[case] nested: bool,
) {
    let uri = TempStrDir::default();
    let mut dataset = json_index_with_recorded_docs(
        &uri,
        LanceFileVersion::Stable,
        target,
        target_type as i32,
        &[r#"{"p":"many"}"#, r#"{"p":null}"#, r#"{}"#, r#"{"p":"7"}"#],
        2,
    )
    .await;
    if nested {
        let mut segment = dataset
            .load_indices_by_name("json_p_idx")
            .await
            .unwrap()
            .remove(0);
        let outer = JsonIndexDetails {
            path: "p".into(),
            target_details: segment.index_details.as_deref().cloned(),
            target_index_version: Some(segment.index_version as u32),
            target_data_type: JsonTargetDataType::Utf8 as i32,
        };
        segment.index_details = Some(Arc::new(prost_types::Any::from_msg(&outer).unwrap()));
        persist_fixture(&mut dataset, vec![segment]).await;
    }
    assert_json_scan_coverage(&dataset, "json_p_idx", routes.then_some(4), routes).await;
    let dataset = DatasetBuilder::from_uri(uri.as_str()).load().await.unwrap();
    let filter = "json_get_string(json, 'p') = '7'";
    let plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert_eq!(plan.contains("ScalarIndexQuery"), routes, "{plan}");
    assert_eq!(json_filter_ids(&dataset, filter, true).await, vec![3]);
    assert_eq!(json_filter_ids(&dataset, filter, false).await, vec![3]);
}

#[rstest]
#[case::integer(JsonTargetDataType::Int64 as i32, "int64", true)]
#[case::binary(JsonTargetDataType::LargeBinary as i32, "large_binary", false)]
#[case::future(99, "unknown(99)", false)]
#[tokio::test]
async fn test_index_scan_statistics_json_query_coverage(
    #[case] recorded_type: i32,
    #[case] type_name: &str,
    #[case] is_routable: bool,
) {
    let test_uri = TempStrDir::default();
    let batch = json_id_batch(vec![r#"{"p": 7}"#, r#"{"p": 9}"#]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let name = "json_scan_stats_idx";
    let segments = json_index_segment_per_fragment(
        &mut dataset,
        name,
        &[
            JsonSegmentSpec::new("btree", "Int64", "p"),
            JsonSegmentSpec::new("btree", "Int64", "p")
                .with_recorded_target_data_type(recorded_type),
        ],
    )
    .await;
    let valid_uuid = segments[0].uuid;
    let specialized_uuid = segments[1].uuid;
    dataset
        .commit_existing_index_segments(name, "json", segments)
        .await
        .unwrap();

    for detailed in [false, true] {
        let stats = dataset
            .index_scan_statistics(
                name,
                IndexScanStatisticsOptions::default().with_segment_stats(detailed),
            )
            .await
            .unwrap();
        assert_eq!(stats.live_rows, Some(2));
        assert_eq!(stats.coverage.is_some(), is_routable);
        if let Some(coverage) = stats.coverage {
            assert_eq!(coverage.covered_fragment_count, 2);
            assert_eq!(coverage.uncovered_fragment_live_rows, Some(0));
        }
        let valid = stats
            .segments
            .iter()
            .find(|segment| segment.uuid == valid_uuid)
            .unwrap();
        assert_eq!(valid.covered_fragment_live_rows, Some(1));
        let specialized = stats
            .segments
            .iter()
            .find(|segment| segment.uuid == specialized_uuid)
            .unwrap();
        assert_eq!(specialized.covered_fragment_ids.is_some(), is_routable);
        assert!(specialized.size_bytes.is_some());
        let details = specialized.details.as_ref().unwrap();
        assert_eq!(details["target_data_type"], type_name);
        assert_eq!(details["target_index_type"], "BTree");
    }
    let filter = "json_get_int(json, 'p') = 7";
    let plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert_eq!(plan.contains(name), is_routable, "{plan}");
    assert_eq!(json_filter_ids(&dataset, filter, true).await, vec![0]);
    assert_eq!(json_filter_ids(&dataset, filter, false).await, vec![0]);
}

#[rstest]
#[case::implicit_version(None)]
#[case::case_change(Some("/LANCE.TABLE.btreeindexdetails"))]
#[case::historical_package(Some("/lance.index.pb.BTreeIndexDetails"))]
#[case::authority(Some("https://types.example/lance.table.BTreeIndexDetails"))]
#[tokio::test]
async fn test_json_multi_segment_agrees_on_effective_domain(#[case] alias: Option<&str>) {
    let test_uri = TempStrDir::default();
    let batch = json_id_batch(vec![r#"{"p": 7}"#, r#"{"p": 9}"#]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let name = "json_same_domain";
    let mut segments = json_index_segment_per_fragment(
        &mut dataset,
        name,
        &[
            JsonSegmentSpec::new("btree", "Int64", "p"),
            JsonSegmentSpec::new("btree", "Int64", "p"),
        ],
    )
    .await;
    for (position, segment) in segments.iter_mut().enumerate() {
        let mut details =
            JsonIndexDetails::decode(segment.index_details.as_ref().unwrap().value.as_slice())
                .unwrap();
        assert_eq!(details.target_index_version, Some(0));
        if position == 1 {
            if let Some(alias) = alias {
                details.target_details.as_mut().unwrap().type_url = alias.into();
            } else {
                details.target_index_version = None;
            }
            segment.index_details = Some(Arc::new(prost_types::Any::from_msg(&details).unwrap()));
        }
    }
    dataset
        .commit_existing_index_segments(name, "json", segments)
        .await
        .unwrap();
    assert_json_scan_coverage(&dataset, name, Some(1), true).await;
    let dataset = DatasetBuilder::from_uri(test_uri.as_str())
        .load()
        .await
        .unwrap();
    let filter = "json_get_int(json, 'p') >= 7";
    let plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(
        plan.contains("ScalarIndexQuery") && plan.contains(name),
        "{plan}"
    );
    assert_eq!(json_filter_ids(&dataset, filter, true).await, vec![0, 1]);
    assert_eq!(json_filter_ids(&dataset, filter, false).await, vec![0, 1]);
}

#[rstest]
#[case::authority("type.googleapis.com/lance.index.pb.JsonIndexDetails", true)]
#[case::case_change("/LANCE.INDEX.PB.JSONINDEXDETAILS", true)]
#[case::foreign("/example.JsonIndexDetails", false)]
#[tokio::test]
async fn test_json_multi_segment_outer_identity(
    #[case] alias: &str,
    #[case] compatible: bool,
    #[values("staged", "retained", "transaction")] publication: &str,
) {
    let uri = TempStrDir::default();
    let batch = json_id_batch(vec![r#"{"p":0}"#, r#"{"p":1}"#, r#"{"p":2}"#, r#"{"p":3}"#]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let name = "json_outer";
    let mut segments = json_index_segment_per_fragment(
        &mut dataset,
        name,
        &[
            JsonSegmentSpec::new("btree", "Int64", "p"),
            JsonSegmentSpec::new("btree", "Int64", "p"),
        ],
    )
    .await;
    Arc::make_mut(segments[1].index_details.as_mut().unwrap()).type_url = alias.into();
    let first_uuid = segments[0].uuid;
    let second_uuid = segments[1].uuid;

    let committed = match publication {
        "transaction" => {
            let transaction = Transaction::new(
                dataset.manifest().version,
                Operation::CreateIndex {
                    new_indices: segments,
                    removed_indices: vec![],
                },
                None,
            );
            dataset
                .apply_commit(transaction, &Default::default(), &Default::default())
                .await
        }
        "retained" => {
            let second = segments.pop().unwrap();
            dataset
                .commit_existing_index_segments(name, "json", segments)
                .await
                .unwrap();
            dataset
                .commit_existing_index_segments(name, "json", vec![second])
                .await
        }
        _ => {
            dataset
                .commit_existing_index_segments(name, "json", segments)
                .await
        }
    };
    if !compatible && publication != "transaction" {
        let error = committed.unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("incompatible index detail types")
                || message.contains("cannot change index"),
            "{message}"
        );
        return;
    }
    committed.unwrap();
    let dataset = DatasetBuilder::from_uri(uri.as_str()).load().await.unwrap();

    if compatible {
        assert_json_scan_coverage(&dataset, name, Some(2), true).await;
        let fragments = dataset.fragment_bitmap();
        let scope =
            crate::index::scalar_logical::scalar_index_fragment_bitmap(&dataset, "json", name)
                .await
                .unwrap();
        assert_eq!(scope.as_ref(), Some(fragments.as_ref()));
        let filter = "json_get_int(json, 'p') >= 0";
        assert_eq!(
            dataset
                .count_indexed_rows(name, filter, Some(&[first_uuid, second_uuid]), None)
                .await
                .unwrap(),
            4
        );
    } else {
        for detail in [false, true] {
            let stats = dataset
                .index_scan_statistics(
                    name,
                    IndexScanStatisticsOptions::default().with_segment_stats(detail),
                )
                .await
                .unwrap();
            assert!(stats.coverage.is_none());
            assert!(
                stats
                    .segments
                    .iter()
                    .find(|segment| segment.uuid == second_uuid)
                    .unwrap()
                    .covered_fragment_ids
                    .is_none()
            );
        }
    }
    let filter = "json_get_int(json, 'p') >= 2";
    let plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    if compatible {
        assert!(
            plan.contains("ScalarIndexQuery") && plan.contains(name),
            "{plan}"
        );
    }
    assert_eq!(json_filter_ids(&dataset, filter, true).await, vec![2, 3]);
    assert_eq!(json_filter_ids(&dataset, filter, false).await, vec![2, 3]);
}

#[rstest]
#[case::bare("p", "json_get_int(json, 'p') = 2", true)]
#[case::rooted("$.p", "json_get_int(json, 'p') = 2", false)]
#[case::nested("n.v", "json_get_int(json_get(json, 'n'), 'v') = 2", false)]
#[case::numeric("0", "json_get_int(json, '0') = 2", false)]
#[tokio::test]
async fn test_json_scan_statistics_requires_routable_path(
    #[case] path: &str,
    #[case] filter: &str,
    #[case] typed_accessor_routable: bool,
) {
    let uri = TempStrDir::default();
    let batch = json_id_batch(vec![
        r#"{"p":0,"n":{"v":0},"0":0}"#,
        r#"{"p":1,"n":{"v":1},"0":1}"#,
        r#"{"p":2,"n":{"v":2},"0":2}"#,
        r#"{"p":3,"n":{"v":3},"0":3}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let name = "json_path";
    let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
        "target_index_type": "btree", "target_data_type": "Int64", "path": path,
    }));
    dataset
        .create_index(
            &["json"],
            IndexType::Scalar,
            Some(name.into()),
            &params,
            false,
        )
        .await
        .unwrap();
    let dataset = DatasetBuilder::from_uri(uri.as_str()).load().await.unwrap();
    assert_json_scan_coverage(&dataset, name, Some(4), true).await;
    let extract = format!("json_extract(json, '{path}') = '2'");
    let plan = dataset
        .scan()
        .filter(&extract)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(
        plan.contains("ScalarIndexQuery") && plan.contains(name),
        "{plan}"
    );
    assert_eq!(json_filter_ids(&dataset, &extract, true).await, vec![2]);
    for detail in [false, true] {
        let stats = dataset
            .index_scan_statistics(
                name,
                IndexScanStatisticsOptions::default().with_segment_stats(detail),
            )
            .await
            .unwrap();
        let details = stats.details.unwrap();
        assert_eq!(details["path"], path);
        assert_eq!(details["target_index_type"], "BTree");
        assert_eq!(stats.segments[0].index_version, 1);
        assert!(stats.segments[0].size_bytes.is_some_and(|bytes| bytes > 0));
    }
    let plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert_eq!(
        plan.contains("ScalarIndexQuery"),
        typed_accessor_routable,
        "{plan}"
    );
    assert_eq!(json_filter_ids(&dataset, filter, true).await, vec![2]);
    assert_eq!(json_filter_ids(&dataset, filter, false).await, vec![2]);
}

#[rstest]
#[case::json_btree(Some("btree"), None, true, false)]
#[case::json_bitmap(Some("bitmap"), None, true, false)]
#[case::json_mixed_case(Some("btree"), Some("/LANCE.INDEX.PB.jsonindexdetails"), true, false)]
#[case::json_partial_coverage(Some("bitmap"), None, true, true)]
#[case::json_zonemap(Some("zonemap"), None, true, false)]
#[case::json_non_srid(Some("bitmap"), None, false, false)]
#[case::btree_canonical(None, None, true, false)]
#[case::btree_mixed_case(None, Some("/LANCE.TABLE.btreeindexdetails"), true, false)]
#[tokio::test]
async fn test_json_and_btree_coverage_after_eager_compaction(
    #[case] target: Option<&str>,
    #[case] alias: Option<&str>,
    #[case] stable_row_ids: bool,
    #[case] append_unindexed: bool,
) {
    let uri = TempStrDir::default();
    let batch = json_id_batch(vec![
        r#"{"p":2}"#,
        r#"{"p":2}"#,
        r#"{"p":2}"#,
        r#"{"p":3}"#,
        r#"{"p":2}"#,
        r#"{}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.slice(0, 4))], schema.clone()),
        &uri,
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let name = "rewritten_idx";
    let (column, filter, params) = if let Some(target) = target {
        (
            "json",
            "json_get_int(json, 'p') = 2",
            ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
                "target_index_type": target,
                "target_data_type": "Int64",
                "path": "p",
            })),
        )
    } else {
        ("id", "id = 2", ScalarIndexParams::default())
    };
    let mut segment = dataset
        .create_index_builder(&[column], IndexType::Scalar, &params)
        .name(name.into())
        .execute_uncommitted()
        .await
        .unwrap();
    let can_remap = target != Some("zonemap");
    if let Some(target) = target {
        let details = segment.index_details.as_ref().unwrap();
        let backing_type = match target {
            "btree" => IndexDetailsType::BTree,
            "bitmap" => IndexDetailsType::Bitmap,
            "zonemap" => IndexDetailsType::ZoneMap,
            _ => unreachable!(),
        };
        assert_eq!(IndexDetailsType::backing_type(details), Some(backing_type));
        if can_remap {
            let version = u32::from(stable_row_ids);
            let details = JsonIndexDetails::decode(details.value.as_slice()).unwrap();
            assert_eq!(segment.index_version, version as i32);
            assert_eq!(details.target_index_version, Some(version));
        } else {
            assert!(segment.results_are_row_addrs());
        }
    } else {
        assert_eq!(segment.index_version, 1);
    }
    if let Some(alias) = alias {
        Arc::make_mut(segment.index_details.as_mut().unwrap()).type_url = alias.into();
    }
    let original_uuid = segment.uuid;
    dataset
        .commit_existing_index_segments(name, column, vec![segment])
        .await
        .unwrap();
    if append_unindexed {
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch.slice(4, 2))], schema),
                None,
            )
            .await
            .unwrap();
    }
    let mut dataset = DatasetBuilder::from_uri(uri.as_str()).load().await.unwrap();
    let original_plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(original_plan.contains(name), "{original_plan}");
    // Deletion changes the offset of a surviving matching row within the
    // first fragment, in addition to both source fragment IDs changing.
    dataset.delete("id = 0").await.unwrap();
    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 10,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(metrics.fragments_removed, 2);
    assert_eq!(metrics.fragments_added, 1);

    let dataset = DatasetBuilder::from_uri(uri.as_str()).load().await.unwrap();
    let fragments = dataset.fragment_bitmap();
    assert_eq!(fragments.len(), 1 + u64::from(append_unindexed));
    assert!(!fragments.contains(0) && !fragments.contains(1));

    let expected_ids = match (target, append_unindexed) {
        (None, _) => vec![2],
        (Some(_), false) => vec![1, 2],
        (Some(_), true) => vec![1, 2, 4],
    };
    assert_eq!(json_filter_ids(&dataset, filter, true).await, expected_ids);
    assert_eq!(json_filter_ids(&dataset, filter, false).await, expected_ids);
    let plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    let uses_index = plan.contains("ScalarIndexQuery") && plan.contains(name);
    let mut expected_coverage = fragments.as_ref().clone();
    if !can_remap {
        expected_coverage.clear();
    } else if append_unindexed {
        assert!(expected_coverage.remove(2));
    }
    for detailed in [false, true] {
        let stats = dataset
            .index_scan_statistics(
                name,
                IndexScanStatisticsOptions::default().with_segment_stats(detailed),
            )
            .await
            .unwrap();
        let segment = &stats.segments[0];
        let coverage = stats.coverage.unwrap();
        assert_eq!(
            (segment.covered_fragment_ids.as_ref(), uses_index),
            (Some(&expected_coverage), can_remap),
            "indexed and flat queries both returned {expected_ids:?}; plan: {plan}"
        );
        assert_eq!(segment.uuid != original_uuid, can_remap);
        let covered_rows = if can_remap { 3 } else { 0 };
        assert_eq!(coverage.covered_fragment_live_rows, Some(covered_rows));
        assert_eq!(
            coverage.uncovered_fragment_live_rows,
            Some(3 + 2 * u64::from(append_unindexed) - covered_rows)
        );
    }
}

#[rstest]
#[case::recorded_btree("btree", JsonTargetDataType::Int64 as i32)]
#[case::recovered_btree("btree", JsonTargetDataType::Unspecified as i32)]
#[case::recorded_foreign("foreign", JsonTargetDataType::Int64 as i32)]
#[case::unspecified_foreign("foreign", JsonTargetDataType::Unspecified as i32)]
#[case::recorded_future("future", JsonTargetDataType::Int64 as i32)]
#[case::unspecified_future("future", JsonTargetDataType::Unspecified as i32)]
#[case::recorded_inverted("inverted", JsonTargetDataType::Int64 as i32)]
#[case::unspecified_inverted("inverted", JsonTargetDataType::Unspecified as i32)]
#[tokio::test]
async fn test_index_scan_statistics_json_resolved_target(
    #[case] target: &str,
    #[case] recorded_type: i32,
) {
    let test_uri = TempStrDir::default();
    let batch = json_id_batch(vec![r#"{"p": 7}"#, r#"{"p": 9}"#]);
    let mut fields = batch.schema().fields().iter().cloned().collect::<Vec<_>>();
    fields.push(Arc::new(ArrowField::new("text", DataType::Utf8, false)));
    let mut columns = batch.columns().to_vec();
    columns.push(Arc::new(StringArray::from(vec!["seven", "nine"])));
    let schema = Arc::new(ArrowSchema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        None,
    )
    .await
    .unwrap();
    let name = "json_resolved_target";
    let (mut segment, mut wrapper) = if target == "inverted" {
        let segment = dataset
            .create_index_builder(
                &["text"],
                IndexType::Inverted,
                &InvertedIndexParams::default(),
            )
            .name(name.into())
            .execute_uncommitted()
            .await
            .unwrap();
        let wrapper = JsonIndexDetails {
            path: "p".into(),
            target_details: segment.index_details.as_deref().cloned(),
            target_index_version: Some(segment.index_version as u32),
            ..Default::default()
        };
        (
            IndexMetadata {
                fields: vec![dataset.schema().field_id("json").unwrap()],
                index_version: 0,
                ..segment
            },
            wrapper,
        )
    } else {
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": "btree", "target_data_type": "Int64", "path": "p",
        }));
        let segment = dataset
            .create_index_builder(&["json"], IndexType::Scalar, &params)
            .name(name.into())
            .execute_uncommitted()
            .await
            .unwrap();
        let wrapper =
            JsonIndexDetails::decode(segment.index_details.as_ref().unwrap().value.as_slice())
                .unwrap();
        (segment, wrapper)
    };
    wrapper.target_data_type = recorded_type;
    if target == "foreign" {
        wrapper.target_details.as_mut().unwrap().type_url = "/example.BTreeIndexDetails".into();
    } else if target == "future" {
        wrapper.target_index_version = Some(99);
    }
    segment.index_details = Some(Arc::new(prost_types::Any::from_msg(&wrapper).unwrap()));
    let uuid = segment.uuid;
    let footprint = segment.total_size_bytes();
    persist_fixture(&mut dataset, vec![segment]).await;
    let dataset = DatasetBuilder::from_uri(&test_uri)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    let is_routable = target == "btree";
    for detail in [false, true] {
        let stats = dataset
            .index_scan_statistics(
                name,
                IndexScanStatisticsOptions::default().with_segment_stats(detail),
            )
            .await
            .unwrap();
        assert_eq!(stats.index_type.as_deref(), Some("Json"));
        let has_coverage =
            is_routable && (detail || recorded_type != JsonTargetDataType::Unspecified as i32);
        assert_eq!(stats.coverage.is_some(), has_coverage);
        let segment = &stats.segments[0];
        assert_eq!(segment.uuid, uuid);
        assert_eq!(segment.size_bytes, footprint);
        assert_eq!(
            segment.covered_fragment_live_rows,
            has_coverage.then_some(2)
        );
        match target {
            "btree" => assert_eq!(stats.details.unwrap()["target_index_type"], "BTree"),
            "inverted" => assert_eq!(stats.details.unwrap()["target_index_type"], "Inverted"),
            _ => assert!(stats.details.is_none()),
        }
    }

    let filter = "json_get_int(json, 'p') = 7";
    let plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert_eq!(plan.contains(name), is_routable, "{plan}");
    assert_eq!(json_filter_ids(&dataset, filter, true).await, vec![0]);
    assert_eq!(json_filter_ids(&dataset, filter, false).await, vec![0]);
    if target == "foreign" || target == "future" {
        let error = dataset
            .open_scalar_index("json", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("JSON index path 'p'"), "{message}");
        let expected = if target == "foreign" {
            "/example.BTreeIndexDetails"
        } else {
            "99"
        };
        assert!(message.contains(expected), "{message}");
    }
}

#[rstest]
#[case::int64([r#"{"val": 1}"#, r#"{"val": 2}"#], DataType::Int64, "json_get_int")]
#[case::float64([r#"{"val": 1.5}"#, r#"{"val": 2.5}"#], DataType::Float64, "json_get_float")]
#[case::boolean([r#"{"val": true}"#, r#"{"val": false}"#], DataType::Boolean, "json_get_bool")]
#[tokio::test]
async fn test_load_scalar_segment_params_json_rebuild_preserves_type(
    #[case] docs: [&str; 2],
    #[case] target_type: DataType,
    #[case] accessor: &str,
) {
    let test_uri = TempStrDir::default();
    let batch = json_batch(vec![
        docs[0],
        docs[1],
        r#"{"val": null}"#,
        r#"{"other": 3}"#,
        r#"{"val": null}"#,
        r#"{}"#,
    ]);
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 3);

    let target_params = BTreeParameters {
        zone_size: Some(2),
        ..Default::default()
    };
    let params: ScalarIndexParams = JsonIndexParameters::new(
        "val",
        ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree)
            .with_params(&target_params),
    )
    .into();
    dataset
        .create_index(
            &["json"],
            IndexType::Scalar,
            Some("json_idx".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();
    drop(dataset);

    let mut dataset = Dataset::open(test_uri.as_str()).await.unwrap();
    let segments = dataset.load_indices_by_name("json_idx").await.unwrap();
    let recovered = load_scalar_segment_params(&dataset, &segments[0])
        .await
        .unwrap();
    assert_eq!(recovered.index_type, "json");
    let recovered_json: serde_json::Value =
        serde_json::from_str(recovered.params.as_deref().unwrap()).unwrap();
    assert_eq!(recovered_json["path"], "val");
    assert_eq!(recovered_json["target_index_type"], "btree");
    assert_eq!(
        recovered_json["target_data_type"],
        format!("{target_type:?}")
    );
    let recovered_target: BTreeParameters =
        serde_json::from_str(recovered_json["target_index_parameters"].as_str().unwrap()).unwrap();
    assert_eq!(recovered_target.zone_size, Some(2));

    // These fragments have no non-null path values from which to recover the learned type.
    dataset
        .create_index_builder(&["json"], IndexType::Scalar, &recovered)
        .name("json_idx".to_string())
        .replace(true)
        .fragments(vec![1, 2])
        .await
        .unwrap();
    drop(dataset);

    let dataset = Dataset::open(test_uri.as_str()).await.unwrap();
    let segments = dataset.load_indices_by_name("json_idx").await.unwrap();
    assert_eq!(segments.len(), 1);
    assert_eq!(
        segments[0].fragment_bitmap.as_ref().unwrap(),
        &roaring::RoaringBitmap::from_iter([1, 2])
    );
    assert_eq!(
        load_scalar_segment_params(&dataset, &segments[0])
            .await
            .unwrap(),
        recovered
    );
    let opened = dataset
        .open_scalar_index("json", &segments[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(opened.training_data_type(), Some(target_type));

    let predicate = format!("{accessor}(json, 'val') IS NULL");
    let result = dataset
        .scan()
        .filter(&predicate)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut baseline = dataset.scan();
    baseline.use_scalar_index(false);
    let baseline = baseline
        .filter(&predicate)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 4);
    assert_eq!(result, baseline);
}

mod zone_coverage_verification {
    use super::*;
    use crate::dataset::UpdateBuilder;
    use crate::dataset::scanner::{ExprFilter, SplitOptions};
    use crate::index::frag_reuse_with_stable_row_ids::tests::plant;
    use crate::index::loading::load_all_indices;
    use crate::index::optimize::{ZoneMapMaintenance, plan_optimize_indices};
    use crate::utils::test::as_legacy_row_id_segment;
    use arrow_array::{ArrayRef, Int64Array};
    use datafusion::scalar::ScalarValue;
    use lance_core::Error;
    use lance_core::utils::deletion::DeletionVector;
    use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
    use lance_index::scalar::BuiltinIndexType;
    use lance_index::scalar::bloomfilter::BLOOMFILTER_FILENAME;
    use lance_index::scalar::zonemap::ZONEMAP_INDEX_FILENAME;
    use lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
    use lance_table::io::deletion::write_deletion_file;
    use roaring::RoaringBitmap;

    #[derive(Clone, Copy, Debug)]
    enum DamageKind {
        Update,
        Compact,
    }

    #[derive(Clone, Copy, Debug)]
    enum RepairMode {
        Default,
        Append,
        AppendNew,
        Split,
    }

    #[derive(Clone, Copy, Debug)]
    enum HealthyMode {
        AppendOptimize,
        DeferredCompaction,
        LiftedTaggedCompaction,
        AllDeletedFragment,
    }

    fn zone_batch_iter(
        ids: std::ops::Range<i64>,
    ) -> RecordBatchIterator<
        std::vec::IntoIter<std::result::Result<RecordBatch, arrow_schema::ArrowError>>,
    > {
        let vals: Vec<i64> = ids.collect();
        let vecs: Vec<f32> = vals.iter().flat_map(|&id| [id as f32, 1.0]).collect();
        let vectors =
            <arrow_array::FixedSizeListArray as FixedSizeListArrayExt>::try_new_from_values(
                Float32Array::from(vecs),
                2,
            )
            .unwrap();
        let item = Arc::new(ArrowField::new("item", DataType::Float32, true));
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("val", DataType::Int64, false),
            ArrowField::new("vec", DataType::FixedSizeList(item, 2), false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vals.clone())),
                Arc::new(Int64Array::from(vals)),
                Arc::new(vectors),
            ],
        )
        .unwrap();
        RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema)
    }

    async fn write_zone_table(uri: &str, ids: std::ops::Range<i64>) -> Dataset {
        let params = WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: true,
            ..Default::default()
        };
        Dataset::write(zone_batch_iter(ids), uri, Some(params))
            .await
            .unwrap()
    }

    async fn create_zone_index(ds: &mut Dataset, kind: IndexType, name: &str) {
        let params = match kind {
            IndexType::ZoneMap => ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
                .with_params(&serde_json::json!({"rows_per_zone": 4, "use_seeds": false})),
            IndexType::BloomFilter => ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter)
                .with_params(&serde_json::json!({"number_of_items": 16, "probability": 0.0001})),
            other => panic!("unexpected zone index type {other:?}"),
        };
        ds.create_index(&["val"], kind, Some(name.into()), &params, false)
            .await
            .unwrap();
    }

    async fn compact_zone_table(ds: &mut Dataset, defer_index_remap: bool) {
        ds.delete("id = 0").await.unwrap();
        let opts = CompactionOptions {
            target_rows_per_fragment: 8,
            defer_index_remap,
            ..Default::default()
        };
        compact_files(ds, opts, None).await.unwrap();
    }

    async fn scan_ids(ds: &Dataset, filter: &str, vector: bool) -> Vec<i64> {
        let query = Float32Array::from(vec![0.0, 1.0]);
        let mut scan = ds.scan();
        scan.project(&["id"]).unwrap().filter(filter).unwrap();
        if vector {
            scan.nearest("vec", &query, 10).unwrap().prefilter(true);
        }
        let batch = scan.try_into_batch().await.unwrap();
        let col = batch["id"].as_any().downcast_ref::<Int64Array>().unwrap();
        let mut ids = col.values().to_vec();
        ids.sort_unstable();
        ids
    }

    async fn assert_plan_uses_index(ds: &Dataset, filter: &str, name: &str, expected: bool) {
        let mut scan = ds.scan();
        scan.filter(filter).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        let uses = plan.contains("ScalarIndexQuery") && plan.contains(name);
        assert_eq!(uses, expected, "{plan}");
    }

    async fn unindexed_bitmap(ds: &Dataset, name: &str) -> RoaringBitmap {
        ds.unindexed_fragments(name)
            .await
            .unwrap()
            .into_iter()
            .map(|f| f.id as u32)
            .collect()
    }

    async fn assert_noop_optimize(ds: &mut Dataset, split: bool) {
        let ver = ds.manifest.version;
        ds.optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        if split {
            let opts = OptimizeOptions::default().max_rows_per_task(Some(4));
            ds.optimize_indices(&opts).await.unwrap();
        }
        assert_eq!(ds.manifest.version, ver);
    }

    async fn replace_named_indices(ds: &mut Dataset, name: &str, reps: Vec<IndexMetadata>) {
        let mut all: Vec<_> = load_all_indices(ds)
            .await
            .unwrap()
            .iter()
            .filter(|i| i.name != name)
            .cloned()
            .collect();
        all.extend(reps);
        persist_fixture(ds, all).await;
    }

    async fn downgrade_zone_to_v0(ds: &mut Dataset, name: &str) {
        let mut seg = ds.load_indices_by_name(name).await.unwrap().remove(0);
        seg.index_version = 0;
        replace_named_indices(ds, name, vec![seg]).await;
    }

    async fn open_cold(uri: &str) -> Dataset {
        DatasetBuilder::from_uri(uri)
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap()
    }

    async fn update_val_rows(ds: Dataset, predicate: &str, val: &str) -> Dataset {
        let b = UpdateBuilder::new(Arc::new(ds))
            .update_where(predicate)
            .unwrap();
        let job = b.set("val", val).unwrap().build().unwrap();
        job.execute().await.unwrap().new_dataset.as_ref().clone()
    }

    struct DamagedZoneFixture {
        uri: TempStrDir,
        name: &'static str,
        covered: RoaringBitmap,
        uncovered: RoaringBitmap,
        filters: [(&'static str, Vec<i64>); 2],
        vector_filter: (&'static str, Vec<i64>),
        prune_filter: &'static str,
    }

    /// Build a table with a damaged v0 ZoneMap or BloomFilter claim matching
    /// what Lance before 11.0.0 wrote on update or eager compaction.
    async fn damaged_zone_fixture(kind: IndexType, damage: DamageKind) -> DamagedZoneFixture {
        let uri = TempStrDir::default();
        let mut ds = write_zone_table(uri.as_str(), 0..16).await;
        let initial: RoaringBitmap = [0, 1, 2, 3].into_iter().collect();
        assert_eq!(ds.fragment_bitmap().as_ref(), &initial);

        let name = "val_idx";
        create_zone_index(&mut ds, kind, name).await;
        let vp = VectorIndexParams::ivf_flat(1, MetricType::L2);
        ds.create_index(
            &["vec"],
            IndexType::IvfFlat,
            Some("vec_idx".into()),
            &vp,
            false,
        )
        .await
        .unwrap();

        let original = ds.load_indices_by_name(name).await.unwrap().remove(0);
        match damage {
            DamageKind::Update => ds = update_val_rows(ds, "id IN (0, 4)", "100").await,
            DamageKind::Compact => compact_zone_table(&mut ds, false).await,
        }
        let live = ds.fragment_bitmap().as_ref().clone();
        let damaged = IndexMetadata {
            index_version: 0,
            fragment_bitmap: Some(live.clone()),
            ..original
        };
        replace_named_indices(&mut ds, name, vec![damaged]).await;

        let (filters, vector_filter, prune_filter, covered, uncovered) = match damage {
            DamageKind::Update => {
                let moved = ds.fragments().last().unwrap().id as u32;
                assert!(!initial.contains(moved));
                (
                    [
                        ("val = 100", vec![0, 4]),
                        ("val = 100 OR val = 10", vec![0, 4, 10]),
                    ],
                    ("val = 100 OR val = 10", vec![0, 4, 10]),
                    "val = 100",
                    initial,
                    RoaringBitmap::from_iter([moved]),
                )
            }
            DamageKind::Compact => {
                assert!(live.is_disjoint(&initial));
                (
                    [("val = 10", vec![10]), ("val = 1 OR val = 15", vec![1, 15])],
                    ("val = 10", vec![10]),
                    "val = 10",
                    RoaringBitmap::new(),
                    live,
                )
            }
        };
        DamagedZoneFixture {
            uri,
            name,
            covered,
            uncovered,
            filters,
            vector_filter,
            prune_filter,
        }
    }

    /// Damaged v0 ZoneMap and BloomFilter claims return every matching row across
    /// filter scans, prefiltered vector search, column range, fragment pruning,
    /// split planning, and scan statistics.
    #[rstest]
    #[tokio::test]
    async fn test_zone_stale_coverage_reads(
        #[values(IndexType::ZoneMap, IndexType::BloomFilter)] kind: IndexType,
        #[values(DamageKind::Update, DamageKind::Compact)] damage: DamageKind,
    ) {
        let fx = damaged_zone_fixture(kind, damage).await;
        let ds = open_cold(fx.uri.as_str()).await;

        for (filter, expected) in &fx.filters {
            assert_eq!(scan_ids(&ds, filter, false).await, *expected);
        }
        assert_eq!(
            scan_ids(&ds, fx.vector_filter.0, true).await,
            fx.vector_filter.1
        );
        if kind == IndexType::ZoneMap {
            assert_eq!(
                ds.statistics().column_value_range("val").await.unwrap(),
                None
            );
        }

        let cands = ds
            .candidate_fragment_ids(ExprFilter::Sql(fx.prune_filter.into()))
            .await
            .unwrap();
        let mut split_scan = ds.scan();
        split_scan.filter(fx.prune_filter).unwrap();
        let split_frags: RoaringBitmap = split_scan
            .plan_splits(&SplitOptions::default())
            .await
            .unwrap()
            .into_iter()
            .flatten()
            .map(|s| s.fragment_id)
            .collect();
        for frags in [&cands, &split_frags] {
            assert!(fx.uncovered.is_subset(frags));
            if kind == IndexType::ZoneMap || matches!(damage, DamageKind::Compact) {
                assert_eq!(*frags, fx.uncovered);
            }
        }

        let def_opts = IndexScanStatisticsOptions::default();
        let def_stats = ds.index_scan_statistics(fx.name, def_opts).await.unwrap();
        assert!(def_stats.coverage.is_none());
        assert_eq!(def_stats.segments[0].covered_fragment_ids, None);

        let det_opts = IndexScanStatisticsOptions::default().with_segment_stats(true);
        let detail = ds.index_scan_statistics(fx.name, det_opts).await.unwrap();
        assert_eq!(
            detail.segments[0].covered_fragment_ids.as_ref(),
            Some(&fx.covered)
        );
        assert_eq!(
            detail.coverage.unwrap().uncovered_fragment_ids,
            fx.uncovered
        );
        assert_eq!(unindexed_bitmap(&ds, fx.name).await, fx.uncovered);
    }

    /// Healthy ZoneMap (v0 and v1) and BloomFilter indices stay in use across
    /// append+optimize, deferred compaction, lifted tagged v1 FRI, and
    /// all-deleted fragments, asserting the real `index_version` at check time.
    #[rstest]
    #[case::zm_v0_append(IndexType::ZoneMap, true, HealthyMode::AppendOptimize)]
    #[case::zm_v0_deferred(IndexType::ZoneMap, true, HealthyMode::DeferredCompaction)]
    #[case::zm_v0_lifted(IndexType::ZoneMap, true, HealthyMode::LiftedTaggedCompaction)]
    #[case::zm_v0_deleted(IndexType::ZoneMap, true, HealthyMode::AllDeletedFragment)]
    #[case::bf_append(IndexType::BloomFilter, false, HealthyMode::AppendOptimize)]
    #[case::bf_deferred(IndexType::BloomFilter, false, HealthyMode::DeferredCompaction)]
    #[case::bf_lifted(IndexType::BloomFilter, false, HealthyMode::LiftedTaggedCompaction)]
    #[case::bf_deleted(IndexType::BloomFilter, false, HealthyMode::AllDeletedFragment)]
    #[case::zm_v1_append(IndexType::ZoneMap, false, HealthyMode::AppendOptimize)]
    #[tokio::test]
    async fn test_healthy_zone_indices_stay_in_use(
        #[case] kind: IndexType,
        #[case] downgrade_to_v0: bool,
        #[case] mode: HealthyMode,
    ) {
        let uri = TempStrDir::default();
        let end = match mode {
            HealthyMode::AppendOptimize => 8,
            HealthyMode::AllDeletedFragment => 12,
            _ => 16,
        };
        let mut ds = write_zone_table(uri.as_str(), 0..end).await;
        let name = "val_idx";

        if matches!(mode, HealthyMode::AllDeletedFragment) {
            let mut f0 = ds.manifest.fragments[0].clone();
            let rm = DeletionVector::from_iter(0..4u32);
            let (ts, ver) = (&ds.table_state, ds.manifest.version);
            f0.deletion_file = write_deletion_file(&ts.base, f0.id, ver, &rm, &ts.storage, 0)
                .await
                .unwrap();
            assert_eq!(f0.num_rows(), Some(0));
            let op = Operation::Delete {
                updated_fragments: vec![f0],
                deleted_fragment_ids: vec![],
                predicate: "id < 4".into(),
            };
            let tx = Transaction::new(ver, op, None);
            ds.apply_commit(tx, &Default::default(), &Default::default())
                .await
                .unwrap();
        }

        create_zone_index(&mut ds, kind, name).await;
        let is_deferred = matches!(
            mode,
            HealthyMode::DeferredCompaction | HealthyMode::LiftedTaggedCompaction
        );
        if downgrade_to_v0 && is_deferred {
            downgrade_zone_to_v0(&mut ds, name).await;
        }
        let segs = ds.load_indices_by_name(name).await.unwrap();
        let compacted = segs[0].fragment_bitmap.clone();
        let ds_opts = OptimizeOptions::default();
        match mode {
            HealthyMode::AppendOptimize => {
                ds.append(zone_batch_iter(8..12), None).await.unwrap();
                ds.optimize_indices(&ds_opts).await.unwrap();
            }
            HealthyMode::DeferredCompaction | HealthyMode::LiftedTaggedCompaction => {
                compact_zone_table(&mut ds, true).await;
                if matches!(mode, HealthyMode::LiftedTaggedCompaction) {
                    let mut all = load_all_indices(&ds).await.unwrap().as_ref().clone();
                    all.iter_mut()
                        .filter(|i| i.name == FRAG_REUSE_INDEX_NAME)
                        .for_each(|i| i.index_version = 1);
                    // A tagged history keeps the fragments from before the compaction.
                    all.iter_mut()
                        .filter(|i| i.name == name)
                        .for_each(|i| i.fragment_bitmap = compacted.clone());
                    let manifest = Arc::make_mut(&mut ds.manifest);
                    manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
                    manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
                    persist_fixture(&mut ds, all).await;
                }
            }
            HealthyMode::AllDeletedFragment => {}
        }
        if downgrade_to_v0 && !is_deferred {
            downgrade_zone_to_v0(&mut ds, name).await;
        }

        let mut reopened = open_cold(uri.as_str()).await;
        let expected_ver = i32::from(kind == IndexType::ZoneMap && !downgrade_to_v0);
        assert_eq!(
            reopened.load_indices_by_name(name).await.unwrap()[0].index_version,
            expected_ver
        );

        let filter = "val = 10";
        assert_plan_uses_index(&reopened, filter, name, true).await;
        assert_eq!(scan_ids(&reopened, filter, false).await, vec![10]);
        assert!(unindexed_bitmap(&reopened, name).await.is_empty());

        if matches!(mode, HealthyMode::AllDeletedFragment) {
            assert!(scan_ids(&reopened, "val = 1", false).await.is_empty());
            if kind == IndexType::ZoneMap {
                let r = reopened
                    .statistics()
                    .column_value_range("val")
                    .await
                    .unwrap();
                assert_eq!(
                    r,
                    Some((ScalarValue::Int64(Some(4)), ScalarValue::Int64(Some(11))))
                );
            }
        } else if !is_deferred {
            // Under a fragment reuse index neither kind prunes fragments.
            let cands = reopened
                .candidate_fragment_ids(ExprFilter::Sql(filter.into()))
                .await
                .unwrap();
            assert!(
                reopened.fragments().len() >= 2
                    && (cands.len() as usize) < reopened.fragments().len()
            );
            if kind == IndexType::ZoneMap {
                assert_eq!(cands.len(), 1);
            }
        }
        assert_noop_optimize(&mut reopened, true).await;
        let ver = reopened.manifest.version;
        let named = OptimizeOptions::default()
            .index_names(vec![name.to_string()])
            .max_rows_per_task(Some(4));
        reopened.optimize_indices(&named).await.unwrap();
        assert_eq!(reopened.manifest.version, ver);

        if matches!(mode, HealthyMode::LiftedTaggedCompaction) {
            // An unreadable segment is reported even when the others cover the table.
            let mut segs = reopened.load_indices_by_name(name).await.unwrap();
            segs[0].fragment_bitmap = compacted;
            let mut unreadable = segs[0].clone();
            unreadable.uuid = uuid::Uuid::new_v4();
            segs.push(unreadable);
            replace_named_indices(&mut reopened, name, segs).await;
            let err = reopened.optimize_indices(&named).await.unwrap_err();
            assert!(err.to_string().contains("could not verify"), "{err}");
        }
    }

    /// Checking a BloomFilter does not change what `optimize_indices` does with
    /// another index: one that the fragment reuse index hides is still skipped.
    #[tokio::test]
    async fn test_zone_check_leaves_a_hidden_sibling_alone() {
        let uri = TempStrDir::default();
        let mut ds = write_zone_table(uri.as_str(), 0..16).await;
        create_zone_index(&mut ds, IndexType::BloomFilter, "val_idx").await;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let btree = Some("id_idx".to_string());
        ds.create_index(&["id"], IndexType::BTree, btree, &params, false)
            .await
            .unwrap();
        compact_zone_table(&mut ds, true).await;
        // The table a build from before the two could conflict leaves behind.
        let mut all = load_all_indices(&ds).await.unwrap().as_ref().clone();
        let sibling = all.iter_mut().find(|index| index.name == "id_idx").unwrap();
        *sibling = as_legacy_row_id_segment(sibling.clone());
        sibling.fragment_bitmap = Some(ds.fragment_bitmap().as_ref().clone());
        plant(&mut ds, all).await;

        let mut cold = open_cold(uri.as_str()).await;
        assert!(
            cold.load_indices_by_name("id_idx")
                .await
                .unwrap()
                .is_empty()
        );
        assert!(unindexed_bitmap(&cold, "val_idx").await.is_empty());
        assert_noop_optimize(&mut cold, true).await;
    }

    /// Stable-ID BloomFilter verification reads only `bloomfilter.lance` on
    /// cold open (0 HEADs, 1..=2 GETs), caches across warm calls and dataset
    /// versions, and does 0 index I/O on a warm no-op split optimize.
    #[tokio::test]
    async fn test_bloomfilter_verification_io_and_caching() {
        let uri = TempStrDir::default();
        let mut ds = write_zone_table(uri.as_str(), 0..8).await;
        create_zone_index(&mut ds, IndexType::BloomFilter, "val_idx").await;

        let session = Arc::new(Session::default());
        let open_with_session = |s: Arc<Session>| {
            DatasetBuilder::from_uri(uri.as_str())
                .with_session(s)
                .load()
        };
        let index_reqs = |d: &Dataset| {
            let stats = d.table_state.storage.io_tracker().incremental_stats();
            stats
                .requests
                .into_iter()
                .filter(|r| r.path.as_ref().contains("_indices"))
                .collect::<Vec<_>>()
        };

        let cold = open_with_session(session.clone()).await.unwrap();
        index_reqs(&cold);
        assert_eq!(cold.load_indices().await.unwrap().len(), 1);
        let reqs = index_reqs(&cold);
        assert!((1..=2).contains(&reqs.len()), "{reqs:?}");
        assert!(
            reqs.iter()
                .all(|r| r.path.as_ref().ends_with(BLOOMFILTER_FILENAME) && r.method != "head"),
            "{reqs:?}"
        );

        index_reqs(&cold);
        cold.load_indices().await.unwrap();
        let split_opts = OptimizeOptions::default().max_rows_per_task(Some(4));
        let plan = plan_optimize_indices(&cold, &split_opts).await.unwrap();
        assert!(plan.tasks.is_empty() && index_reqs(&cold).is_empty());

        ds.append(zone_batch_iter(8..12), None).await.unwrap();
        let next = open_with_session(session).await.unwrap();
        index_reqs(&next);
        next.load_indices().await.unwrap();
        assert!(index_reqs(&next).is_empty());
    }

    /// An unreadable ZoneMap v0 or BloomFilter file falls back to a scan,
    /// skips optimization without rebuilding, and recovers on the next call
    /// once the file is readable again.
    #[rstest]
    #[tokio::test]
    async fn test_zone_unreadable_file_fallback_and_recovery(
        #[values(IndexType::ZoneMap, IndexType::BloomFilter)] kind: IndexType,
    ) {
        let uri = TempStrDir::default();
        let mut ds = write_zone_table(uri.as_str(), 0..8).await;
        let name = "val_idx";
        create_zone_index(&mut ds, kind, name).await;
        if kind == IndexType::ZoneMap {
            downgrade_zone_to_v0(&mut ds, name).await;
        }
        let seg = ds.load_indices_by_name(name).await.unwrap().remove(0);
        let file = if kind == IndexType::ZoneMap {
            ZONEMAP_INDEX_FILENAME
        } else {
            BLOOMFILTER_FILENAME
        };
        let path = ds
            .indice_files_dir(&seg)
            .unwrap()
            .join(seg.uuid.to_string())
            .join(file);
        let store = ds.table_state.storage.clone();
        let backup = store.open(&path).await.unwrap().get_all().await.unwrap();
        store.delete(&path).await.unwrap();

        let mut cold = open_cold(uri.as_str()).await;
        assert_plan_uses_index(&cold, "val = 6", name, false).await;
        assert_eq!(scan_ids(&cold, "val = 6", false).await, vec![6]);
        let det = IndexScanStatisticsOptions::default().with_segment_stats(true);
        let stats = cold.index_scan_statistics(name, det).await.unwrap();
        assert!(stats.coverage.is_none() && stats.segments[0].covered_fragment_ids.is_none());

        let ver = cold.manifest.version;
        for opts in [OptimizeOptions::default(), OptimizeOptions::retrain()] {
            let plan = plan_optimize_indices(&cold, &opts).await.unwrap();
            assert!(plan.tasks.is_empty() && plan.merges.is_empty());
            cold.optimize_indices(&opts).await.unwrap();
        }
        if kind == IndexType::ZoneMap {
            assert!(!ZoneMapMaintenance::default().run(&mut cold).await.unwrap());
        }
        // A caller that names the index gets an error instead of a warning.
        let named = OptimizeOptions::default().index_names(vec![name.to_string()]);
        let err = cold.optimize_indices(&named).await.unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err:?}");
        assert!(err.to_string().contains("could not verify"), "{err}");
        assert_eq!(cold.manifest.version, ver);

        store.put(&path, &backup).await.unwrap();
        assert_plan_uses_index(&cold, "val = 6", name, true).await;
        assert_eq!(scan_ids(&cold, "val = 6", false).await, vec![6]);
        assert!(unindexed_bitmap(&cold, name).await.is_empty());
    }

    /// `optimize_indices` repairs damaged v0 ZoneMap and BloomFilter claims
    /// across default, append, post-append, and split modes, upgrading ZoneMap to v1.
    #[rstest]
    #[case::zm_upd_def(IndexType::ZoneMap, DamageKind::Update, RepairMode::Default)]
    #[case::zm_cmp_app(IndexType::ZoneMap, DamageKind::Compact, RepairMode::AppendNew)]
    #[case::zm_upd_split(IndexType::ZoneMap, DamageKind::Update, RepairMode::Split)]
    #[case::bf_upd_app(IndexType::BloomFilter, DamageKind::Update, RepairMode::Append)]
    #[case::bf_cmp_app(IndexType::BloomFilter, DamageKind::Compact, RepairMode::AppendNew)]
    #[case::bf_cmp_split(IndexType::BloomFilter, DamageKind::Compact, RepairMode::Split)]
    #[tokio::test]
    async fn test_zone_stale_coverage_repair(
        #[case] kind: IndexType,
        #[case] damage: DamageKind,
        #[case] mode: RepairMode,
    ) {
        let fx = damaged_zone_fixture(kind, damage).await;
        let mut ds = open_cold(fx.uri.as_str()).await;
        if matches!(mode, RepairMode::AppendNew) {
            ds.append(zone_batch_iter(16..20), None).await.unwrap();
        }
        let expected_live = ds.fragment_bitmap().as_ref().clone();
        let opts = match mode {
            RepairMode::Default => OptimizeOptions::default(),
            RepairMode::Append | RepairMode::AppendNew => OptimizeOptions::append(),
            RepairMode::Split => OptimizeOptions::default().max_rows_per_task(Some(8)),
        };
        ds.optimize_indices(&opts).await.unwrap();

        let mut repaired = open_cold(fx.uri.as_str()).await;
        let segs = repaired.load_indices_by_name(fx.name).await.unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].fragment_bitmap.as_ref(), Some(&expected_live));
        assert_eq!(segs[0].index_version, i32::from(kind == IndexType::ZoneMap));
        assert!(unindexed_bitmap(&repaired, fx.name).await.is_empty());
        assert_plan_uses_index(&repaired, fx.prune_filter, fx.name, true).await;
        for (filter, expected) in &fx.filters {
            assert_eq!(scan_ids(&repaired, filter, false).await, *expected);
        }
        if matches!(mode, RepairMode::AppendNew) {
            assert_eq!(scan_ids(&repaired, "val = 18", false).await, vec![18]);
        }
        assert_eq!(
            scan_ids(&repaired, fx.vector_filter.0, true).await,
            fx.vector_filter.1
        );
        assert_noop_optimize(&mut repaired, false).await;
    }

    /// A damaged v0 ZoneMap or BloomFilter with newer overlay rows repairs the
    /// false claim and incorporates the overlay in one default or split
    /// `optimize_indices` call, instead of rewriting through the refresh path
    /// and carrying the false claim forward.
    #[rstest]
    #[tokio::test]
    async fn test_zone_stale_coverage_repair_with_overlay(
        #[values(IndexType::ZoneMap, IndexType::BloomFilter)] kind: IndexType,
        #[values(false, true)] split: bool,
    ) {
        let fx = damaged_zone_fixture(kind, DamageKind::Update).await;
        let ds = open_cold(fx.uri.as_str()).await;
        let val_field_id = ds.schema().field("val").unwrap().id;
        // Overlay row 0 of fragment 2 (id = 8, truly stored in the v0 file)
        // from val = 8 to val = 200 while fragment 4 stays falsely claimed.
        let mut ds = commit_overlay(
            ds,
            "val_overlay",
            2,
            &[val_field_id],
            OverlayCoverage::dense([0].into_iter().collect()),
            vec![Arc::new(Int64Array::from(vec![200])) as ArrayRef],
        )
        .await;

        let det = IndexScanStatisticsOptions::default().with_segment_stats(true);
        let before = ds
            .index_scan_statistics(fx.name, det)
            .await
            .unwrap()
            .coverage
            .unwrap();
        assert_eq!(before.uncovered_fragment_ids, fx.uncovered);
        assert_eq!(before.overlay_stale_row_slots, 1);

        let opts = if split {
            OptimizeOptions::default().max_rows_per_task(Some(4))
        } else {
            OptimizeOptions::default()
        };
        let plan = plan_optimize_indices(&ds, &opts).await.unwrap();
        let val_tasks: Vec<_> = plan
            .tasks
            .iter()
            .filter(|t| t.reference.name == fx.name)
            .collect();
        let rebuilt: RoaringBitmap = val_tasks
            .iter()
            .flat_map(|task| task.fragments.iter().copied())
            .collect();
        assert_eq!(&rebuilt, ds.fragment_bitmap().as_ref());
        assert_eq!(
            val_tasks.len(),
            if split { ds.fragments().len() } else { 1 }
        );
        assert!(val_tasks.iter().all(|task| {
            task.rebuild
                && task.old_segments.is_empty()
                && task.fragments.len() == if split { 1 } else { ds.fragments().len() }
        }));

        let snapshot = ds.manifest.version;
        let expected_live = ds.fragment_bitmap().as_ref().clone();
        ds.optimize_indices(&opts).await.unwrap();

        let mut repaired = open_cold(fx.uri.as_str()).await;
        let segs = repaired.load_indices_by_name(fx.name).await.unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].fragment_bitmap.as_ref(), Some(&expected_live));
        assert_eq!(segs[0].index_version, i32::from(kind == IndexType::ZoneMap));
        assert_eq!(segs[0].dataset_version, snapshot);
        assert!(unindexed_bitmap(&repaired, fx.name).await.is_empty());

        let after = repaired
            .index_scan_statistics(fx.name, det)
            .await
            .unwrap()
            .coverage
            .unwrap();
        assert_eq!(after.overlay_stale_row_slots, 0);
        assert!(after.uncovered_fragment_ids.is_empty());

        assert_plan_uses_index(&repaired, "val = 100", fx.name, true).await;
        assert_plan_uses_index(&repaired, "val = 200", fx.name, true).await;
        assert_eq!(scan_ids(&repaired, "val = 100", false).await, vec![0, 4]);
        assert_eq!(scan_ids(&repaired, "val = 200", false).await, vec![8]);
        assert_eq!(
            scan_ids(&repaired, "val = 8", false).await,
            Vec::<i64>::new()
        );
        assert_eq!(
            scan_ids(&repaired, "val = 100 OR val = 200", false).await,
            vec![0, 4, 8]
        );
        assert_eq!(
            scan_ids(&repaired, "val = 100 OR val = 200", true).await,
            vec![0, 4, 8]
        );
        let cands_repaired = repaired
            .candidate_fragment_ids(ExprFilter::Sql("val = 100".into()))
            .await
            .unwrap();
        assert!(fx.uncovered.is_subset(&cands_repaired));
        let cands_overlay = repaired
            .candidate_fragment_ids(ExprFilter::Sql("val = 200".into()))
            .await
            .unwrap();
        assert!(cands_overlay.contains(2));
        if kind == IndexType::ZoneMap {
            // The overlay widened the zone of fragment 2 to 9..=200, so it may hold 100 too.
            assert_eq!(cands_repaired, RoaringBitmap::from_iter([2, 4]));
            assert_eq!(cands_overlay, RoaringBitmap::from_iter([2]));
        }
        assert_noop_optimize(&mut repaired, true).await;
    }

    /// A stale claim on an earlier (non-last) segment is folded in and repaired
    /// by append-mode `optimize_indices` and by `ZoneMapMaintenance::run`.
    #[rstest]
    #[case::bloom_append(IndexType::BloomFilter)]
    #[case::zonemap_maintenance(IndexType::ZoneMap)]
    #[tokio::test]
    async fn test_zone_non_last_segment_and_maintenance_repair(#[case] kind: IndexType) {
        let uri = TempStrDir::default();
        let mut ds = write_zone_table(uri.as_str(), 0..8).await;
        let name = "val_idx";
        create_zone_index(&mut ds, kind, name).await;
        let extras: &[_] = if kind == IndexType::ZoneMap {
            &[8..12, 12..16]
        } else {
            &[8..12]
        };
        let app = OptimizeOptions::append();
        for range in extras {
            ds.append(zone_batch_iter(range.clone()), None)
                .await
                .unwrap();
            ds.optimize_indices(&app).await.unwrap();
        }
        ds = update_val_rows(ds, "id = 0", "100").await;
        let moved = ds.fragments().last().unwrap().id as u32;
        let mut segs = ds.load_indices_by_name(name).await.unwrap();
        assert_eq!(segs.len(), extras.len() + 1);
        segs[0].index_version = 0;
        segs[0].fragment_bitmap.as_mut().unwrap().insert(moved);
        replace_named_indices(&mut ds, name, segs).await;

        let mut cold = open_cold(uri.as_str()).await;
        assert_eq!(unindexed_bitmap(&cold, name).await.len(), 1);
        assert_eq!(scan_ids(&cold, "val = 100", false).await, vec![0]);

        if kind == IndexType::ZoneMap {
            let maint = ZoneMapMaintenance::new(1, 2, 1_048_576).unwrap();
            assert!(maint.run(&mut cold).await.unwrap());
            assert!(!maint.run(&mut cold).await.unwrap());
        } else {
            cold.optimize_indices(&app).await.unwrap();
        }

        let mut repaired = open_cold(uri.as_str()).await;
        assert!(unindexed_bitmap(&repaired, name).await.is_empty());
        let expected_ver = i32::from(kind == IndexType::ZoneMap);
        let segs = repaired.load_indices_by_name(name).await.unwrap();
        assert!(segs.iter().all(|s| s.index_version == expected_ver));
        assert_plan_uses_index(&repaired, "val = 100", name, true).await;
        let ids = scan_ids(&repaired, "val = 100 OR val = 10", false).await;
        assert_eq!(ids, vec![0, 10]);
        assert_noop_optimize(&mut repaired, false).await;
    }

    async fn open_with_maintenance(uri: &str, policy: ZoneMapMaintenance) -> Dataset {
        DatasetBuilder::from_uri(uri)
            .with_session(Arc::new(
                Session::default().with_zone_map_maintenance(policy),
            ))
            .load()
            .await
            .unwrap()
    }

    /// Repairing a stale claim rebuilds all of it, so maintenance leaves the
    /// segment alone until the whole claim fits the row budget.
    #[rstest]
    #[tokio::test]
    async fn test_zone_stale_repair_respects_maintenance_budget(
        #[values(false, true)] automatic: bool,
    ) {
        let fx = damaged_zone_fixture(IndexType::ZoneMap, DamageKind::Update).await;
        // The missing fragment has 2 rows, the whole claim 18.
        let policy = |max_rows| ZoneMapMaintenance::new(1, 2, max_rows).unwrap();
        let mut ds = open_with_maintenance(fx.uri.as_str(), policy(17)).await;
        let stale = ds.load_indices_by_name(fx.name).await.unwrap()[0].uuid;
        if automatic {
            ds.append(zone_batch_iter(16..18), None).await.unwrap();
            ds.checkout_latest().await.unwrap();
        } else {
            assert!(!policy(17).run(&mut ds).await.unwrap());
        }

        // The appended fragment is still indexed, in a segment of its own.
        let segs = ds.load_indices_by_name(fx.name).await.unwrap();
        assert_eq!(segs.len(), 1 + usize::from(automatic));
        assert!(segs.iter().any(|s| s.uuid == stale));
        assert_eq!(unindexed_bitmap(&ds, fx.name).await, fx.uncovered);
        assert_eq!(scan_ids(&ds, "val = 100", false).await, vec![0, 4]);

        assert!(policy(18).run(&mut ds).await.unwrap());
        let segs = ds.load_indices_by_name(fx.name).await.unwrap();
        assert!(segs.iter().all(|s| s.uuid != stale));
        assert!(unindexed_bitmap(&ds, fx.name).await.is_empty());
        assert_eq!(scan_ids(&ds, "val = 100", false).await, vec![0, 4]);
    }

    /// A pass that writes a fragment replaces every segment that claims it, and
    /// counts all that they claim. `rows` is what the smallest such pass scans.
    #[rstest]
    #[case::unindexed(&[0], false, true, 22, 1)]
    #[case::unindexed_and_claimed_twice(&[0, 1], false, false, 22, 1)]
    #[case::held_by_another_segment(&[0], true, false, 18, 2)]
    #[tokio::test]
    async fn test_zone_maintenance_counts_whole_claims(
        #[case] stale: &[usize],
        #[case] is_held: bool,
        #[case] is_after_append: bool,
        #[case] rows: u64,
        #[case] segments_left: usize,
    ) {
        let uri = TempStrDir::default();
        let name = "val_idx";
        // Segments of 16 and 4 rows, and 2 rows moved to a new fragment.
        let mut ds = write_zone_table(uri.as_str(), 0..16).await;
        create_zone_index(&mut ds, IndexType::ZoneMap, name).await;
        let append = OptimizeOptions::append();
        ds.append(zone_batch_iter(16..20), None).await.unwrap();
        ds.optimize_indices(&append).await.unwrap();
        ds = update_val_rows(ds, "id IN (0, 4)", "100").await;
        let moved = ds.fragments().last().unwrap().id as u32;
        if is_held {
            ds.optimize_indices(&append).await.unwrap();
        }
        let mut segs = ds.load_indices_by_name(name).await.unwrap();
        for i in stale {
            segs[*i].index_version = 0;
            segs[*i].fragment_bitmap.as_mut().unwrap().insert(moved);
        }
        let before = segs.iter().map(|s| s.uuid).collect::<Vec<_>>();
        replace_named_indices(&mut ds, name, segs).await;

        for (max_rows, is_rebuilt) in [(rows - 1, false), (rows, true)] {
            // A merge is due. After an append, a refresh is not.
            let policy = ZoneMapMaintenance::new(8, before.len(), max_rows).unwrap();
            let mut ds = open_with_maintenance(uri.as_str(), policy).await;
            if is_after_append {
                ds.append(zone_batch_iter(20..22), None).await.unwrap();
            } else {
                // Any commit drops claims that overlap, so only `run` can meet them.
                assert_eq!(policy.run(&mut ds).await.unwrap(), is_rebuilt);
            }
            let cold = open_cold(uri.as_str()).await;
            let after = cold.load_indices_by_name(name).await.unwrap();
            if is_rebuilt {
                assert_eq!(after.len(), segments_left);
                assert!(!unindexed_bitmap(&cold, name).await.contains(moved));
            } else {
                assert_eq!(after.iter().map(|s| s.uuid).collect::<Vec<_>>(), before);
            }
            assert_eq!(scan_ids(&cold, "val = 100", false).await, vec![0, 4]);
        }
    }

    /// The segment that claims a pending fragment can also claim one that a
    /// healthy segment holds. The pass then replaces both, since a commit
    /// rejects two segments with the same fragment.
    #[tokio::test]
    async fn test_zone_repair_replaces_overlapping_segment() {
        let uri = TempStrDir::default();
        let name = "val_idx";
        // Segments of 16, 4 and 22 rows, and 2 rows moved to a new fragment.
        let mut ds = write_zone_table(uri.as_str(), 0..16).await;
        create_zone_index(&mut ds, IndexType::ZoneMap, name).await;
        for range in [16..20, 20..42] {
            ds.append(zone_batch_iter(range), None).await.unwrap();
            ds.optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        ds = update_val_rows(ds, "id IN (0, 4)", "100").await;
        let mut segs = ds.load_indices_by_name(name).await.unwrap();
        let mut claim =
            &segs[0].fragment_bitmap.clone().unwrap() | segs[1].fragment_bitmap.as_ref().unwrap();
        claim.insert(ds.fragments().last().unwrap().id as u32);
        segs[0].index_version = 0;
        segs[0].fragment_bitmap = Some(claim);
        let large = segs[2].uuid;
        replace_named_indices(&mut ds, name, segs).await;

        let policy = |max_rows| ZoneMapMaintenance::new(1, 8, max_rows).unwrap();
        assert!(!policy(21).run(&mut ds).await.unwrap());
        assert!(policy(22).run(&mut ds).await.unwrap());
        let segs = ds.load_indices_by_name(name).await.unwrap();
        assert_eq!(segs.len(), 2);
        assert!(segs.iter().any(|s| s.uuid == large));
        assert!(unindexed_bitmap(&ds, name).await.is_empty());
        assert_eq!(scan_ids(&ds, "val = 100", false).await, vec![0, 4]);
    }
}
