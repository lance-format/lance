// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;
use std::vec;

use crate::dataset::builder::DatasetBuilder;
use crate::dataset::write::merge_insert::WhenNotMatched;
use crate::dataset::{CommitBuilder, InsertBuilder, MergeInsertBuilder, WriteDestination};
use crate::{Dataset, Error, Result};

use crate::dataset::write::{WriteMode, WriteParams};
use crate::index::DatasetIndexExt;
use arrow_array::RecordBatch;
use arrow_array::{Int32Array, RecordBatchIterator, record_batch};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::TryStreamExt;
use lance_core::utils::tempfile::TempStrDir;
use lance_datafusion::utils::reader_to_stream;
use lance_index::{IndexType, scalar::ScalarIndexParams};
use lance_io::object_store::{ObjectStoreParams, StorageOptionsAccessor};
use lance_table::format::BasePath;

#[tokio::test]
async fn concurrent_create() {
    async fn write(uri: &str) -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            false,
        )]));
        let empty_reader = RecordBatchIterator::new(vec![], schema.clone());
        Dataset::write(empty_reader, uri, None).await?;
        Ok(())
    }

    for _ in 0..5 {
        let test_uri = TempStrDir::default();

        let (res1, res2) = tokio::join!(write(&test_uri), write(&test_uri));

        assert!(res1.is_ok() || res2.is_ok());
        if res1.is_err() {
            assert!(
                matches!(res1, Err(Error::DatasetAlreadyExists { .. })),
                "{:?}",
                res1
            );
        } else if res2.is_err() {
            assert!(
                matches!(res2, Err(Error::DatasetAlreadyExists { .. })),
                "{:?}",
                res2
            );
        } else {
            assert!(res1.is_ok() && res2.is_ok());
        }
    }
}

#[tokio::test]
async fn test_limit_pushdown_in_physical_plan() -> Result<()> {
    use tempfile::tempdir;
    let temp_dir = tempdir()?;

    let dataset_path = temp_dir.path().join("limit_pushdown_dataset");
    let values: Vec<i32> = (0..1000).collect();
    let array = Int32Array::from(values);
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "value",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(array)])?;

    let write_params = WriteParams {
        mode: WriteMode::Create,
        max_rows_per_file: 100,
        ..Default::default()
    };

    let batch_reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    Dataset::write(
        batch_reader,
        dataset_path.to_str().unwrap(),
        Some(write_params),
    )
    .await?;

    let mut dataset = Dataset::open(dataset_path.to_str().unwrap()).await?;

    dataset
        .create_index(
            &["value"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await?;

    // Test 1: No filter with limit
    {
        let mut scanner = dataset.scan();
        scanner.limit(Some(100), None)?;
        let plan = scanner.explain_plan(true).await?;

        assert!(plan.contains("range_before=Some(0..100)"));
        assert!(plan.contains("range_after=None"));

        let batches: Vec<RecordBatch> = scanner.try_into_stream().await?.try_collect().await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(100, total_rows);
    }

    // Test 2: Indexed filter with limit
    {
        let mut scanner = dataset.scan();
        scanner.filter("value >= 500")?.limit(Some(50), None)?;
        let plan = scanner.explain_plan(true).await?;

        assert!(plan.contains("range_after=Some(0..50)"));
        assert!(plan.contains("range_before=None"));

        let batches: Vec<RecordBatch> = scanner.try_into_stream().await?.try_collect().await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(50, total_rows);
    }

    // Test 3: Offset + Limit
    {
        let mut scanner = dataset.scan();
        scanner.filter("value < 500")?.limit(Some(30), Some(20))?;
        let plan = scanner.explain_plan(true).await?;

        assert!(plan.contains("GlobalLimitExec: skip=20, fetch=30"));
        assert!(plan.contains("range_after=Some(0..50)"));

        let batches: Vec<RecordBatch> = scanner.try_into_stream().await?.try_collect().await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(30, total_rows);

        // Verify exact values (should be 20..50)
        let all_values: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("value")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(all_values, (20..50).collect::<Vec<i32>>());
    }

    // Test 4: Large limit exceeding data
    {
        let mut scanner = dataset.scan();
        scanner.limit(Some(5000), None)?;
        let plan = scanner.explain_plan(true).await?;

        assert!(plan.contains("range_before=Some(0..1000)"));

        let batches: Vec<RecordBatch> = scanner.try_into_stream().await?.try_collect().await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(1000, total_rows);
    }

    // Test 5: Cross-fragment filter with limit
    {
        let mut scanner = dataset.scan();
        scanner
            .filter("value >= 95 AND value <= 205")?
            .limit(Some(50), None)?;
        let plan = scanner.explain_plan(true).await?;

        assert!(plan.contains("range_after=Some(0..50)"));

        let batches: Vec<RecordBatch> = scanner.try_into_stream().await?.try_collect().await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(50, total_rows);
    }

    Ok(())
}

#[tokio::test]
async fn test_add_bases() {
    let test_uri = "shared-memory://add_bases_test/primary";
    let base = |path, name: Option<&str>, is_dataset_root| {
        BasePath::new(
            0,
            format!("shared-memory://add_bases_test/{path}"),
            name.map(str::to_owned),
            is_dataset_root,
        )
    };
    let data = record_batch!(("id", Int32, [0, 1])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], data.schema()),
        test_uri,
        None,
    )
    .await
    .unwrap();

    let new_bases = vec![
        base("bucket1", Some("bucket1"), false),
        base("bucket2", Some("bucket2"), true),
        base("unnamed1", None, false),
        base("unnamed2", None, false),
    ];
    let updated = Arc::new(dataset)
        .add_bases(new_bases.clone(), None)
        .await
        .unwrap();

    let registered = &updated.manifest().base_paths;
    assert_eq!(registered.len(), new_bases.len());
    for expected in new_bases {
        let (&id, actual) = registered
            .iter()
            .find(|(_, actual)| actual.path == expected.path)
            .unwrap_or_else(|| panic!("Missing base at {}", expected.path));
        assert_ne!(id, 0);
        assert_eq!(actual, &BasePath { id, ..expected });
    }

    // A conflict on the second entry must leave the entire batch uncommitted.
    let updated = Arc::new(updated);
    for conflicting_base in [
        base("name_conflict", Some("bucket1"), false),
        base("unnamed1", None, false),
    ] {
        let conflicting_path = conflicting_base.path.clone();
        let error = updated
            .add_bases(vec![base("pending", None, false), conflicting_base], None)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let message = error.to_string();
        assert!(
            message.contains("already exists") && message.contains(conflicting_path.as_str()),
            "{error}"
        );
    }

    let reopened = crate::utils::test::reopen_with_base_bindings(&updated)
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.version().version, updated.version().version);
    assert_eq!(
        reopened.manifest().base_paths,
        updated.manifest().base_paths
    );
}

const MEMORY_BASE: &str = "memory:///secondary";

fn static_params(options: HashMap<String, String>) -> ObjectStoreParams {
    ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            options,
        ))),
        ..Default::default()
    }
}

async fn with_registered_memory_base(
    options: Option<HashMap<String, String>>,
    target_bases: Option<Vec<u32>>,
) -> (Dataset, RecordBatch) {
    let data = record_batch!(("id", Int32, [1, 2])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], data.schema()),
        "memory:///primary",
        Some(WriteParams {
            session: Some(Arc::default()),
            store_params: options.map(static_params),
            initial_bases: Some(vec![BasePath::new(1, MEMORY_BASE.into(), None, true)]),
            target_bases,
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.base_grant_origins()[MEMORY_BASE], Some(1));
    assert!(dataset.base_storage_options()[MEMORY_BASE].is_empty());
    (dataset, data)
}

#[rstest::rstest]
#[case::default(None)]
#[case::empty(Some(HashMap::new()))]
#[case::primary_only(Some(HashMap::from([("primary_option".into(), "value".into())])))]
#[tokio::test]
async fn registered_base_first_write_reopens(
    #[case] options: Option<HashMap<String, String>>,
    #[values(
        "append",
        "staged",
        "merge",
        "override_append",
        "override_staged",
        "scoped_staged",
        "default_staged",
        "exact_over_scoped"
    )]
    write: &str,
) {
    let (dataset, _) = with_registered_memory_base(options, None).await;
    let dataset = Arc::new(dataset);
    let session = dataset.session();
    let primary = dataset.store_params().cloned().unwrap_or_default();
    let next = record_batch!(("id", Int32, [3, 4])).unwrap();
    let explicit = !matches!(write, "append" | "staged" | "merge");
    let bindings = explicit.then(|| HashMap::from([(MEMORY_BASE.into(), primary.clone())]));
    let mut params = WriteParams {
        mode: WriteMode::Append,
        target_bases: Some(vec![1]),
        session: Some(session.clone()),
        ..Default::default()
    };
    match write {
        "default_staged" => params.store_params = Some(primary.clone()),
        "scoped_staged" => {
            let scoped = primary
                .storage_options()
                .into_iter()
                .flatten()
                .map(|(key, value)| (format!("base_1.{key}"), value.clone()))
                .collect();
            params.store_params = Some(static_params(scoped));
        }
        "exact_over_scoped" => {
            params.store_params = Some(static_params(HashMap::from([(
                "base_1.primary_option".into(),
                "other".into(),
            )])));
            params.base_store_params = bindings.clone();
            // Inherit the destination session when the caller supplies none.
            params.session = None;
        }
        _ => params.base_store_params = bindings.clone(),
    }
    let insert = InsertBuilder::new(dataset.clone()).with_params(&params);
    let committed = match write {
        "append" | "override_append" => Arc::new(insert.execute(vec![next]).await.unwrap()),
        "merge" => {
            let schema = next.schema();
            let reader = RecordBatchIterator::new([Ok(next)], schema);
            let (result, _) = MergeInsertBuilder::try_new(dataset, vec!["id".into()])
                .unwrap()
                .when_not_matched(WhenNotMatched::InsertAll)
                .target_bases(vec![1])
                .try_build()
                .unwrap()
                .execute(reader_to_stream(Box::new(reader)))
                .await
                .unwrap();
            result
        }
        _ => {
            let txn = insert.execute_uncommitted(vec![next]).await.unwrap();
            Arc::new(
                CommitBuilder::new(dataset)
                    .with_base_store_params(bindings)
                    .execute(txn)
                    .await
                    .unwrap(),
            )
        }
    };
    // The first scan must not depend on the writer's cached store or files.
    let reopened = DatasetBuilder::from_uri("memory:///primary")
        .with_session(session)
        .with_store_params(primary.clone())
        .with_base_store_params(
            MEMORY_BASE,
            if explicit {
                primary
            } else {
                ObjectStoreParams::default()
            },
        )
        .load()
        .await
        .unwrap();
    let expected = record_batch!(("id", Int32, [1, 2, 3, 4])).unwrap();
    assert_eq!(
        committed.base_grant_origins().contains_key(MEMORY_BASE),
        !explicit
    );
    assert_eq!(reopened.scan().try_into_batch().await.unwrap(), expected);
    assert_eq!(committed.scan().try_into_batch().await.unwrap(), expected);
}

#[rstest::rstest]
#[case::default(None)]
#[case::empty(Some(HashMap::new()))]
#[case::primary_only(Some(HashMap::from([("primary_option".into(), "value".into())])))]
#[tokio::test]
async fn registered_base_reads_from_the_writer_store(
    #[case] options: Option<HashMap<String, String>>,
    #[values(
        "append",
        "block_size",
        "add_base",
        "policy",
        "clone",
        "branch",
        "wrapper"
    )]
    change: &str,
) {
    let (mut dataset, data) = with_registered_memory_base(options, Some(vec![1])).await;
    let expected = record_batch!(("id", Int32, [1, 2, 1, 2])).unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(data.clone())], data.schema()),
            Some(WriteParams {
                target_bases: Some(vec![1]),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    let dataset = match change {
        "clone" | "branch" => {
            let version = dataset.version().version;
            let child = if change == "branch" {
                dataset.create_branch("dev", version, None).await.unwrap()
            } else {
                dataset
                    .shallow_clone("memory:///clone", version, None)
                    .await
                    .unwrap()
            };
            drop(dataset);
            assert_eq!(child.scan().try_into_batch().await.unwrap(), expected);
            return;
        }
        "policy" => dataset
            .reconfigure(crate::dataset::DatasetRuntimeConfig {
                allow_external_blob_outside_bases: Some(false),
                ..Default::default()
            })
            .await
            .unwrap(),
        "wrapper" => {
            let tracker = Arc::new(lance_io::utils::tracking_store::IOTracker::default());
            let wrapped = dataset.with_object_store_wrappers([
                tracker.clone() as Arc<dyn lance_io::object_store::WrappingObjectStore>
            ]);
            assert_eq!(wrapped.scan().try_into_batch().await.unwrap(), expected);
            assert!(tracker.incremental_stats().read_iops > 0);
            return;
        }
        "block_size" => dataset
            .reconfigure(crate::dataset::DatasetRuntimeConfig {
                block_size: Some(65536),
                ..Default::default()
            })
            .await
            .unwrap(),
        "add_base" => Arc::new(dataset)
            .add_bases(
                vec![BasePath::new(0, "memory:///other".into(), None, true)],
                None,
            )
            .await
            .unwrap(),
        _ => dataset,
    };
    // Read the old snapshot first so the latest scan cannot warm the cache.
    let original = dataset.checkout_version(1).await.unwrap();
    assert_eq!(original.scan().try_into_batch().await.unwrap(), data);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), expected);
}

/// Files refer to their base by ID, so binding an ID already in use to another
/// location would redirect every file stored through it.
#[tokio::test]
async fn test_add_bases_refuses_a_base_id_in_use() {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/primary", test_dir.as_str());
    let base = |id, name: &str| {
        BasePath::new(
            id,
            format!("{}/{name}", test_dir.as_str()),
            Some(name.to_string()),
            true,
        )
    };
    let data = record_batch!(("id", Int32, [0, 1, 2, 3])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], data.schema()),
        &uri,
        Some(WriteParams {
            initial_bases: Some(vec![base(7, "in_use")]),
            target_bases: Some(vec![7]),
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    assert!(
        dataset
            .get_fragments()
            .iter()
            .flat_map(|fragment| &fragment.metadata().files)
            .all(|file| file.base_id == Some(7))
    );
    let dataset = Arc::new(dataset);

    // Only the second entry collides, and only on its ID.
    let error = dataset
        .add_bases(vec![base(0, "pending"), base(7, "elsewhere")], None)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("Cannot replace base ID 7"),
        "{error}"
    );

    let reopened = crate::utils::test::reopen_with_base_bindings(&dataset)
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.version().version, dataset.version().version);
    assert_eq!(reopened.manifest.base_paths, dataset.manifest.base_paths);
    assert_eq!(reopened.scan().try_into_batch().await.unwrap(), data);

    // An unused ID is accepted, and 0 still asks for one to be assigned.
    let updated = Arc::new(reopened)
        .add_bases(vec![base(9, "unused"), base(0, "assigned")], None)
        .await
        .unwrap();
    let ids = updated
        .manifest
        .base_paths
        .iter()
        .map(|(id, base)| (base.name.as_deref().unwrap(), *id))
        .collect::<HashMap<_, _>>();
    assert_eq!(
        ids,
        HashMap::from([("in_use", 7), ("unused", 9), ("assigned", 1)])
    );
    assert_eq!(
        updated.manifest.base_paths[&7],
        dataset.manifest.base_paths[&7]
    );
    assert_eq!(updated.scan().try_into_batch().await.unwrap(), data);
}

#[rstest::rstest]
#[case::named(Some("base1"), Some("base2"))]
#[case::unnamed(None, None)]
#[tokio::test]
async fn test_concurrent_add_bases_to_distinct_paths(
    #[case] first_name: Option<&str>,
    #[case] second_name: Option<&str>,
) {
    let data = record_batch!(("id", Int32, [0, 1])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], data.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let dataset = Arc::new(dataset);

    let first_path = "memory://base1";
    let second_path = "memory://base2";
    let first = dataset
        .add_bases(
            vec![BasePath::new(
                0,
                first_path.to_owned(),
                first_name.map(str::to_owned),
                false,
            )],
            None,
        )
        .await
        .unwrap();

    // Reuse the initial snapshot so the second commit must rebase.
    let rebased = dataset
        .add_bases(
            vec![BasePath::new(
                0,
                second_path.to_owned(),
                second_name.map(str::to_owned),
                false,
            )],
            None,
        )
        .await
        .unwrap();

    assert_eq!(rebased.version().version, first.version().version + 1);
    let bases = &rebased.manifest().base_paths;
    assert_eq!(bases.len(), 2);
    let names_by_path = bases
        .values()
        .map(|base| (base.path.as_str(), base.name.as_deref()))
        .collect::<HashMap<_, _>>();
    assert_eq!(
        names_by_path,
        HashMap::from([(first_path, first_name), (second_path, second_name)])
    );
}

#[tokio::test]
async fn test_concurrent_add_bases_name_conflict() {
    use lance_table::format::BasePath;
    use lance_testing::datagen::{BatchGenerator, IncrementingInt32};
    use std::sync::Arc;

    // Create a test dataset
    let test_uri = "shared-memory://concurrent_name_conflict_test/primary";
    let mut data_gen =
        BatchGenerator::new().col(Box::new(IncrementingInt32::new().named("id".to_owned())));

    let dataset = Dataset::write(
        data_gen.batch(5),
        test_uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Clone the dataset to simulate concurrent access
    let dataset_clone = dataset.clone();
    let dataset = Arc::new(dataset);
    let dataset_clone = Arc::new(dataset_clone);

    // First transaction adds base with name "shared_base"
    let new_bases1 = vec![BasePath::new(
        0,
        "shared-memory://concurrent_name_conflict_test/bucket1".to_string(),
        Some("shared_base".to_string()),
        false,
    )];

    let _updated_dataset = dataset.add_bases(new_bases1, None).await.unwrap();

    // Second transaction tries to add a different base with same name
    // This should fail due to name conflict
    let new_bases2 = vec![BasePath::new(
        0,
        "shared-memory://concurrent_name_conflict_test/bucket2".to_string(),
        Some("shared_base".to_string()),
        false,
    )];

    let result = dataset_clone.add_bases(new_bases2, None).await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("incompatible with concurrent transaction")
    );
}

#[tokio::test]
async fn test_concurrent_add_bases_path_conflict() {
    use lance_table::format::BasePath;
    use lance_testing::datagen::{BatchGenerator, IncrementingInt32};
    use std::sync::Arc;

    // Create a test dataset
    let test_uri = "shared-memory://concurrent_path_conflict_test/primary";
    let mut data_gen =
        BatchGenerator::new().col(Box::new(IncrementingInt32::new().named("id".to_owned())));

    let dataset = Dataset::write(
        data_gen.batch(5),
        test_uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Clone the dataset to simulate concurrent access
    let dataset_clone = dataset.clone();
    let dataset = Arc::new(dataset);
    let dataset_clone = Arc::new(dataset_clone);

    // First transaction adds a base at the shared path
    let new_bases1 = vec![BasePath::new(
        0,
        "shared-memory://concurrent_path_conflict_test/shared_path".to_string(),
        Some("base1".to_string()),
        false,
    )];

    let _updated_dataset = dataset.add_bases(new_bases1, None).await.unwrap();

    // Second transaction tries to add a different base with same path
    // This should fail due to path conflict
    let new_bases2 = vec![BasePath::new(
        0,
        "shared-memory://concurrent_path_conflict_test/shared_path".to_string(),
        Some("base2".to_string()),
        false,
    )];

    let result = dataset_clone.add_bases(new_bases2, None).await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("incompatible with concurrent transaction")
    );
}

/// Conflict resolution compares only IDs both transactions named, so an
/// explicit ID that a concurrent commit assigned is refused when the rebased
/// manifest is built.
#[tokio::test]
async fn test_concurrent_add_bases_assigned_id_conflict() {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/primary", test_dir.as_str());
    let base = |id, name: &str| {
        BasePath::new(
            id,
            format!("{}/{name}", test_dir.as_str()),
            Some(name.to_string()),
            true,
        )
    };
    let data = record_batch!(("id", Int32, [0, 1])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], data.schema()),
        &uri,
        None,
    )
    .await
    .unwrap();
    let stale = Arc::new(dataset.clone());

    let assigned = Arc::new(dataset)
        .add_bases(vec![base(0, "assigned")], None)
        .await
        .unwrap();
    assert_eq!(
        assigned.manifest.base_paths[&1].name.as_deref(),
        Some("assigned")
    );

    let error = stale
        .add_bases(vec![base(1, "explicit")], None)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("Cannot replace base ID 1"),
        "{error}"
    );
    let latest = crate::utils::test::reopen_with_base_bindings(&assigned)
        .load()
        .await
        .unwrap();
    assert_eq!(latest.version().version, assigned.version().version);
    assert_eq!(latest.manifest.base_paths, assigned.manifest.base_paths);
}

#[tokio::test]
async fn test_concurrent_add_bases_with_data_write() {
    use lance_table::format::BasePath;
    use lance_testing::datagen::{BatchGenerator, IncrementingInt32};
    use std::sync::Arc;

    // Create a test dataset
    let test_uri = "shared-memory://concurrent_write_test/primary";
    let mut data_gen =
        BatchGenerator::new().col(Box::new(IncrementingInt32::new().named("id".to_owned())));

    let dataset = Dataset::write(
        data_gen.batch(5),
        test_uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Clone the dataset to simulate concurrent access
    let dataset_clone = dataset.clone();
    let dataset = Arc::new(dataset);

    // First transaction adds a new base
    let new_bases = vec![BasePath::new(
        0,
        "shared-memory://concurrent_write_test/bucket1".to_string(),
        Some("base1".to_string()),
        false,
    )];

    let updated_dataset = dataset.add_bases(new_bases, None).await.unwrap();

    // Concurrent transaction appends data
    // This should succeed as add_bases doesn't conflict with data writes
    let result = Dataset::write(
        data_gen.batch(5),
        WriteDestination::Dataset(Arc::new(dataset_clone)),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await;

    assert!(result.is_ok());

    // Verify both operations are reflected
    let mut final_dataset = updated_dataset;
    final_dataset.checkout_latest().await.unwrap();

    // Should have the new base
    assert_eq!(final_dataset.manifest.base_paths.len(), 1);
    assert!(
        final_dataset
            .manifest
            .base_paths
            .values()
            .any(|bp| bp.name == Some("base1".to_string()))
    );

    // Should have both data writes (10 rows total)
    assert_eq!(final_dataset.count_rows(None).await.unwrap(), 10);
}
