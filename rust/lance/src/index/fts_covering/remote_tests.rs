// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::FeatureChange;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{RecordBatchIterator, StringArray};
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::{GreedyMemoryPool, UnboundedMemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index::{
    IndexType,
    scalar::{
        IndexStore, InvertedIndexParams,
        inverted::{InvertedIndex, InvertedIndexPlugin},
    },
};
use lance_io::object_store::ObjectStoreParams;
use lance_io::storage::BackendConfig;
use lance_io::utils::testing::{DelayedBackend, TestObjectStoreProvider, memory_backend};
use std::time::Duration;

use crate::io::exec::fts::{FTS_DOC_LOCATION, MatchQueryExec};
use crate::session::Session;
use crate::{dataset::WriteParams, index::DatasetIndexExt};

async fn fixture(rows: usize) -> Result<(Payload, Uuid, u64, Arc<DelayedBackend>)> {
    fixture_with_columns(rows, &["id"], false).await
}

async fn fixture_with_columns(
    rows: usize,
    columns: &[&str],
    stable_row_ids: bool,
) -> Result<(Payload, Uuid, u64, Arc<DelayedBackend>)> {
    let uri = "s3://example-bucket/remote-covering-test";
    let backing = Arc::new(DelayedBackend::new(memory_backend(), Default::default()));
    let session = Arc::new(Session::default());
    let config = BackendConfig::new(backing.clone(), "s3").with_block_size(64);
    session
        .store_registry()
        .insert("s3", Arc::new(TestObjectStoreProvider(config)));
    let store = ObjectStoreParams {
        block_size: Some(64),
        ..Default::default()
    };
    let batch = RecordBatch::try_from_iter([
        (
            "text",
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|i| if i == 0 { "match rare" } else { "match" }),
            )) as ArrayRef,
        ),
        (
            "id",
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|i| format!("winner-{i}")),
            )) as ArrayRef,
        ),
        (
            "tag",
            Arc::new(StringArray::from(vec!["tag"; rows])) as ArrayRef,
        ),
    ])?;
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            session: Some(session),
            store_params: Some(store),
            commit_handler: Some(Arc::new(
                lance_table::io::commit::ConditionalPutCommitHandler,
            )),
            features: FeatureChange::enabling([
                Feature::ObjectMetadata,
                Feature::IndependentCoveringFields,
            ]),
            ..Default::default()
        }),
    )
    .await?;
    let mut params = InvertedIndexParams::default();
    params.covering_columns = columns.iter().map(|&name| name.to_owned()).collect();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".into()),
            &params,
            false,
        )
        .await?;
    let indices = dataset.load_indices_by_name("fts").await?;
    let uuid = indices[0].uuid;
    let partition = indices[0]
        .files
        .as_ref()
        .unwrap()
        .iter()
        .find_map(|f| {
            f.path
                .strip_prefix("part_")?
                .strip_suffix("_docs.lance")?
                .parse()
                .ok()
        })
        .expect("index contains a docs file");
    let field = dataset.schema().field("id").unwrap();
    let payload = Payload {
        field: Field::from(field),
        id: field.id,
        dataset: Arc::new(dataset),
        files: PayloadFiles {
            indices: Arc::new(indices),
            segments: vec![0],
        },
    };
    Ok((payload, uuid, partition, backing))
}

#[tokio::test]
async fn undeclared_column_withdraws_the_whole_document_file() -> Result<()> {
    let (mut payload, uuid, partition, _) = fixture_with_columns(12, &["id", "tag"], false).await?;
    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    let metrics = Arc::new(CoveringMetrics::default());
    let stage = CoveringOutput::new(&pool, &metrics);
    let all_fields = payload.files.indices[0].covering_fields.clone();
    let partial = vec![payload.id];
    Arc::make_mut(&mut payload.files.indices)[0].covering_fields = partial.clone();
    assert!(
        payload
            .read(uuid, partition, &[0], &pool, &metrics, &stage)
            .await?
            .is_none()
    );

    Arc::make_mut(&mut payload.files.indices)[0].covering_fields = all_fields;
    for _ in 0..2 {
        assert!(
            payload
                .read(uuid, partition, &[0], &pool, &metrics, &stage)
                .await?
                .is_some()
        );
    }
    assert_eq!(metrics.fills.value(), 1);
    Arc::make_mut(&mut payload.files.indices)[0].covering_fields = partial;
    assert!(
        payload
            .read(uuid, partition, &[0], &pool, &metrics, &stage)
            .await?
            .is_none()
    );

    let segment = &payload.files.indices[0];
    let source = LanceIndexStore::from_dataset_for_existing(&payload.dataset, segment).await?;
    let index = InvertedIndex::load(Arc::new(source), None, &LanceCache::no_cache())
        .in_domain_of_version(segment.index_version as u32)
        .await?;
    let dest = LanceIndexStore::from_dataset_for_new(&payload.dataset, &Uuid::new_v4())?;
    let delete = RowAddrRemap::direct([(0, None)].into());
    index
        .remap_with_columns((&delete).into(), &dest, &segment.covering_fields)
        .await?;
    let docs = dest
        .open_index_file(&format!("part_{partition}_docs.lance"))
        .await?;
    assert_eq!(docs.num_rows(), 11);
    assert_eq!(docs.schema().fields.len(), 2);
    assert!(!docs.schema().metadata.contains_key("covering_field_ids"));
    Ok(())
}

#[rstest::rstest]
#[tokio::test]
async fn remap_preserves_covering_values_and_source_with_and_without_deletions(
    #[values(false, true)] stable_row_ids: bool,
) -> Result<()> {
    let (payload, _, partition, _) = fixture_with_columns(3, &["id"], stable_row_ids).await?;
    let segment = &payload.files.indices[0];
    let source = LanceIndexStore::from_dataset_for_existing(&payload.dataset, segment).await?;
    let path = format!("part_{partition}_docs.lance");
    let original = source.open_index_file(&path).await?;
    let snapshot = &original.schema().metadata[COVERING_SOURCE];
    let field_ids = &original.schema().metadata["covering_field_ids"];
    let identity = InvertedIndexPlugin::identity_column_for_version(segment.index_version as u32);
    let index = InvertedIndex::load(Arc::new(source), None, &LanceCache::no_cache())
        .in_domain_of_version(segment.index_version as u32)
        .await?;
    for delete_middle in [false, true] {
        let dest = LanceIndexStore::from_dataset_for_new(&payload.dataset, &Uuid::new_v4())?;
        let mapping = RowAddrRemap::direct(
            [
                (0, Some(2)),
                (1, (!delete_middle).then_some(0)),
                (2, Some(1)),
            ]
            .into(),
        );
        index
            .remap_with_columns((&mapping).into(), &dest, &segment.covering_fields)
            .await?;

        let docs = dest.open_index_file(&path).await?;
        assert_eq!(docs.schema().metadata.get(COVERING_SOURCE), Some(snapshot));
        assert_eq!(
            docs.schema().metadata.get("covering_field_ids"),
            Some(field_ids)
        );
        let batch = docs.read_range(0..docs.num_rows(), None).await?;
        let addresses = batch[identity].as_primitive::<UInt64Type>().values();
        let values = batch["id"].as_string::<i32>();
        let mut pairs: Vec<_> = addresses.iter().copied().zip(values.iter()).collect();
        pairs.sort_unstable();
        let mut expected = vec![(1, Some("winner-2")), (2, Some("winner-0"))];
        if !delete_middle {
            expected.insert(0, (0, Some("winner-1")));
        }
        assert_eq!(pairs, expected);
    }
    Ok(())
}

#[tokio::test]
async fn cloud_points_fill_on_reuse_and_drain_on_cancel() -> Result<()> {
    let (payload, uuid, partition, backing) = fixture(12).await?;
    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    let metrics = Arc::new(CoveringMetrics::default());
    let offsets: Vec<u64> = (0..12).collect();
    let stage = CoveringOutput::new(&pool, &metrics);
    let first = payload
        .read(uuid, partition, &offsets, &pool, &metrics, &stage)
        .await?
        .unwrap();
    assert_eq!(metrics.fills.value(), 0);
    assert_eq!(metrics.demand_rows.value(), offsets.len());
    let second = payload
        .read(uuid, partition, &offsets, &pool, &metrics, &stage)
        .await?
        .unwrap();
    assert_eq!(metrics.fills.value(), 1);
    assert_eq!(first, second);
    drop(stage);
    assert_eq!(pool.reserved(), 0);

    // Delay actual object reads at the point offsets. Cancelling a query stops
    // further launches and retains coverage for the four already-issued reads.
    payload.dataset.session.set_index_cache_capacity(0)?;
    backing.config_mut(|c| c.wait_get_per_call = Duration::from_millis(60));
    let stage = CoveringOutput::new(&pool, &metrics);
    let mut reading = Box::pin(payload.read(uuid, partition, &offsets, &pool, &metrics, &stage));
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            res = &mut reading => panic!("all points finished before cancellation: {res:?}"),
            _ = async {
                while pool.reserved() < 4096 { tokio::task::yield_now().await; }
            } => {}
        }
    })
    .await
    .unwrap();
    drop(reading);
    assert_eq!(pool.reserved(), 4096);
    tokio::time::timeout(Duration::from_secs(5), async {
        while pool.reserved() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    Ok(())
}

#[tokio::test]
async fn covering_match_keeps_locations_charged_to_the_callers_pool() -> Result<()> {
    let (payload, uuid, partition, _) = fixture(1).await?;
    let plan = payload
        .dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("rare".into()))?
        .project(&["id"])?
        .limit(Some(1), None)?
        .create_plan()
        .await?;
    // Inspect the scanner's native Match output before the covering projection
    // consumes its document locations and discards them from the public batch.
    let mut leaf = plan.as_ref();
    while !leaf.is::<MatchQueryExec>() {
        leaf = leaf.children()[0].as_ref();
    }
    assert!(leaf.schema().column_with_name(FTS_DOC_LOCATION).is_some());
    let run = async |pool: Arc<dyn MemoryPool>| {
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool)
            .build_arc()?;
        let context = Arc::new(TaskContext::default().with_runtime(runtime));
        leaf.execute(0, context)?.try_collect::<Vec<_>>().await
    };
    let pool = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let [batch]: [RecordBatch; 1] = run(pool.clone()).await?.try_into().unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch[ROW_ADDR].as_primitive::<UInt64Type>().value(0), 0);
    assert_eq!(fts_doc_location(&batch, 0)?, Some((uuid, partition, 0)));
    let locations = batch[FTS_DOC_LOCATION].clone();
    drop(batch);
    assert!(pool.reserved() >= locations.as_fixed_size_binary().value_data().len());
    drop(locations);
    assert_eq!(pool.reserved(), 0);

    // The same plan now sees a different pool at execution time.
    let tight = Arc::new(GreedyMemoryPool::new(1));
    let err = run(tight.clone()).await.unwrap_err();
    assert!(
        matches!(err.find_root(), DataFusionError::ResourcesExhausted(_)),
        "{err}"
    );
    assert_eq!(tight.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn large_cloud_winner_pages_take_in_rank_order() -> Result<()> {
    let (payload, _, _, _) = fixture(128).await?;
    let ds = &payload.dataset;
    let run = |query: &'static str, k: i64| async move {
        let mut scan = ds.scan();
        scan.full_text_search(FullTextSearchQuery::new(query.into()))
            .unwrap()
            .with_row_id()
            .project(&["id", "_score"])
            .unwrap()
            .limit(Some(k), None)
            .unwrap()
            .batch_size(8)
            .strict_batch_size(true);
        let plan = scan.create_plan().await.unwrap();
        let batches =
            datafusion_physical_plan::collect(plan.clone(), Arc::new(TaskContext::default()))
                .await
                .unwrap();
        let result = arrow_select::concat::concat_batches(&plan.schema(), &batches).unwrap();
        let mut plan: &dyn ExecutionPlan = plan.as_ref();
        while !plan.is::<FtsCoveringExec>() {
            plan = plan.children()[0].as_ref();
        }
        let metrics = &plan.downcast_ref::<FtsCoveringExec>().unwrap().metrics;
        (
            result,
            metrics.take_rows.value(),
            metrics.demand_rows.value(),
        )
    };

    // Two accesses at ample capacity populate the encoded field.
    run("match", 10).await;
    run("match", 10).await;
    let (resident, taken, demand) = run("match", 128).await;
    assert_eq!(resident.num_rows(), 128);
    assert_eq!((taken, demand), (0, 0));

    ds.session.set_index_cache_capacity(512)?;
    let (from_table, taken, demand) = run("match", 128).await;
    assert_eq!(from_table, resident);
    assert_eq!((taken, demand), (128, 0));
    let (small, taken, demand) = run("rare", 128).await;
    assert_eq!(small.num_rows(), 1);
    assert_eq!((taken, demand), (0, 1));
    Ok(())
}

#[tokio::test]
async fn cloud_take_preserves_the_ranked_page_before_strict_output_batching() -> Result<()> {
    use datafusion::prelude::SessionConfig;

    const ROWS: usize = 16_384;
    let (payload, _, _, _) = fixture(ROWS).await?;
    payload.dataset.session.set_index_cache_capacity(0)?;
    let mut scan = payload.dataset.scan();
    scan.full_text_search(FullTextSearchQuery::new("match".into()))?
        .with_row_id()
        .project(&["id", "_score"])?
        .limit(Some(ROWS as i64), None)?
        .batch_size(64)
        .strict_batch_size(true);
    let plan = scan.create_plan().await?;
    let mut node = plan.as_ref();
    while !node.is::<FtsCoveringExec>() {
        node = node.children()[0].as_ref();
    }
    let covering = node.downcast_ref::<FtsCoveringExec>().unwrap();
    let context = Arc::new(
        TaskContext::default().with_session_config(SessionConfig::default().with_batch_size(64)),
    );
    // Inspect the ordinary Take output before the scanner enforces the 64-row
    // delivery size. This ordered read joins once per input batch of ranked keys.
    let mut taken = covering.execute(0, context)?;
    let page = taken.try_next().await?.unwrap();
    assert_eq!(page.num_rows(), ROWS);
    assert!(taken.try_next().await?.is_none());
    assert_eq!(covering.metrics.take_rows.value(), ROWS);
    assert_eq!(covering.metrics.demand_rows.value(), 0);
    Ok(())
}
