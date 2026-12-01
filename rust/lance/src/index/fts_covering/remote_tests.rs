// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow_array::{RecordBatchIterator, StringArray};
use datafusion::execution::memory_pool::UnboundedMemoryPool;
use lance_index::{IndexType, scalar::InvertedIndexParams};
use lance_io::object_store::{ObjectStoreParams, uri_to_url};
use object_store::{memory::InMemory, throttle::ThrottledStore};
use std::time::Duration;

use crate::{dataset::WriteParams, index::DatasetIndexExt};

#[tokio::test]
async fn cloud_points_fill_on_reuse_and_drain_on_cancel() -> Result<()> {
    let uri = "s3://example-bucket/remote-covering-test";
    let backing = Arc::new(ThrottledStore::new(InMemory::new(), Default::default()));
    #[allow(deprecated)]
    let store = ObjectStoreParams {
        object_store: Some((backing.clone(), uri_to_url(uri)?)),
        block_size: Some(64),
        ..Default::default()
    };
    let batch = RecordBatch::try_from_iter([
        (
            "text",
            Arc::new(StringArray::from(vec!["match"; 12])) as ArrayRef,
        ),
        (
            "id",
            Arc::new(StringArray::from_iter_values(
                (0..12).map(|i| format!("winner-{i}")),
            )) as ArrayRef,
        ),
    ])?;
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams {
            store_params: Some(store),
            commit_handler: Some(Arc::new(
                lance_table::io::commit::ConditionalPutCommitHandler,
            )),
            ..Default::default()
        }),
    )
    .await?;
    let mut params = InvertedIndexParams::default();
    params.covering_columns.push("id".into());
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
