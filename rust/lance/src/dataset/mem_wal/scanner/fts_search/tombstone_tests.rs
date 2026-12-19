// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Public-API regression tests ensuring `LsmScanner` full-text search drops
//! tombstone rows when querying string primary-key columns.

use std::sync::Arc;
use std::time::Duration;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{
    ArrayRef, Int64Array, LargeStringArray, RecordBatch, RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use lance_core::datatypes::{LANCE_UNENFORCED_PRIMARY_KEY, LANCE_UNENFORCED_PRIMARY_KEY_POSITION};
use lance_index::IndexType;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::query::{
    BooleanQuery, FtsQuery, MatchQuery, MultiMatchQuery, Occur,
};
use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;
use rstest::rstest;
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::mem_wal::scanner::LsmScanner;
use crate::dataset::mem_wal::{DatasetMemWalExt, ShardWriterConfig};
use crate::index::DatasetIndexExt;

fn string_array(data_type: &DataType, values: &[&str]) -> ArrayRef {
    match data_type {
        DataType::Utf8 => Arc::new(StringArray::from(values.to_vec())),
        DataType::LargeUtf8 => Arc::new(LargeStringArray::from(values.to_vec())),
        other => panic!("unexpected string PK type: {other:?}"),
    }
}

fn read_strings(batch: &RecordBatch, column: &str, data_type: &DataType) -> Vec<String> {
    let array = batch.column_by_name(column).unwrap();
    match data_type {
        DataType::Utf8 => array
            .as_string::<i32>()
            .iter()
            .map(|value| value.unwrap().to_string())
            .collect(),
        DataType::LargeUtf8 => array
            .as_string::<i64>()
            .iter()
            .map(|value| value.unwrap().to_string())
            .collect(),
        other => panic!("unexpected string PK type: {other:?}"),
    }
}

fn single_pk_schema(data_type: &DataType, nullable_payload: bool) -> Arc<ArrowSchema> {
    let id_field = Field::new("id", data_type.clone(), false)
        .with_metadata([(LANCE_UNENFORCED_PRIMARY_KEY.to_string(), "true".to_string())].into());
    Arc::new(ArrowSchema::new(vec![
        id_field,
        Field::new("v", DataType::Int64, nullable_payload),
        Field::new("txt", DataType::Utf8, true),
    ]))
}

fn single_pk_batch(schema: &Arc<ArrowSchema>, rows: &[(&str, i64, &str)]) -> RecordBatch {
    let data_type = schema.field(0).data_type();
    let ids: Vec<&str> = rows.iter().map(|(id, _, _)| *id).collect();
    let vals: Vec<i64> = rows.iter().map(|(_, v, _)| *v).collect();
    let txts: Vec<&str> = rows.iter().map(|(_, _, txt)| *txt).collect();
    RecordBatch::try_new(
        schema.clone(),
        vec![
            string_array(data_type, &ids),
            Arc::new(Int64Array::from(vals)),
            Arc::new(StringArray::from(txts)),
        ],
    )
    .unwrap()
}

fn single_pk_keys(data_type: &DataType, ids: &[&str]) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        data_type.clone(),
        false,
    )]));
    RecordBatch::try_new(schema, vec![string_array(data_type, ids)]).unwrap()
}

async fn setup_single_pk_dataset(
    prefix: &str,
    data_type: &DataType,
    indexed_pk: bool,
    indexed_txt: bool,
    nullable_payload: bool,
) -> (Arc<Dataset>, Arc<ArrowSchema>, Uuid) {
    let uri = format!("shared-memory://{prefix}-{}/", Uuid::new_v4().simple());
    let schema = single_pk_schema(data_type, nullable_payload);
    let base_batch = single_pk_batch(
        &schema,
        &[("alpha", 1, "hello world"), ("beta", 2, "beta doc")],
    );
    let reader = RecordBatchIterator::new(vec![Ok(base_batch)], schema.clone());
    let mut dataset = Dataset::write(reader, &uri, None).await.unwrap();

    if indexed_pk {
        dataset
            .create_index(
                &["id"],
                IndexType::Inverted,
                Some("id_fts".to_string()),
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }
    if indexed_txt {
        dataset
            .create_index(
                &["txt"],
                IndexType::Inverted,
                Some("txt_fts".to_string()),
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }

    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    (Arc::new(dataset), schema, Uuid::new_v4())
}

async fn latest_scanner(
    dataset: &Arc<Dataset>,
    shard: Uuid,
    memtables: Option<crate::dataset::mem_wal::scanner::InMemoryMemTables>,
) -> LsmScanner {
    let scanner = LsmScanner::latest(dataset.clone()).await.unwrap();
    match memtables {
        Some(refs) => scanner.with_in_memory_memtables(shard, refs),
        None => scanner,
    }
}

fn fast_writer_config(shard: Uuid) -> ShardWriterConfig {
    ShardWriterConfig::new(shard).with_max_wal_flush_interval(Duration::from_millis(10))
}

#[rstest]
#[case::utf8_indexed_non_null_active(DataType::Utf8, true, false, false)]
#[case::utf8_indexed_non_null_flushed(DataType::Utf8, true, false, true)]
#[case::utf8_unindexed_nullable_active(DataType::Utf8, false, true, false)]
#[case::utf8_unindexed_nullable_flushed(DataType::Utf8, false, true, true)]
#[case::large_utf8_indexed_nullable_active(DataType::LargeUtf8, true, true, false)]
#[case::large_utf8_unindexed_non_null_flushed(DataType::LargeUtf8, false, false, true)]
#[tokio::test]
async fn utf8_and_large_utf8_pk_tombstones_filtered(
    #[case] data_type: DataType,
    #[case] indexed_pk: bool,
    #[case] nullable_payload: bool,
    #[case] flushed: bool,
) {
    let (dataset, schema, shard) = setup_single_pk_dataset(
        "fts_pk_tombstone_matrix",
        &data_type,
        indexed_pk,
        false,
        nullable_payload,
    )
    .await;

    let writer = dataset
        .mem_wal_writer(shard, fast_writer_config(shard))
        .await
        .unwrap();
    writer
        .put(vec![single_pk_batch(
            &schema,
            &[("gamma", 3, "gamma doc"), ("delta", 4, "delta doc")],
        )])
        .await
        .unwrap();
    writer
        .delete(vec![single_pk_keys(&data_type, &["alpha", "delta"])])
        .await
        .unwrap();

    let (writer_guard, memtables) = if flushed {
        writer.close().await.unwrap();
        (None, None)
    } else {
        let refs = writer.in_memory_memtable_refs().await.unwrap();
        (Some(writer), Some(refs))
    };

    for deleted_id in ["alpha", "delta"] {
        let query = FullTextSearchQuery::new(deleted_id.to_string())
            .with_column("id".to_string())
            .unwrap();
        let batch = latest_scanner(&dataset, shard, memtables.clone())
            .await
            .full_text_search(query.clone())
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            batch.num_rows(),
            0,
            "deleted PK '{deleted_id}' leaked through FTS (type={data_type:?}, indexed={indexed_pk}, nullable={nullable_payload}, flushed={flushed})"
        );
        let count = latest_scanner(&dataset, shard, memtables.clone())
            .await
            .full_text_search(query)
            .unwrap()
            .count_rows()
            .await
            .unwrap();
        assert_eq!(count, 0);
    }

    let plain = latest_scanner(&dataset, shard, memtables)
        .await
        .try_into_batch()
        .await
        .unwrap();
    let mut live_ids = read_strings(&plain, "id", &data_type);
    live_ids.sort();
    assert_eq!(live_ids, vec!["beta", "gamma"]);
    drop(writer_guard);
}

#[rstest]
#[tokio::test]
async fn pk_tombstone_query_shapes_and_limit_refill(#[values(false, true)] flushed: bool) {
    let data_type = DataType::Utf8;
    let (dataset, schema, shard) =
        setup_single_pk_dataset("fts_pk_tombstone_shapes", &data_type, true, true, false).await;

    let writer = dataset
        .mem_wal_writer(shard, fast_writer_config(shard))
        .await
        .unwrap();
    writer
        .put(vec![single_pk_batch(
            &schema,
            &[("gamma", 3, "gamma doc"), ("delta", 4, "delta doc")],
        )])
        .await
        .unwrap();
    writer
        .delete(vec![single_pk_keys(&data_type, &["alpha", "delta"])])
        .await
        .unwrap();

    let (writer_guard, memtables) = if flushed {
        writer.close().await.unwrap();
        (None, None)
    } else {
        let refs = writer.in_memory_memtable_refs().await.unwrap();
        (Some(writer), Some(refs))
    };

    // Boost deleted "alpha" above same-tier live "gamma" so limit(1) pins within-tier prefilter refill.
    let boosted_query = FullTextSearchQuery::new_query(FtsQuery::Boolean(BooleanQuery::new(vec![
        (
            Occur::Should,
            MatchQuery::new("alpha".to_string())
                .with_column(Some("id".to_string()))
                .with_boost(10.0)
                .into(),
        ),
        (
            Occur::Should,
            MatchQuery::new("gamma".to_string())
                .with_column(Some("id".to_string()))
                .with_boost(1.0)
                .into(),
        ),
    ])));
    let limited = latest_scanner(&dataset, shard, memtables.clone())
        .await
        .full_text_search(boosted_query)
        .unwrap()
        .limit(Some(1), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(read_strings(&limited, "id", &data_type), vec!["gamma"]);

    // MultiMatch across PK and non-PK columns must still drop tombstones from the PK arm.
    let multi_match = FullTextSearchQuery::new_query(FtsQuery::MultiMatch(
        MultiMatchQuery::try_new(
            "alpha".to_string(),
            vec!["id".to_string(), "txt".to_string()],
        )
        .unwrap(),
    ));
    let multi_batch = latest_scanner(&dataset, shard, memtables.clone())
        .await
        .full_text_search(multi_match)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(multi_batch.num_rows(), 0);

    // BooleanQuery MUST over PK column drops tombstones.
    let bool_query = FullTextSearchQuery::new_query(FtsQuery::Boolean(BooleanQuery::new(vec![(
        Occur::Must,
        MatchQuery::new("alpha".to_string())
            .with_column(Some("id".to_string()))
            .into(),
    )])));
    let bool_batch = latest_scanner(&dataset, shard, memtables.clone())
        .await
        .full_text_search(bool_query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(bool_batch.num_rows(), 0);

    // Combining user .filter(...) with PK FTS keeps NOT _tombstone folded.
    let filtered_query = FullTextSearchQuery::new("alpha".to_string())
        .with_column("id".to_string())
        .unwrap();
    let filtered_batch = latest_scanner(&dataset, shard, memtables)
        .await
        .full_text_search(filtered_query)
        .unwrap()
        .filter("id = 'alpha'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(filtered_batch.num_rows(), 0);

    // Delete then re-insert must return the resurrected live row.
    let (resurrect_writer, resurrect_memtables) = if flushed {
        let writer = dataset
            .mem_wal_writer(shard, fast_writer_config(shard))
            .await
            .unwrap();
        writer
            .put(vec![single_pk_batch(&schema, &[("alpha", 10, "reborn")])])
            .await
            .unwrap();
        writer.close().await.unwrap();
        (None, None)
    } else {
        let writer = writer_guard.unwrap();
        writer
            .put(vec![single_pk_batch(&schema, &[("alpha", 10, "reborn")])])
            .await
            .unwrap();
        let refs = writer.in_memory_memtable_refs().await.unwrap();
        (Some(writer), Some(refs))
    };

    let reborn_query = FullTextSearchQuery::new("alpha".to_string())
        .with_column("id".to_string())
        .unwrap();
    let reborn = latest_scanner(&dataset, shard, resurrect_memtables)
        .await
        .full_text_search(reborn_query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(read_strings(&reborn, "id", &data_type), vec!["alpha"]);
    assert_eq!(
        reborn
            .column_by_name("v")
            .unwrap()
            .as_primitive::<Int64Type>()
            .values()
            .to_vec(),
        vec![10]
    );
    drop(resurrect_writer);
}

#[rstest]
#[tokio::test]
async fn composite_pk_string_component_tombstone_filtered(#[values(false, true)] flushed: bool) {
    let uri = format!(
        "shared-memory://fts-composite-pk-tombstone-{}/",
        Uuid::new_v4().simple()
    );
    let tenant_field = Field::new("tenant", DataType::Utf8, false).with_metadata(
        [
            (LANCE_UNENFORCED_PRIMARY_KEY.to_string(), "true".to_string()),
            (
                LANCE_UNENFORCED_PRIMARY_KEY_POSITION.to_string(),
                "1".to_string(),
            ),
        ]
        .into(),
    );
    let id_field = Field::new("id", DataType::Int64, false).with_metadata(
        [
            (LANCE_UNENFORCED_PRIMARY_KEY.to_string(), "true".to_string()),
            (
                LANCE_UNENFORCED_PRIMARY_KEY_POSITION.to_string(),
                "2".to_string(),
            ),
        ]
        .into(),
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        tenant_field,
        id_field,
        Field::new("v", DataType::Int64, false),
    ]));
    let base_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["alpha", "bravo", "bravo"])),
            Arc::new(Int64Array::from(vec![1, 1, 2])),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(base_batch)], schema);
    let mut dataset = Dataset::write(reader, &uri, None).await.unwrap();
    dataset
        .create_index(
            &["tenant"],
            IndexType::Inverted,
            Some("tenant_fts".to_string()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    let dataset = Arc::new(dataset);
    let shard = Uuid::new_v4();

    let writer = dataset
        .mem_wal_writer(shard, fast_writer_config(shard))
        .await
        .unwrap();
    let delete_keys = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            Field::new("tenant", DataType::Utf8, false),
            Field::new("id", DataType::Int64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["bravo"])),
            Arc::new(Int64Array::from(vec![1])),
        ],
    )
    .unwrap();
    writer.delete(vec![delete_keys]).await.unwrap();

    let (writer_guard, memtables) = if flushed {
        writer.close().await.unwrap();
        (None, None)
    } else {
        let refs = writer.in_memory_memtable_refs().await.unwrap();
        (Some(writer), Some(refs))
    };

    let query = FullTextSearchQuery::new("bravo".to_string())
        .with_column("tenant".to_string())
        .unwrap();
    let batch = latest_scanner(&dataset, shard, memtables.clone())
        .await
        .full_text_search(query.clone())
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        read_strings(&batch, "tenant", &DataType::Utf8),
        vec!["bravo"]
    );
    assert_eq!(
        batch
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int64Type>()
            .values()
            .to_vec(),
        vec![2]
    );
    assert_eq!(
        batch
            .column_by_name("v")
            .unwrap()
            .as_primitive::<Int64Type>()
            .values()
            .to_vec(),
        vec![30]
    );

    let count = latest_scanner(&dataset, shard, memtables)
        .await
        .full_text_search(query)
        .unwrap()
        .count_rows()
        .await
        .unwrap();
    assert_eq!(count, 1);
    drop(writer_guard);
}
