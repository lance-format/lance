use std::collections::HashMap;
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{Arc, Mutex};
use std::vec;

use crate::dataset::builder::DatasetBuilder;
use crate::dataset::cleanup::CleanupPolicyBuilder;
use crate::dataset::transaction::{Operation, Transaction, UpdateMode, UpdatedFragmentOffsets};
use crate::dataset::{
    ColumnAlteration, MergeInsertBuilder, NewColumnTransform, ReadParams, TRANSACTIONS_DIR,
    UncommittedMergeInsert, UpdateBuilder, WhenMatched, write_manifest_file,
};
use crate::io::StorageParams;
use crate::session::Session;
use crate::{Dataset, Result};
use lance_file::version::LanceFileVersion;
use lance_io::storage::Path;
use lance_table::feature_flags::{
    FLAG_COVERED_INDEX_METADATA, FLAG_INDEPENDENT_COVERING_FIELDS, FLAG_INDEX_MINOR_VERSIONS,
    FLAG_ROW_ADDR_INDICES,
};
use lance_table::format::{IndexMetadata, Manifest, Transaction as ManifestTransaction};
use lance_table::io::commit::{
    CommitError, CommitHandler, ConditionalPutCommitHandler, ManifestLocation,
    ManifestNamingScheme, ManifestWriter,
};
use lance_table::transaction::action::{
    Action, AddDataFile, AddField, AddFragment, AddFragmentParts, CompositeOperation, FieldRef,
    Ref, UserStep,
};
use roaring::RoaringBitmap;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::Notify;
use uuid::Uuid;

use crate::dataset::write::{CommitBuilder, InsertBuilder, WriteMode, WriteParams};
use crate::index::DatasetIndexExt;
use crate::utils::test::{AmbiguousCommitHandler, AmbiguousFailure};
use arrow_array::Array;
use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{
    Int32Array, Int64Array, RecordBatchIterator, StringArray, StructArray, record_batch,
    types::{Int32Type, Int64Type},
};
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
use lance_core::Error;
use lance_core::datatypes::{Field as LanceCoreField, FieldId, LogicalType, Schema as LanceSchema};
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::{TempDir, TempStrDir};
use lance_core::{ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION};
use lance_datagen::{BatchCount, RowCount, array};
use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy};

use crate::datafusion::LanceTableProvider;
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::prelude::SessionContext;
use futures::{StreamExt, TryStreamExt};
use lance_datafusion::udf::register_functions;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_io::utils::tracking_store::IoStats;

#[tokio::test]
async fn test_read_transaction_properties() {
    const LANCE_COMMIT_MESSAGE_KEY: &str = "__lance_commit_message";
    // Create a test dataset
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("value", DataType::Utf8, false),
    ]));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
        ],
    )
    .unwrap();

    let test_uri = TempStrDir::default();

    // Create WriteParams with properties
    let mut properties1 = HashMap::new();
    properties1.insert(
        LANCE_COMMIT_MESSAGE_KEY.to_string(),
        "First commit".to_string(),
    );
    properties1.insert("custom_prop".to_string(), "custom_value".to_string());

    let write_params = WriteParams {
        transaction_properties: Some(Arc::new(properties1)),
        ..Default::default()
    };

    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
        &test_uri,
        Some(write_params),
    )
    .await
    .unwrap();

    let transaction = dataset.read_transaction_by_version(1).await.unwrap();
    assert!(transaction.is_some());
    let props = transaction.unwrap().transaction_properties.unwrap();
    assert_eq!(props.len(), 2);
    assert_eq!(
        props.get(LANCE_COMMIT_MESSAGE_KEY),
        Some(&"First commit".to_string())
    );
    assert_eq!(props.get("custom_prop"), Some(&"custom_value".to_string()));

    let mut properties2 = HashMap::new();
    properties2.insert(
        LANCE_COMMIT_MESSAGE_KEY.to_string(),
        "Second commit".to_string(),
    );
    properties2.insert("another_prop".to_string(), "another_value".to_string());

    let write_params = WriteParams {
        transaction_properties: Some(Arc::new(properties2)),
        mode: WriteMode::Append,
        ..Default::default()
    };

    let batch2 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![4, 5])),
            Arc::new(StringArray::from(vec!["d", "e"])),
        ],
    )
    .unwrap();

    let mut dataset = dataset;
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch2)], schema.clone()),
            Some(write_params),
        )
        .await
        .unwrap();

    let transaction = dataset.read_transaction_by_version(2).await.unwrap();
    assert!(transaction.is_some());
    let props = transaction.unwrap().transaction_properties.unwrap();
    assert_eq!(props.len(), 2);
    assert_eq!(
        props.get(LANCE_COMMIT_MESSAGE_KEY),
        Some(&"Second commit".to_string())
    );
    assert_eq!(
        props.get("another_prop"),
        Some(&"another_value".to_string())
    );

    let transaction = dataset.read_transaction_by_version(1).await.unwrap();
    assert!(transaction.is_some());
    let props = transaction.unwrap().transaction_properties.unwrap();
    assert_eq!(props.len(), 2);
    assert_eq!(
        props.get(LANCE_COMMIT_MESSAGE_KEY),
        Some(&"First commit".to_string())
    );
    assert_eq!(props.get("custom_prop"), Some(&"custom_value".to_string()));

    let result = dataset.read_transaction_by_version(999).await;
    assert!(result.is_err());
}

#[tokio::test]
async fn test_session_store_registry() {
    // Create a session
    let session = Arc::new(Session::default());
    let registry = session.store_registry();
    assert!(registry.active_stores().is_empty());

    // Create a dataset with memory store
    let write_params = WriteParams {
        session: Some(session.clone()),
        ..Default::default()
    };
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            false,
        )])),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
    )
    .unwrap();
    let dataset = InsertBuilder::new("memory://test")
        .with_params(&write_params)
        .execute(vec![batch.clone()])
        .await
        .unwrap();

    // Assert there is one active store.
    assert_eq!(registry.active_stores().len(), 1);

    // If we create another dataset also in memory, it should re-use the
    // existing store.
    let dataset2 = InsertBuilder::new("memory://test2")
        .with_params(&write_params)
        .execute(vec![batch.clone()])
        .await
        .unwrap();
    assert_eq!(registry.active_stores().len(), 1);
    assert!(
        dataset
            .table_state
            .storage
            .same_backend(&dataset2.table_state.storage)
    );

    // If we create another with **different parameters**, it should create a new store.
    let write_params2 = WriteParams {
        session: Some(session.clone()),
        store_params: Some(StorageParams {
            block_size: Some(10_000),
            ..Default::default()
        }),
        ..Default::default()
    };
    let dataset3 = InsertBuilder::new("memory://test3")
        .with_params(&write_params2)
        .execute(vec![batch.clone()])
        .await
        .unwrap();
    assert_eq!(registry.active_stores().len(), 2);
    assert!(
        !dataset
            .table_state
            .storage
            .same_backend(&dataset3.table_state.storage)
    );

    // Remove both datasets
    drop(dataset3);
    assert_eq!(registry.active_stores().len(), 1);
    drop(dataset2);
    drop(dataset);
    assert_eq!(registry.active_stores().len(), 0);
}

/// A transaction as a future Lance might write it: the `operation` oneof holds
/// a field number this version does not know. 199 is the top of the reserved
/// operation range, the number least likely to be assigned; if it ever is, the
/// `Unknown` assertions in these tests fail and a new number must be picked.
#[derive(Clone, PartialEq, prost::Message)]
struct FutureTransaction {
    #[prost(uint64, tag = "1")]
    read_version: u64,
    #[prost(string, tag = "2")]
    uuid: String,
    #[prost(message, optional, tag = "199")]
    future_operation: Option<()>,
}

fn future_transaction(uuid: &str) -> FutureTransaction {
    FutureTransaction {
        read_version: 1,
        uuid: uuid.to_string(),
        future_operation: Some(()),
    }
}

/// Rewrite the latest manifest of `dataset` in place so its inline transaction
/// section holds `inline_tx`, stored in the deprecated field 21 if
/// `deprecated_field` is set and in field 23 otherwise.
async fn rewrite_inline_transaction(
    dataset: &Dataset,
    inline_tx: &impl prost::Message,
    deprecated_field: bool,
) {
    use lance_file::format::{MAGIC, MAJOR_VERSION, MINOR_VERSION};
    use lance_io::object_writer::ObjectWriter;
    use lance_io::traits::{WriteExt, Writer};
    use lance_table::format::pb;

    assert!(dataset.manifest.index_section.is_none());
    let path = &dataset.manifest_location().path;
    let mut writer = ObjectWriter::new(dataset.table_state.storage.as_ref(), path)
        .await
        .unwrap();
    let tx_pos = writer.write_protobuf(inline_tx).await.unwrap() as u64;
    let mut manifest = pb::Manifest::from(dataset.manifest.as_ref());
    if deprecated_field {
        manifest.transaction_section = None;
        manifest.transaction_section_deprecated = Some(tx_pos);
    } else {
        manifest.transaction_section = Some(tx_pos);
        manifest.transaction_section_deprecated = None;
    }
    let pos = writer.write_protobuf(&manifest).await.unwrap();
    writer
        .write_magics(pos, MAJOR_VERSION, MINOR_VERSION, MAGIC)
        .await
        .unwrap();
    Writer::shutdown(&mut writer).await.unwrap();
}

async fn two_version_dataset(uri: &str) -> Dataset {
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    let dataset = lance_datagen::gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_dataset(uri, FragmentCount::from(1), FragmentRowCount::from(10))
        .await
        .unwrap();
    let batch = lance_datagen::gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_batch_rows(RowCount::from(10))
        .unwrap();
    InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap()
}

#[tokio::test]
async fn test_open_version_with_unknown_operation() {
    let test_uri = TempStrDir::default();
    let dataset = two_version_dataset(&test_uri).await;
    rewrite_inline_transaction(&dataset, &future_transaction("future"), false).await;

    let dataset = Dataset::open(&test_uri).await.unwrap();
    assert_eq!(dataset.version().version, 2);
    let tx = dataset.read_transaction().await.unwrap().unwrap();
    assert!(matches!(tx.operation, Operation::Unknown { .. }));
    assert_eq!(tx.uuid, "future");
    let page = dataset.transaction_history(1, None, &[]).await.unwrap();
    assert_eq!(page.entries[0].operation.as_deref(), Some("Unknown"));

    // It can be neither re-encoded nor committed.
    assert!(lance_table::format::pb::Transaction::try_from(&tx).is_err());
    assert!(
        CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(tx)
            .await
            .is_err()
    );

    // A concurrent writer cannot tell what the unknown operation touched, so
    // it must not commit over it.
    let stale = dataset.checkout_version(1).await.unwrap();
    let append = Transaction::new(1, Operation::Append { fragments: vec![] }, None);
    let err = CommitBuilder::new(Arc::new(stale))
        .execute(append)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::IncompatibleTransaction { .. }),
        "unexpected error: {err:?}"
    );
}

#[tokio::test]
async fn test_inline_transaction_written_to_new_field() {
    use lance_table::format::pb;
    use prost::Message;

    // Lance v1.0-v11.0 fail to open a version whose field 21 holds an
    // operation they don't know, so it must never be written again.
    let test_uri = TempStrDir::default();
    let dataset = two_version_dataset(&test_uri).await;
    let bytes = dataset
        .table_state
        .storage
        .read_one_all(&dataset.manifest_location().path)
        .await
        .unwrap();
    let footer = &bytes[bytes.len() - 16..];
    let pos = u64::from_le_bytes(footer[..8].try_into().unwrap()) as usize;
    let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
    let manifest = pb::Manifest::decode(&bytes[pos + 4..pos + 4 + len]).unwrap();
    assert!(manifest.transaction_section_deprecated.is_none());
    assert!(manifest.transaction_section.is_some());
}

#[tokio::test]
async fn test_read_inline_transaction_from_deprecated_field() {
    use lance_table::format::pb;

    let test_uri = TempStrDir::default();
    let dataset = two_version_dataset(&test_uri).await;
    let expected = dataset.read_transaction().await.unwrap().unwrap();
    rewrite_inline_transaction(
        &dataset,
        &pb::Transaction::try_from(&expected).unwrap(),
        true,
    )
    .await;
    // Remove the external copy so only field 21 can supply the transaction.
    let tx_path = dataset
        .table_state
        .base
        .clone()
        .join(TRANSACTIONS_DIR)
        .join(dataset.manifest.transaction_file.as_deref().unwrap());
    dataset.table_state.storage.delete(&tx_path).await.unwrap();

    let dataset = Dataset::open(&test_uri).await.unwrap();
    assert!(dataset.manifest.transaction_section.is_some());
    assert_eq!(dataset.read_transaction().await.unwrap().unwrap(), expected);
}

#[tokio::test]
async fn test_read_inline_transaction_from_released_deprecated_field() {
    use crate::utils::test::copy_test_data_to_tmp;

    // Written by Lance v1.0.1, which stores the inline transaction in field 21.
    let test_dir = copy_test_data_to_tmp("v1.0.1/list_struct_reorder.lance").unwrap();
    // Remove the external copies so only field 21 can supply the transactions.
    std::fs::remove_dir_all(test_dir.std_path().join(TRANSACTIONS_DIR)).unwrap();

    let dataset = Dataset::open(test_dir.path_str().as_str()).await.unwrap();
    assert!(dataset.manifest.transaction_section.is_some());
    let tx = dataset.read_transaction().await.unwrap().unwrap();
    assert_eq!(tx.uuid, "87766aea-beb2-4942-8830-df51d2f17492");
    assert_eq!(tx.read_version, 1);
}

#[test]
fn test_distinct_unknown_transactions_are_not_equal() {
    use lance_table::format::pb;
    use prost::Message;

    // Commit-outcome detection compares transactions for equality; two
    // unknown operations must not be mistaken for the same commit.
    let decode = |uuid: &str| {
        Transaction::try_from(
            pb::Transaction::decode(future_transaction(uuid).encode_to_vec().as_slice()).unwrap(),
        )
        .unwrap()
    };
    assert_eq!(decode("a"), decode("a"));
    assert_ne!(decode("a"), decode("b"));
}

#[rstest::rstest]
#[case::current_version(2, false)]
#[case::older_version(1, false)]
#[case::strict_overwrite(2, true)]
#[tokio::test]
async fn test_migrate_v2_manifest_paths(
    #[case] stale_version: u64,
    #[case] is_strict_overwrite: bool,
) {
    let session = Arc::new(Session::default());
    let mut dataset = Dataset::write(
        gen_rows(),
        "memory://",
        Some(WriteParams {
            enable_v2_manifest_paths: false,
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.append(gen_rows(), None).await.unwrap();
    let mut stale_writer = dataset.checkout_version(stale_version).await.unwrap();
    assert_eq!(
        dataset.manifest_location().naming_scheme,
        ManifestNamingScheme::V1
    );

    dataset.migrate_manifest_paths_v2().await.unwrap();
    assert_eq!(
        dataset.manifest_location().naming_scheme,
        ManifestNamingScheme::V2
    );

    // Migration does not advance the version or refresh other open handles.
    assert_eq!(dataset.version().version, 2);
    assert_eq!(
        stale_writer.manifest_location().naming_scheme,
        ManifestNamingScheme::V1
    );
    if is_strict_overwrite {
        let transaction = Transaction::new(
            stale_version,
            Operation::Overwrite {
                schema: stale_writer.schema().clone(),
                fragments: stale_writer.manifest.fragments.as_ref().clone(),
                config_upsert_values: Some(HashMap::from([(
                    "feature".to_string(),
                    "yes".to_string(),
                )])),
                initial_bases: None,
            },
            None,
        );
        stale_writer = CommitBuilder::new(Arc::new(stale_writer))
            .with_max_retries(0)
            .execute(transaction)
            .await
            .unwrap();
    } else {
        stale_writer
            .update_config([("feature", "yes")])
            .await
            .unwrap();
    }
    assert_eq!(stale_writer.version().version, 3);
    assert_eq!(
        stale_writer.manifest_location().naming_scheme,
        ManifestNamingScheme::V2
    );

    let reopened = DatasetBuilder::from_uri("memory://")
        .with_session(session)
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.version().version, 3);
    assert_eq!(reopened.manifest.config["feature"], "yes");
    assert_eq!(reopened.manifest.fragments.len(), 2);
    assert_eq!(reopened.count_rows(None).await.unwrap(), 20);

    let versions = reopened
        .table_state
        .commit_handler
        .list_manifest_locations(
            &reopened.table_state.base,
            &reopened.table_state.storage,
            true,
        )
        .map_ok(|location| {
            assert_eq!(location.naming_scheme, ManifestNamingScheme::V2);
            location.version
        })
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(versions, vec![3, 2, 1]);
}

pub(super) async fn execute_sql(
    sql: &str,
    table: String,
    dataset: Arc<Dataset>,
) -> Result<Vec<RecordBatch>> {
    let ctx = SessionContext::new();
    ctx.register_table(
        table,
        Arc::new(LanceTableProvider::new(dataset, false, false)),
    )?;
    register_functions(&ctx);

    let df = ctx.sql(sql).await?;
    Ok(df
        .execute_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await?)
}

pub(super) fn assert_results<T: Array + PartialEq + 'static>(
    results: Vec<RecordBatch>,
    values: &T,
) {
    assert_eq!(results.len(), 1);
    let results = results.into_iter().next().unwrap();
    assert_eq!(results.num_columns(), 1);

    assert_eq!(
        results.column(0).as_any().downcast_ref::<T>().unwrap(),
        values
    )
}

fn gen_rows() -> impl arrow_array::RecordBatchReader + Send + 'static {
    lance_datagen::gen_batch()
        .col("key", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(10), BatchCount::from(1))
}

/// Write a dataset with `versions` versions of 10 rows each.
async fn write_versions(uri: &str, versions: usize, enable_v2_manifest_paths: bool) -> Dataset {
    let mut ds = Dataset::write(
        gen_rows(),
        uri,
        Some(WriteParams {
            enable_v2_manifest_paths,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for _ in 1..versions {
        ds.append(
            gen_rows(),
            Some(WriteParams {
                mode: WriteMode::Append,
                enable_v2_manifest_paths,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }
    ds
}

#[tokio::test]
async fn test_retained_transactions_after_cleanup() {
    let dir = TempStrDir::default();
    let ds = write_versions(&dir, 10, true).await;
    ds.tags().create("baseline", 1).await.unwrap();
    let policy = || {
        CleanupPolicyBuilder::default()
            .versions((1..=8).collect())
            .unwrap()
            .error_if_tagged_old_versions(false)
            .build()
    };
    assert_eq!(
        ds.cleanup(policy()).execute().await.unwrap().old_versions,
        7
    );

    let ds = reopen(&dir).await;
    assert_eq!(ds.get_transactions(10).await.unwrap().len(), 2);
    let delta = ds.delta().compared_against_version(1).build().unwrap();
    assert!(matches!(
        delta.list_transactions().await,
        Err(Error::VersionNotFound { .. })
    ));

    let store = &ds.table_state.storage;
    store.io_stats_incremental();
    let empty = ds.transaction_history(0, None, &[]).await.unwrap();
    assert!(empty.entries.is_empty() && empty.gaps.is_empty());
    assert!(store.io_stats_incremental().requests.is_empty());
    let page = ds.transaction_history(2, None, &[]).await.unwrap();
    let stats = store.io_stats_incremental();
    let reads = stats
        .requests
        .iter()
        .filter(|r| r.method == "get_opts")
        .count();
    assert_eq!(
        reads, 2,
        "expected one tail per selected manifest: {stats:?}"
    );
    assert_eq!(
        page.entries.iter().map(|t| t.version).collect::<Vec<_>>(),
        [10, 9]
    );
    assert!(page.gaps.is_empty());
    assert_eq!(page.entries[0].operation.as_deref(), Some("Append"));
    assert_eq!(page.entries[0].timestamp, ds.version().timestamp);
    let boundary = page.entries[1].version;
    let last = ds
        .transaction_history(2, Some(boundary), &[])
        .await
        .unwrap();
    assert_eq!(last.gaps, [2..=8]);
    assert_eq!(last.entries.len(), 1);
    assert_eq!(last.entries[0].version, 1);
    assert_eq!(last.entries[0].operation.as_deref(), Some("Overwrite"));
    let partial = ds.transaction_history(1, Some(6), &[]).await.unwrap();
    assert_eq!(partial.gaps, [2..=5]);
    assert!(ds.transaction_history(1, Some(12), &[]).await.is_err());

    ds.tags().delete("baseline").await.unwrap();
    assert_eq!(
        ds.cleanup(policy()).execute().await.unwrap().old_versions,
        1
    );
    let tail = ds
        .transaction_history(2, Some(boundary), &[])
        .await
        .unwrap();
    assert!(tail.entries.is_empty());
    assert_eq!(tail.gaps, [1..=8]);
}

#[tokio::test]
async fn test_inline_transaction() {
    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use std::sync::Arc;

    async fn create_dataset(rows: i32) -> Arc<Dataset> {
        let dir = TempDir::default();
        let uri = dir.path_str();
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..rows))],
        )
        .unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri.as_str(),
            None,
        )
        .await
        .unwrap();
        Arc::new(ds)
    }

    fn make_tx(read_version: u64) -> Transaction {
        Transaction::new(read_version, Operation::Append { fragments: vec![] }, None)
    }

    async fn delete_external_tx_file(ds: &Dataset) {
        if let Some(tx_file) = ds.manifest.transaction_file.as_ref() {
            let tx_path = ds
                .table_state
                .base
                .clone()
                .join(TRANSACTIONS_DIR)
                .join(tx_file.as_str());
            let _ = ds.table_state.storage.delete(&tx_path).await; // ignore errors
        }
    }

    let session = Arc::new(Session::default());

    // Case 1: Default write_flag=true, delete external transaction file, read should use inline transaction
    let ds = create_dataset(5).await;
    let read_version = ds.manifest().version;
    let tx = make_tx(read_version);
    let ds2 = CommitBuilder::new(ds.clone())
        .execute(tx.clone())
        .await
        .unwrap();
    delete_external_tx_file(&ds2).await;
    let read_tx = ds2.read_transaction().await.unwrap().unwrap();
    assert_eq!(read_tx, tx.clone());

    // Case 2: reading small manifest caches transaction data, eliminating transaction reading IO.
    let read_ds2 = DatasetBuilder::from_uri(ds2.table_state.uri.clone())
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    let stats = read_ds2.table_state.storage.as_ref().io_stats_incremental(); // Reset
    assert!(stats.read_bytes < 64 * 1024);
    // Because the manifest is so small, we should have opportunistically
    // cached the transaction in memory already.
    let inline_tx = read_ds2.read_transaction().await.unwrap().unwrap();
    let stats = read_ds2.table_state.storage.as_ref().io_stats_incremental();
    assert_eq!(stats.read_iops, 0);
    assert_eq!(stats.read_bytes, 0);
    assert_eq!(inline_tx, tx);

    // Case 3: manifest does not contain inline transaction, read should fall back to external transaction file
    let ds = create_dataset(2).await;
    let tx = make_tx(ds.manifest().version);
    let tx_file = crate::io::commit::write_transaction_file(
        ds.table_state.storage.as_ref(),
        &ds.table_state.base,
        &lance_table::format::pb::Transaction::try_from(&tx).unwrap(),
    )
    .await
    .unwrap();
    let build_config = lance_table::format::ManifestBuildConfig::default();
    let (mut manifest, indices) = tx
        .build_manifest(
            Some(ds.manifest.as_ref()),
            ds.load_indices().await.unwrap().as_ref().clone(),
            &tx_file,
            &build_config,
        )
        .unwrap();
    let location = write_manifest_file(
        ds.table_state.storage.as_ref(),
        ds.table_state.commit_handler.as_ref(),
        &ds.table_state.base,
        &mut manifest,
        if indices.is_empty() {
            None
        } else {
            Some(indices.clone())
        },
        &build_config,
        ds.table_state.manifest_location.naming_scheme,
        None,
        // Previously classified from a None inline copy, which validated.
        true,
    )
    .await
    .unwrap();
    let ds_new = ds.checkout_version(location.version).await.unwrap();
    assert!(ds_new.manifest.transaction_section.is_none());
    assert!(ds_new.manifest.transaction_file.is_some());

    // The handle's own version takes the same external-file fallback without
    // touching the manifest again.
    ds_new.table_state.storage.io_stats_incremental();
    let version_transaction = ds_new
        .read_version_transaction(location.version)
        .await
        .unwrap();
    let stats = ds_new.table_state.storage.io_stats_incremental();
    assert_eq!(version_transaction.transaction, Some(tx.clone()));
    assert!(
        stats.read_iops >= 1,
        "expected the external file to be read"
    );
    assert!(
        stats
            .requests
            .iter()
            .all(|request| request.path != ds_new.manifest_location().path),
        "manifest must not be re-read: {:#?}",
        stats.requests
    );

    let read_tx = ds_new.read_transaction().await.unwrap().unwrap();
    assert_eq!(read_tx, tx);
}

#[tokio::test]
async fn test_read_version_transaction_does_not_populate_caches() {
    use lance_index::IndexType;
    use lance_index::scalar::ScalarIndexParams;

    let test_uri = TempStrDir::default();
    let mut dataset = write_versions(&test_uri, 1, true).await;
    // Index the table so historical manifests carry an IndexSection that a
    // caching read path would decode.
    dataset
        .create_index(
            &["key"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap(); // version 2
    for _ in 0..18 {
        dataset
            .append(
                gen_rows(),
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }
    let latest_version = dataset.version().version;
    assert_eq!(latest_version, 20);

    // Fresh session so any cache insertion by the API under test shows as growth.
    let session = Arc::new(Session::default());
    let dataset = DatasetBuilder::from_uri(&test_uri)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();

    let metadata_stats_before = session.metadata_cache_stats().await;
    let index_stats_before = session.index_cache_stats().await;

    let mut actual = Vec::with_capacity(latest_version as usize);
    for version in 1..=latest_version {
        let version_transaction = dataset.read_version_transaction(version).await.unwrap();
        assert_eq!(version_transaction.version, version);
        actual.push(version_transaction);
    }

    let metadata_stats_after = session.metadata_cache_stats().await;
    let index_stats_after = session.index_cache_stats().await;
    assert_eq!(
        metadata_stats_after.num_entries,
        metadata_stats_before.num_entries
    );
    assert_eq!(
        metadata_stats_after.size_bytes,
        metadata_stats_before.size_bytes
    );
    assert_eq!(
        index_stats_after.num_entries,
        index_stats_before.num_entries
    );
    assert_eq!(index_stats_after.size_bytes, index_stats_before.size_bytes);

    // Results match a full checkout.
    for version_transaction in &actual {
        let checked_out = dataset
            .checkout_version(version_transaction.version)
            .await
            .unwrap();
        assert_eq!(
            version_transaction.transaction,
            checked_out.read_transaction().await.unwrap()
        );
        assert_eq!(
            version_transaction.timestamp,
            checked_out.version().timestamp
        );
        assert!(version_transaction.transaction.is_some());
    }

    // A missing (e.g. cleaned up) version errors as DatasetNotFound, matching
    // the historical checkout_version-based contract of the public API.
    let err = dataset.read_version_transaction(9999).await.unwrap_err();
    assert!(
        matches!(err, crate::Error::DatasetNotFound { .. }),
        "expected DatasetNotFound for a missing version, got {err:?}"
    );
}

/// Size of the config value used to inflate a manifest well past the 64 KiB
/// tail prefetch, so a full manifest read is distinguishable from a ranged
/// transaction read by byte count alone.
const MANIFEST_PADDING_BYTES: usize = 256 * 1024;

/// Bytes transferred by ranged reads. The tracking store records a HEAD as a
/// read of the object's full size even though no body is transferred, so plain
/// `read_bytes` cannot tell a manifest download from a `resolve_version_location`.
fn ranged_read_bytes(stats: &IoStats) -> u64 {
    stats
        .requests
        .iter()
        .filter_map(|request| request.range.as_ref())
        .map(|range| range.end - range.start)
        .sum()
}

/// Manifest body bytes of the dataset handle's current version.
async fn manifest_size(ds: &Dataset) -> u64 {
    ds.table_state
        .storage
        .stat(&ds.manifest_location().path)
        .await
        .unwrap()
        .size
}

#[tokio::test]
async fn test_read_version_transaction_same_version_skips_manifest_read() {
    let test_uri = TempStrDir::default();
    // v1: one fragment. v2: inflate the manifest via config so every later
    // manifest is >= 256 KiB while the Append transactions stay tiny. v3..v5:
    // three more fragments.
    let mut writer = write_versions(&test_uri, 1, true).await;
    let padding = "x".repeat(MANIFEST_PADDING_BYTES);
    writer
        .update_config([("padding", padding.as_str())])
        .await
        .unwrap();
    for _ in 0..3 {
        writer
            .append(
                gen_rows(),
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }
    let latest = writer.version().version;
    assert_eq!(latest, 5);
    assert_eq!(writer.get_fragments().len(), 4);

    let session = Arc::new(Session::default());
    let ds = DatasetBuilder::from_uri(&test_uri)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    let latest_manifest_size = manifest_size(&ds).await;
    assert!(latest_manifest_size > MANIFEST_PADDING_BYTES as u64);

    // Measure the underlying storage read independently of either public API.
    let yardstick = DatasetBuilder::from_uri(&test_uri)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    yardstick.table_state.storage.io_stats_incremental();
    let expected_transaction = yardstick
        .table_state
        .read_transaction_from_storage(yardstick.manifest(), yardstick.manifest_location())
        .await
        .unwrap();
    let yardstick_stats = yardstick.table_state.storage.io_stats_incremental();

    // Same version as the handle: no resolve, no manifest body, just the
    // transaction message (one block).
    ds.table_state.storage.io_stats_incremental();
    let same_version = ds.read_version_transaction(latest).await.unwrap();
    let stats = ds.table_state.storage.io_stats_incremental();
    assert_eq!(stats.read_iops, yardstick_stats.read_iops);
    assert_eq!(stats.read_bytes, yardstick_stats.read_bytes);
    assert!(
        stats.read_bytes <= 4 * 1024,
        "expected at most one 4 KiB block, read {} bytes",
        stats.read_bytes
    );
    assert!(stats.read_bytes < latest_manifest_size);
    assert_eq!(same_version.version, latest);
    assert_eq!(same_version.timestamp, ds.version().timestamp);
    assert_eq!(same_version.transaction, expected_transaction);
    assert!(same_version.transaction.is_some());
    // Reading the numbered record leaves the session's transaction cache cold.
    assert_eq!(ds.read_transaction().await.unwrap(), expected_transaction);
    let stats = ds.table_state.storage.io_stats_incremental();
    assert_eq!(stats.read_iops, yardstick_stats.read_iops);
    assert_eq!(stats.read_bytes, yardstick_stats.read_bytes);

    // The fallback path (a handle at another version, fresh session so nothing
    // is cached) reads the whole manifest and must agree with the fast path.
    let historical = DatasetBuilder::from_uri(&test_uri)
        .with_version(1)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    historical.table_state.storage.io_stats_incremental();
    let via_fallback = historical.read_version_transaction(latest).await.unwrap();
    let stats = historical.table_state.storage.io_stats_incremental();
    assert!(
        ranged_read_bytes(&stats) > MANIFEST_PADDING_BYTES as u64,
        "fallback should read the manifest body: {:#?}",
        stats.requests
    );
    assert_eq!(via_fallback.version, same_version.version);
    assert_eq!(via_fallback.timestamp, same_version.timestamp);
    assert_eq!(via_fallback.transaction, same_version.transaction);

    // Missing versions still surface as DatasetNotFound.
    let err = ds.read_version_transaction(9999).await.unwrap_err();
    assert!(
        matches!(err, crate::Error::DatasetNotFound { .. }),
        "expected DatasetNotFound for a missing version, got {err:?}"
    );

    // After checkout_version(v_old) the historical handle serves v_old cheaply
    // and still resolves latest through the fallback.
    let old_version = 3;
    let old = ds.checkout_version(old_version).await.unwrap();
    old.table_state.storage.io_stats_incremental();
    let old_transaction = old.read_version_transaction(old_version).await.unwrap();
    let stats = old.table_state.storage.io_stats_incremental();
    assert!(
        stats.read_bytes <= 4 * 1024,
        "expected at most one 4 KiB block, read {} bytes",
        stats.read_bytes
    );
    assert_eq!(old_transaction.version, old_version);
    assert_eq!(old_transaction.timestamp, old.version().timestamp);
    assert_eq!(
        old_transaction.transaction,
        old.read_transaction().await.unwrap()
    );
    assert!(old_transaction.transaction.is_some());
    assert_ne!(old_transaction.transaction, same_version.transaction);
    let latest_from_old = old.read_version_transaction(latest).await.unwrap();
    assert_eq!(latest_from_old.version, latest);
    assert_eq!(latest_from_old.timestamp, same_version.timestamp);
    assert_eq!(latest_from_old.transaction, same_version.transaction);

    // A different handle on the same session finds v_old's manifest in the
    // session cache (populated by checkout_version) and skips the manifest body.
    let other = DatasetBuilder::from_uri(&test_uri)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(other.version().version, latest);
    let metadata_stats_before = session.metadata_cache_stats().await;
    other.table_state.storage.io_stats_incremental();
    let via_cached_manifest = other.read_version_transaction(old_version).await.unwrap();
    let stats = other.table_state.storage.io_stats_incremental();
    // Resolving the location still costs a HEAD, but the manifest body is not
    // fetched.
    assert!(
        ranged_read_bytes(&stats) <= 4 * 1024,
        "cached manifest should not be re-read: {:#?}",
        stats.requests
    );
    assert_eq!(via_cached_manifest.version, old_version);
    assert_eq!(via_cached_manifest.timestamp, old_transaction.timestamp);
    assert_eq!(via_cached_manifest.transaction, old_transaction.transaction);
    // Reading another version through the cache does not add cache entries.
    let metadata_stats_after = session.metadata_cache_stats().await;
    assert_eq!(
        metadata_stats_after.num_entries,
        metadata_stats_before.num_entries
    );

    // Without the cached manifest the same read pays for the manifest body.
    let uncached = DatasetBuilder::from_uri(&test_uri)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    uncached.table_state.storage.io_stats_incremental();
    let via_uncached_manifest = uncached
        .read_version_transaction(old_version)
        .await
        .unwrap();
    let stats = uncached.table_state.storage.io_stats_incremental();
    assert!(
        ranged_read_bytes(&stats) > MANIFEST_PADDING_BYTES as u64,
        "uncached manifest should be read in full: {:#?}",
        stats.requests
    );
    assert_eq!(
        via_uncached_manifest.transaction,
        via_cached_manifest.transaction
    );
    assert_eq!(
        via_uncached_manifest.timestamp,
        via_cached_manifest.timestamp
    );
}

#[rstest::rstest]
#[case::with_etag(true)]
#[case::without_etag(false)]
#[tokio::test]
async fn test_read_transaction_after_recreate_at_same_uri(#[case] has_etag: bool) {
    let uri = TempStrDir::default();
    let first = write_versions(&uri, 1, has_etag).await;
    // Explicit V1 version resolution has no ETag or size. V2 resolves both
    // from the manifest's object metadata.
    let session = Arc::new(Session::default());
    let reader = DatasetBuilder::from_uri(&uri)
        .with_session(session.clone())
        .with_version(1);
    let old_reader = reader.clone().load().await.unwrap();
    assert_eq!(old_reader.manifest_location().e_tag.is_some(), has_etag);
    old_reader.table_state.storage.io_stats_incremental();
    let old_tx = old_reader.read_transaction().await.unwrap().unwrap();
    let old_read = old_reader.table_state.storage.io_stats_incremental();
    assert_eq!(old_tx, first.read_transaction().await.unwrap().unwrap());
    std::fs::remove_dir_all(uri.as_str()).unwrap();

    // Keep the new transaction outside the manifest tail read so loading the
    // recreated table cannot overwrite the session's cached transaction.
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![ArrowField::new("key", DataType::Int32, false)],
        HashMap::from([("padding".to_owned(), "x".repeat(MANIFEST_PADDING_BYTES))]),
    ));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![42]))]).unwrap();
    let recreated = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &uri,
        Some(WriteParams {
            enable_v2_manifest_paths: has_etag,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let expected = recreated.read_transaction().await.unwrap().unwrap();
    assert_ne!(expected.uuid, old_tx.uuid);

    let reopened = reader.clone().load().await.unwrap();
    assert_eq!(reopened.version().version, 1);
    assert_eq!(reopened.manifest_location().e_tag.is_some(), has_etag);
    if has_etag {
        assert_ne!(
            reopened.manifest_location().e_tag,
            old_reader.manifest_location().e_tag
        );
    }

    let record = reopened.read_version_transaction(1).await.unwrap();
    assert_eq!(record.timestamp, reopened.version().timestamp);
    assert_eq!(record.transaction.as_ref(), Some(&expected));
    assert_eq!(
        reopened.read_transaction().await.unwrap(),
        Some(expected.clone())
    );

    let another = reader.load().await.unwrap();
    another.table_state.storage.io_stats_incremental();
    assert_eq!(another.read_transaction().await.unwrap(), Some(expected));
    let new_read = another.table_state.storage.io_stats_incremental();
    assert_eq!(old_read.read_iops == 0, has_etag, "inline prefetch");
    assert_eq!(new_read.read_iops == 0, has_etag, "shared-session reuse");
    if !has_etag {
        // Explicit V1 opens also skip the manifest cache because the location
        // has no size, so a transaction insert would be visible here.
        assert_eq!(session.metadata_cache_stats().await.num_entries, 0);
    }
}

#[rstest::rstest]
#[case::v1(false, false)]
#[case::v2_inline_only(true, true)]
#[tokio::test]
async fn transaction_history_rejects_a_replaced_table(
    #[case] enable_v2_manifest_paths: bool,
    #[case] disable_transaction_file: bool,
) -> Result<()> {
    let dir = TempStrDir::default();
    let params = || {
        Some(WriteParams {
            enable_table_uuid: true,
            enable_v2_manifest_paths,
            disable_transaction_file,
            ..Default::default()
        })
    };
    let mut original = Dataset::write(gen_rows(), &dir, params()).await?;
    original.append(gen_rows(), params()).await?;
    let reader = DatasetBuilder::from_uri(&dir).with_session(Arc::new(Session::default()));
    let held = reader.clone().load().await?;
    let history = held.get_transactions(2).await?;
    let supplied = reader
        .clone()
        .with_serialized_manifest(&held.manifest().serialized())?
        .load()
        .await?;
    assert_eq!(supplied.read_transaction().await?, history[0]);
    assert_eq!(history.len(), 2);
    assert_eq!(history[0], held.read_transaction().await?);
    assert_eq!(history[1], held.read_transaction_by_version(1).await?);

    std::fs::remove_dir_all(dir.as_str()).unwrap();
    let mut replacement = Dataset::write(gen_rows(), &dir, params()).await?;
    replacement.append(gen_rows(), params()).await?;
    assert_ne!(
        held.manifest().table_uuid,
        replacement.manifest().table_uuid
    );

    let cold = held.read_version_transaction(1).await;
    let current = reader.clone().load().await?;
    let first = current.checkout_version(1).await?;
    assert_ne!(first.read_transaction().await?, history[1]);
    let warm = held.read_transaction_by_version(1).await;
    let recent = held.get_transactions(2).await;
    let same = held.read_version_transaction(2).await;
    let supplied = reader
        .with_serialized_manifest(&held.manifest().serialized())?
        .load()
        .await?;
    assert!(matches!(
        supplied.read_transaction().await,
        Err(Error::CorruptFile { .. })
    ));
    assert!(matches!(
        same,
        Err(Error::RefConflict { .. } | Error::CorruptFile { .. })
    ));
    assert!(matches!(cold, Err(Error::CorruptFile { .. })));
    assert!(matches!(warm, Err(Error::CorruptFile { .. })));
    assert!(matches!(recent, Err(Error::CorruptFile { .. })));
    assert_eq!(held.get_transactions(1).await?, &history[..1]);
    assert_eq!(
        current.get_transactions(2).await?,
        [
            current.read_transaction().await?,
            first.read_transaction().await?
        ]
    );
    Ok(())
}

#[rstest::rstest]
#[case::predecessor(false, false)]
#[case::tag(true, false)]
#[case::same_header(true, true)]
#[tokio::test]
async fn transaction_history_after_storage_rebind(
    #[values(false, true)] wrap: bool,
    #[case] tagged: bool,
    #[case] same_header: bool,
) -> Result<()> {
    use lance_io::storage::BackendWrapper;
    use lance_io::utils::testing::TestBackendWrapper;

    async fn write(tagged: bool) -> Result<Dataset> {
        let uri = format!("shared-memory://{}/table", uuid::Uuid::new_v4());
        let params = WriteParams {
            enable_table_uuid: true,
            enable_v2_manifest_paths: true,
            ..Default::default()
        };
        let mut ds = Dataset::write(gen_rows(), &uri, Some(params)).await?;
        if tagged {
            let mut branch = ds.create_branch("dev", 1, None).await?;
            branch
                .append(
                    gen_rows(),
                    Some(WriteParams {
                        disable_transaction_file: true,
                        ..Default::default()
                    }),
                )
                .await?;
            branch.tags().create("release", 2).await?;
            return Ok(ds);
        }
        ds.append(gen_rows(), None).await?;
        Ok(ds)
    }

    let a = write(tagged).await?;
    let b = write(tagged).await?;
    let (a, b) = if tagged {
        if same_header {
            // Republish the same header on both backends, changing only the
            // inline transaction. Each store issues the same local ETag.
            let branch = a.checkout_branch("dev").await?;
            let mut tx = branch.read_transaction().await?.unwrap();
            for target in [&a, &b] {
                let copy = branch.with_storage(target.table_state.storage.clone(), None);
                rewrite_inline_transaction(
                    &copy,
                    &lance_table::format::pb::Transaction::try_from(&tx)?,
                    false,
                )
                .await;
                tx.uuid = uuid::Uuid::new_v4().to_string();
            }
        }
        let open = |ds: &Dataset| {
            DatasetBuilder::from_uri(ds.uri())
                .with_session(Arc::new(Session::new(0, 0, ds.session.store_registry())))
                .with_tag("release")
        };
        (
            open(&a).load().await?,
            open(&b)
                .with_base_store_params(a.uri(), StorageParams::default())
                .load()
                .await?,
        )
    } else {
        (a, b)
    };
    let (first, other) = if tagged {
        (a.clone(), b.clone())
    } else {
        (a.checkout_version(1).await?, b.checkout_version(1).await?)
    };
    if same_header {
        assert_eq!(first.manifest(), other.manifest());
        assert_ne!(
            first.read_transaction().await?,
            other.read_transaction().await?
        );
    } else {
        assert_ne!(first.manifest().table_uuid, other.manifest().table_uuid);
    }
    assert_eq!(
        first.manifest_location().path,
        other.manifest_location().path
    );
    assert!(first.manifest_location().e_tag.is_some());
    assert_eq!(
        first.manifest_location().e_tag,
        other.manifest_location().e_tag
    );

    let rebound = if wrap {
        let target = std::sync::OnceLock::new();
        let wrapper: Arc<dyn BackendWrapper> = Arc::new(TestBackendWrapper::new(move |backend| {
            target.get_or_init(|| backend).clone()
        }));
        let _ = b.with_backend_wrappers([wrapper.clone()]);
        a.with_backend_wrappers([wrapper])
    } else {
        a.with_storage(b.table_state.storage.clone(), None)
    };
    if tagged {
        assert!(matches!(
            rebound.get_transactions(1).await,
            Err(Error::CorruptFile { .. } | Error::RefConflict { .. })
        ));
        assert!(rebound.read_transaction().await.is_err());
        return Ok(());
    }
    assert!(matches!(
        rebound.read_version_transaction(1).await,
        Err(Error::CorruptFile { .. })
    ));
    assert_eq!(
        a.read_transaction_by_version(1).await?,
        first.read_transaction().await?
    );
    Ok(())
}

#[rstest::rstest]
#[case::tokenless(false, false, false)]
#[case::conditional(true, false, false)]
#[case::cache_hit(true, false, true)]
#[case::outside_tail(true, true, false)]
#[tokio::test]
async fn rebound_branch_tag_rejects_replaced_transaction(
    #[case] etag: bool,
    #[case] outside_tail: bool,
    #[case] warm: bool,
) -> Result<()> {
    use lance_io::storage::BackendWrapper;
    use lance_io::utils::testing::TestBackendWrapper;

    let dir = TempStrDir::default();
    let mut root = Dataset::write(gen_rows(), &dir, None).await?;
    let mut branch = root.create_branch("dev", 1, None).await?;
    branch
        .append(
            gen_rows(),
            Some(WriteParams {
                disable_transaction_file: true,
                transaction_properties: outside_tail
                    .then(|| Arc::new(HashMap::from([("padding".into(), "a".repeat(8192))]))),
                ..Default::default()
            }),
        )
        .await?;
    branch.tags().create("release", 2).await?;
    let mut policy = ProxyBackendPolicy::new();
    if !etag {
        policy.set_obj_meta_policy(
            "no_etag",
            Arc::new(|_, mut meta| {
                meta.e_tag = None;
                Ok(meta)
            }),
        );
    }
    let policy = Arc::new(Mutex::new(policy));
    let reader = DatasetBuilder::from_uri(&dir)
        .with_metadata_cache_size_bytes(0)
        .with_store_params(StorageParams {
            block_size: Some(2048),
            backend_wrappers: vec![Arc::new(TestBackendWrapper::new(move |backend| {
                Arc::new(ProxyBackend::new(backend, policy.clone()))
            }))],
            ..Default::default()
        })
        .with_tag("release");
    let held = if warm {
        let reader = reader.with_session(Arc::new(Session::default()));
        let first = reader.clone().load().await?;
        let second = reader.load().await?;
        assert!(Arc::ptr_eq(&first.manifest, &second.manifest));
        second
    } else {
        reader.load().await?
    };
    assert_eq!(held.manifest_location().e_tag.is_some(), etag);
    let wrapper: Arc<dyn BackendWrapper> = Arc::new(TestBackendWrapper::new(|backend| {
        Arc::new(ProxyBackend::new(
            backend,
            Arc::new(Mutex::new(ProxyBackendPolicy::new())),
        ))
    }));
    let rebound = held.with_backend_wrappers([wrapper]);
    assert!(
        !held
            .table_state
            .storage
            .same_backend(&rebound.table_state.storage)
    );
    let mut tx = branch.read_transaction().await?.unwrap();
    if outside_tail {
        // No transaction bytes were captured. Only the original backend can
        // use its validator to read a transaction beyond the tail.
        assert_eq!(held.read_transaction().await?, Some(tx));
        assert!(matches!(
            rebound.read_transaction().await,
            Err(Error::RefConflict { .. })
        ));
        return Ok(());
    }
    assert_eq!(rebound.read_transaction().await?, Some(tx.clone()));
    tx.uuid = uuid::Uuid::new_v4().to_string();
    rewrite_inline_transaction(
        &branch,
        &lance_table::format::pb::Transaction::try_from(&tx)?,
        false,
    )
    .await;
    assert_eq!(
        root.checkout_version("release")
            .await?
            .read_transaction()
            .await?,
        Some(tx)
    );
    assert!(matches!(
        rebound.get_transactions(1).await,
        Err(Error::RefConflict { .. })
    ));
    assert!(matches!(
        rebound.read_transaction().await,
        Err(Error::RefConflict { .. })
    ));
    Ok(())
}

#[tokio::test]
async fn transaction_history_with_legacy_dictionary() -> Result<()> {
    let dir = TempStrDir::default();
    let values = arrow_array::Int32DictionaryArray::from_iter(["a", "b"]);
    let rows = RecordBatch::try_from_iter([("key", Arc::new(values) as arrow_array::ArrayRef)])?;
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::Legacy),
        enable_v2_manifest_paths: false,
        ..Default::default()
    };
    let input = || RecordBatchIterator::new([Ok(rows.clone())], rows.schema());
    Dataset::write(input(), &dir, Some(params.clone())).await?;
    let ds = Dataset::open(&dir).await?;
    let expected = ds.read_transaction().await?;
    assert!(expected.is_some());
    let supplied = DatasetBuilder::from_uri(&dir)
        .with_serialized_manifest(&ds.manifest().serialized())?
        .load()
        .await?;
    assert_eq!(supplied.read_transaction().await?, expected);
    let path_only = DatasetBuilder::from_uri(&dir)
        .with_version(1)
        .load()
        .await?;
    assert_eq!(path_only.read_transaction_by_version(1).await?, expected);
    std::fs::remove_dir_all(dir.as_str()).unwrap();
    Dataset::write(input(), &dir, Some(params)).await?;
    assert!(matches!(
        supplied.read_transaction().await,
        Err(Error::RefConflict { .. })
    ));
    Ok(())
}

#[tokio::test]
async fn test_read_transaction_recovers_from_stale_manifest_size() {
    let test_uri = TempStrDir::default();
    let ds = write_versions(&test_uri, 1, true).await;
    let manifest = ds.manifest().clone();
    // Only meaningful for the inline path; a plain write inlines the transaction.
    assert!(manifest.transaction_section.is_some());

    // A size at/under the transaction offset makes the first read_message fail
    // "file size is too small"; only the retry at the true size can recover.
    let mut stale = ds.manifest_location().clone();
    stale.size = Some(1);
    let recovered = ds
        .table_state
        .read_transaction_from_storage(&manifest, &stale)
        .await
        .unwrap();
    assert_eq!(recovered, ds.read_transaction().await.unwrap());
    assert!(recovered.is_some());
}

#[tokio::test]
async fn test_read_version_transaction_v1_manifest_naming() {
    let test_uri = TempStrDir::default();
    let ds = write_versions(&test_uri, 3, false).await;
    assert_eq!(
        ds.manifest_location().naming_scheme,
        ManifestNamingScheme::V1
    );

    for version in 1..=3 {
        let version_transaction = ds.read_version_transaction(version).await.unwrap();
        let checked_out = ds.checkout_version(version).await.unwrap();
        assert_eq!(
            version_transaction.transaction,
            checked_out.read_transaction().await.unwrap()
        );
        assert_eq!(
            version_transaction.timestamp,
            checked_out.version().timestamp
        );
    }
}

#[tokio::test]
async fn test_historical_inline_transaction_uses_one_tail_read() {
    let ds = write_versions("memory://", 3, false).await;
    let store = &ds.table_state.storage;
    store.io_stats_incremental();
    let record = ds.read_version_transaction(2).await.unwrap();
    let stats = store.io_stats_incremental();

    assert_eq!(record.version, 2);
    assert!(record.transaction.is_some());
    let path = ManifestNamingScheme::V1.manifest_path(&ds.table_state.base, 2);
    assert_eq!(stats.requests.len(), 1, "{:?}", stats.requests);
    assert_eq!(stats.requests[0].path, path);
    assert_eq!(stats.requests[0].method, "get_opts");

    let historical = ds.checkout_version(2).await.unwrap();
    assert!(historical.manifest().transaction_section.is_some());
}

#[tokio::test]
async fn test_read_version_transaction_on_branch() {
    let test_uri = TempStrDir::default();
    let mut main_ds = write_versions(&test_uri, 1, true).await;
    let branch_ds = main_ds.create_branch("dev", 1, None).await.unwrap();

    // Commit on the branch.
    let branch_ds = Dataset::write(
        gen_rows(),
        branch_ds.uri(),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(branch_ds.manifest().branch.as_deref(), Some("dev"));

    // Versions resolve against the branch chain and match a full checkout.
    for version in branch_ds.versions().await.unwrap() {
        let version_transaction = branch_ds
            .read_version_transaction(version.version)
            .await
            .unwrap();
        assert_eq!(version_transaction.version, version.version);
        assert_eq!(version_transaction.timestamp, version.timestamp);
        let checked_out = branch_ds.checkout_version(version.version).await.unwrap();
        assert_eq!(checked_out.manifest().branch.as_deref(), Some("dev"));
        assert_eq!(
            version_transaction.transaction,
            checked_out.read_transaction().await.unwrap()
        );
    }

    // The append on the branch is the branch's own transaction.
    let latest = branch_ds.version().version;
    let version_transaction = branch_ds.read_version_transaction(latest).await.unwrap();
    assert!(matches!(
        version_transaction.transaction,
        Some(Transaction {
            operation: Operation::Append { .. },
            ..
        })
    ));

    let first = branch_ds.checkout_version(1).await.unwrap();
    let uncached = DatasetBuilder::from_uri(branch_ds.uri()).with_session(Arc::new(Session::new(
        0,
        0,
        main_ds.session.store_registry(),
    )));
    let retained = uncached.clone().load().await.unwrap();
    assert_eq!(
        retained.get_transactions(1).await.unwrap(),
        std::slice::from_ref(&version_transaction.transaction)
    );
    main_ds.delete_branch("dev").await.unwrap();
    let mut replacement = main_ds.create_branch("dev", 1, None).await.unwrap();
    replacement.append(gen_rows(), None).await.unwrap();
    let new_commit = replacement.read_version_transaction(latest).await.unwrap();
    assert_eq!(
        uncached
            .load()
            .await
            .unwrap()
            .get_transactions(1)
            .await
            .unwrap(),
        std::slice::from_ref(&new_commit.transaction)
    );
    assert!(matches!(
        retained.get_transactions(1).await,
        Err(Error::RefNotFound { .. })
    ));
    assert_ne!(
        new_commit.transaction.unwrap().uuid,
        version_transaction.transaction.unwrap().uuid
    );
    for reader in [&branch_ds, &first] {
        assert!(
            matches!(
                reader.read_version_transaction(latest).await,
                Err(Error::RefNotFound { .. })
            ),
            "old handle returned history from a recreated branch"
        );
    }
}

#[rstest::rstest]
#[case::historical(false, false)]
#[case::held(true, false)]
#[case::history(true, true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_read_version_transaction_on_branch_during_recreation(
    #[case] held: bool,
    #[case] history: bool,
) {
    use mock_instant::thread_local::MockClock;
    use prost::Message;
    use std::time::Duration;

    MockClock::set_system_time(Duration::from_secs(1));
    let uri = TempStrDir::default();
    let mut root = write_versions(&uri, 1, true).await;
    let mut old = root.create_branch("dev", 1, None).await.unwrap();
    old.append(gen_rows(), None).await.unwrap();
    old.migrate_manifest_paths_v2().await.unwrap();

    let mut reader = root.checkout_version(("dev", 1)).await.unwrap();
    let target = old.manifest_location().path.clone();
    let replace = Arc::new(AtomicBool::new(false));
    let pending = replace.clone();
    let writer = root.clone();
    let mut policy = ProxyBackendPolicy::new();
    policy.set_obj_meta_policy(
        "no_etag",
        Arc::new(|_, mut meta| {
            meta.e_tag = None;
            Ok(meta)
        }),
    );
    policy.set_before_policy(
        "recreate",
        Arc::new(move |method, path| {
            if method == "get_opts" && *path == target && pending.swap(false, Ordering::SeqCst) {
                let mut writer = writer.clone();
                tokio::task::block_in_place(|| {
                    tokio::runtime::Handle::current().block_on(async {
                        writer.delete_branch("dev").await.unwrap();
                        let mut new = writer.create_branch("dev", 1, None).await.unwrap();
                        MockClock::set_system_time(Duration::from_secs(2));
                        new.append(gen_rows(), None).await.unwrap();
                        new.migrate_manifest_paths_v2().await.unwrap();
                    })
                });
            }
            Ok(())
        }),
    );
    let store = Arc::make_mut(&mut reader.table_state.storage);
    let policy = Arc::new(Mutex::new(policy));
    store.apply_wrapper(&lance_io::utils::testing::TestBackendWrapper::new(
        move |inner| Arc::new(ProxyBackend::new(inner, policy.clone())),
    ));
    let cached = reader.checkout_version(2).await.unwrap();
    assert!(cached.manifest_location().size.is_some());
    assert!(cached.manifest_location().e_tag.is_none());

    replace.store(true, Ordering::SeqCst);
    let in_flight = if held { &cached } else { &reader };
    let result = if history {
        in_flight
            .transaction_history(1, None, &[])
            .await
            .map(|_| ())
    } else {
        in_flight.read_version_transaction(2).await.map(|_| ())
    };
    assert!(!replace.load(Ordering::SeqCst));
    assert!(matches!(result, Err(Error::RefNotFound { .. })));

    let fresh = root.checkout_version(("dev", 2)).await.unwrap();
    let expected = fresh.read_version_transaction(2).await.unwrap();
    assert_ne!(cached.manifest.timestamp(), expected.timestamp);

    // A transferred manifest can predate the registration and location bound at open.
    let serialized = lance_table::format::pb::Manifest::from(cached.manifest()).encode_to_vec();
    let transferred = DatasetBuilder::from_uri(fresh.uri())
        .with_serialized_manifest(&serialized)
        .unwrap()
        .load()
        .await
        .unwrap();
    assert!(transferred.manifest_location().e_tag.is_some());
    assert_eq!(
        transferred.manifest().timestamp(),
        cached.manifest.timestamp()
    );
    let actual = transferred.read_version_transaction(2).await.unwrap();
    assert_eq!(actual.timestamp, expected.timestamp);
    assert_eq!(actual.transaction, expected.transaction);

    let mut shared = root.clone();
    shared.table_state.storage = reader.table_state.storage.clone();
    let reopened = shared.checkout_version(("dev", 2)).await.unwrap();
    assert!(reopened.manifest_location().e_tag.is_none());
    let actual = reopened.read_version_transaction(2).await.unwrap();
    assert_eq!(actual.timestamp, expected.timestamp);
    assert_eq!(actual.transaction, expected.transaction);
    let mut first = fresh.checkout_version(1).await.unwrap();
    first.table_state.storage = reader.table_state.storage;
    let actual = first.read_version_transaction(2).await.unwrap();
    assert_eq!(actual.timestamp, expected.timestamp);
    assert_eq!(actual.transaction, expected.transaction);
}

#[tokio::test]
async fn test_list_detached_manifests() {
    let test_uri = TempStrDir::default();

    // Create initial dataset
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
    )
    .unwrap();

    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
            &test_uri,
            None,
        )
        .await
        .unwrap(),
    );

    // Initially there should be no detached manifests
    let detached = dataset.list_detached_manifests().await.unwrap();
    assert!(detached.is_empty());

    // Create a detached transaction with properties
    let mut properties = HashMap::new();
    properties.insert("detached_key".to_string(), "detached_value".to_string());

    let batch2 = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![4, 5, 6]))],
    )
    .unwrap();

    // Use execute_uncommitted + CommitBuilder with_detached(true)
    let transaction = InsertBuilder::new(dataset.clone())
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            transaction_properties: Some(Arc::new(properties.clone())),
            ..Default::default()
        })
        .execute_uncommitted(vec![batch2])
        .await
        .unwrap();

    CommitBuilder::new(dataset.clone())
        .with_detached(true)
        .execute(transaction)
        .await
        .unwrap();

    // Now there should be one detached manifest
    let detached = dataset.list_detached_manifests().await.unwrap();
    assert_eq!(detached.len(), 1);
    assert_eq!(
        dataset
            .version_refs()
            .await
            .unwrap()
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        vec![1]
    );

    // The detached version should have the high bit set
    let detached_version = detached[0].version;
    assert!(lance_table::format::is_detached_version(detached_version));

    // We should be able to checkout the detached version and read transaction properties
    let checked_out = dataset.checkout_version(detached_version).await.unwrap();
    let tx = checked_out.read_transaction().await.unwrap().unwrap();
    let tx_props = tx.transaction_properties.unwrap();
    assert_eq!(
        tx_props.get("detached_key"),
        Some(&"detached_value".to_string())
    );

    // The detached dataset should have more rows
    assert_eq!(checked_out.count_rows(None).await.unwrap(), 6);

    // Create another detached transaction
    let batch3 = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![7, 8, 9]))],
    )
    .unwrap();

    let mut properties2 = HashMap::new();
    properties2.insert("second_key".to_string(), "second_value".to_string());

    let transaction2 = InsertBuilder::new(dataset.clone())
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            transaction_properties: Some(Arc::new(properties2)),
            ..Default::default()
        })
        .execute_uncommitted(vec![batch3])
        .await
        .unwrap();

    CommitBuilder::new(dataset.clone())
        .with_detached(true)
        .execute(transaction2)
        .await
        .unwrap();

    // Now there should be two detached manifests
    let detached = dataset.list_detached_manifests().await.unwrap();
    assert_eq!(detached.len(), 2);

    // Both should be detached versions
    for loc in &detached {
        assert!(lance_table::format::is_detached_version(loc.version));
    }

    // Regular versions() should not include detached manifests
    let versions = dataset.versions().await.unwrap();
    assert_eq!(versions.len(), 1);
    assert_eq!(versions[0].version, 1);
}

/// Transaction properties large enough to push the transaction over the
/// inline threshold.
fn large_props(key: &str) -> Option<Arc<HashMap<String, String>>> {
    use crate::io::commit::MAX_INLINE_TRANSACTION_BYTES;
    let mut props = HashMap::new();
    props.insert(
        key.to_string(),
        "x".repeat(2 * MAX_INLINE_TRANSACTION_BYTES),
    );
    Some(Arc::new(props))
}

fn spill_test_batch() -> (Arc<ArrowSchema>, RecordBatch) {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..10))],
    )
    .unwrap();
    (schema, batch)
}

/// Load the dataset with a fresh session so assertions hit storage, not caches.
async fn reopen(uri: &str) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap()
}

#[tokio::test]
async fn test_large_transaction_spills_to_external_file() {
    use crate::io::commit::MAX_INLINE_TRANSACTION_BYTES;

    let (schema, batch) = spill_test_batch();
    let test_uri = TempStrDir::default();

    // New-dataset commit path: a transaction too large to inline is written
    // only to the external transaction file.
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
        &test_uri,
        Some(WriteParams {
            transaction_properties: large_props("payload"),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let ds = reopen(&test_uri).await;
    assert!(ds.manifest.transaction_section.is_none());
    assert!(matches!(ds.manifest.transaction_file.as_deref(), Some(f) if !f.is_empty()));
    let tx = ds.read_transaction().await.unwrap().unwrap();
    assert_eq!(
        tx.transaction_properties
            .unwrap()
            .get("payload")
            .unwrap()
            .len(),
        2 * MAX_INLINE_TRANSACTION_BYTES
    );

    // Normal commit path: a small append is still inlined.
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let ds = reopen(&test_uri).await;
    assert!(ds.manifest.transaction_section.is_some());

    let page = ds
        .transaction_history(1, Some(2), &["payload".into()])
        .await
        .unwrap();
    assert_eq!(
        page.entries[0].transaction_properties["payload"].len(),
        2 * MAX_INLINE_TRANSACTION_BYTES
    );
    let first = ds.checkout_version(1).await.unwrap();
    let sidecar = ds
        .transactions_dir()
        .join(first.manifest.transaction_file.as_deref().unwrap());
    ds.table_state.storage.delete(&sidecar).await.unwrap();
    assert_eq!(ds.versions_before(3, None).await.unwrap().len(), 2);
    assert_eq!(
        ds.transaction_history(1, None, &[]).await.unwrap().entries[0].version,
        2
    );
    assert!(
        ds.transaction_history(2, None, &[])
            .await
            .unwrap_err()
            .is_not_found()
    );
}

/// With the transaction file disabled, the inline copy is the only durable
/// one, so a transaction above the spill threshold must still be inlined on
/// every commit path instead of being dropped.
#[tokio::test]
async fn test_large_transaction_inlined_when_transaction_file_disabled() {
    use crate::dataset::transaction::TransactionBuilder;
    use crate::io::commit::MAX_INLINE_TRANSACTION_BYTES;

    let assert_inlined = |ds: &Dataset| {
        assert!(ds.manifest.transaction_section.is_some());
        assert!(
            ds.manifest
                .transaction_file
                .as_deref()
                .is_none_or(str::is_empty)
        );
    };
    let payload_len = |tx: Transaction| {
        tx.transaction_properties
            .unwrap()
            .get("payload")
            .unwrap()
            .len()
    };

    let (schema, batch) = spill_test_batch();
    let test_uri = TempStrDir::default();

    // New-dataset and regular commit paths.
    for mode in [WriteMode::Create, WriteMode::Append] {
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
            &test_uri,
            Some(WriteParams {
                mode,
                disable_transaction_file: true,
                transaction_properties: large_props("payload"),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let ds = reopen(&test_uri).await;
        assert_inlined(&ds);
        let tx = ds.read_transaction().await.unwrap().unwrap();
        assert_eq!(payload_len(tx), 2 * MAX_INLINE_TRANSACTION_BYTES);
    }

    // Detached commit path.
    let ds = reopen(&test_uri).await;
    let tx = TransactionBuilder::new(
        ds.manifest().version,
        Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: None,
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        },
    )
    .transaction_properties(large_props("payload"))
    .build();
    let detached_version = CommitBuilder::new(Arc::new(ds))
        .with_detached(true)
        .with_disable_transaction_file(true)
        .execute(tx)
        .await
        .unwrap()
        .version_id();
    let detached = reopen(&test_uri)
        .await
        .checkout_version(detached_version)
        .await
        .unwrap();
    assert_inlined(&detached);
    let tx = detached.read_transaction().await.unwrap().unwrap();
    assert_eq!(payload_len(tx), 2 * MAX_INLINE_TRANSACTION_BYTES);
}

#[tokio::test]
async fn test_spilled_restore_and_deep_clone_read_own_transaction() {
    // Restore and deep clone both rebuild the new manifest from an existing
    // manifest file, inheriting its inline transaction offset and external
    // transaction file name. When the new transaction is too large to inline,
    // readers fall back to exactly those fields, so the stale inherited values
    // must not leak into the new manifest.
    use crate::dataset::transaction::TransactionBuilder;

    let (schema, batch) = spill_test_batch();
    let source_uri = TempStrDir::default();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
        &source_uri,
        None,
    )
    .await
    .unwrap();
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &source_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // The manifests restored from / cloned from below carry an inline
    // transaction offset and their own transaction file.
    assert!(ds.manifest.transaction_section.is_some());
    let source_version = ds.manifest().version;
    let source_ref_path = ds.uri().to_string();
    let source_tx_file = ds.manifest.transaction_file.clone();
    assert!(matches!(source_tx_file.as_deref(), Some(f) if !f.is_empty()));

    // Restore with a spilled transaction: the stale inline offset must be
    // cleared and the transaction read back from the external file.
    let restore_tx = TransactionBuilder::new(source_version, Operation::Restore { version: 1 })
        .transaction_properties(large_props("payload"))
        .build();
    CommitBuilder::new(Arc::new(ds))
        .execute(restore_tx.clone())
        .await
        .unwrap();
    let restored = reopen(&source_uri).await;
    assert!(restored.manifest.transaction_section.is_none());
    assert_eq!(
        restored.read_transaction().await.unwrap().unwrap(),
        restore_tx
    );

    // Deep clone with a spilled transaction: the manifest must reference the
    // clone's own transaction file, not the source's.
    let clone_tx = TransactionBuilder::new(
        source_version,
        Operation::Clone {
            is_shallow: false,
            ref_name: None,
            ref_version: source_version,
            ref_path: source_ref_path,
            branch_name: None,
        },
    )
    .transaction_properties(large_props("payload"))
    .build();
    let clone_uri = TempStrDir::default();
    // Only the manifest is checked here, so skipping the file copy is fine.
    CommitBuilder::new(&clone_uri)
        .with_deep_clone_files_copied()
        .execute(clone_tx.clone())
        .await
        .unwrap();
    let cloned = reopen(&clone_uri).await;
    assert!(cloned.manifest.transaction_section.is_none());
    assert_ne!(cloned.manifest.transaction_file, source_tx_file);
    assert_eq!(cloned.read_transaction().await.unwrap().unwrap(), clone_tx);
}

async fn restore_fence_dataset() -> (TempStrDir, Dataset) {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let first = record_batch!(("id", Int32, [1])).unwrap();
    let second = record_batch!(("id", Int32, [2])).unwrap();
    let dir = TempStrDir::default();
    Dataset::write(
        RecordBatchIterator::new([Ok(first)], schema.clone()),
        &dir,
        None,
    )
    .await
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(second)], schema),
        &dir,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.version().version, 2);
    (dir, dataset)
}

#[rstest::rstest]
#[tokio::test]
async fn restore_rejects_a_replaced_source(
    #[values(false, true)] strict: bool,
    #[values(false, true)] disable_transaction_file: bool,
) -> Result<()> {
    let dir = TempStrDir::default();
    let batch = |id: i32| {
        let rows = record_batch!(("id", Int32, [id, id + 1])).unwrap();
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema())
    };
    let params = || {
        Some(WriteParams {
            enable_table_uuid: false,
            disable_transaction_file,
            max_rows_per_file: 1,
            ..Default::default()
        })
    };
    let mut old = Dataset::write(batch(10), &dir, params()).await?;
    old.append(batch(12), params()).await?;
    let mut target = old.checkout_version(1).await?;
    old.table_state
        .storage
        .remove_dir_all(old.table_state.base.clone())
        .await?;

    let mut current = Dataset::write(batch(90), &dir, params()).await?;
    current.append(batch(92), params()).await?;
    let err = if strict {
        target.restore_from(2).await
    } else {
        target.restore().await
    }
    .unwrap_err();
    assert!(matches!(err, Error::RefConflict { .. }), "{err}");
    assert_eq!(target.version_id(), 1);

    let latest = reopen(&dir).await;
    assert_eq!(latest.version_id(), 2);
    let rows = latest.scan().try_into_batch().await?;
    assert_eq!(
        rows["id"].as_primitive::<Int32Type>().values(),
        &[90, 91, 92, 93]
    );
    let mut valid = latest.checkout_version(1).await?;
    valid.restore_from(2).await?;
    assert_eq!(valid.version_id(), 3);
    assert_eq!(valid.count_rows(None).await?, 2);
    Ok(())
}

#[tokio::test]
async fn restore_checks_the_supplied_manifest_even_with_a_transaction_file() -> Result<()> {
    let (dir, current) = restore_fence_dataset().await;
    let mut supplied = current.manifest().clone();
    assert!(supplied.transaction_file.is_some());
    assert_eq!(supplied.fragments.len(), 2);
    Arc::make_mut(&mut supplied.fragments).truncate(1);
    let mut target = DatasetBuilder::from_uri(dir.as_str())
        .with_serialized_manifest(&supplied.serialized())?
        .load()
        .await?;
    assert_eq!(target.count_rows(None).await?, 1);
    assert!(matches!(
        target.restore_from(2).await,
        Err(Error::RefConflict { .. })
    ));
    let latest = reopen(&dir).await;
    assert_eq!(latest.version_id(), 2);
    assert_eq!(latest.count_rows(None).await?, 2);
    let mut original = DatasetBuilder::from_uri(dir.as_str())
        .with_serialized_manifest(&current.manifest().serialized())?
        .load()
        .await?;
    original.restore_from(2).await?;
    assert_eq!(original.version_id(), 3);
    assert_eq!(original.count_rows(None).await?, 2);
    Ok(())
}

#[tokio::test]
async fn test_restore_from_requires_the_expected_latest_version() {
    let (dir, _) = restore_fence_dataset().await;
    let mut target = reopen(&dir).await.checkout_version(1).await.unwrap();

    target.restore_from(2).await.unwrap();

    assert_eq!(target.version().version, 3);
    let restored = reopen(&dir).await;
    assert_eq!(restored.version().version, 3);
    assert_eq!(restored.count_rows(None).await.unwrap(), 1);
    let batch = restored.scan().try_into_batch().await.unwrap();
    assert_eq!(batch["id"].as_primitive::<Int32Type>().values(), &[1]);
}

#[derive(Clone, Copy, Debug)]
enum ConcurrentCommit {
    UpdateConfig,
    Merge,
}

#[rstest::rstest]
#[case::update_config(ConcurrentCommit::UpdateConfig)]
#[case::merge(ConcurrentCommit::Merge)]
#[tokio::test]
async fn test_restore_from_rejects_a_concurrent_commit(#[case] commit: ConcurrentCommit) {
    let (dir, _) = restore_fence_dataset().await;
    let mut target = reopen(&dir).await.checkout_version(1).await.unwrap();
    let mut writer = reopen(&dir).await;
    match commit {
        ConcurrentCommit::UpdateConfig => {
            writer
                .update_schema_metadata([("restore_fence", "advanced")])
                .await
                .unwrap();
        }
        ConcurrentCommit::Merge => {
            writer
                .add_columns(
                    NewColumnTransform::SqlExpressions(vec![(
                        "added".to_string(),
                        "id + 10".to_string(),
                    )]),
                    None,
                    None,
                )
                .await
                .unwrap();
        }
    }

    let error = target.restore_from(2).await.unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { version: 2, .. }),
        "restore must return a retryable conflict: {error:?}"
    );
    assert!(
        error.to_string().contains("latest version advanced"),
        "{error}"
    );

    let latest = reopen(&dir).await;
    assert_eq!(latest.version().version, 3);
    assert_eq!(latest.count_rows(None).await.unwrap(), 2);
    match commit {
        ConcurrentCommit::UpdateConfig => {
            assert_eq!(
                latest
                    .schema()
                    .metadata
                    .get("restore_fence")
                    .map(String::as_str),
                Some("advanced")
            );
        }
        ConcurrentCommit::Merge => {
            assert!(latest.schema().field("added").is_some());
        }
    }
}

#[derive(Debug, PartialEq)]
enum CommitPause {
    Before,
    AfterPublication,
    BeforeAndAfterConflict,
}

#[derive(Debug)]
struct GateNextCommitHandler {
    inner: Arc<dyn CommitHandler>,
    pause_at: CommitPause,
    gate_next: AtomicBool,
    entered: Notify,
    release: Notify,
}

impl GateNextCommitHandler {
    fn arm(&self) {
        self.gate_next.store(true, Ordering::SeqCst);
    }
}

#[lance_derive::async_trait]
impl CommitHandler for GateNextCommitHandler {
    fn is_manifest_write_once(&self) -> bool {
        self.inner.is_manifest_write_once()
    }

    fn is_version_not_found_definitive(&self) -> bool {
        self.inner.is_version_not_found_definitive()
    }

    fn propagate_commit_error_after_success(&self) -> bool {
        self.inner.propagate_commit_error_after_success()
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &lance_io::storage::Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<ManifestTransaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        let pause = self.gate_next.swap(false, Ordering::SeqCst);
        if pause && self.pause_at != CommitPause::AfterPublication {
            self.entered.notify_one();
            self.release.notified().await;
        }
        let result = self
            .inner
            .commit(
                manifest,
                indices,
                base_path,
                storage,
                manifest_writer,
                naming_scheme,
                transaction,
            )
            .await;
        if pause
            && (self.pause_at == CommitPause::AfterPublication
                || (self.pause_at == CommitPause::BeforeAndAfterConflict
                    && matches!(result, Err(CommitError::CommitConflict))))
        {
            self.entered.notify_one();
            self.release.notified().await;
        }
        result
    }
}

#[rstest::rstest]
#[case::acknowledged(false)]
#[case::lost_acknowledgement(true)]
#[tokio::test]
async fn test_reader_before_commit_acknowledgement(#[case] lose_ack: bool) {
    let dir = TempStrDir::default();
    let first = record_batch!(("id", Int32, [1, 2])).unwrap();
    let base = InsertBuilder::new(dir.as_str())
        .execute(vec![first.clone()])
        .await
        .unwrap();
    let inner = Arc::new(AmbiguousCommitHandler::default());
    if lose_ack {
        inner.fail_next(AmbiguousFailure::LandAndError);
    }
    let gate = Arc::new(GateNextCommitHandler {
        inner,
        pause_at: CommitPause::AfterPublication,
        gate_next: AtomicBool::new(true),
        entered: Notify::new(),
        release: Notify::new(),
    });
    let params = WriteParams {
        mode: WriteMode::Append,
        commit_handler: Some(gate.clone()),
        ..Default::default()
    };
    let writer = InsertBuilder::new(dir.as_str()).with_params(&params);
    let published = record_batch!(("id", Int32, [1, 2, 3, 4])).unwrap();
    let (result, ()) = tokio::time::timeout(std::time::Duration::from_secs(30), async {
        tokio::join!(
            writer.execute(vec![record_batch!(("id", Int32, [3, 4])).unwrap()]),
            async {
                gate.entered.notified().await;
                let reader = Dataset::open(dir.as_str()).await.unwrap();
                assert_eq!(reader.version_id(), 2);
                assert_eq!(reader.scan().try_into_batch().await.unwrap(), published);
                assert_eq!(base.scan().try_into_batch().await.unwrap(), first);
                gate.release.notify_one();
            }
        )
    })
    .await
    .expect("writer must reach the acknowledgement boundary");
    assert_eq!(result.unwrap().version_id(), 2);
    let latest = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(latest.versions().await.unwrap().len(), 2);
    assert_eq!(latest.scan().try_into_batch().await.unwrap(), published);
}

async fn stage_one_row_update(dir: &str) -> (Dataset, UncommittedMergeInsert) {
    let dataset = InsertBuilder::new(dir)
        .execute(vec![
            record_batch!(("id", Int32, [0, 1, 2, 3]), ("value", Int32, [0, 0, 0, 0])).unwrap(),
        ])
        .await
        .unwrap();
    let staged = MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap()
        .execute_uncommitted_batches(vec![
            record_batch!(("id", Int32, [1]), ("value", Int32, [10])).unwrap(),
        ])
        .await
        .unwrap();
    (dataset, staged)
}

#[rstest::rstest]
#[case::another_delete("id = 0", false)]
#[case::restore_rows("id = 0", true)]
#[case::restore_after_tentative_removal("id IN (0, 2, 3)", true)]
#[tokio::test]
async fn test_staged_merge_row_conflicts_retry_after_publication_race(
    #[case] first_delete: &str,
    #[case] restore: bool,
) {
    let dir = TempStrDir::default();
    let (mut dataset, staged) = stage_one_row_update(&dir).await;
    let read = Arc::new(dataset.clone());
    let original_fragment = read.fragments()[0].clone();
    dataset.delete(first_delete).await.unwrap();

    let handler = Arc::new(GateNextCommitHandler {
        inner: Arc::new(ConditionalPutCommitHandler),
        pause_at: CommitPause::BeforeAndAfterConflict,
        gate_next: AtomicBool::new(true),
        entered: Notify::new(),
        release: Notify::new(),
    });
    let commit = CommitBuilder::new(read)
        .with_commit_handler(handler.clone())
        .with_affected_rows(staged.affected_rows.unwrap())
        .with_inserted_row_count(staged.stats.num_inserted_rows)
        .execute(staged.transaction);
    tokio::pin!(commit);
    tokio::select! {
        _ = handler.entered.notified() => {}
        result = &mut commit => panic!("expected staged disjoint rows to commit after retry: {result:?}"),
    }
    if restore {
        let txn = Transaction::new(
            dataset.version_id(),
            Operation::Delete {
                updated_fragments: vec![original_fragment],
                deleted_fragment_ids: vec![],
                predicate: String::new(),
            },
            None,
        );
        CommitBuilder::new(Arc::new(dataset))
            .execute(txn)
            .await
            .unwrap();
    } else {
        dataset.delete("id = 2").await.unwrap();
    }
    handler.release.notify_one();
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        tokio::select! {
            _ = handler.entered.notified() => {}
            result = &mut commit => panic!("expected a conflict before retry: {result:?}"),
        }
    })
    .await
    .expect("losing publication must report a conflict");
    let observer = Dataset::open(dir.as_str()).await.unwrap();
    let winning_rows = if restore {
        vec![(0, 0), (1, 0), (2, 0), (3, 0)]
    } else {
        vec![(1, 0), (3, 0)]
    };
    assert_eq!(observer.version_id(), 3);
    assert_eq!(sorted_id_values(&observer).await, winning_rows);
    handler.release.notify_one();
    let committed = commit
        .await
        .expect("expected staged disjoint rows to commit after retry");
    assert_eq!(committed.version().version, 4);
    let expected = if restore {
        vec![(0, 0), (1, 10), (2, 0), (3, 0)]
    } else {
        vec![(1, 10), (3, 0)]
    };
    assert_eq!(sorted_id_values(&committed).await, expected);
    assert_eq!(sorted_id_values(&observer).await, winning_rows);
    let latest = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(latest.version_id(), 4);
    assert_eq!(sorted_id_values(&latest).await, expected);
}

async fn sorted_id_values(dataset: &Dataset) -> Vec<(i32, i32)> {
    let rows = dataset.scan().try_into_batch().await.unwrap();
    let ids = rows["id"].as_primitive::<Int32Type>();
    let values = rows["value"].as_primitive::<Int32Type>();
    let mut rows: Vec<_> = ids
        .values()
        .iter()
        .zip(values.values())
        .map(|(&id, &value)| (id, value))
        .collect();
    rows.sort_unstable();
    rows
}

#[derive(Clone, Copy, Debug)]
enum RowCommitPath {
    Commit,
    Rebase,
    RebaseNewestFirst,
}

#[rstest::rstest]
#[case::cleared(false, false)]
#[case::cleared_then_deleted(false, true)]
#[case::different_inline_mask(true, false)]
#[tokio::test]
async fn test_staged_merge_row_conflicts_after_intermediate_undelete(
    #[values(false, true)] supply_rows: bool,
    #[values(0, 1)] concurrent_id: i32,
    #[values(
        RowCommitPath::Commit,
        RowCommitPath::Rebase,
        RowCommitPath::RebaseNewestFirst
    )]
    path: RowCommitPath,
    #[case] replace_inline: bool,
    #[case] delete_again: bool,
) {
    let dir = TempStrDir::default();
    let (mut dataset, staged) = stage_one_row_update(&dir).await;
    let read = Arc::new(dataset.clone());
    let mut restored = read.fragments()[0].clone();
    if replace_inline {
        dataset
            .update_config([(
                crate::dataset::deletions::INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY,
                "4096",
            )])
            .await
            .unwrap();
    }
    dataset
        .delete(&format!("id = {concurrent_id}"))
        .await
        .unwrap();
    if replace_inline {
        // The row set of an inline deletion file lives in the manifest itself.
        restored = dataset.fragments()[0].clone();
        let file = restored.deletion_file.as_mut().unwrap();
        assert!(file.inline.is_some());
        let mut bytes = Vec::new();
        RoaringBitmap::from_iter([2])
            .serialize_into(&mut bytes)
            .unwrap();
        file.inline = Some(bytes.into());
    }
    // The final mask omits the concurrent writer's original deletion.
    let restore_rows = Transaction::new(
        dataset.version().version,
        Operation::Delete {
            updated_fragments: vec![restored],
            deleted_fragment_ids: vec![],
            predicate: String::new(),
        },
        None,
    );
    dataset = CommitBuilder::new(Arc::new(dataset))
        .execute(restore_rows)
        .await
        .unwrap();
    if delete_again {
        dataset.delete("id = 2").await.unwrap();
    }
    let latest_version = dataset.version().version;
    let affected = supply_rows.then(|| staged.affected_rows.unwrap());
    let result = if !matches!(path, RowCommitPath::Commit) {
        async {
            let mut rebase = crate::io::commit::conflict_resolver::TransactionRebase::try_new_with_inserted_row_count(
                &read,
                staged.transaction,
                affected.as_ref(),
                Some(staged.stats.num_inserted_rows),
            )
            .await?;
            let mut versions: Vec<_> = (read.version_id() + 1..=latest_version).collect();
            if matches!(path, RowCommitPath::RebaseNewestFirst) {
                versions.reverse();
            }
            for version in versions {
                let other = dataset.read_transaction_by_version(version).await?.unwrap();
                rebase.check_txn(&other, version)?;
            }
            let transaction = rebase.finish(&dataset).await?;
            CommitBuilder::new(Arc::new(dataset.clone()))
                .execute(transaction)
                .await
        }
        .await
    } else {
        let mut commit =
            CommitBuilder::new(read).with_inserted_row_count(staged.stats.num_inserted_rows);
        if let Some(affected) = affected {
            commit = commit.with_affected_rows(affected);
        }
        commit.execute(staged.transaction).await
    };
    let conflicts = !supply_rows || concurrent_id == 1;
    if conflicts {
        assert!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            "{result:?}"
        );
    } else {
        result.expect("the transient deletion was disjoint from the staged write");
    }
    dataset.checkout_latest().await.unwrap();
    assert_eq!(
        dataset.version().version,
        latest_version + u64::from(!conflicts)
    );
    let value = if conflicts { 0 } else { 10 };
    let mut expected = vec![(0, 0), (1, value), (3, 0)];
    if !replace_inline && !delete_again {
        expected.insert(2, (2, 0));
    }
    assert_eq!(sorted_id_values(&dataset).await, expected);
}

#[tokio::test]
async fn test_staged_merge_row_conflicts_out_of_bounds_deletion() {
    let dir = TempStrDir::default();
    let (mut dataset, staged) = stage_one_row_update(&dir).await;
    let read = Arc::new(dataset.clone());
    dataset.delete("id IN (0, 2)").await.unwrap();
    let mut rows = staged.affected_rows.unwrap();
    // Cardinality alone is insufficient to prove that every physical row was deleted.
    rows.insert(RowAddress::new_from_parts(0, 4).into());
    let result = CommitBuilder::new(read)
        .with_affected_rows(rows)
        .with_inserted_row_count(staged.stats.num_inserted_rows)
        .execute(staged.transaction)
        .await;
    assert!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        "{result:?}"
    );
    let latest = Dataset::open(&dir).await.unwrap();
    assert_eq!(latest.version_id(), dataset.version_id());
    assert_eq!(latest.count_rows(Some("id = 3".into())).await.unwrap(), 1);
}

/// Once the restore has checked its predecessor, a commit that wins the next
/// version must make the restore conflict instead of rebasing to a later
/// version.
#[tokio::test]
async fn test_restore_from_does_not_rebase_after_predecessor_validation() {
    let (dir, _) = restore_fence_dataset().await;
    let handler = Arc::new(GateNextCommitHandler {
        inner: Arc::new(ConditionalPutCommitHandler),
        pause_at: CommitPause::Before,
        gate_next: AtomicBool::new(false),
        entered: Notify::new(),
        release: Notify::new(),
    });
    handler.arm();

    let restore_handler: Arc<dyn CommitHandler> = handler.clone();
    let mut target = DatasetBuilder::from_uri(&dir)
        .with_read_params(ReadParams {
            commit_handler: Some(restore_handler),
            ..Default::default()
        })
        .load()
        .await
        .unwrap()
        .checkout_version(1)
        .await
        .unwrap();

    let restore = tokio::spawn(async move { target.restore_from(2).await });
    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        handler.entered.notified(),
    )
    .await
    .expect("restore must reach publication");

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]));
    Dataset::write(
        RecordBatchIterator::new([Ok(record_batch!(("id", Int32, [3])).unwrap())], schema),
        &dir,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    handler.release.notify_one();
    let error = restore.await.unwrap().unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { version: 3, .. }),
        "restore must not rebase after validation: {error:?}"
    );

    let latest = reopen(&dir).await;
    assert_eq!(latest.version().version, 3);
    assert_eq!(latest.count_rows(None).await.unwrap(), 3);
}

#[tokio::test]
async fn test_staged_commit_after_a_scan_does_not_rebase_past_a_racer() {
    let (dir, dataset) = restore_fence_dataset().await;
    let handler = Arc::new(GateNextCommitHandler {
        inner: Arc::new(ConditionalPutCommitHandler),
        pause_at: CommitPause::BeforeAndAfterConflict,
        gate_next: AtomicBool::new(false),
        entered: Notify::new(),
        release: Notify::new(),
    });
    handler.arm();

    let mut staged = dataset.begin_experimental_transaction().await.unwrap();
    staged
        .append(vec![record_batch!(("id", Int32, [3])).unwrap()])
        .await
        .unwrap();
    let staged_rows = staged.scan().unwrap().try_into_batch().await.unwrap();
    assert_eq!(staged_rows.num_rows(), 3);

    let gated_handler: Arc<dyn CommitHandler> = handler.clone();
    let commit = tokio::spawn(async move {
        staged
            .commit_with()
            .with_commit_handler(gated_handler)
            .execute()
            .await
    });
    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        handler.entered.notified(),
    )
    .await
    .expect("staged commit must reach publication");

    InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![record_batch!(("id", Int32, [4])).unwrap()])
        .await
        .unwrap();

    handler.release.notify_one();
    tokio::time::timeout(
        std::time::Duration::from_secs(30),
        handler.entered.notified(),
    )
    .await
    .expect("losing publication must report a conflict");
    let observer = reopen(&dir).await;
    assert_eq!(observer.version_id(), 3);
    let winning_rows = observer.scan().try_into_batch().await.unwrap();
    assert_eq!(
        winning_rows["id"].as_primitive::<Int32Type>().values(),
        &[1, 2, 4]
    );
    handler.release.notify_one();
    let error = commit.await.unwrap().unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { version: 3, .. }),
        "staged commit must not rebase after a scan: {error:?}"
    );

    assert_eq!(
        observer.scan().try_into_batch().await.unwrap(),
        winning_rows
    );
    let latest = reopen(&dir).await;
    assert_eq!(latest.version().version, 3);
    let rows = latest.scan().try_into_batch().await.unwrap();
    assert_eq!(rows["id"].as_primitive::<Int32Type>().values(), &[1, 2, 4]);
}

/// Partial RewriteColumns refresh in `build_manifest`: only matched physical
/// rows get `last_updated_at_version` bumped; same-fragment unmatched rows and
/// untouched fragments keep both version sequences.
#[tokio::test]
async fn test_build_manifest_partial_last_updated_rewrite_columns_stable_row_ids() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, false),
        ArrowField::new("x", DataType::Int32, false),
    ]));
    let batch0 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..8)),
            Arc::new(Int32Array::from(vec![0_i32; 8])),
        ],
    )
    .unwrap();
    let reader0 = RecordBatchIterator::new(vec![Ok(batch0)], schema.clone());
    let write_params = WriteParams {
        enable_stable_row_ids: true,
        data_storage_version: Some(LanceFileVersion::Stable),
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader0, uri, Some(write_params))
        .await
        .unwrap();

    let batch1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(100..108)),
            Arc::new(Int32Array::from(vec![0_i32; 8])),
        ],
    )
    .unwrap();
    let reader1 = RecordBatchIterator::new(vec![Ok(batch1)], schema.clone());
    dataset.append(reader1, None).await.unwrap();

    let frags = dataset.get_fragments();
    assert_eq!(
        frags.len(),
        2,
        "expected two fragments (append creates a new fragment)"
    );

    async fn scan_row_versions(ds: &Dataset) -> HashMap<(u32, u32), (u64, u64)> {
        let mut scanner = ds.scan();
        scanner
            .project(&[
                ROW_ADDR,
                ROW_LAST_UPDATED_AT_VERSION,
                ROW_CREATED_AT_VERSION,
            ])
            .unwrap();
        let batches = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let mut out = HashMap::new();
        for batch in batches {
            let addrs = batch
                .column_by_name(ROW_ADDR)
                .unwrap()
                .as_primitive::<UInt64Type>();
            let last = batch
                .column_by_name(ROW_LAST_UPDATED_AT_VERSION)
                .unwrap()
                .as_primitive::<UInt64Type>();
            let created = batch
                .column_by_name(ROW_CREATED_AT_VERSION)
                .unwrap()
                .as_primitive::<UInt64Type>();
            for row in 0..batch.num_rows() {
                let addr = RowAddress::from(addrs.value(row));
                out.insert(
                    (addr.fragment_id(), addr.row_offset()),
                    (last.value(row), created.value(row)),
                );
            }
        }
        out
    }

    let before = scan_row_versions(&dataset).await;
    assert_eq!(before.len(), 16);

    // Update only rows i in {2, 4, 6} within fragment 0 (physical offsets 2, 4, 6).
    let update_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, false),
        ArrowField::new("x", DataType::Int32, false),
    ]));
    let update_batch = RecordBatch::try_new(
        update_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![2, 4, 6])),
            Arc::new(Int32Array::from(vec![99, 99, 99])),
        ],
    )
    .unwrap();
    let right: Box<dyn arrow_array::RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
        vec![Ok(update_batch)].into_iter(),
        update_schema,
    ));

    let mut frag0 = dataset.get_fragment(0).unwrap();
    let u = frag0
        .update_columns_with_offsets(right, "i", "i")
        .await
        .unwrap();
    assert_eq!(u.matched_offsets.iter().count(), 3);
    for off in [2_u32, 4, 6] {
        assert!(u.matched_offsets.contains(off));
    }

    let updated_fragment_offsets = Some(UpdatedFragmentOffsets(HashMap::from([(
        u.fragment.id,
        u.matched_offsets,
    )])));

    let op = Operation::Update {
        removed_fragment_ids: vec![],
        updated_fragments: vec![u.fragment],
        new_fragments: vec![],
        fields_modified: u.fields_modified,
        mem_wal_dir_id: None,
        compacted_sstables: Vec::new(),
        fields_for_preserving_frag_bitmap: vec![],
        update_mode: Some(UpdateMode::RewriteColumns),
        inserted_rows_filter: None,
        updated_fragment_offsets,
    };

    let read_v = dataset.version().version;
    let dataset = Dataset::commit(
        uri,
        op,
        Some(read_v),
        None,
        None,
        Arc::new(Session::default()),
        true,
    )
    .await
    .unwrap();

    let new_v = dataset.version().version;
    assert_eq!(new_v, read_v + 1);

    let after = scan_row_versions(&dataset).await;
    for off in 0..8_u32 {
        let key = (0, off);
        let (last_before, created_before) = before[&key];
        let (last_after, created_after) = after[&key];
        assert_eq!(created_after, created_before);
        if off == 2 || off == 4 || off == 6 {
            assert_eq!(
                last_after, new_v,
                "matched row offset {off} should advance last_updated to new version"
            );
        } else {
            assert_eq!(
                last_after, last_before,
                "unmatched row offset {off} in fragment 0 should keep last_updated"
            );
        }
    }

    for off in 0..8_u32 {
        let key = (1, off);
        assert_eq!(
            after[&key], before[&key],
            "fragment 1 row offset {off}: both version columns unchanged"
        );
    }
}

/// Repro shape for issue 7700: write a, b, c; drop one column; add d. The
/// dropped id stays referenced by the data files and max_field_id stays 3.
async fn dataset_with_dropped_column(uri: &str, dropped: &str) -> Dataset {
    let arrow_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
        ArrowField::new("c", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(Int32Array::from(vec![10, 20])),
            Arc::new(Int32Array::from(vec![100, 200])),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], arrow_schema);
    let mut dataset = Dataset::write(reader, uri, None).await.unwrap();
    dataset.drop_columns(&[dropped]).await.unwrap();
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("d".into(), "CAST(5 AS INT)".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    let dropped_id = ["a", "b", "c"].iter().position(|c| *c == dropped).unwrap() as i32;
    let mut expected_ids: Vec<FieldId> = (0..3)
        .filter(|id| *id != dropped_id)
        .map(FieldId::from)
        .collect();
    expected_ids.push(FieldId::from(3));
    assert_eq!(dataset.schema().field_ids(), expected_ids);
    assert_eq!(dataset.manifest.max_field_id(), FieldId::from(3));
    dataset
}

/// Expected values of every column surviving `dropped`, plus d.
fn surviving_columns(dropped: &str) -> Vec<(&'static str, [i32; 2])> {
    [
        ("a", [1, 2]),
        ("b", [10, 20]),
        ("c", [100, 200]),
        ("d", [5, 5]),
    ]
    .into_iter()
    .filter(|(name, _)| *name != dropped)
    .collect()
}

fn assert_columns(batch: &RecordBatch, cols: &[(&str, [i32; 2])]) {
    for (name, expected) in cols {
        let col = &batch[*name];
        assert_eq!(
            col.as_primitive::<Int32Type>().values(),
            expected,
            "column {}",
            name
        );
    }
}

async fn commit_merge(dataset: &Dataset, schema: LanceSchema) -> Result<Dataset> {
    let fragments = dataset
        .get_fragments()
        .iter()
        .map(|f| f.metadata().clone())
        .collect();
    Dataset::commit(
        Arc::new(dataset.clone()),
        Operation::Merge {
            fragments,
            schema,
            preserves_nullability: true,
        },
        Some(dataset.manifest.version),
        None,
        None,
        dataset.session(),
        false,
    )
    .await
}

#[rstest::rstest]
#[tokio::test]
async fn test_alter_columns_rename_and_cast(
    #[values(false, true)] non_reusable_field_ids: bool,
    #[values(false, true)] rename_first: bool,
) -> Result<()> {
    let batch = record_batch!(
        ("id", Int32, [1, 2, 3]),
        ("name", Utf8, [Some("a"), None, Some("c")])
    )?;
    let uri = "memory://";
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await?;
    assert_eq!(dataset.fragments().len(), 2);
    if non_reusable_field_ids {
        dataset.migrate_to_non_reusable_field_ids().await?;
    }
    let version = dataset.version().version;
    let name_id = dataset.schema().field("name").unwrap().id;
    let max_field_id = dataset.manifest.max_field_id();
    let original = dataset.clone();

    let mut alterations = [
        ColumnAlteration::new("id".into()).cast_to(DataType::Int64),
        ColumnAlteration::new("name".into()).rename("full_name".into()),
    ];
    if rename_first {
        alterations.reverse();
    }
    dataset.alter_columns(&alterations).await?;
    dataset.validate().await?;

    assert_eq!(dataset.version().version, version + 1);
    assert!(dataset.schema().field("name").is_none());
    assert_eq!(dataset.schema().field("full_name").unwrap().id, name_id);
    let id_field = dataset.schema().field("id").unwrap();
    assert!(id_field.id > max_field_id);
    assert_eq!(id_field.data_type(), DataType::Int64);

    let reopened = original.checkout_version(version + 1).await?;
    assert_eq!(reopened.schema(), dataset.schema());
    let data = reopened.scan().try_into_batch().await?;
    assert_eq!(data["id"].as_ref(), &Int64Array::from(vec![1, 2, 3]));
    assert_eq!(data["full_name"].as_ref(), batch["name"].as_ref());
    Ok(())
}

#[rstest::rstest]
#[case::cast(false)]
#[case::drop_and_readd(true)]
#[tokio::test]
async fn test_append_conflicts_with_concurrent_schema_change(
    #[case] drop_and_readd: bool,
    #[values(false, true)] streaming_write: bool,
) {
    let batch = record_batch!(
        ("id", Int64, [1, 2, 3, 4]),
        ("x", Int64, [Some(5), None, Some(7), Some(9)])
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            session: Some(Arc::new(Session::default())),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 2);
    let session = dataset.session();
    let mut changed = dataset.clone();
    let change_schema = async move {
        if drop_and_readd {
            changed.drop_columns(&["x"]).await.unwrap();
            changed
                .add_columns(
                    NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![
                        ArrowField::new("x", DataType::Int64, true),
                    ]))),
                    None,
                    None,
                )
                .await
                .unwrap();
        } else {
            changed
                .alter_columns(&[ColumnAlteration::new("x".into()).cast_to(DataType::Int32)])
                .await
                .unwrap();
        }
    };
    let append_batch = record_batch!(("id", Int64, [5, 6]), ("x", Int64, [Some(3), None])).unwrap();
    let error = if streaming_write {
        // The writer peeks the first batch before opening the URI. Change the
        // schema on the second poll, after the append has resolved its schema.
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            append_batch.schema(),
            futures::stream::iter([Ok(append_batch.clone())]).chain(futures::stream::once(
                async move {
                    change_schema.await;
                    Ok(append_batch)
                },
            )),
        ));
        InsertBuilder::new(dataset.uri())
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                session: Some(session),
                ..Default::default()
            })
            .execute_stream(stream)
            .await
            .unwrap_err()
    } else {
        change_schema.await;
        dataset
            .append(
                RecordBatchIterator::new([Ok(append_batch.clone())], append_batch.schema()),
                None,
            )
            .await
            .unwrap_err()
    };
    assert!(matches!(error, Error::RetryableCommitConflict { .. }));
    let message = error.to_string();
    assert!(
        message.contains("Append") && message.contains("Please retry"),
        "{message}"
    );

    dataset.checkout_latest().await.unwrap();
    assert_eq!(
        dataset.version().version,
        if drop_and_readd { 3 } else { 2 }
    );
    assert_eq!(dataset.count_rows(None).await.unwrap(), 4);
    let retry = if drop_and_readd {
        record_batch!(("id", Int64, [5]), ("x", Int64, [3])).unwrap()
    } else {
        record_batch!(("id", Int64, [5]), ("x", Int32, [3])).unwrap()
    };
    dataset
        .append(
            RecordBatchIterator::new([Ok(retry.clone())], retry.schema()),
            None,
        )
        .await
        .unwrap();
    let rows = dataset
        .scan()
        .filter("id = 5")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(rows.num_rows(), 1);
    assert_eq!(rows["x"].null_count(), 0);
    if drop_and_readd {
        assert_eq!(rows["x"].as_primitive::<Int64Type>().value(0), 3);
    } else {
        assert_eq!(rows["x"].as_primitive::<Int32Type>().value(0), 3);
    }
}

/// `batch` appended as an action set over `read`, staged but not committed.
async fn stage_action_append(read: &Arc<Dataset>, batch: RecordBatch) -> Transaction {
    let Operation::Append { fragments } = InsertBuilder::new(read.clone())
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute_uncommitted(vec![batch])
        .await
        .unwrap()
        .operation
    else {
        unreachable!("an uncommitted append stages Operation::Append");
    };
    let mut actions = Vec::new();
    for (token, fragment) in (0u32..).zip(fragments) {
        actions.push(Action::AddFragment(AddFragment::new_unchecked(
            AddFragmentParts {
                id: Ref::Local(token),
                physical_rows: fragment.physical_rows.unwrap() as u64,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: fragment
                    .clustering_id
                    .map(|id| Ref::Committed(u64::from(id))),
                metadata: Arc::new(fragment.metadata),
                data_change: true,
            },
        )));
        for mut file in fragment.files {
            let fields = file
                .fields
                .iter()
                .copied()
                .map(FieldRef::Committed)
                .collect();
            file.fields = Default::default();
            actions.push(Action::AddDataFile(
                AddDataFile::try_new_unchecked(Ref::Local(token), file, fields, None, true)
                    .unwrap(),
            ));
        }
    }
    Transaction::new_from_version(
        read.manifest.version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "append", actions,
        )])),
    )
}

/// On a table whose field ids are reusable, a column added after a drop may
/// take the dropped field's id. An action append that read before both is
/// adapted to the drop: its values for the dropped field never show up in
/// the column that took its id.
#[tokio::test]
async fn test_action_append_over_a_drop_then_an_add_reusing_the_id() {
    let batch = record_batch!(("id", Int64, [1, 2])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    // A data file of its own, so the drop removes it and nothing references
    // the id any more.
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("x".into(), "id * 10".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    let read = Arc::new(dataset.clone());
    let append_batch = record_batch!(("id", Int64, [3]), ("x", Int64, [7])).unwrap();
    let append = stage_action_append(&read, append_batch).await;

    let x_id = dataset.schema().field("x").unwrap().id;
    dataset.drop_columns(&["x"]).await.unwrap();
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("y".into(), "CAST(NULL AS BIGINT)".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.schema().field("y").unwrap().id, x_id);

    let committed = CommitBuilder::new(read.clone())
        .with_experimental_composite_operations(true)
        .execute(append)
        .await
        .unwrap();
    let reopened = read
        .checkout_version(committed.version().version)
        .await
        .unwrap();
    let rows = reopened.scan().try_into_batch().await.unwrap();
    assert_eq!(rows["id"].as_ref(), &Int64Array::from(vec![1, 2, 3]));
    assert_eq!(
        rows["y"].as_ref(),
        &Int64Array::from(vec![None, None, None])
    );
}

/// An action set appending values for a field that a cast replaces since it
/// read cannot be adapted as it is to a drop: the cast field would read its
/// rows as null. A cast that also renames the field is still a replacement.
#[rstest::rstest]
#[tokio::test]
async fn test_action_append_conflicts_with_concurrent_cast(#[values(false, true)] rename: bool) {
    let batch = record_batch!(("id", Int64, [1, 2]), ("x", Int64, [Some(5), None])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let read = Arc::new(dataset.clone());

    let append_batch = record_batch!(("id", Int64, [3]), ("x", Int64, [7])).unwrap();
    let append = stage_action_append(&read, append_batch).await;

    let mut cast = ColumnAlteration::new("x".into()).cast_to(DataType::Int32);
    if rename {
        cast = cast.rename("y".into());
    }
    dataset.alter_columns(&[cast]).await.unwrap();

    let error = CommitBuilder::new(read.clone())
        .with_experimental_composite_operations(true)
        .execute(append)
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );

    let reopened = read
        .checkout_version(dataset.version().version)
        .await
        .unwrap();
    let name = if rename { "y" } else { "x" };
    let rows = reopened.scan().try_into_batch().await.unwrap();
    assert_eq!(rows[name].as_ref(), &Int32Array::from(vec![Some(5), None]));
}

#[rstest::rstest]
#[case::rename("rename")]
#[case::nullable_add("add")]
#[case::drop("drop")]
#[tokio::test]
async fn test_append_allows_compatible_concurrent_schema_change(#[case] change: &str) {
    let batch = record_batch!(("id", Int64, [1, 2]), ("x", Int64, [Some(5), None])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut changed = dataset.clone();
    if change == "drop" {
        changed.drop_columns(&["x"]).await.unwrap();
    } else if change == "rename" {
        changed
            .alter_columns(&[ColumnAlteration::new("x".into()).rename("y".into())])
            .await
            .unwrap();
    } else {
        changed
            .add_columns(
                NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![ArrowField::new(
                    "y",
                    DataType::Int64,
                    true,
                )]))),
                None,
                None,
            )
            .await
            .unwrap();
    }
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    let rows = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(rows.num_rows(), 4);
    assert_eq!(rows["id"].as_ref(), &Int64Array::from(vec![1, 2, 1, 2]));
    if change == "drop" {
        assert!(rows.schema().field_with_name("x").is_err());
    } else {
        assert_eq!(
            rows[if change == "rename" { "y" } else { "x" }].as_ref(),
            &Int64Array::from(vec![Some(5), None, Some(5), None])
        );
    }
    if change == "add" {
        assert_eq!(rows["y"].null_count(), 4);
    }
}

/// While field ids are reusable, a column added after a drop can take the
/// dropped column's id. An append that read the table before both must not
/// land its values for the dropped column in the new one.
#[rstest::rstest]
#[case::same_type(DataType::Int64, false)]
#[case::other_type(DataType::Utf8, false)]
#[case::same_type_action_set(DataType::Int64, true)]
#[case::other_type_action_set(DataType::Utf8, true)]
#[tokio::test]
async fn test_append_conflicts_with_concurrent_drop_and_reused_field_id(
    #[case] new_type: DataType,
    #[case] add_as_action_set: bool,
) {
    let batch = record_batch!(("id", Int64, [1, 2])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    // A data file of its own, so the drop removes the file and nothing
    // references the id any more.
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("x".into(), "id * 10".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    let mut stale = dataset.clone();
    let x_id = dataset.schema().field("x").unwrap().id;
    dataset.drop_columns(&["x"]).await.unwrap();
    let y = ArrowField::new("y", new_type, true);
    if add_as_action_set {
        // The column comes back through an `AddField` action, whose id is
        // only minted when it applies.
        let read_version = dataset.version().version;
        let transaction = Transaction::new(
            read_version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "add y",
                vec![Action::AddField(AddField::new(
                    0,
                    LanceCoreField::try_from(&y).unwrap(),
                ))],
            )])),
            None,
        );
        dataset = CommitBuilder::new(Arc::new(dataset))
            .with_experimental_composite_operations(true)
            .execute(transaction)
            .await
            .unwrap();
    } else {
        dataset
            .add_columns(
                NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![y]))),
                None,
                None,
            )
            .await
            .unwrap();
    }
    assert_eq!(dataset.schema().field("y").unwrap().id, x_id);

    let append_batch = record_batch!(("id", Int64, [3]), ("x", Int64, [7])).unwrap();
    let result = stale
        .append(
            RecordBatchIterator::new([Ok(append_batch.clone())], append_batch.schema()),
            None,
        )
        .await;
    assert!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        "{result:?}"
    );

    dataset.checkout_latest().await.unwrap();
    let rows = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(rows["id"].as_ref(), &Int64Array::from(vec![1, 2]));
    assert_eq!(rows["y"].null_count(), 2);
}

// Which clause rejects the lossy round-trip depends on the hole's
// position: a hole before the last field remaps a shared id, while a
// hole at the end reuses the dropped id for the new field.
#[rstest::rstest]
#[case::drop_a_remaps_shared_id("a", "remaps field id 1 from \"b\" to \"c\"")]
#[case::drop_b_remaps_shared_id("b", "remaps field id 2 from \"c\" to \"d\"")]
#[case::drop_c_reuses_dropped_id("c", "assigns id 2 to new field \"d\"")]
#[tokio::test]
async fn test_merge_rejects_renumbered_field_ids(#[case] dropped: &str, #[case] expected: &str) {
    let dataset = dataset_with_dropped_column("memory://", dropped).await;

    let arrow_schema = ArrowSchema::from(dataset.schema());
    let renumbered = LanceSchema::try_from(&arrow_schema).unwrap();
    assert_eq!(
        renumbered.field_ids(),
        vec![FieldId::from(0), FieldId::from(1), FieldId::from(2)]
    );

    let err = commit_merge(&dataset, renumbered).await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);
    let message = err.to_string();
    assert!(message.contains(expected), "unexpected error: {}", message);
}

#[tokio::test]
async fn test_merge_rejects_dropped_field_id_reuse() {
    // Deliberate reuse of a tombstoned id, as opposed to the renumbering
    // accident covered above.
    let dataset = dataset_with_dropped_column("memory://", "b").await;

    let mut schema = dataset.schema().clone();
    let mut field = LanceCoreField::try_from(&ArrowField::new("e", DataType::Int32, true)).unwrap();
    field.id = FieldId::from(1);
    schema.fields.push(field);

    let err = commit_merge(&dataset, schema).await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);
    let message = err.to_string();
    assert!(
        message.contains("assigns id 1 to new field \"e\"")
            && message.contains("must use ids of at least 4"),
        "unexpected error: {}",
        message
    );
}

#[tokio::test]
async fn test_merge_rejects_renumbered_nested_field_ids() {
    // A hole inside a struct shifts a nested leaf's id onto a field
    // outside the struct on renumbering; the full-path comparison must
    // catch the cross-parent remap.
    let struct_fields = Fields::from(vec![
        ArrowField::new("x", DataType::Int32, true),
        ArrowField::new("y", DataType::Int32, true),
    ]);
    let arrow_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("s", DataType::Struct(struct_fields.clone()), true),
        ArrowField::new("z", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![
            Arc::new(StructArray::new(
                struct_fields,
                vec![
                    Arc::new(Int32Array::from(vec![1, 2])),
                    Arc::new(Int32Array::from(vec![10, 20])),
                ],
                None,
            )),
            Arc::new(Int32Array::from(vec![100, 200])),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], arrow_schema);
    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
    dataset.drop_columns(&["s.x"]).await.unwrap();
    assert_eq!(
        dataset.schema().field_ids(),
        vec![FieldId::from(0), FieldId::from(2), FieldId::from(3)]
    );

    let arrow_schema = ArrowSchema::from(dataset.schema());
    let renumbered = LanceSchema::try_from(&arrow_schema).unwrap();
    assert_eq!(
        renumbered.field_ids(),
        vec![FieldId::from(0), FieldId::from(1), FieldId::from(2)]
    );

    let err = commit_merge(&dataset, renumbered).await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);
    let message = err.to_string();
    assert!(
        message.contains("remaps field id 2 from \"s.y\" to \"z\""),
        "unexpected error: {}",
        message
    );
}

#[rstest::rstest]
#[case::dropped_parent(false)]
#[case::retained_parent(true)]
#[tokio::test]
async fn test_merge_rejects_move_with_stale_parent_id(#[case] retain_parent: bool) -> Result<()> {
    let nested = StructArray::from(record_batch!(
        ("x", Int32, [Some(1), None, Some(3)]),
        ("y", Int32, [10, 20, 30])
    )?);
    let batch = RecordBatch::try_from_iter([("s", Arc::new(nested) as Arc<dyn Array>)])?;
    let uri = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await?;
    assert_eq!(dataset.fragments().len(), 2);
    let version = dataset.version().version;

    let mut moved = dataset.schema().clone();
    let mut child = moved.fields[0].children.remove(0);
    assert_eq!(child.parent_id, moved.fields[0].id);
    if !retain_parent {
        moved.fields.clear();
    }
    child.name = "renamed".into();
    moved.fields.push(child);
    moved.validate()?;

    let err = commit_merge(&dataset, moved).await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string()
            .contains("inconsistent parent ids for field id 1"),
        "{err}"
    );

    // A rejected merge must leave the persisted version readable with its original schema.
    let reopened = Dataset::open(&uri).await?;
    assert_eq!(reopened.version().version, version);
    assert_eq!(reopened.schema(), dataset.schema());
    assert_eq!(reopened.scan().try_into_batch().await?, batch);
    Ok(())
}

#[rstest::rstest]
#[case::drop_a("a")]
#[case::drop_b("b")]
#[case::drop_c("c")]
#[tokio::test]
async fn test_merge_allows_id_preserving_schema_change(#[case] dropped: &str) {
    let dataset = dataset_with_dropped_column("memory://", dropped).await;

    let survivors = surviving_columns(dropped);
    let first_id = dataset.schema().field(survivors[0].0).unwrap().id;
    let mut schema = dataset.schema().clone();
    schema
        .mut_field_by_id(first_id)
        .unwrap()
        .metadata
        .insert("wm".into(), "42".into());

    let dataset = commit_merge(&dataset, schema).await.unwrap();
    assert_eq!(
        dataset
            .schema()
            .field(survivors[0].0)
            .unwrap()
            .metadata
            .get("wm"),
        Some(&"42".to_string())
    );

    let batch = dataset.scan().try_into_batch().await.unwrap();
    assert_columns(&batch, &survivors);
}

#[rstest::rstest]
#[case::drop_a("a")]
#[case::drop_b("b")]
#[case::drop_c("c")]
#[tokio::test]
async fn test_merge_allows_dropping_field(#[case] dropped: &str) {
    let dataset = dataset_with_dropped_column("memory://", dropped).await;

    let mut survivors = surviving_columns(dropped);
    let omitted = survivors.remove(0);
    let names: Vec<&str> = survivors.iter().map(|(n, _)| *n).collect();
    let schema = dataset.schema().project(&names).unwrap();

    let dataset = commit_merge(&dataset, schema).await.unwrap();
    assert!(dataset.schema().field(omitted.0).is_none());

    let batch = dataset.scan().try_into_batch().await.unwrap();
    assert_columns(&batch, &survivors);
}

#[tokio::test]
async fn test_merge_rejects_schema_only_path_remap() {
    let dataset = dataset_with_dropped_column("memory://", "c").await;
    let prior_id = dataset.schema().field("a").unwrap().id;
    let fresh_id = FieldId::from(dataset.manifest.max_field_id().get() + 1);

    let mut schema = dataset.schema().clone();
    schema.mut_field_by_id(prior_id).unwrap().id = fresh_id;

    let err = commit_merge(&dataset, schema).await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);
    let message = err.to_string();
    assert!(
        message.contains(&format!(
            "remaps existing field \"a\" from id {} to id {}",
            prior_id, fresh_id
        )) && message.contains("base data file"),
        "unexpected error: {}",
        message
    );
}

#[rstest::rstest]
#[case::logical_type(DataType::Float32, true, "logical type")]
#[case::nullability(DataType::Int32, false, "nullable")]
#[tokio::test]
async fn test_merge_rejects_shared_id_type_or_nullability_change(
    #[case] data_type: DataType,
    #[case] nullable: bool,
    #[case] expected: &str,
) {
    let dataset = dataset_with_dropped_column("memory://", "c").await;
    let field_id = dataset.schema().field("a").unwrap().id;

    let mut schema = dataset.schema().clone();
    let field = schema.mut_field_by_id(field_id).unwrap();
    field.logical_type = LogicalType::try_from(&data_type).unwrap();
    field.nullable = nullable;

    let err = commit_merge(&dataset, schema).await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);
    let message = err.to_string();
    assert!(
        message.contains(&format!("changes field id {} (\"a\")", field_id))
            && message.contains(expected),
        "unexpected error: {}",
        message
    );
}

/// The pure schema/fragment-shape half of this check lives in
/// `lance_table::transaction`'s `test_merge_allows_rewritten_fresh_field_id`;
/// this covers the `Dataset`-level effect of a rewrite that assigns a fresh
/// field id.
#[tokio::test]
async fn test_alter_columns_materializes_fresh_field_id_in_every_fragment() {
    let mut dataset = dataset_with_dropped_column("memory://", "c").await;
    let prior_id = dataset.schema().field("a").unwrap().id;
    dataset
        .alter_columns(&[ColumnAlteration::new("a".into()).cast_to(DataType::Int64)])
        .await
        .unwrap();
    let new_id = dataset.schema().field("a").unwrap().id;
    assert_ne!(new_id, prior_id);
    assert!(
        dataset.get_fragments().iter().all(|fragment| {
            fragment
                .metadata()
                .files
                .iter()
                .any(|file| file.fields.contains(&new_id))
        }),
        "alter_columns must materialize the fresh id in every fragment base file"
    );
    let batch = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(batch["a"].as_primitive::<Int64Type>().values(), &[1, 2]);
}

#[rstest::rstest]
#[case::independent(vec![FieldId::from(0)], None)]
#[case::repeated_carried_field(vec![FieldId::from(1), FieldId::from(1)], Some("more than once"))]
#[tokio::test]
async fn test_create_index_commits_independent_covering_fields(
    #[case] covering_fields: Vec<FieldId>,
    #[case] refusal: Option<&str>,
) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, false),
        ArrowField::new("x", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..8)),
            Arc::new(Int32Array::from(vec![0_i32; 8])),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let mut dataset = Dataset::write(reader, uri, None).await.unwrap();

    let index = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "covered_idx".to_string(),
        fields: vec![FieldId::from(0), FieldId::from(1)],
        covering_fields: covering_fields.clone(),
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(RoaringBitmap::from_iter([0u32])),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };

    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![index],
            removed_indices: vec![],
        },
        None,
    );

    let committed = dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await;
    if let Some(refusal) = refusal {
        let err = committed.expect_err("a repeated carried field must not commit");
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        assert!(
            err.to_string().contains(refusal),
            "unexpected message: {err}"
        );
        return;
    }
    committed.unwrap();
    let covering = FLAG_COVERED_INDEX_METADATA | FLAG_INDEPENDENT_COVERING_FIELDS;
    assert_eq!(dataset.manifest.reader_feature_flags & covering, covering);
    assert_eq!(dataset.manifest.writer_feature_flags & covering, covering);
    let reopened = DatasetBuilder::from_uri(uri).load().await.unwrap();
    let stored = reopened.load_indices().await.unwrap();
    assert_eq!(
        stored[0].keyed_fields(),
        [FieldId::from(0), FieldId::from(1)]
    );
    assert_eq!(stored[0].covering_fields, covering_fields);
}

/// A shallow clone copies the index metadata wholesale, `covering_fields`
/// included, but `Manifest::shallow_clone` builds the new manifest directly --
/// `Operation::Clone` is refused by `build_manifest` -- so the fence is not
/// recomputed there and has to be carried explicitly. Without that, a clone of
/// a covered table comes back unfenced and a build predating covering can open
/// it and read carried columns as keyed ones.
#[tokio::test]
async fn test_shallow_clone_preserves_the_covering_fence() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, false),
        ArrowField::new("x", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..8)),
            Arc::new(Int32Array::from(vec![0_i32; 8])),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let mut dataset = Dataset::write(reader, uri, None).await.unwrap();
    let index = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "covered_idx".to_string(),
        fields: vec![FieldId::from(0), FieldId::from(1)],
        covering_fields: vec![FieldId::from(1)],
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(RoaringBitmap::from_iter([0u32])),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::CreateIndex {
                    new_indices: vec![index],
                    removed_indices: vec![],
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    assert_ne!(
        dataset.manifest.reader_feature_flags & FLAG_COVERED_INDEX_METADATA,
        0,
        "precondition: the source table is fenced"
    );

    let clone_dir = TempStrDir::default();
    let cloned = dataset
        .shallow_clone(clone_dir.as_str(), dataset.version().version, None)
        .await
        .unwrap();

    // The clone really does carry the covering declaration, so it really does
    // need the fence -- assert that first, or the flag check below could pass
    // for a clone that simply dropped the index.
    let cloned_indices = cloned.load_indices().await.unwrap();
    assert_eq!(
        cloned_indices
            .iter()
            .find(|i| i.name == "covered_idx")
            .map(|i| i.covering_fields.clone()),
        Some(vec![FieldId::from(1)]),
        "precondition: the clone carries the covering declaration"
    );
    assert_ne!(
        cloned.manifest.reader_feature_flags & FLAG_COVERED_INDEX_METADATA,
        0,
        "a clone of a covered table must stay fenced for readers"
    );
    assert_ne!(
        cloned.manifest.writer_feature_flags & FLAG_COVERED_INDEX_METADATA,
        0,
        "a clone of a covered table must stay fenced for writers"
    );
}

#[tokio::test]
async fn test_row_addr_index_writer_fence_survives_dataset_operations() {
    let dir = TempStrDir::default();
    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(12), BatchCount::from(1));
    let mut dataset = Dataset::write(
        reader,
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let indexed_version = dataset.version().version;
    let assert_fenced = |dataset: &Dataset| {
        let flag = FLAG_ROW_ADDR_INDICES;
        assert_ne!(dataset.manifest.writer_feature_flags & flag, 0);
        assert_eq!(dataset.manifest.reader_feature_flags & flag, 0);
    };
    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert_fenced(&dataset);

    let dataset = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id < 2")
        .unwrap()
        .set("value", "value + 100")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    assert_fenced(&dataset);
    assert_eq!(
        dataset
            .scan()
            .filter("id < 2")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap()
            .num_rows(),
        2
    );

    let mut dataset = dataset.as_ref().clone();
    let clone_dir = TempStrDir::default();
    let cloned = dataset
        .shallow_clone(clone_dir.as_str(), dataset.version().version, None)
        .await
        .unwrap();
    assert_fenced(&cloned);

    dataset.drop_index("id_idx").await.unwrap();
    assert_eq!(
        dataset.manifest.writer_feature_flags & FLAG_ROW_ADDR_INDICES,
        0
    );

    let mut dataset = dataset.checkout_version(indexed_version).await.unwrap();
    dataset.restore().await.unwrap();
    let restored = Dataset::open(dir.as_str()).await.unwrap();
    assert_fenced(&restored);
}

/// v15 knows the row-address bit but takes a full text segment for one that
/// stores row ids, so only the minor-versions bit keeps its writers out (#13320).
#[tokio::test]
async fn test_row_addr_fts_index_fences_v15_writers() {
    let dir = TempStrDir::default();
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("text", Utf8, ["hello a", "hello b", "hello c", "hello d"])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let unindexed_version = dataset.version().version;
    let is_fenced = |dataset: &Dataset| {
        let flag = FLAG_INDEX_MINOR_VERSIONS;
        assert_eq!(dataset.manifest.reader_feature_flags & flag, 0);
        dataset.manifest.writer_feature_flags & flag != 0
    };
    assert!(!is_fenced(&dataset));

    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".to_string()),
            &lance_index::scalar::InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let mut dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert!(dataset.load_indices().await.unwrap()[0].results_are_row_addrs());
    assert!(is_fenced(&dataset));

    let clone_dir = TempStrDir::default();
    let cloned = dataset
        .shallow_clone(clone_dir.as_str(), dataset.version().version, None)
        .await
        .unwrap();
    assert!(is_fenced(&cloned));

    // This build still writes the table, and the bit outlives the index.
    dataset.delete("id = 0").await.unwrap();
    assert!(is_fenced(&dataset));
    dataset.drop_index("text_idx").await.unwrap();
    assert!(is_fenced(&dataset));

    let mut dataset = dataset.checkout_version(unindexed_version).await.unwrap();
    assert!(!is_fenced(&dataset));
    dataset.restore().await.unwrap();
    assert!(is_fenced(&dataset));
}

/// Covering redefines what `fields` means, so a build that predates it would
/// select a vector index by membership of `fields` and answer a query on a
/// merely-carried column with an index keyed on a different one. The fence is
/// the feature flag: a covering commit must set it in both words so such a
/// build refuses the table outright, and dropping the last covering index
/// must clear it again rather than fence the table forever.
#[tokio::test]
async fn test_covering_commit_fences_the_table_with_a_feature_flag() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, false),
        ArrowField::new("x", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..8)),
            Arc::new(Int32Array::from(vec![0_i32; 8])),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let mut dataset = Dataset::write(reader, uri, None).await.unwrap();

    assert_eq!(
        dataset.manifest.reader_feature_flags & FLAG_COVERED_INDEX_METADATA,
        0,
        "precondition: a plain dataset carries no covering fence"
    );

    let index = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "covered_idx".to_string(),
        fields: vec![FieldId::from(0), FieldId::from(1)],
        covering_fields: vec![FieldId::from(1)],
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(RoaringBitmap::from_iter([0u32])),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let uuid = index.uuid;

    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::CreateIndex {
                    new_indices: vec![index.clone()],
                    removed_indices: vec![],
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();

    // Both words: a reader would select the wrong index, a writer would
    // mismaintain it.
    assert_ne!(
        dataset.manifest.reader_feature_flags & FLAG_COVERED_INDEX_METADATA,
        0,
        "a covering commit must fence readers"
    );
    assert_ne!(
        dataset.manifest.writer_feature_flags & FLAG_COVERED_INDEX_METADATA,
        0,
        "a covering commit must fence writers"
    );

    // The flag has to survive the reload, not just the in-memory manifest:
    // `apply_feature_flags` runs a second time in `write_manifest_file` and
    // resets both words.
    let reopened = Dataset::open(uri).await.unwrap();
    assert_ne!(
        reopened.manifest.reader_feature_flags & FLAG_COVERED_INDEX_METADATA,
        0,
        "the fence must be persisted, not only set in memory"
    );

    // An ordinary commit that has nothing to do with indices must not drop the
    // fence. `Manifest::new_from_previous` zeroes both flag words, so the bit
    // survives only because `build_manifest` re-derives it from the surviving
    // index list on every commit rather than inheriting it -- an append is the
    // cheapest way to pin that.
    let mut dataset = reopened;
    let more = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(8..16)),
            Arc::new(Int32Array::from(vec![1_i32; 8])),
        ],
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(more)], schema.clone()),
            None,
        )
        .await
        .unwrap();
    assert_ne!(
        dataset.manifest.reader_feature_flags & FLAG_COVERED_INDEX_METADATA,
        0,
        "an ordinary append must not lift the covering fence"
    );
    assert_ne!(
        dataset.manifest.writer_feature_flags & FLAG_COVERED_INDEX_METADATA,
        0,
        "an ordinary append must not lift the writer half of the fence"
    );

    // Dropping the last covering index lifts the fence. Nothing clears the bit
    // explicitly -- the words start zeroed and it is simply not set again -- so
    // this is the pin against someone making the fence sticky via an inherit
    // step, the way MemWAL catch-up is.
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::CreateIndex {
                    new_indices: vec![],
                    removed_indices: vec![IndexMetadata { uuid, ..index }],
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    assert_eq!(
        dataset.manifest.reader_feature_flags & FLAG_COVERED_INDEX_METADATA,
        0,
        "dropping the last covering index must clear the fence"
    );
}

mod composite {
    //! End-to-end coverage for committing an action set against a real dataset.
    //!
    //! Each of these is a single commit that does work a named operation would
    //! have needed several commits for: a fragment is added and then modified, a
    //! field is added and then filled, all inside one version. That is what the
    //! action vocabulary buys -- steps that reference each other's minted ids can
    //! be squashed into one atomic manifest change.
    //!
    //! The commit path checks that a referenced data file exists, so most tests
    //! point their actions at files the fixture dataset already wrote and inspect
    //! the resulting manifests rather than read values -- the files hold the
    //! wrong columns for where they end up attached. Tests that need real values
    //! write a fixture whose columns stay aligned and read through the scanner.

    use std::sync::Arc;

    use crate::dataset::{CommitBuilder, InsertBuilder, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::index::loading::load_all_indices;
    use crate::index::vector::VectorIndexParams;
    use crate::{Dataset, Error, Result};
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int32Type, UInt64Type};
    use arrow_array::{
        Array, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, StructArray,
    };
    use arrow_schema::{DataType, Field, Schema};
    use futures::{TryStreamExt, stream};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::datatypes::{Field as LanceField, FieldId};
    use lance_core::utils::tempfile::TempStrDir;
    use lance_file::version::LanceFileVersion;
    use lance_index::IndexType;
    use lance_index::pb::vector_index_details::{Compression, FlatCompression};
    use lance_index::pb::{VectorIndexDetails, VectorMetricType};
    use lance_index::scalar::ScalarIndexParams;
    use lance_index::vector::{
        hnsw::builder::HnswBuildParams, ivf::IvfBuildParams, sq::builder::SQBuildParams,
    };
    use lance_linalg::distance::DistanceType;
    use lance_table::feature_flags::{
        FLAG_COVERED_INDEX_METADATA, FLAG_MANAGED_BLOBS, FLAG_OBJECT_METADATA,
        MANAGED_BLOBS_META_KEY,
    };
    use lance_table::format::key_existence::{FilterType, KeyExistenceFilter};
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::format::{
        BasePath, DataFile, DeletionFile, DeletionFileType, Fragment, IndexMetadata, RowIdMeta,
    };
    use lance_table::rowids::{RowIdSequence, write_row_ids};
    use lance_table::system_index::mem_wal::{
        CompactedSsTable, MEM_WAL_INDEX_NAME, MemWalIndexDetails, load_mem_wal_index_details,
        new_mem_wal_index_meta,
    };
    use lance_table::transaction::action::{
        Action, AddBase, AddDataFile, AddField, AddFragment, AddFragmentParts, AddIndexSegment,
        AddIndexSegmentParts, AddOverlays, AdjustIndexCoverage, AdjustIndexCoverageParts,
        AlterField, AssertCellsUnchanged, AssertUniqueKeys, CompositeOperation, ConfigUpdate,
        DropField, FieldRef, Ref, RefreshRowVersionMetadata, RemoveFragment, RemoveIndexSegment,
        ReserveFragmentIds, ReserveRowIds, ResetTable, RowSelection, SelectedRows, SetDeletionFile,
        TombstoneFieldData, UpdateCompactedSsTables, UserStep,
    };
    use lance_table::transaction::{Operation, Transaction, UpdateMap, UpdateMapEntry};
    use roaring::RoaringBitmap;
    use std::collections::{HashMap, HashSet};
    use uuid::Uuid;

    mod isolation;
    mod reserved_ids;

    /// A two-fragment dataset, so its two data files can stand in for the files an
    /// action set would otherwise have had to write. Its column is nullable, so
    /// a test may mint a fragment without writing data for it.
    async fn test_dataset(enable_stable_row_ids: bool) -> Dataset {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
        let data =
            RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from_iter_values(0..10))])
                .unwrap();

        InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                enable_stable_row_ids,
                max_rows_per_file: 5,
                ..Default::default()
            })
            .execute(vec![data])
            .await
            .unwrap()
    }

    /// A data file of `fragment`, as an `AddDataFile` carries it: with no
    /// field list of its own, since the action's `field_ids` is that list.
    fn existing_data_file(dataset: &Dataset, fragment: usize) -> DataFile {
        without_fields(existing_overlay_file(dataset, fragment))
    }

    /// A data file of `fragment` as an overlay carries it, field list and all.
    fn existing_overlay_file(dataset: &Dataset, fragment: usize) -> DataFile {
        dataset.fragments()[fragment].files[0].clone()
    }

    fn without_fields(file: DataFile) -> DataFile {
        DataFile {
            fields: Arc::from([]),
            ..file
        }
    }

    fn int32_field(name: &str) -> LanceField {
        LanceField::try_from(Field::new(name, DataType::Int32, true)).unwrap()
    }

    fn composite_txn(read_version: u64, actions: Vec<Action>) -> Transaction {
        Transaction::new(
            read_version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "step", actions,
            )])),
            None,
        )
    }

    async fn try_commit(dataset: Dataset, actions: Vec<Action>) -> Result<Dataset> {
        let read_version = dataset.version().version;
        CommitBuilder::new(Arc::new(dataset))
            .with_experimental_composite_operations(true)
            .execute(composite_txn(read_version, actions))
            .await
    }

    async fn commit(dataset: Dataset, actions: Vec<Action>) -> Dataset {
        try_commit(dataset, actions).await.unwrap()
    }

    /// The covering fence is re-derived from the published index list on every
    /// commit rather than inherited -- `Manifest::new_from_previous` zeroes both
    /// flag words -- so every build path has to re-derive it. See
    /// `test_covering_commit_fences_the_table_with_a_feature_flag` for what the
    /// fence protects; without this, the first composite operation on a covered
    /// table republishes its covering indices with the fence down.
    #[tokio::test]
    async fn test_a_composite_commit_keeps_the_covering_fence() {
        // Two columns, so the index can be keyed on one and merely carry the
        // other -- a covering index needs at least one field left indexed.
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let data = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(0..10)),
                Arc::new(Int32Array::from_iter_values(10..20)),
            ],
        )
        .unwrap();
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: 5,
                ..Default::default()
            })
            .execute(vec![data])
            .await
            .unwrap();

        let index = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "covered_idx".to_string(),
            fields: vec![FieldId::from(0), FieldId::from(1)],
            covering_fields: vec![FieldId::from(1)],
            dataset_version: dataset.manifest.version,
            fragment_bitmap: Some(RoaringBitmap::from_iter([0u32, 1])),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![index],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
        assert_ne!(
            dataset.manifest.reader_feature_flags & FLAG_COVERED_INDEX_METADATA,
            0,
            "precondition: the covering commit fenced the table"
        );

        // Any action set will do -- the fence is a property of the index list
        // this commit publishes, not of what the actions touch.
        let dataset = commit(
            dataset,
            vec![Action::ReserveFragmentIds(ReserveFragmentIds::new(1))],
        )
        .await;

        assert_ne!(
            dataset.manifest.reader_feature_flags & FLAG_COVERED_INDEX_METADATA,
            0,
            "an action commit must not lift the covering fence"
        );
        assert_ne!(
            dataset.manifest.writer_feature_flags & FLAG_COVERED_INDEX_METADATA,
            0,
            "an action commit must not lift the writer half of the fence"
        );
    }

    /// Transaction V2 is experimental for now, so a caller has to opt in before
    /// a composite operation is written into a dataset's history.
    #[tokio::test]
    async fn test_committing_a_composite_operation_requires_opting_in() {
        let dataset = test_dataset(false).await;
        let read_version = dataset.version().version;

        let error = CommitBuilder::new(Arc::new(dataset))
            .execute(composite_txn(
                read_version,
                vec![Action::RemoveFragment(RemoveFragment::new(Ref::Committed(
                    0,
                )))],
            ))
            .await
            .unwrap_err();

        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("with_experimental_composite_operations"),
            "{error}"
        );
    }

    /// Version independence: the same action set, committed after losing any
    /// number of races, lands the same change it would have landed alone.
    ///
    /// This is the property [`Ref::Local`] exists for. Each replay re-resolves
    /// the local tokens against whatever version won, so the ids come out
    /// different every time while the shape -- which field the minted fragment
    /// carries data for, and where it sits in the schema -- does not. A writer
    /// that stamped ids in itself would either collide with a racer or silently
    /// bind its data to the racer's field.
    #[rstest::rstest]
    #[case::uncontended(0)]
    #[case::one_loss(1)]
    #[case::three_losses(3)]
    #[tokio::test]
    async fn test_an_action_set_lands_the_same_change_however_many_races_it_loses(
        #[case] losses: usize,
    ) {
        let dataset = Arc::new(test_dataset(false).await);
        let read_version = dataset.version().version;
        let fragments_before = dataset.fragments().len();
        let borrowed_file = existing_data_file(&dataset, 0);

        // Each racer mints in the same three id spaces this action set does, so
        // every one of them moves the ids it would otherwise have taken.
        for racer in 0..losses {
            CommitBuilder::new(dataset.clone())
                .with_experimental_composite_operations(true)
                .execute(composite_txn(
                    dataset.version().version,
                    vec![
                        Action::AddField(AddField::new(0, int32_field(&format!("racer_{racer}")))),
                        Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                            id: Ref::Local(0),
                            physical_rows: 5,
                            row_id_meta: None,
                            last_updated_at_version_meta: None,
                            created_at_version_meta: None,
                            clustering_id: None,
                            metadata: Default::default(),
                            data_change: true,
                        })),
                    ],
                ))
                .await
                .unwrap();
        }

        // Still reading the version it was built against, so it has to relocate
        // onto everything the racers committed.
        let committed = CommitBuilder::new(dataset)
            .with_experimental_composite_operations(true)
            .execute(composite_txn(
                read_version,
                vec![
                    Action::AddField(AddField::new(0, int32_field("mine"))),
                    Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                        id: Ref::Local(0),
                        physical_rows: 5,
                        row_id_meta: None,
                        last_updated_at_version_meta: None,
                        created_at_version_meta: None,
                        clustering_id: None,
                        metadata: Default::default(),
                        data_change: true,
                    })),
                    Action::AddDataFile(
                        AddDataFile::try_new_unchecked(
                            Ref::Local(0),
                            without_fields(borrowed_file),
                            vec![FieldRef::Local(0)],
                            None,
                            true,
                        )
                        .unwrap(),
                    ),
                ],
            ))
            .await
            .unwrap();

        // The change itself: one new field named "mine", one new fragment, and
        // that fragment's one data file backing exactly that field. None of it
        // depends on how many commits landed in between.
        let mine = committed
            .schema()
            .fields
            .iter()
            .find(|field| field.name == "mine")
            .expect("the field this action set added should be in the schema");
        assert_eq!(
            committed.fragments().len(),
            fragments_before + losses + 1,
            "every racer and this set should each have added one fragment"
        );

        let minted = committed.fragments().last().unwrap();
        assert_eq!(minted.files.len(), 1);
        assert_eq!(
            minted.files[0].fields.as_ref(),
            &[mine.id],
            "the data file must be bound to the field this set minted, not a racer's"
        );

        // Distinct ids all round: relocation re-resolved rather than reused.
        let field_ids: HashSet<FieldId> = committed.schema().fields.iter().map(|f| f.id).collect();
        assert_eq!(field_ids.len(), committed.schema().fields.len());
        let fragment_ids: HashSet<u64> = committed.fragments().iter().map(|f| f.id).collect();
        assert_eq!(fragment_ids.len(), committed.fragments().len());
    }

    /// The rest of the vocabulary, one commit each. These carry no
    /// cross-referencing between steps -- that is covered above -- and exist so
    /// that every action is exercised through the real commit path, not only
    /// through `build_manifest`.
    #[tokio::test]
    async fn test_one_commit_adds_a_base() {
        let dataset = test_dataset(false).await;

        let dataset = commit(
            dataset,
            vec![Action::AddBase(AddBase::new(
                0,
                BasePath::new(
                    0,
                    "s3://elsewhere/data".into(),
                    Some("staging".into()),
                    false,
                ),
            ))],
        )
        .await;

        let base = dataset
            .manifest()
            .base_paths
            .values()
            .find(|base| base.name.as_deref() == Some("staging"))
            .expect("the base should be in the manifest");
        assert_eq!(base.path, "s3://elsewhere/data");
    }

    #[tokio::test]
    async fn test_one_commit_removes_a_fragment() {
        let dataset = test_dataset(false).await;
        let removed = dataset.fragments()[0].id;

        let dataset = commit(
            dataset,
            vec![Action::RemoveFragment(RemoveFragment::new(Ref::Committed(
                removed,
            )))],
        )
        .await;

        assert_eq!(dataset.fragments().len(), 1);
        assert!(dataset.fragments().iter().all(|f| f.id != removed));
    }

    #[tokio::test]
    async fn test_one_commit_sets_a_deletion_file() {
        let dataset = test_dataset(false).await;
        let fragment_id = dataset.fragments()[0].id;
        let read_version = dataset.version().version;

        let dataset = commit(
            dataset,
            vec![Action::SetDeletionFile(
                SetDeletionFile::try_new_unchecked(
                    Ref::Committed(fragment_id),
                    DeletionFile {
                        read_version,
                        id: 1,
                        file_type: DeletionFileType::Array,
                        num_deleted_rows: Some(2),
                        base_id: None,
                        path: None,
                        inline: None,
                    },
                    None,
                    true,
                )
                .unwrap(),
            )],
        )
        .await;

        let deletion = dataset.fragments()[0]
            .deletion_file
            .as_ref()
            .expect("the fragment should carry a deletion file");
        assert_eq!(deletion.num_deleted_rows, Some(2));
        assert_eq!(deletion.read_version, read_version);
    }

    #[tokio::test]
    async fn test_one_commit_alters_a_field() {
        let dataset = test_dataset(false).await;
        let field_id = dataset.schema().fields[0].id;

        let dataset = commit(
            dataset,
            vec![Action::AlterField(
                AlterField::new(FieldRef::Committed(field_id))
                    .with_name("renamed")
                    .with_nullable(true),
            )],
        )
        .await;

        let field = dataset.schema().field_by_id(field_id).unwrap();
        assert_eq!(field.name, "renamed");
        assert!(field.nullable);
    }

    #[tokio::test]
    async fn test_one_commit_resets_the_table() {
        let dataset = test_dataset(false).await;
        assert_eq!(dataset.fragments().len(), 2);

        let dataset = commit(dataset, vec![Action::ResetTable(ResetTable)]).await;

        assert!(dataset.fragments().is_empty());
        assert_eq!(dataset.count_rows(None).await.unwrap(), 0);
    }

    #[tokio::test]
    async fn test_one_commit_updates_the_config() {
        let dataset = test_dataset(false).await;

        let dataset = commit(
            dataset,
            vec![Action::ConfigUpdate(ConfigUpdate::default().with_config(
                UpdateMap {
                    update_entries: vec![UpdateMapEntry {
                        key: "owner".into(),
                        value: Some("analytics".into()),
                    }],
                    replace: false,
                },
            ))],
        )
        .await;

        assert_eq!(
            dataset.manifest().config.get("owner").map(String::as_str),
            Some("analytics")
        );
    }

    /// `SetDeletionFile` carries an absolute post-image -- the whole deletion
    /// file, computed against the read version -- and apply writes it in
    /// blindly. That is only safe because two sets touching the same fragment's
    /// deletions collide on `Part::Deletions`: without the conflict, the
    /// loser's deletions would be silently dropped rather than recomputed.
    #[tokio::test]
    async fn test_two_action_sets_setting_the_same_deletion_file_conflict() {
        let dataset = Arc::new(test_dataset(false).await);
        let read_version = dataset.version().version;
        let fragment_id = dataset.fragments()[0].id;

        let delete = |id: u64| {
            composite_txn(
                read_version,
                vec![Action::SetDeletionFile(
                    SetDeletionFile::try_new_unchecked(
                        Ref::Committed(fragment_id),
                        DeletionFile {
                            read_version,
                            id,
                            file_type: DeletionFileType::Array,
                            num_deleted_rows: Some(1),
                            base_id: None,
                            path: None,
                            inline: None,
                        },
                        None,
                        true,
                    )
                    .unwrap(),
                )],
            )
        };

        CommitBuilder::new(dataset.clone())
            .with_experimental_composite_operations(true)
            .execute(delete(1))
            .await
            .unwrap();

        let error = CommitBuilder::new(dataset)
            .with_experimental_composite_operations(true)
            .with_max_retries(0)
            .execute(delete(2))
            .await
            .unwrap_err();

        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn test_one_commit_adds_a_fragment_and_then_modifies_it() {
        let dataset = test_dataset(false).await;
        let before = dataset.version().version;
        let first_file = existing_data_file(&dataset, 0);
        let second_file = existing_data_file(&dataset, 1);
        let second_path = second_file.path.clone();

        let dataset = commit(
            dataset,
            vec![
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Local(0),
                    physical_rows: 4,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                })),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Local(0),
                        first_file,
                        vec![FieldRef::Committed(FieldId::from(0))],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
                // The same commit then replaces the data it just added, naming the
                // fragment by the token it was minted under.
                Action::TombstoneFieldData(TombstoneFieldData::new(
                    Ref::Local(0),
                    vec![FieldRef::Committed(FieldId::from(0))],
                )),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Local(0),
                        second_file,
                        vec![FieldRef::Committed(FieldId::from(0))],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
            ],
        )
        .await;

        assert_eq!(dataset.version().version, before + 1);
        let fragments = dataset.fragments();
        assert_eq!(fragments.len(), 3);
        let added = fragments.last().unwrap();
        assert_eq!(added.physical_rows, Some(4));
        // The tombstoned file is gone; only the replacement survives the commit.
        let paths = added
            .files
            .iter()
            .map(|file| file.path.clone())
            .collect::<Vec<_>>();
        assert_eq!(paths, vec![second_path]);
    }

    #[tokio::test]
    async fn test_one_commit_adds_a_field_and_then_fills_it() {
        let dataset = test_dataset(false).await;
        let fragment_id = dataset.fragments()[0].id;
        let file = existing_data_file(&dataset, 1);
        let path = file.path.clone();

        let dataset = commit(
            dataset,
            vec![
                Action::AddField(AddField::new(
                    0,
                    lance_core::datatypes::Field::try_from(Field::new("b", DataType::Int32, true))
                        .unwrap(),
                )),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(fragment_id),
                        without_fields(file),
                        vec![FieldRef::Local(0)],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
            ],
        )
        .await;

        let field = dataset.schema().field("b").expect("field b was added");
        let fragment = &dataset.fragments()[0];
        let added = fragment
            .files
            .iter()
            .find(|file| file.path == path)
            .expect("the new field's data file was attached");
        // The file points at the id the commit minted, which the caller never knew.
        assert_eq!(added.fields.as_ref(), &[field.id]);
    }

    #[tokio::test]
    async fn test_one_commit_swaps_a_field_for_a_new_one() {
        let dataset = test_dataset(false).await;
        let fragment_id = dataset.fragments()[0].id;
        let file = existing_data_file(&dataset, 1);

        let dataset = commit(
            dataset,
            vec![
                Action::DropField(DropField::new(FieldRef::Committed(FieldId::from(0)))),
                Action::AddField(AddField::new(
                    0,
                    lance_core::datatypes::Field::try_from(Field::new("a", DataType::Int64, true))
                        .unwrap(),
                )),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(fragment_id),
                        without_fields(file),
                        vec![FieldRef::Local(0)],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
            ],
        )
        .await;

        // Dropping "a" and adding a new "a" of a different type is one version, and
        // the new field gets a fresh id rather than inheriting the dropped one.
        let schema = dataset.schema();
        assert_eq!(schema.fields.len(), 1);
        let field = schema.field("a").unwrap();
        assert_ne!(field.id, FieldId::from(0));
        assert_eq!(field.logical_type.to_string(), "int64");
    }

    /// A legacy V1 reader finds a field's pages by its position among the file's
    /// fields, so dropping the first column must not tombstone its slot while a
    /// sibling in the same file is still live. Reading the survivor through the
    /// scanner is the check: if the file's field list shifts, `b` decodes `a`'s
    /// pages and returns the wrong values at the wrong row ids.
    #[tokio::test]
    async fn test_dropping_the_first_field_of_a_v1_file_keeps_the_surviving_values() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let data = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values([10, 11, 12, 13])),
                // Disjoint from `a`: decoding the wrong pages gives values that
                // cannot be mistaken for the right ones.
                Arc::new(Int32Array::from_iter_values([100, 101, 102, 103])),
            ],
        )
        .unwrap();
        let test_uri = TempStrDir::default();
        let dataset = InsertBuilder::new(test_uri.as_str())
            .with_params(&WriteParams {
                data_storage_version: Some(LanceFileVersion::Legacy),
                enable_stable_row_ids: true,
                max_rows_per_file: 2,
                ..Default::default()
            })
            .execute(vec![data])
            .await
            .unwrap();

        assert_eq!(dataset.fragments().len(), 2);
        for fragment in dataset.fragments().iter() {
            assert_eq!(fragment.files.len(), 1);
            assert_eq!(
                fragment.files[0].file_version().unwrap(),
                LanceFileVersion::Legacy.resolve()
            );
            assert_eq!(
                fragment.files[0].fields.as_ref(),
                &[FieldId::from(0), FieldId::from(1)]
            );
        }
        let before = dataset.scan().with_row_id().try_into_batch().await.unwrap();
        assert_eq!(
            before["a"].as_primitive::<Int32Type>().values(),
            &[10, 11, 12, 13]
        );
        assert_eq!(
            before["b"].as_primitive::<Int32Type>().values(),
            &[100, 101, 102, 103]
        );
        let row_ids = before["_rowid"]
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec();
        assert_eq!(row_ids, vec![0, 1, 2, 3]);

        let committed = commit(
            dataset,
            vec![Action::DropField(DropField::new(FieldRef::Committed(
                FieldId::from(0),
            )))],
        )
        .await;
        // Reopen with a fresh session so the page table is loaded from the
        // committed file, not from the cache the pre-commit read populated.
        let dataset = Dataset::open(test_uri.as_str()).await.unwrap();
        assert_eq!(dataset.version().version, committed.version().version);

        assert_eq!(dataset.schema().fields.len(), 1);
        assert!(dataset.schema().field("b").is_some());
        for fragment in dataset.fragments().iter() {
            assert_eq!(fragment.files.len(), 1);
            // The slot the dropped field was written at stays in place while
            // `b` is live, so the reader can still find `b`'s pages.
            assert_eq!(
                fragment.files[0].fields.as_ref(),
                &[FieldId::from(0), FieldId::from(1)]
            );
        }

        let after = dataset.scan().with_row_id().try_into_batch().await.unwrap();
        assert!(after.column_by_name("a").is_none());
        assert_eq!(
            after["b"].as_primitive::<Int32Type>().values(),
            &[100, 101, 102, 103]
        );
        assert_eq!(
            after["_rowid"].as_primitive::<UInt64Type>().values(),
            row_ids.as_slice()
        );
        // Values and row ids must still agree pair-wise, not just as sets.
        for (value, row_id) in after["b"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .zip(after["_rowid"].as_primitive::<UInt64Type>().values())
        {
            assert_eq!(*value - 100, *row_id as i32);
        }
    }

    #[tokio::test]
    async fn test_one_commit_assigns_row_ids_to_the_fragments_it_mints() {
        let dataset = test_dataset(true).await;
        let next_row_id = dataset.manifest().next_row_id;
        assert_eq!(next_row_id, 10);

        let dataset = commit(
            dataset,
            vec![
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Local(0),
                    physical_rows: 4,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                })),
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Local(1),
                    physical_rows: 6,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                })),
            ],
        )
        .await;

        assert_eq!(dataset.manifest().next_row_id, 20);
        for fragment in dataset.fragments().iter().skip(2) {
            assert!(
                fragment.row_id_meta.is_some(),
                "fragment {} was minted without row ids",
                fragment.id
            );
            assert!(fragment.created_at_version_meta.is_some());
        }
    }

    /// The flow a writer needs when it has to know ids before it commits --
    /// because it is baking them into an index it writes in the same commit as
    /// the data. One reservation commit, then one commit carrying both.
    #[tokio::test]
    async fn test_a_reservation_lets_a_later_commit_name_its_ids() {
        let dataset = test_dataset(true).await;
        let file = existing_data_file(&dataset, 0);
        assert_eq!(dataset.manifest.max_fragment_id, Some(1));
        assert_eq!(dataset.manifest.next_row_id, 10);

        let reserved = commit(
            dataset,
            vec![
                Action::ReserveFragmentIds(ReserveFragmentIds::new(1)),
                Action::ReserveRowIds(ReserveRowIds::new(5)),
            ],
        )
        .await;

        // The writer reads its range off the committed high-water marks: one
        // fragment id ending at 2, and five row ids ending at 15.
        assert_eq!(reserved.manifest.max_fragment_id, Some(2));
        assert_eq!(reserved.manifest.next_row_id, 15);

        let written = commit(
            reserved,
            vec![
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Committed(2),
                    physical_rows: 5,
                    row_id_meta: Some(RowIdMeta::Inline(
                        write_row_ids(&RowIdSequence::from(10u64..15)).into(),
                    )),
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                })),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(2),
                        without_fields(file),
                        vec![FieldRef::Committed(FieldId::from(0))],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
            ],
        )
        .await;

        assert_eq!(
            written.fragments().iter().map(|f| f.id).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        // Both reservations were consumed rather than added to: the fragment
        // landed on the id it named, and the rows kept the ids they arrived
        // with instead of being numbered again.
        assert_eq!(written.manifest.max_fragment_id, Some(2));
        assert_eq!(written.manifest.next_row_id, 15);
    }

    #[tokio::test]
    async fn test_two_action_sets_on_disjoint_parts_both_commit() {
        let dataset = Arc::new(test_dataset(false).await);
        let read_version = dataset.version().version;

        let append = |local| {
            vec![Action::AddFragment(AddFragment::new_unchecked(
                AddFragmentParts {
                    id: Ref::Local(local),
                    physical_rows: 4,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                },
            ))]
        };

        let first = CommitBuilder::new(dataset.clone())
            .with_experimental_composite_operations(true)
            .execute(Transaction::new(
                read_version,
                Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                    "step",
                    append(0),
                )])),
                None,
            ))
            .await
            .unwrap();

        // The second commit still reads the original version, so it has to be
        // checked against the first. Both only mint, so neither writes anything
        // the other does.
        let second = CommitBuilder::new(dataset)
            .with_experimental_composite_operations(true)
            .execute(Transaction::new(
                read_version,
                Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                    "step",
                    append(0),
                )])),
                None,
            ))
            .await
            .unwrap();

        assert_eq!(second.version().version, first.version().version + 1);
        assert_eq!(second.fragments().len(), 4);
    }

    #[tokio::test]
    async fn test_two_action_sets_writing_the_same_field_data_conflict() {
        let dataset = Arc::new(test_dataset(false).await);
        let read_version = dataset.version().version;
        let fragment_id = dataset.fragments()[0].id;

        let tombstone = || {
            Transaction::new(
                read_version,
                Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                    "step",
                    vec![Action::TombstoneFieldData(TombstoneFieldData::new(
                        Ref::Committed(fragment_id),
                        vec![FieldRef::Committed(FieldId::from(0))],
                    ))],
                )])),
                None,
            )
        };

        CommitBuilder::new(dataset.clone())
            .with_experimental_composite_operations(true)
            .execute(tombstone())
            .await
            .unwrap();

        let error = CommitBuilder::new(dataset)
            .with_experimental_composite_operations(true)
            .with_max_retries(0)
            .execute(tombstone())
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains(
                "Commit conflict with a concurrent step \"step\" (version 2) in step \"step\": \
                 the data of field 'a' in fragment 0 changed. Retry the operation."
            ),
            "unexpected error: {error}"
        );
    }

    /// One fragment of five rows with `a` = 0..5 and `b` = 10..15.
    async fn two_column_dataset() -> Dataset {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let data = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(0..5)),
                Arc::new(Int32Array::from_iter_values(10..15)),
            ],
        )
        .unwrap();
        InsertBuilder::new("memory://")
            .execute(vec![data])
            .await
            .unwrap()
    }

    /// `UPDATE t SET {target} = {source}` over the only fragment, as an action
    /// set: rewrite `target` with `source`'s values, and declare the read of
    /// `source` when `declare_read` is set.
    async fn set_column_from(
        dataset: &Dataset,
        target: &str,
        source: &str,
        declare_read: bool,
    ) -> Vec<Action> {
        let fragment = dataset.get_fragments().remove(0);
        let source_values = dataset
            .scan()
            .project(&[source])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap()
            .column(0)
            .clone();
        let target_schema = dataset.schema().project(&[target]).unwrap();
        let batch =
            RecordBatch::try_new(Arc::new(Schema::from(&target_schema)), vec![source_values])
                .unwrap();
        let (fragment_id, file) = fragment
            .write_columns(stream::iter(vec![Ok(batch)]), &target_schema)
            .await
            .map(|group| (group.0, group.1))
            .unwrap();
        let target_id = dataset.schema().field(target).unwrap().id;
        let source_id = dataset.schema().field(source).unwrap().id;

        let mut actions = vec![
            Action::TombstoneFieldData(TombstoneFieldData::new(
                Ref::Committed(fragment_id),
                vec![FieldRef::Committed(target_id)],
            )),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(fragment_id),
                    without_fields(file),
                    vec![FieldRef::Committed(target_id)],
                    None,
                    true,
                )
                .unwrap(),
            ),
        ];
        if declare_read {
            actions.push(Action::AssertCellsUnchanged(
                AssertCellsUnchanged::try_new(
                    vec![FieldRef::Committed(source_id)],
                    vec![RowSelection {
                        fragment_id: u32::try_from(fragment_id).unwrap(),
                        rows: SelectedRows::Full,
                    }],
                )
                .unwrap(),
            ));
        }
        actions
    }

    /// `a = b` and `b = a` from one snapshot write disjoint columns. Without
    /// declared reads both commit and the columns end up swapped, which neither
    /// serial order produces (either leaves them equal) -- snapshot isolation.
    /// With each declaring the column it read, the second commit conflicts.
    #[rstest::rstest]
    #[case::reads_declared(true)]
    #[case::reads_undeclared(false)]
    #[tokio::test]
    async fn test_swapping_two_columns_concurrently(#[case] declare_reads: bool) {
        let dataset = two_column_dataset().await;
        let read_version = dataset.version().version;
        let a_from_b = set_column_from(&dataset, "a", "b", declare_reads).await;
        let b_from_a = set_column_from(&dataset, "b", "a", declare_reads).await;

        let updated = commit(dataset, a_from_b).await;
        let result = CommitBuilder::new(Arc::new(updated))
            .with_experimental_composite_operations(true)
            .with_max_retries(0)
            .execute(composite_txn(read_version, b_from_a))
            .await;

        if declare_reads {
            let error = result.unwrap_err();
            assert!(
                matches!(error, Error::RetryableCommitConflict { .. }),
                "{error:?}"
            );
            return;
        }
        let swapped = result.unwrap();
        let batch = swapped.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch["a"].as_ref(),
            &Int32Array::from_iter_values(10..15) as &dyn arrow_array::Array
        );
        assert_eq!(
            batch["b"].as_ref(),
            &Int32Array::from_iter_values(0..5) as &dyn arrow_array::Array
        );
    }

    /// Footprints are compared only against transactions that survive. With
    /// the commit that wrote `a` cleaned up, the declared read of `a` has
    /// nothing to conflict with, so the commit must refuse the gap rather than
    /// swap the columns.
    #[rstest::rstest]
    #[case::history_present(false)]
    #[case::history_cleaned(true)]
    #[tokio::test]
    async fn test_a_declared_read_conflicts_across_cleaned_up_history(#[case] clean_history: bool) {
        let original = two_column_dataset().await;
        let read_version = original.version().version;
        let a_from_b = set_column_from(&original, "a", "b", true).await;
        let b_from_a = set_column_from(&original, "b", "a", true).await;
        let updated = commit(original.clone(), a_from_b).await;
        let latest = commit(updated, append_with_both_fields(&original)).await;
        assert_eq!(latest.version().version, read_version + 2);
        if clean_history {
            let policy = crate::dataset::cleanup::CleanupPolicyBuilder::default()
                .versions(vec![read_version + 1])
                .unwrap()
                .build();
            let stats = latest.cleanup(policy).execute().await.unwrap();
            assert_eq!(stats.old_versions, 1);
        }

        let error = CommitBuilder::new(Arc::new(original))
            .with_experimental_composite_operations(true)
            .with_max_retries(0)
            .execute(composite_txn(read_version, b_from_a))
            .await
            .unwrap_err();

        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error:?}"
        );
    }

    fn append_with_both_fields(dataset: &Dataset) -> Vec<Action> {
        vec![
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 5,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
                data_change: true,
            })),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(0),
                    existing_data_file(dataset, 0),
                    vec![
                        FieldRef::Committed(FieldId::from(0)),
                        FieldRef::Committed(FieldId::from(1)),
                    ],
                    None,
                    true,
                )
                .unwrap(),
            ),
        ]
    }

    fn append_with_field_zero(dataset: &Dataset) -> Vec<Action> {
        vec![
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 5,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
                data_change: true,
            })),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(0),
                    existing_data_file(dataset, 0),
                    vec![FieldRef::Committed(FieldId::from(0))],
                    None,
                    true,
                )
                .unwrap(),
            ),
        ]
    }

    /// Commit `actions` against `dataset`'s version, expecting to lose a race.
    async fn commit_expecting_conflict(dataset: &Dataset, read_version: u64, actions: Vec<Action>) {
        let error = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_experimental_composite_operations(true)
            .with_max_retries(0)
            .execute(composite_txn(read_version, actions))
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error:?}"
        );
    }

    fn add_non_nullable_b_over_existing_data(dataset: &Dataset) -> Vec<Action> {
        let mut actions = vec![Action::AddField(AddField::new(
            0,
            LanceField::try_from(Field::new("b", DataType::Int32, false)).unwrap(),
        ))];
        for (index, fragment) in dataset.fragments().iter().enumerate() {
            actions.push(Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(fragment.id),
                    existing_data_file(dataset, index),
                    vec![FieldRef::Local(0)],
                    None,
                    true,
                )
                .unwrap(),
            ));
        }
        actions
    }

    /// A stale append mints rows that carry no value for a column added while it
    /// was being prepared, and the column is not nullable.
    #[tokio::test]
    async fn test_non_nullable_add_conflicts_with_a_stale_append_in_either_order() {
        let original = test_dataset(false).await;
        let read_version = original.version().version;
        let with_b = commit(
            original.clone(),
            add_non_nullable_b_over_existing_data(&original),
        )
        .await;
        commit_expecting_conflict(&with_b, read_version, append_with_field_zero(&original)).await;

        let original = test_dataset(false).await;
        let appended = commit(original.clone(), append_with_field_zero(&original)).await;
        commit_expecting_conflict(
            &appended,
            read_version,
            add_non_nullable_b_over_existing_data(&original),
        )
        .await;
    }

    async fn nullable_test_dataset() -> Dataset {
        commit(
            test_dataset(false).await,
            vec![Action::AlterField(
                AlterField::new(FieldRef::Committed(FieldId::from(0))).with_nullable(true),
            )],
        )
        .await
    }

    fn tighten_field_zero() -> Vec<Action> {
        vec![Action::AlterField(
            AlterField::new(FieldRef::Committed(FieldId::from(0))).with_nullable(false),
        )]
    }

    /// The tightening was valid against the version it read, but nulls written
    /// since are never revalidated by applying it.
    #[tokio::test]
    async fn test_tightening_conflicts_with_a_concurrent_append_in_either_order() {
        let nullable = nullable_test_dataset().await;
        let read_version = nullable.version().version;
        let appended = commit(nullable.clone(), append_with_field_zero(&nullable)).await;
        commit_expecting_conflict(&appended, read_version, tighten_field_zero()).await;

        let nullable = nullable_test_dataset().await;
        let tightened = commit(nullable.clone(), tighten_field_zero()).await;
        commit_expecting_conflict(&tightened, read_version, append_with_field_zero(&nullable))
            .await;
    }

    /// Adding a nullable field and tightening it in one set promises a value in
    /// every row, which a stale append cannot keep.
    #[rstest::rstest]
    #[case::add_and_tighten_first(false)]
    #[case::append_first(true)]
    #[tokio::test]
    async fn test_adding_then_tightening_a_local_field_conflicts_with_a_stale_append(
        #[case] append_first: bool,
    ) {
        let original = test_dataset(false).await;
        let read_version = original.version().version;
        let mut add_and_tighten = vec![
            Action::AddField(AddField::new(0, int32_field("b"))),
            Action::AlterField(AlterField::new(FieldRef::Local(0)).with_nullable(false)),
        ];
        for (index, fragment) in original.fragments().iter().enumerate() {
            add_and_tighten.push(Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(fragment.id),
                    existing_data_file(&original, index),
                    vec![FieldRef::Local(0)],
                    None,
                    true,
                )
                .unwrap(),
            ));
        }
        let append = append_with_field_zero(&original);
        let (first, stale) = if append_first {
            (append, add_and_tighten)
        } else {
            (add_and_tighten, append)
        };
        let current = commit(original, first).await;
        commit_expecting_conflict(&current, read_version, stale).await;
    }

    /// A stale append that never names the tightened field still leaves it null
    /// in every row it adds.
    #[rstest::rstest]
    #[case::tightening_first(false)]
    #[case::append_first(true)]
    #[tokio::test]
    async fn test_tightening_conflicts_with_an_append_omitting_the_field(
        #[case] append_first: bool,
    ) {
        let nullable = nullable_test_dataset().await;
        let with_b = commit(
            nullable,
            vec![Action::AddField(AddField::new(0, int32_field("b")))],
        )
        .await;
        let read_version = with_b.version().version;
        let b = with_b.schema().field("b").unwrap().id;
        let append_only_b = vec![
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 5,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
                data_change: true,
            })),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(0),
                    existing_data_file(&with_b, 0),
                    vec![FieldRef::Committed(b)],
                    None,
                    true,
                )
                .unwrap(),
            ),
        ];
        let (first, stale) = if append_first {
            (append_only_b, tighten_field_zero())
        } else {
            (tighten_field_zero(), append_only_b)
        };
        let current = commit(with_b, first).await;
        commit_expecting_conflict(&current, read_version, stale).await;
    }

    /// Detached commits allocate field ids from their own parent's watermark, so
    /// two of them, or one and the main line, can mint the same id for
    /// different fields.
    #[tokio::test]
    async fn test_detached_composite_add_field_is_rejected_once_field_ids_are_non_reusable() {
        let mut original = test_dataset(false).await;
        original.migrate_manifest_paths_v2().await.unwrap();
        original.migrate_to_non_reusable_field_ids().await.unwrap();
        let read_version = original.version().version;
        let original = Arc::new(original);
        let detached = |actions| {
            CommitBuilder::new(original.clone())
                .with_experimental_composite_operations(true)
                .with_detached(true)
                .execute(composite_txn(read_version, actions))
        };

        let error = detached(vec![Action::AddField(AddField::new(
            0,
            int32_field("detached"),
        ))])
        .await
        .unwrap_err();
        assert!(error.to_string().contains("Detached"), "{error}");

        detached(vec![Action::AlterField(
            AlterField::new(FieldRef::Committed(FieldId::from(0))).with_name("renamed"),
        )])
        .await
        .unwrap();
    }

    fn packed_batch(values: Vec<i32>) -> RecordBatch {
        let child = Arc::new(Field::new("x", DataType::Int32, false));
        let field =
            Field::new("s", DataType::Struct(vec![child.clone()].into()), false).with_metadata(
                HashMap::from([("lance-encoding:packed".to_string(), "true".to_string())]),
            );
        let array = StructArray::from(vec![(
            child,
            Arc::new(Int32Array::from(values)) as arrow_array::ArrayRef,
        )]);
        RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![Arc::new(array)]).unwrap()
    }

    /// A packed struct is stored under the parent's field id, so rewriting it
    /// changes what an index on a child recorded.
    #[tokio::test]
    async fn test_packed_parent_rewrite_removes_the_fragment_from_a_child_index() {
        let mut original = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            })
            .execute(vec![packed_batch(vec![1, 2, 3, 4])])
            .await
            .unwrap();
        original
            .create_index(
                &["s.x"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let fragment = original.get_fragments().remove(0);
        let (fragment_id, file) = fragment
            .write_columns(
                stream::iter(vec![Ok(packed_batch(vec![9, 10]))]),
                original.schema(),
            )
            .await
            .map(|group| (group.0, group.1))
            .unwrap();
        let fields: Vec<FieldRef> = file
            .fields
            .iter()
            .map(|id| FieldRef::Committed(*id))
            .collect();

        let updated = commit(
            original,
            vec![
                Action::TombstoneFieldData(TombstoneFieldData::new(
                    Ref::Committed(fragment_id),
                    fields.clone(),
                )),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(fragment_id),
                        without_fields(file),
                        fields,
                        None,
                        true,
                    )
                    .unwrap(),
                ),
            ],
        )
        .await;

        assert_eq!(
            updated.count_rows(Some("s.x = 9".into())).await.unwrap(),
            1,
            "the indexed predicate missed the new value"
        );
    }

    /// Every `ConfigUpdate` step is checked against the version the operation
    /// read, so no single step sees the settings the set finally leaves. Each
    /// step here is valid on its own; together they name both the retention
    /// policy and the legacy interval it replaces.
    #[tokio::test]
    async fn test_a_contradictory_auto_cleanup_config_publishes_nothing() {
        let dataset = test_dataset(false).await;
        let version = dataset.version().version;
        let set = |key: &str, value: &str| {
            Action::ConfigUpdate(ConfigUpdate::default().with_config(UpdateMap {
                update_entries: vec![UpdateMapEntry {
                    key: key.into(),
                    value: Some(value.into()),
                }],
                replace: false,
            }))
        };

        let error = try_commit(
            dataset.clone(),
            vec![
                set("lance.auto_cleanup.interval", "10"),
                set("lance.auto_cleanup.policy", "keep_last"),
                set("lance.auto_cleanup.policy_interval", "10"),
            ],
        )
        .await
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("remove lance.auto_cleanup.interval"),
            "unexpected error: {error}"
        );

        // Rejected before publication: the next commit lands on the version
        // after the one the rejected set read, and none of its settings are
        // visible. A version published by the rejected set would have moved it
        // two versions on.
        let dataset = commit(dataset, vec![set("owner", "analytics")]).await;
        assert_eq!(dataset.version().version, version + 1);
        assert_eq!(
            dataset.manifest().config.get("owner").map(String::as_str),
            Some("analytics")
        );
        for key in [
            "lance.auto_cleanup.interval",
            "lance.auto_cleanup.policy",
            "lance.auto_cleanup.policy_interval",
        ] {
            assert!(
                !dataset.manifest().config.contains_key(key),
                "{key} outlived the rejected commit"
            );
        }
    }

    /// Schema metadata is edited by an action too, and the managed-blob fence
    /// has to follow the schema the commit publishes rather than the version it
    /// read. A set that only adds the metadata key must land both flag words,
    /// and a value that is neither `true` nor `false` must publish nothing.
    #[tokio::test]
    async fn test_a_schema_metadata_opt_in_sets_the_managed_blob_flags() {
        let dataset = test_dataset(false).await;
        let version = dataset.version().version;
        assert_eq!(
            dataset.manifest().reader_feature_flags & FLAG_MANAGED_BLOBS,
            0
        );
        let opt_in = |value: &str| {
            Action::ConfigUpdate(ConfigUpdate::default().with_schema_metadata(UpdateMap {
                update_entries: vec![UpdateMapEntry {
                    key: MANAGED_BLOBS_META_KEY.into(),
                    value: Some(value.into()),
                }],
                replace: false,
            }))
        };

        let error = try_commit(dataset.clone(), vec![opt_in("maybe")])
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("must be true or false"),
            "unexpected error: {error}"
        );

        let dataset = commit(dataset, vec![opt_in("true")]).await;

        assert_eq!(dataset.version().version, version + 1);
        assert_eq!(
            dataset
                .schema()
                .metadata
                .get(MANAGED_BLOBS_META_KEY)
                .map(String::as_str),
            Some("true")
        );
        for (word, flags) in [
            ("reader", dataset.manifest().reader_feature_flags),
            ("writer", dataset.manifest().writer_feature_flags),
        ] {
            assert_ne!(
                flags & FLAG_MANAGED_BLOBS,
                0,
                "the {word} flags do not fence the schema they publish"
            );
        }
        assert!(dataset.manifest().has_managed_blobs());
    }

    /// Two fragments of a packed `s.x`, and a BTree on `s.x` staged over
    /// fragment 0 but not committed. The segment records the child's field id.
    async fn packed_table_with_staged_child_index() -> (Dataset, IndexMetadata) {
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            })
            .execute(vec![packed_batch(vec![1, 2, 3, 4])])
            .await
            .unwrap();
        let staged = dataset
            .create_index_builder(&["s.x"], IndexType::BTree, &ScalarIndexParams::default())
            .name("by_x".into())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        assert_eq!(staged.fields, vec![FieldId::from(1)]);
        (dataset, staged)
    }

    /// Rewrite fragment 0's `s` with new values. A packed struct is written
    /// under the parent's field id alone.
    async fn rewrite_packed_parent(dataset: &Dataset) -> Vec<Action> {
        let (fragment_id, file) = dataset
            .get_fragments()
            .remove(0)
            .write_columns(
                stream::iter(vec![Ok(packed_batch(vec![9, 10]))]),
                dataset.schema(),
            )
            .await
            .map(|group| (group.0, group.1))
            .unwrap();
        assert_eq!(file.fields.as_ref(), &[FieldId::from(0)]);
        vec![
            Action::TombstoneFieldData(TombstoneFieldData::new(
                Ref::Committed(fragment_id),
                vec![FieldRef::Committed(FieldId::from(0))],
            )),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(fragment_id),
                    without_fields(file),
                    vec![FieldRef::Committed(FieldId::from(0))],
                    None,
                    true,
                )
                .unwrap(),
            ),
        ]
    }

    /// The segment was built from the child values the parent rewrite
    /// replaced, and requires only the child's id, which the rewrite does not
    /// name. Committed after the rewrite, it would answer `s.x = 9` from the
    /// old values.
    #[tokio::test]
    async fn test_a_child_index_staged_before_a_packed_parent_rewrite_conflicts_with_it() {
        let (dataset, staged) = packed_table_with_staged_child_index().await;
        let stale = Arc::new(dataset.clone());
        let rewrite = rewrite_packed_parent(&dataset).await;
        commit(dataset, rewrite).await;

        let error = commit_from_stale(stale, vec![add_built_segment(staged)])
            .await
            .expect_err("the segment describes child values the parent rewrite replaced");

        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error:?}"
        );
    }

    /// The other order: the rewrite lands on the published segment and prunes
    /// fragment 0 from it, so the indexed predicate falls back to a scan there.
    #[tokio::test]
    async fn test_a_packed_parent_rewrite_after_a_child_index_prunes_it() {
        let (dataset, staged) = packed_table_with_staged_child_index().await;
        let stale = Arc::new(dataset.clone());
        let rewrite = rewrite_packed_parent(&dataset).await;
        commit(dataset, vec![add_built_segment(staged)]).await;

        let rewritten = commit_from_stale(stale, rewrite).await.unwrap();

        let coverage = index_coverage_opt(&rewritten, "by_x").await;
        assert!(!coverage.unwrap_or_default().contains(&0));
        assert_eq!(
            rewritten.count_rows(Some("s.x = 9".into())).await.unwrap(),
            1
        );
    }

    /// An index segment naming `covered`, with no files of its own -- these
    /// tests inspect the manifest's index section rather than opening the index.
    fn index_segment(name: &str, covered: Vec<Ref>) -> AddIndexSegment {
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            uuid: Uuid::new_v4(),
            name: name.into(),
            fields: vec![FieldRef::Committed(FieldId::from(0))],
            covering_fields: Vec::new(),
            index_details: None,
            index_version: 1,
            covered_fragments: Some(covered),
            files: Vec::new(),
            base: None,
            created_at: None,
            dataset_version: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: false,
            minor_version: 0,
        })
        .unwrap()
    }

    async fn index_coverage(dataset: &Dataset, name: &str) -> Vec<u32> {
        let indices = load_all_indices(dataset).await.unwrap();
        let segment = indices
            .iter()
            .find(|index| index.name == name)
            .expect("index segment should be committed");
        segment
            .fragment_bitmap
            .as_ref()
            .expect("coverage should be recorded")
            .iter()
            .collect()
    }

    #[rstest::rstest]
    #[case::plain(false)]
    #[case::metadata(true)]
    #[tokio::test]
    async fn test_one_commit_appends_and_indexes_what_it_appended(#[case] has_metadata: bool) {
        let dir = TempStrDir::default();
        let data =
            arrow_array::record_batch!(("a", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])).unwrap();
        let dataset = InsertBuilder::new(dir.as_str())
            .with_params(&WriteParams {
                max_rows_per_file: 5,
                ..Default::default()
            })
            .execute(vec![data])
            .await
            .unwrap();
        let existing = dataset.fragments()[0].id;
        let file = existing_data_file(&dataset, 0);
        let fragment_metadata = Arc::new(if has_metadata {
            HashMap::from([("org.example.unknown".into(), "fragment".into())])
        } else {
            HashMap::new()
        });
        let segment_metadata = Arc::new(if has_metadata {
            HashMap::from([("org.example.unknown".into(), "segment".into())])
        } else {
            HashMap::new()
        });

        let dataset = commit(
            dataset,
            vec![
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Local(0),
                    physical_rows: 5,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: fragment_metadata.clone(),
                    data_change: true,
                })),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Local(0),
                        file,
                        vec![FieldRef::Committed(FieldId::from(0))],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
                // The index covers the fragment this same commit minted, which
                // has no id until the commit lands.
                Action::AddIndexSegment(
                    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                        metadata: segment_metadata.clone(),
                        ..index_segment("by_a", vec![Ref::Committed(existing), Ref::Local(0)])
                            .into_parts()
                    })
                    .unwrap(),
                ),
            ],
        )
        .await;

        let appended = dataset.fragments().last().unwrap().id;
        assert_eq!(
            index_coverage(&dataset, "by_a").await,
            vec![existing as u32, appended as u32]
        );
        let reopened = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(reopened.fragments().len(), 3);
        assert_eq!(reopened.count_rows(None).await.unwrap(), 15);
        assert_eq!(
            &reopened.fragments().last().unwrap().metadata,
            fragment_metadata.as_ref()
        );
        let indices = load_all_indices(&reopened).await.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(&indices[0].metadata, segment_metadata.as_ref());
        assert_eq!(
            index_coverage(&reopened, "by_a").await,
            vec![existing as u32, appended as u32]
        );
        assert_eq!(
            reopened.manifest.writer_feature_flags & FLAG_OBJECT_METADATA != 0,
            has_metadata
        );
        assert_eq!(
            reopened.manifest.reader_feature_flags & FLAG_OBJECT_METADATA,
            0
        );
    }

    /// One commit adds a column, fills it in every committed fragment, and
    /// indexes it, naming the field by the token it has until the commit lands.
    ///
    /// The transaction layer accepts this, but no index builder can write the
    /// segment's files for it: a builder reads the column through the committed
    /// schema, which does not have it yet. The segment below records coverage
    /// only.
    #[tokio::test]
    async fn test_one_commit_adds_fills_and_indexes_a_field() {
        let mut dataset = test_dataset(false).await;
        let params = ScalarIndexParams::default();
        let error = dataset
            .create_index_builder(&["b"], IndexType::BTree, &params)
            .execute_uncommitted()
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("column 'b' does not exist"),
            "{error}"
        );

        let mut actions = vec![Action::AddField(AddField::new(0, int32_field("b")))];
        let mut covered = Vec::new();
        for (index, fragment) in dataset.fragments().iter().enumerate() {
            actions.push(Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(fragment.id),
                    existing_data_file(&dataset, index),
                    vec![FieldRef::Local(0)],
                    None,
                    true,
                )
                .unwrap(),
            ));
            covered.push(Ref::Committed(fragment.id));
        }
        actions.push(Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                fields: vec![FieldRef::Local(0)],
                ..index_segment("by_b", covered).into_parts()
            })
            .unwrap(),
        ));
        let dataset = commit(dataset, actions).await;

        let b = dataset.schema().field("b").expect("field b was added").id;
        let indices = load_all_indices(&dataset).await.unwrap();
        let segment = indices.iter().find(|index| index.name == "by_b").unwrap();
        assert_eq!(segment.fields, vec![b]);
        assert_eq!(index_coverage(&dataset, "by_b").await, vec![0, 1]);
        let values = dataset
            .scan()
            .project(&["b"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            values.column(0).as_ref(),
            &Int32Array::from_iter_values(0..10) as &dyn arrow_array::Array
        );
    }

    #[tokio::test]
    async fn test_one_commit_replaces_an_index_segment() {
        let dataset = test_dataset(false).await;
        let old = index_segment("by_a", vec![Ref::Committed(0)]);
        let old_uuid = old.parts().uuid;
        let dataset = commit(dataset, vec![Action::AddIndexSegment(old)]).await;

        let new = index_segment("by_a", vec![Ref::Committed(0), Ref::Committed(1)]);
        let new_uuid = new.parts().uuid;
        let dataset = commit(
            dataset,
            vec![
                Action::RemoveIndexSegment(
                    RemoveIndexSegment::try_new_unchecked(old_uuid, "by_a", false).unwrap(),
                ),
                Action::AddIndexSegment(new),
            ],
        )
        .await;

        let uuids = load_all_indices(&dataset)
            .await
            .unwrap()
            .iter()
            .map(|index| index.uuid)
            .collect::<Vec<_>>();
        assert_eq!(uuids, vec![new_uuid]);
    }

    /// Commit `actions` against `dataset` as it was, whatever has landed since.
    /// This is what a concurrent writer does: it planned at that version and
    /// arrives at the commit after someone else got there first.
    async fn commit_from_stale(dataset: Arc<Dataset>, actions: Vec<Action>) -> Result<Dataset> {
        let read_version = dataset.version().version;
        CommitBuilder::new(dataset)
            .with_experimental_composite_operations(true)
            .execute(composite_txn(read_version, actions))
            .await
    }

    #[tokio::test]
    async fn test_two_writers_extend_one_index_over_disjoint_fragments() {
        let dataset = test_dataset(false).await;
        let stale = Arc::new(dataset.clone());

        // The first writer wins the race; the second arrives against a version
        // it has not seen.
        commit(
            dataset,
            vec![Action::AddIndexSegment(index_segment(
                "by_a",
                vec![Ref::Committed(0)],
            ))],
        )
        .await;

        let dataset = commit_from_stale(
            stale,
            vec![Action::AddIndexSegment(index_segment(
                "by_a",
                vec![Ref::Committed(1)],
            ))],
        )
        .await
        .expect("segments over disjoint fragments both belong to the index");

        let mut coverage = load_all_indices(&dataset)
            .await
            .unwrap()
            .iter()
            .filter(|index| index.name == "by_a")
            .map(|index| index.fragment_bitmap.as_ref().unwrap().iter().collect())
            .collect::<Vec<Vec<u32>>>();
        coverage.sort();
        assert_eq!(coverage, vec![vec![0], vec![1]]);
    }

    #[tokio::test]
    async fn test_two_writers_indexing_the_same_fragment_conflict() {
        let dataset = test_dataset(false).await;
        let stale = Arc::new(dataset.clone());

        commit(
            dataset,
            vec![Action::AddIndexSegment(index_segment(
                "by_a",
                vec![Ref::Committed(0)],
            ))],
        )
        .await;

        let error = commit_from_stale(
            stale,
            vec![Action::AddIndexSegment(index_segment(
                "by_a",
                vec![Ref::Committed(0)],
            ))],
        )
        .await
        .expect_err("two segments describing one fragment would double-count its rows");

        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error:?}"
        );
    }

    /// Replace field 0's data in fragment 0, the way an in-place column
    /// rewrite does.
    fn rewrite_field_zero(file: DataFile) -> Vec<Action> {
        vec![
            Action::TombstoneFieldData(TombstoneFieldData::new(
                Ref::Committed(0),
                vec![FieldRef::Committed(FieldId::from(0))],
            )),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(0),
                    file,
                    vec![FieldRef::Committed(FieldId::from(0))],
                    None,
                    true,
                )
                .unwrap(),
            ),
        ]
    }

    /// The coverage of `name`, or `None` when no segment carries the name.
    async fn index_coverage_opt(dataset: &Dataset, name: &str) -> Option<Vec<u32>> {
        let indices = load_all_indices(dataset).await.unwrap();
        let segment = indices.iter().find(|index| index.name == name)?;
        Some(
            segment
                .fragment_bitmap
                .as_ref()
                .expect("coverage should be recorded")
                .iter()
                .collect(),
        )
    }

    /// Control for the test below: when the rewrite is the *later* commit, the
    /// coverage is repaired. `TombstoneFieldData::apply` rebinds the field,
    /// which prunes the fragment from every index the manifest carries.
    #[tokio::test]
    async fn test_a_rewrite_prunes_an_index_segment_committed_before_it() {
        let dataset = test_dataset(false).await;
        let file = existing_data_file(&dataset, 0);

        let dataset = commit(
            dataset,
            vec![Action::AddIndexSegment(index_segment(
                "by_a",
                vec![Ref::Committed(0)],
            ))],
        )
        .await;
        assert_eq!(index_coverage(&dataset, "by_a").await, vec![0]);

        let dataset = commit(dataset, rewrite_field_zero(file)).await;

        assert_eq!(
            index_coverage_opt(&dataset, "by_a")
                .await
                .unwrap_or_default(),
            Vec::<u32>::new(),
            "the rewrite should have dropped fragment 0 from the coverage"
        );
    }

    /// The same two commits in the other order must reach the same place.
    ///
    /// The format spec's third invalidation case -- a fragment has had one of
    /// the index's columns updated in place -- "cannot be detected just by
    /// examining metadata", so a reader trusts `fragment_bitmap` and has no
    /// recourse. Keeping it honest is a write-path obligation.
    ///
    /// Apply-time pruning only discharges that obligation when the rewrite is
    /// the later commit, as the control above shows. A segment built before the
    /// rewrite but committed after it carries no rebind of its own, so nothing
    /// prunes it. Its footprint has to catch it instead: the segment records
    /// the data it was built from, which the rewrite replaced.
    #[tokio::test]
    async fn test_an_index_segment_staged_before_a_rewrite_conflicts_with_it() {
        let dataset = test_dataset(false).await;
        let stale = Arc::new(dataset.clone());
        // A real rewrite writes a new file; rebinding the file it read would
        // look unchanged to the check.
        let mut file = existing_data_file(&dataset, 0);
        file.path = format!("rewritten-{}", file.path);

        // The rewrite wins the race.
        commit(dataset, rewrite_field_zero(file)).await;

        // The loser built its segment from the values the rewrite replaced.
        let committed = commit_from_stale(
            stale,
            vec![Action::AddIndexSegment(index_segment(
                "by_a",
                vec![Ref::Committed(0)],
            ))],
        )
        .await;

        // Rejected, because the segment requires the data it describes and the
        // rewrite wrote it. Dropping fragment 0 from the arriving segment's
        // coverage would also be sound and would waste less work -- it is what
        // the legacy path does for `Operation::Update` -- but an action set is
        // never rewritten to move to a newer version, so there is nowhere to
        // put that here.
        let error = committed.expect_err("the segment describes replaced values");
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn test_a_commit_cannot_swap_index_coverage_onto_unrelated_rows() {
        let mut dataset = test_dataset(false).await;
        let segment = dataset
            .create_index_builder(&["a"], IndexType::BTree, &ScalarIndexParams::default())
            .name("by_a".into())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let uuid = segment.uuid;
        let mut dataset = commit(dataset, vec![add_built_segment(segment)]).await;
        assert_eq!(index_coverage(&dataset, "by_a").await, vec![0]);

        let version = dataset.version_id();
        let error = try_commit(
            dataset.clone(),
            vec![Action::AdjustIndexCoverage(
                AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
                    uuid,
                    name: "by_a".into(),
                    add_fragments: vec![Ref::Committed(1)],
                    remove_fragments: vec![0],
                    fields: vec![FieldRef::Committed(FieldId::from(0))],
                    covering_fields: Vec::new(),
                })
                .unwrap(),
            )],
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(message.contains(&uuid.to_string()), "{message}");
        assert!(message.contains("fragment 1"), "{message}");
        assert!(message.contains("rewrite"), "{message}");

        dataset.checkout_latest().await.unwrap();
        assert_eq!(dataset.version_id(), version);
        assert_eq!(index_coverage(&dataset, "by_a").await, vec![0]);
        // The second fragment must still be scanned for rows missing from the B-tree.
        let mut scan = dataset.scan();
        scan.filter("a = 7").unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(
            batch["a"].as_ref(),
            &Int32Array::from(vec![7]) as &dyn arrow_array::Array
        );
    }

    /// Commit a segment a builder staged, as the action set a writer would
    /// compose for it.
    fn add_built_segment(metadata: IndexMetadata) -> Action {
        Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                uuid: metadata.uuid,
                name: metadata.name,
                fields: metadata
                    .fields
                    .into_iter()
                    .map(FieldRef::Committed)
                    .collect(),
                covering_fields: Vec::new(),
                index_details: metadata.index_details,
                index_version: metadata.index_version,
                covered_fragments: metadata
                    .fragment_bitmap
                    .map(|ids| ids.iter().map(|id| Ref::Committed(id as u64)).collect()),
                files: metadata.files.unwrap_or_default(),
                base: metadata.base_id.map(|id| Ref::Committed(id as u64)),
                created_at: metadata.created_at,
                dataset_version: Some(metadata.dataset_version),
                clustering_id: metadata
                    .clustering_id
                    .map(|id| Ref::Committed(u64::from(id))),
                metadata: Arc::new(metadata.metadata),
                data_change: false,
                minor_version: 0,
            })
            .unwrap(),
        )
    }

    /// Two segments under one name keyed on different columns would have the
    /// query path union values from the wrong column.
    #[tokio::test]
    async fn test_a_segment_cannot_join_an_index_keyed_on_another_column() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let data = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(0..10)),
                Arc::new(Int32Array::from_iter_values(100..110)),
            ],
        )
        .unwrap();
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: 5,
                ..Default::default()
            })
            .execute(vec![data])
            .await
            .unwrap();
        let params = ScalarIndexParams::default();
        let first = dataset
            .create_index_builder(&["a"], IndexType::BTree, &params)
            .name("shared".into())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let second = dataset
            .create_index_builder(&["b"], IndexType::BTree, &params)
            .name("shared".into())
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();

        let dataset = commit(dataset, vec![add_built_segment(first)]).await;
        let error = try_commit(dataset, vec![add_built_segment(second)])
            .await
            .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("shared"), "{error}");
    }

    /// A segment built before a rewrite the operation already reads would
    /// resurrect the rewritten values, and the format has no way to detect an
    /// in-place column rewrite from metadata alone.
    #[tokio::test]
    async fn test_a_segment_built_before_the_version_read_is_rejected() {
        let mut dataset = test_dataset(false).await;
        let staged = dataset
            .create_index_builder(&["a"], IndexType::BTree, &ScalarIndexParams::default())
            .name("shared".into())
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        let file = existing_data_file(&dataset, 0);
        let rewritten = commit(
            dataset,
            vec![
                Action::TombstoneFieldData(TombstoneFieldData::new(
                    Ref::Committed(1),
                    vec![FieldRef::Committed(FieldId::from(0))],
                )),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(1),
                        file,
                        vec![FieldRef::Committed(FieldId::from(0))],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
            ],
        )
        .await;

        let error = try_commit(rewritten, vec![add_built_segment(staged)])
            .await
            .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("build snapshot"), "{error}");
    }

    /// A segment committed through the action path lands as the builder staged
    /// it, and the query path can open and use it.
    #[tokio::test]
    async fn test_a_segment_built_at_the_version_read_commits() {
        let mut dataset = test_dataset(false).await;
        let staged = dataset
            .create_index_builder(&["a"], IndexType::BTree, &ScalarIndexParams::default())
            .name("shared".into())
            .execute_uncommitted()
            .await
            .unwrap();

        let dataset = commit(dataset, vec![add_built_segment(staged.clone())]).await;

        let indices = load_all_indices(&dataset).await.unwrap();
        let committed = indices.iter().find(|index| index.name == "shared").unwrap();
        assert_eq!(committed, &staged);

        let mut scan = dataset.scan();
        scan.filter("a = 3").unwrap();
        let plan = scan.explain_plan(true).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(
            batch["a"].as_ref(),
            &Int32Array::from(vec![3]) as &dyn arrow_array::Array
        );
    }

    /// A built segment states the version it was built from, which is the
    /// version its writer read. Losing the race to an unrelated append does
    /// not change that, so the retry still commits.
    #[tokio::test]
    async fn test_a_built_segment_commits_after_an_unrelated_append() {
        let mut dataset = test_dataset(false).await;
        let read_version = dataset.version().version;
        let staged = dataset
            .create_index_builder(&["a"], IndexType::BTree, &ScalarIndexParams::default())
            .name("shared".into())
            .execute_uncommitted()
            .await
            .unwrap();
        let stale = Arc::new(dataset.clone());
        let file = existing_data_file(&dataset, 0);

        commit(
            dataset,
            vec![
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Local(0),
                    physical_rows: 5,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                })),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Local(0),
                        file,
                        vec![FieldRef::Committed(FieldId::from(0))],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
            ],
        )
        .await;

        let dataset = commit_from_stale(stale, vec![add_built_segment(staged)])
            .await
            .expect("an append does not touch what the segment describes");

        let indices = load_all_indices(&dataset).await.unwrap();
        let segment = indices.iter().find(|index| index.name == "shared").unwrap();
        assert_eq!(segment.dataset_version, read_version);
        assert_eq!(index_coverage(&dataset, "shared").await, vec![0, 1]);
    }

    /// Concurrent writers extending one index must agree on its details byte
    /// for byte, since `lance-table` cannot tell which ones matter to a query.
    /// A training knob chosen per build is enough to conflict.
    #[rstest::rstest]
    #[case::identical_details(1024, false)]
    #[case::different_target_partition_size(4096, true)]
    #[tokio::test]
    async fn test_concurrent_segments_of_one_index_must_share_details(
        #[case] their_target_partition_size: u64,
        #[case] conflicts: bool,
    ) {
        let details = |target_partition_size: u64| {
            Some(Arc::new(
                prost_types::Any::from_msg(&VectorIndexDetails {
                    metric_type: VectorMetricType::L2.into(),
                    target_partition_size,
                    hnsw_index_config: None,
                    compression: Some(Compression::Flat(FlatCompression {})),
                    runtime_hints: Default::default(),
                    coarse_routing_identity: None,
                })
                .unwrap(),
            ))
        };
        let dataset = test_dataset(false).await;
        let stale = Arc::new(dataset.clone());
        commit(
            dataset,
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    index_details: details(1024),
                    ..index_segment("shared", vec![Ref::Committed(0)]).into_parts()
                })
                .unwrap(),
            )],
        )
        .await;

        let result = commit_from_stale(
            stale,
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    index_details: details(their_target_partition_size),
                    ..index_segment("shared", vec![Ref::Committed(1)]).into_parts()
                })
                .unwrap(),
            )],
        )
        .await;

        if conflicts {
            let error = result.unwrap_err();
            assert!(
                matches!(error, Error::RetryableCommitConflict { .. }),
                "{error:?}"
            );
        } else {
            result.unwrap();
        }
    }

    /// Raw actions must compare the files of all coexisting vector segments,
    /// including retained ones, before publishing either kind of manifest.
    #[rstest::rstest]
    #[case::metric(VectorIndexParams::ivf_flat(1, DistanceType::Dot), "Dot")]
    #[case::quantization(
        VectorIndexParams::with_ivf_sq_params(
            DistanceType::L2,
            IvfBuildParams::new(1),
            SQBuildParams::default()
        ),
        "IVF_SQ"
    )]
    #[case::sub_index(
        VectorIndexParams::ivf_hnsw(
            DistanceType::L2,
            IvfBuildParams::new(1),
            HnswBuildParams::default()
        ),
        "IVF_HNSW_FLAT"
    )]
    #[tokio::test]
    async fn test_vector_segments_must_share_query_contract(
        #[case] incoming_params: VectorIndexParams,
        #[case] mismatch: &str,
        #[values(false, true)] detached: bool,
    ) {
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![
                2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0, 100.0, 0.0, 101.0, 0.0, 102.0, 0.0, 103.0,
                0.0,
            ]),
            2,
        )
        .unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vector", vectors.data_type().clone(), false),
        ]));
        let data = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5, 6, 7])),
                Arc::new(vectors),
            ],
        )
        .unwrap();
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            })
            .execute(vec![data])
            .await
            .unwrap();
        // Built under a name of its own, since the builder refuses one the
        // dataset already has, then staged to join `shared`.
        async fn build(
            dataset: &mut Dataset,
            fragment: u32,
            params: &VectorIndexParams,
        ) -> IndexMetadata {
            let staged = dataset
                .create_index_builder(&["vector"], IndexType::Vector, params)
                .name(format!("staged_{fragment}"))
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap();
            IndexMetadata {
                name: "shared".into(),
                ..staged
            }
        }
        let l2_params = VectorIndexParams::ivf_flat(1, DistanceType::L2);
        let l2 = build(&mut dataset, 0, &l2_params).await;
        let incoming = build(&mut dataset, 1, &incoming_params).await;
        let assert_mismatch = |error: Error| {
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            let message = error.to_string();
            assert!(message.contains("'shared'"), "{message}");
            assert!(message.contains(mismatch), "{message}");
        };

        // Two additions in a single transaction must be checked together.
        let transaction = composite_txn(
            dataset.version_id(),
            vec![
                add_built_segment(l2.clone()),
                add_built_segment(incoming.clone()),
            ],
        );
        let error = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_experimental_composite_operations(true)
            .with_detached(detached)
            .execute(transaction)
            .await
            .unwrap_err();
        assert_mismatch(error);

        // The vector column may itself be introduced by these actions.
        let mut field = dataset.schema().field("vector").unwrap().clone();
        field.name = "new_vector".into();
        field.nullable = true;
        let mut actions = vec![Action::AddField(AddField::new(0, field))];
        for segment in [l2.clone(), incoming.clone()] {
            let Action::AddIndexSegment(addition) = add_built_segment(segment) else {
                unreachable!();
            };
            let mut parts = addition.into_parts();
            parts.fields = vec![FieldRef::Local(0)];
            actions.push(Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(parts).unwrap(),
            ));
        }
        let error = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_experimental_composite_operations(true)
            .with_detached(detached)
            .execute(composite_txn(dataset.version_id(), actions))
            .await
            .unwrap_err();
        assert_mismatch(error);

        // Concurrent writers still conflict on their differing details.
        let stale = Arc::new(dataset.clone());
        let mut dataset = commit(dataset, vec![add_built_segment(l2.clone())]).await;
        let error = commit_from_stale(stale, vec![add_built_segment(incoming)])
            .await
            .expect_err("incompatible segments cannot join one index");
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error:?}"
        );

        // A sequential addition must compare the retained segment's file,
        // even when the incoming segment claims exactly the same details.
        let mut incoming = build(&mut dataset, 1, &incoming_params).await;
        incoming.index_details = l2.index_details.clone();
        let error = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_experimental_composite_operations(true)
            .with_detached(detached)
            .execute(composite_txn(
                dataset.version_id(),
                vec![add_built_segment(incoming)],
            ))
            .await
            .unwrap_err();
        assert_mismatch(error);
        let mut latest = dataset.clone();
        latest.checkout_latest().await.unwrap();
        assert_eq!(latest.version_id(), dataset.version_id());
        assert_eq!(load_all_indices(&latest).await.unwrap().len(), 1);

        // Adding compatible segments while removing the old contract is an
        // atomic replacement, even when the additions precede the removal.
        let first = build(&mut dataset, 0, &incoming_params).await;
        let second = build(&mut dataset, 1, &incoming_params).await;
        let dataset = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_experimental_composite_operations(true)
            .with_detached(detached)
            .execute(composite_txn(
                dataset.version_id(),
                vec![
                    add_built_segment(first),
                    add_built_segment(second),
                    Action::RemoveIndexSegment(
                        RemoveIndexSegment::try_new_unchecked(l2.uuid, "shared", false).unwrap(),
                    ),
                ],
            ))
            .await
            .unwrap();
        assert_eq!(load_all_indices(&dataset).await.unwrap().len(), 2);
        let mut scan = dataset.scan();
        scan.nearest("vector", &Float32Array::from(vec![4.0, 0.0]), 4)
            .unwrap()
            .distance_metric(incoming_params.metric_type);
        assert!(scan.explain_plan(true).await.unwrap().contains("ANN"));
        let result = scan.try_into_batch().await.unwrap();
        let expected = if incoming_params.metric_type == DistanceType::Dot {
            [4, 5, 6, 7]
        } else {
            [0, 1, 2, 3]
        };
        let actual = result["id"].as_primitive::<Int32Type>();
        let recalled = actual
            .values()
            .iter()
            .filter(|id| expected.contains(id))
            .count();
        let recall = recalled as f64 / expected.len() as f64;
        assert!(recall >= 0.5, "expected recall >= 0.5, got {recall}");
    }

    #[tokio::test]
    async fn test_one_commit_appends_and_overlays_what_was_already_there() {
        let dataset = test_dataset(false).await;
        let overlaid = dataset.fragments()[0].id;
        let file = existing_data_file(&dataset, 0);
        let overlay_file = existing_overlay_file(&dataset, 1);
        let expected_version = dataset.version().version + 1;

        let dataset = commit(
            dataset,
            vec![
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Local(0),
                    physical_rows: 5,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                })),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Local(0),
                        file,
                        vec![FieldRef::Committed(FieldId::from(0))],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
                Action::AddOverlays(AddOverlays::new_unchecked(
                    Ref::Committed(overlaid),
                    vec![DataOverlayFile {
                        data_file: overlay_file,
                        coverage: OverlayCoverage::dense([0u32, 2].into_iter().collect()),
                        // Left for the commit to stamp.
                        committed_version: 0,
                    }],
                )),
            ],
        )
        .await;

        assert_eq!(dataset.fragments().len(), 3);
        let fragment = dataset
            .fragments()
            .iter()
            .find(|fragment| fragment.id == overlaid)
            .unwrap();
        assert_eq!(fragment.overlays.len(), 1);
        assert_eq!(fragment.overlays[0].committed_version, expected_version);
    }

    #[tokio::test]
    async fn test_a_commit_restamps_row_versions_for_a_fragment_it_rewrote() {
        let dataset = test_dataset(true).await;
        let rewritten = dataset.fragments()[0].id;
        let file = existing_data_file(&dataset, 1);
        let expected_version = dataset.version().version + 1;

        let dataset = commit(
            dataset,
            vec![
                // Rewriting a column in place leaves the rows where they are, so
                // nothing else in the commit says when they last changed.
                Action::TombstoneFieldData(TombstoneFieldData::new(
                    Ref::Committed(rewritten),
                    vec![FieldRef::Committed(FieldId::from(0))],
                )),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(rewritten),
                        file,
                        vec![FieldRef::Committed(FieldId::from(0))],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
                Action::RefreshRowVersionMetadata(
                    RefreshRowVersionMetadata::try_new(vec![RowSelection {
                        fragment_id: u32::try_from(rewritten).unwrap(),
                        rows: SelectedRows::Full,
                    }])
                    .unwrap(),
                ),
            ],
        )
        .await;

        let fragment = dataset
            .fragments()
            .iter()
            .find(|fragment| fragment.id == rewritten)
            .unwrap();
        let sequence = fragment
            .last_updated_at_version_meta
            .as_ref()
            .expect("the rewritten fragment should carry a last-updated sequence")
            .load_sequence()
            .unwrap();
        let versions = (0..fragment.physical_rows.unwrap())
            .map(|offset| sequence.version_at(offset).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(versions, vec![expected_version; versions.len()]);
    }

    #[tokio::test]
    async fn test_a_commit_records_mem_wal_compaction_progress() {
        let dataset = test_dataset(false).await;
        let shard = Uuid::new_v4();

        // Progress is only recordable against a table that already carries the
        // index, so put one there the way the MemWAL writer would.
        let read_version = dataset.version().version;
        let dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::CreateIndex {
                    new_indices: vec![
                        new_mem_wal_index_meta(read_version, MemWalIndexDetails::default())
                            .unwrap(),
                    ],
                    removed_indices: Vec::new(),
                },
                None,
            ))
            .await
            .unwrap();

        let dataset = commit(
            dataset,
            vec![Action::UpdateCompactedSsTables(
                UpdateCompactedSsTables::try_new_unchecked(vec![CompactedSsTable::new(shard, 3)])
                    .unwrap(),
            )],
        )
        .await;

        let indices = load_all_indices(&dataset).await.unwrap();
        let mem_wal = indices
            .iter()
            .find(|index| index.name == MEM_WAL_INDEX_NAME)
            .expect("the MemWAL index should still be there");
        let details = load_mem_wal_index_details((*mem_wal).clone()).unwrap();
        assert_eq!(details.compacted_sstables.len(), 1);
        assert_eq!(details.compacted_sstables[0].shard_id, shard);
        assert_eq!(details.compacted_sstables[0].generation, 3);

        // The data is untouched: recording where rows live is not a change to
        // them.
        assert_eq!(dataset.fragments().len(), 2);
    }

    /// An append of five rows, asserting the hashes of their keys over `a`
    /// when `key_hashes` is given.
    fn keyed_append(dataset: &Dataset, key_hashes: Option<&[u64]>) -> Vec<Action> {
        let mut actions = vec![
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 5,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
                data_change: true,
            })),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(0),
                    existing_data_file(dataset, 0),
                    vec![FieldRef::Committed(FieldId::from(0))],
                    None,
                    true,
                )
                .unwrap(),
            ),
        ];
        if let Some(key_hashes) = key_hashes {
            actions.push(Action::AssertUniqueKeys(
                AssertUniqueKeys::try_new_unchecked(
                    vec![FieldRef::Committed(FieldId::from(0))],
                    KeyExistenceFilter {
                        field_ids: Vec::new(),
                        filter: FilterType::ExactSet(key_hashes.iter().copied().collect()),
                    },
                )
                .unwrap(),
            ));
        }
        actions
    }

    #[tokio::test]
    async fn test_a_key_assertion_commits_alongside_the_insert_it_guards() {
        let dataset = test_dataset(false).await;
        let before = dataset.fragments().len();
        let actions = keyed_append(&dataset, Some(&[11, 12]));

        let dataset = commit(dataset, actions).await;

        assert_eq!(dataset.fragments().len(), before + 1);
    }

    /// The assertion travels through the transaction file and is compared by
    /// the commit path's conflict check, not just by footprints in memory.
    #[rstest::rstest]
    #[case::overlapping_keys(Some(&[2, 3][..]), true)]
    #[case::disjoint_keys(Some(&[3, 4][..]), false)]
    // A key assertion is a precondition only on the set that carries it, so
    // an append asserting nothing lands over a committed keyed append.
    #[case::unqualified_append(None, false)]
    #[tokio::test]
    async fn test_a_concurrent_insert_is_checked_against_a_key_assertion(
        #[case] stale_key_hashes: Option<&'static [u64]>,
        #[case] is_conflict: bool,
    ) {
        let dataset = test_dataset(false).await;
        let read_version = dataset.version().version;
        let committed = commit(dataset.clone(), keyed_append(&dataset, Some(&[1, 2]))).await;
        let stale = keyed_append(&dataset, stale_key_hashes);

        if is_conflict {
            commit_expecting_conflict(&committed, read_version, stale).await;
        } else {
            let landed = CommitBuilder::new(Arc::new(committed.clone()))
                .with_experimental_composite_operations(true)
                .execute(composite_txn(read_version, stale))
                .await
                .unwrap();
            assert_eq!(landed.fragments().len(), committed.fragments().len() + 1);
        }
    }

    /// A key assertion is a precondition on its own commit, as legacy merge
    /// insert's inserted-key filter is: a legacy append that landed first fails
    /// it, since the append does not say which keys it inserted, and one that
    /// lands after it is not held to it.
    #[tokio::test]
    async fn test_a_key_assertion_against_a_concurrent_legacy_append() {
        fn asserting(dataset: &Dataset) -> Vec<Action> {
            let mut actions = append_with_field_zero(dataset);
            actions.push(Action::AssertUniqueKeys(
                AssertUniqueKeys::try_new_unchecked(
                    vec![FieldRef::Committed(FieldId::from(0))],
                    KeyExistenceFilter {
                        field_ids: vec![FieldId::from(0)],
                        filter: FilterType::ExactSet([11u64].into_iter().collect()),
                    },
                )
                .unwrap(),
            ));
            actions
        }
        fn legacy_append(dataset: &Dataset) -> Transaction {
            let mut fragment = Fragment::new(0);
            fragment.physical_rows = Some(5);
            fragment.files.push(existing_overlay_file(dataset, 0));
            Transaction::new(
                dataset.version().version,
                Operation::Append {
                    fragments: vec![fragment],
                },
                None,
            )
        }

        let original = test_dataset(false).await;
        let appended = CommitBuilder::new(Arc::new(original.clone()))
            .execute(legacy_append(&original))
            .await
            .unwrap();
        commit_expecting_conflict(&appended, original.version().version, asserting(&original))
            .await;

        let original = test_dataset(false).await;
        let asserted = commit(original.clone(), asserting(&original)).await;
        let landed = CommitBuilder::new(Arc::new(asserted))
            .execute(legacy_append(&original))
            .await
            .unwrap();
        assert_eq!(landed.fragments().len(), original.fragments().len() + 2);
    }

    fn overlay_action(dataset: &Dataset, fragment: u64) -> Action {
        Action::AddOverlays(AddOverlays::new_unchecked(
            Ref::Committed(fragment),
            vec![DataOverlayFile {
                data_file: existing_overlay_file(dataset, 1),
                coverage: OverlayCoverage::dense(RoaringBitmap::from_iter(0..5)),
                committed_version: 0,
            }],
        ))
    }

    /// Incremental consumers find changed rows through the last-updated
    /// versions, so an overlay has to restamp the rows it covers -- including
    /// on a fragment migrated to stable row ids, which has no sequence yet.
    #[rstest::rstest]
    #[case::stable_from_creation(false)]
    #[case::migrated(true)]
    #[tokio::test]
    async fn test_overlaid_rows_are_reported_as_updated(#[case] migrated: bool) {
        let mut dataset = test_dataset(!migrated).await;
        if migrated {
            dataset.migrate_to_stable_row_ids().await.unwrap();
            assert!(
                dataset.fragments()[0]
                    .last_updated_at_version_meta
                    .is_none()
            );
        }
        let fragment = dataset.fragments()[0].id;
        let before = dataset.version().version;
        let actions = vec![overlay_action(&dataset, fragment)];

        let dataset = commit(dataset, actions).await;

        let delta = dataset
            .delta()
            .with_begin_version(before)
            .with_end_version(before + 1)
            .build()
            .unwrap();
        let updated: Vec<RecordBatch> = delta
            .get_updated_rows()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(updated.iter().map(RecordBatch::num_rows).sum::<usize>(), 5);
    }

    /// A row-moving update deletes rows from the fragment and re-creates them
    /// elsewhere from the base the overlay never modified.
    #[tokio::test]
    async fn test_an_overlay_and_a_row_moving_update_conflict_in_either_order() {
        let moving_update = |dataset: &Dataset, fragment: u64, read_version: u64| {
            vec![
                Action::SetDeletionFile(
                    SetDeletionFile::try_new_unchecked(
                        Ref::Committed(fragment),
                        DeletionFile {
                            read_version,
                            id: 1,
                            file_type: DeletionFileType::Array,
                            num_deleted_rows: Some(1),
                            base_id: None,
                            path: None,
                            inline: None,
                        },
                        None,
                        true,
                    )
                    .unwrap(),
                ),
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Local(0),
                    physical_rows: 1,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                })),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Local(0),
                        existing_data_file(dataset, 0),
                        vec![FieldRef::Committed(FieldId::from(0))],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
            ]
        };

        let original = test_dataset(false).await;
        let fragment = original.fragments()[0].id;
        let read_version = original.version().version;
        let overlaid = commit(original.clone(), vec![overlay_action(&original, fragment)]).await;
        commit_expecting_conflict(
            &overlaid,
            read_version,
            moving_update(&original, fragment, read_version),
        )
        .await;

        let original = test_dataset(false).await;
        let updated = commit(
            original.clone(),
            moving_update(&original, fragment, read_version),
        )
        .await;
        commit_expecting_conflict(
            &updated,
            read_version,
            vec![overlay_action(&original, fragment)],
        )
        .await;
    }

    /// A re-encode keeps every row where it was and leaves the overlays alone,
    /// so whichever lands first, the overlay still wins its cells.
    #[rstest::rstest]
    #[case::overlay_first(true)]
    #[case::reencode_first(false)]
    #[tokio::test]
    async fn test_an_overlay_and_a_reencode_of_its_column_both_land(#[case] overlay_first: bool) {
        let original = test_dataset(false).await;
        let fragment = original.fragments()[0].id;
        let read_version = original.version().version;
        let overlay = vec![overlay_action(&original, fragment)];
        let reencode = vec![
            Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
                Ref::Committed(fragment),
                vec![FieldRef::Committed(FieldId::from(0))],
                false,
            )),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(fragment),
                    existing_data_file(&original, 0),
                    vec![FieldRef::Committed(FieldId::from(0))],
                    None,
                    false,
                )
                .unwrap(),
            ),
        ];
        let (first, second) = if overlay_first {
            (overlay, reencode)
        } else {
            (reencode, overlay)
        };

        let committed = commit(original, first).await;
        let landed = CommitBuilder::new(Arc::new(committed))
            .with_experimental_composite_operations(true)
            .execute(composite_txn(read_version, second))
            .await
            .unwrap();

        assert_eq!(landed.fragments()[0].overlays.len(), 1);
        let values = landed.scan().try_into_batch().await.unwrap();
        assert_eq!(
            values.column(0).as_ref(),
            &Int32Array::from_iter_values((5..10).chain(5..10)) as &dyn arrow_array::Array
        );
    }

    /// A stale append that carries an overlay for a column a concurrent set
    /// dropped would leave values for a field the schema no longer has.
    #[tokio::test]
    async fn test_an_overlay_on_a_minted_fragment_conflicts_with_a_dropped_field() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let data = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(0..10)),
                Arc::new(Int32Array::from_iter_values(10..20)),
            ],
        )
        .unwrap();
        let dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: 5,
                ..Default::default()
            })
            .execute(vec![data])
            .await
            .unwrap();
        let read_version = dataset.version().version;
        // The base file is declared for `b` alone, so the conflict with dropping
        // `a` comes from the overlay, whose file carries `a`.
        let b_only = DataFile {
            column_indices: vec![1].into(),
            ..existing_data_file(&dataset, 0)
        };
        let stale_append = vec![
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 5,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
                data_change: true,
            })),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(0),
                    b_only,
                    vec![FieldRef::Committed(FieldId::from(1))],
                    None,
                    true,
                )
                .unwrap(),
            ),
            Action::AddOverlays(AddOverlays::new_unchecked(
                Ref::Local(0),
                vec![DataOverlayFile {
                    data_file: existing_overlay_file(&dataset, 1),
                    coverage: OverlayCoverage::dense(RoaringBitmap::from_iter(0..5)),
                    committed_version: 0,
                }],
            )),
        ];

        let dropped = commit(
            dataset.clone(),
            vec![Action::DropField(DropField::new(FieldRef::Committed(
                FieldId::from(0),
            )))],
        )
        .await;

        commit_expecting_conflict(&dropped, read_version, stale_append).await;
    }

    /// The fragment reuse actions against a real dataset, and how index
    /// builds race the compactions that record them.
    mod frag_reuse {
        use super::*;
        use crate::dataset::WriteMode;
        use lance_core::utils::address::RowAddress;
        use lance_table::format::pb::fragment_reuse_index_details as pb_fri;
        use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
        use lance_table::transaction::action::{
            AppendFragReuseTransition, FragReuseMapping, TrimFragReuse,
        };
        use roaring::RoaringTreemap;

        const ROWS_PER_FRAGMENT: i32 = 5;

        /// Four fragments of five rows; `a` runs 0..20 in fragment order.
        async fn four_fragments() -> Dataset {
            let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
            let data = RecordBatch::try_new(
                schema,
                vec![Arc::new(Int32Array::from_iter_values(
                    0..4 * ROWS_PER_FRAGMENT,
                ))],
            )
            .unwrap();
            InsertBuilder::new("memory://")
                .with_params(&WriteParams {
                    max_rows_per_file: ROWS_PER_FRAGMENT as usize,
                    ..Default::default()
                })
                .execute(vec![data])
                .await
                .unwrap()
        }

        /// Rewrite `sources` into one new fragment holding their rows in scan
        /// order, recording the move as a transition when asked.
        async fn compaction(
            dataset: &Dataset,
            sources: &[u64],
            record_transition: bool,
        ) -> Vec<Action> {
            let fragments = sources
                .iter()
                .map(|id| {
                    dataset
                        .fragments()
                        .iter()
                        .find(|fragment| fragment.id == *id)
                        .unwrap()
                        .clone()
                })
                .collect::<Vec<_>>();
            let mut scan = dataset.scan();
            scan.with_fragments(fragments.clone());
            let batch = scan.try_into_batch().await.unwrap();
            let written = InsertBuilder::new(Arc::new(dataset.clone()))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    max_rows_per_file: 1 << 20,
                    ..Default::default()
                })
                .execute_uncommitted(vec![batch])
                .await
                .unwrap();
            let Operation::Append { fragments: written } = written.operation else {
                unreachable!()
            };
            let [written] = written.as_slice() else {
                panic!("the rows fit one fragment");
            };

            let mut actions: Vec<Action> = sources
                .iter()
                .map(|source| {
                    Action::RemoveFragment(RemoveFragment::new_unchecked(
                        Ref::Committed(*source),
                        false,
                    ))
                })
                .collect();
            actions.push(Action::AddFragment(AddFragment::new_unchecked(
                AddFragmentParts {
                    id: Ref::Local(0),
                    physical_rows: written.physical_rows.unwrap() as u64,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: written
                        .clustering_id
                        .map(|id| Ref::Committed(u64::from(id))),
                    metadata: Arc::new(written.metadata.clone()),
                    data_change: false,
                },
            )));
            for file in &written.files {
                actions.push(Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Local(0),
                        without_fields(file.clone()),
                        file.fields
                            .iter()
                            .copied()
                            .map(FieldRef::Committed)
                            .collect(),
                        None,
                        false,
                    )
                    .unwrap(),
                ));
            }
            if record_transition {
                let mut survivors = RoaringTreemap::new();
                for fragment in &fragments {
                    for offset in 0..fragment.physical_rows.unwrap() as u32 {
                        survivors
                            .insert(RowAddress::new_from_parts(fragment.id as u32, offset).into());
                    }
                }
                let mut changed_row_addrs = Vec::new();
                survivors.serialize_into(&mut changed_row_addrs).unwrap();
                actions.push(Action::AppendFragReuseTransition(
                    AppendFragReuseTransition::try_new_unchecked(
                        sources.iter().copied().map(Ref::Committed).collect(),
                        vec![Ref::Local(0)],
                        FragReuseMapping::OrderedCompaction(pb_fri::OrderedCompaction {
                            changed_row_addrs,
                        }),
                    )
                    .unwrap(),
                ));
            }
            actions
        }

        /// A B-tree segment of `a_idx` over `fragments`, built at `dataset`'s
        /// version and not yet committed.
        async fn build_segment(dataset: &Dataset, fragments: Vec<u32>) -> IndexMetadata {
            let mut dataset = dataset.clone();
            dataset
                .create_index_builder(&["a"], IndexType::BTree, &ScalarIndexParams::default())
                .name("a_idx".into())
                .fragments(fragments)
                .execute_uncommitted()
                .await
                .unwrap()
        }

        fn newest_fragment(dataset: &Dataset) -> u32 {
            dataset.fragments().iter().map(|f| f.id).max().unwrap() as u32
        }

        /// The number of transitions the history records, or `None` without one.
        async fn recorded_transitions(dataset: &Dataset) -> Option<usize> {
            let indices = load_all_indices(dataset).await.unwrap();
            let entry = indices
                .iter()
                .find(|index| index.name == FRAG_REUSE_INDEX_NAME)?;
            let ledger = crate::index::frag_reuse::decode_frag_reuse_ledger(dataset, entry)
                .await
                .unwrap();
            Some(ledger.transitions().len())
        }

        /// Every value of `a` that should be there is found exactly once,
        /// whether the index or a scan answers.
        async fn assert_each_value_once(dataset: &Dataset, values: std::ops::Range<i32>) {
            for value in values.clone() {
                assert_eq!(
                    dataset
                        .count_rows(Some(format!("a = {value}")))
                        .await
                        .unwrap(),
                    1,
                    "a = {value}"
                );
            }
            assert_eq!(
                dataset
                    .count_rows(Some(format!(
                        "a >= {} AND a < {}",
                        values.start, values.end
                    )))
                    .await
                    .unwrap(),
                values.len()
            );
        }

        /// How many rows the index alone returns for `a = value`: a fast
        /// search skips every fragment no segment serves.
        async fn indexed_matches(dataset: &Dataset, value: i32) -> usize {
            let mut scan = dataset.scan();
            scan.filter(&format!("a = {value}"))
                .unwrap()
                .fast_search()
                .project(&["a"])
                .unwrap();
            scan.try_into_batch().await.unwrap().num_rows()
        }

        /// A concurrent compaction tags the fragment reuse history, where
        /// overlays are unsupported, so a retry would fail the same way.
        #[tokio::test]
        async fn test_an_overlay_unsupported_after_a_concurrent_compaction_is_not_retryable() {
            let dataset = four_fragments().await;
            let stale = Arc::new(dataset.clone());
            let overlay = vec![overlay_action(&dataset, 3)];
            let compact = compaction(&dataset, &[0, 1], true).await;
            let dataset = commit(dataset, compact).await;
            drop(dataset);

            let error = commit_from_stale(stale, overlay).await.unwrap_err();

            assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
            assert!(
                error.to_string().contains("tagged fragment reuse history"),
                "{error}"
            );
        }

        /// Removal isn't staleness: an index build and a compaction of the
        /// fragments it covers both commit, in either order, with or without
        /// a transition. With one the segment translates onto the
        /// destination; without one it loses that coverage and the rows are
        /// scanned. Either way every row is found once.
        #[rstest::rstest]
        #[case::build_lands_first_with_transition(true, true)]
        #[case::build_lands_first_without_transition(true, false)]
        #[case::compaction_lands_first_with_transition(false, true)]
        #[case::compaction_lands_first_without_transition(false, false)]
        #[tokio::test]
        async fn test_an_index_build_and_a_compaction_both_commit(
            #[case] build_lands_first: bool,
            #[case] record_transition: bool,
        ) {
            let dataset = four_fragments().await;
            let stale = Arc::new(dataset.clone());
            let segment = build_segment(&dataset, vec![0, 1]).await;
            let compact = compaction(&dataset, &[0, 1], record_transition).await;

            let dataset = if build_lands_first {
                let dataset = commit(dataset, vec![add_built_segment(segment)]).await;
                drop(dataset);
                commit_from_stale(stale, compact).await.unwrap()
            } else {
                let dataset = commit(dataset, compact).await;
                drop(dataset);
                commit_from_stale(stale, vec![add_built_segment(segment)])
                    .await
                    .unwrap()
            };

            let destination = newest_fragment(&dataset);
            let served = dataset
                .load_indices_by_name("a_idx")
                .await
                .unwrap()
                .iter()
                .flat_map(|segment| segment.fragment_bitmap.clone().unwrap_or_default())
                .collect::<RoaringBitmap>();
            assert_eq!(
                served.contains(destination),
                record_transition,
                "{served:?}"
            );
            if record_transition {
                for value in 0..2 * ROWS_PER_FRAGMENT {
                    assert_eq!(indexed_matches(&dataset, value).await, 1, "a = {value}");
                }
            }
            assert_eq!(
                recorded_transitions(&dataset).await.is_some(),
                record_transition
            );
            assert_each_value_once(&dataset, 0..4 * ROWS_PER_FRAGMENT).await;
        }

        /// Deleting a whole covered fragment is a removal too, and does not
        /// fence a concurrent build either.
        #[tokio::test]
        async fn test_an_index_build_survives_a_whole_fragment_deletion() {
            let dataset = four_fragments().await;
            let stale = Arc::new(dataset.clone());
            let segment = build_segment(&dataset, vec![0, 1]).await;
            let deleted = commit(
                dataset,
                vec![Action::RemoveFragment(RemoveFragment::new(Ref::Committed(
                    0,
                )))],
            )
            .await;
            drop(deleted);

            let dataset = commit_from_stale(stale, vec![add_built_segment(segment)])
                .await
                .unwrap();

            assert_eq!(dataset.count_rows(Some("a < 5".into())).await.unwrap(), 0);
            assert_each_value_once(&dataset, ROWS_PER_FRAGMENT..4 * ROWS_PER_FRAGMENT).await;
        }

        /// A column written into a committed fragment dies with the fragment,
        /// so that write still conflicts with the fragment's removal.
        #[tokio::test]
        async fn test_a_column_written_into_a_fragment_conflicts_with_its_removal() {
            let dataset = four_fragments().await;
            let read_version = dataset.version().version;
            let new_column = vec![
                Action::AddField(AddField::new(0, int32_field("b"))),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(0),
                        existing_data_file(&dataset, 0),
                        vec![FieldRef::Local(0)],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
            ];
            let compacted = commit(dataset, compaction_without_files(&[0])).await;

            commit_expecting_conflict(&compacted, read_version, new_column).await;
        }

        /// The removal half of a compaction, which is all a conflict test
        /// needs.
        fn compaction_without_files(sources: &[u64]) -> Vec<Action> {
            sources
                .iter()
                .map(|source| {
                    Action::RemoveFragment(RemoveFragment::new_unchecked(
                        Ref::Committed(*source),
                        false,
                    ))
                })
                .collect()
        }

        /// Compactions of disjoint fragments both record their transitions;
        /// compactions sharing a source conflict through its removal.
        #[rstest::rstest]
        #[case::disjoint_sources(&[2, 3], true)]
        #[case::shared_source(&[1, 2], false)]
        #[tokio::test]
        async fn test_two_compactions_recording_transitions(
            #[case] theirs: &[u64],
            #[case] both_commit: bool,
        ) {
            let dataset = four_fragments().await;
            let read_version = dataset.version().version;
            let stale = compaction(&dataset, theirs, true).await;
            let first = commit(dataset.clone(), compaction(&dataset, &[0, 1], true).await).await;

            if !both_commit {
                commit_expecting_conflict(&first, read_version, stale).await;
                return;
            }
            let second = commit_from_stale(Arc::new(dataset), stale).await.unwrap();
            assert_eq!(recorded_transitions(&second).await, Some(2));
            assert_each_value_once(&second, 0..4 * ROWS_PER_FRAGMENT).await;
        }

        /// A trim planned before a compaction landed judges the history it
        /// lands on, so the compaction's transition, still needed by the
        /// index over its sources, survives. Neither conflicts.
        #[tokio::test]
        async fn test_a_trim_keeps_a_transition_appended_concurrently() {
            let dataset = four_fragments().await;
            let segment = build_segment(&dataset, vec![0, 1, 2, 3]).await;
            let dataset = commit(dataset, vec![add_built_segment(segment)]).await;
            let stale = Arc::new(dataset.clone());
            let compacted =
                commit(dataset.clone(), compaction(&dataset, &[0, 1], true).await).await;
            drop(compacted);

            let trimmed = commit_from_stale(stale, vec![Action::TrimFragReuse(TrimFragReuse {})])
                .await
                .unwrap();

            assert_eq!(recorded_transitions(&trimmed).await, Some(1));
            assert_each_value_once(&trimmed, 0..4 * ROWS_PER_FRAGMENT).await;
        }

        /// A trim that drops a transition an in-flight build will need costs
        /// that build its coverage of the moved rows, not correctness: both
        /// commit and the rows are scanned.
        #[tokio::test]
        async fn test_a_trim_racing_an_index_build_loses_coverage_not_rows() {
            let dataset = four_fragments().await;
            let stale = Arc::new(dataset.clone());
            let segment = build_segment(&dataset, vec![0, 1]).await;
            let compacted =
                commit(dataset.clone(), compaction(&dataset, &[0, 1], true).await).await;
            let trimmed = commit(compacted, vec![Action::TrimFragReuse(TrimFragReuse {})]).await;
            assert_eq!(recorded_transitions(&trimmed).await, None);
            drop(trimmed);

            let dataset = commit_from_stale(stale, vec![add_built_segment(segment)])
                .await
                .unwrap();

            let served = dataset.load_indices_by_name("a_idx").await.unwrap();
            assert!(
                served.iter().all(|segment| !segment
                    .fragment_bitmap
                    .as_ref()
                    .is_some_and(|bitmap| bitmap.contains(newest_fragment(&dataset)))),
                "{served:?}"
            );
            assert_each_value_once(&dataset, 0..4 * ROWS_PER_FRAGMENT).await;
        }

        /// A segment built late over a compacted source and a newer one built
        /// over its destination both cover the moved rows once the history is
        /// applied. The reader gives direct
        /// coverage precedence, so no row is counted twice.
        #[tokio::test]
        async fn test_a_late_source_segment_beside_a_destination_segment_counts_rows_once() {
            let dataset = four_fragments().await;
            let stale = Arc::new(dataset.clone());
            let late = build_segment(&dataset, vec![1]).await;
            let compacted = commit(dataset.clone(), compaction(&dataset, &[1], true).await).await;
            let destination = newest_fragment(&compacted);
            let direct = build_segment(&compacted, vec![destination]).await;
            let indexed = commit(compacted, vec![add_built_segment(direct)]).await;
            drop(indexed);

            let dataset = commit_from_stale(stale, vec![add_built_segment(late)])
                .await
                .unwrap();

            let stored = load_all_indices(&dataset).await.unwrap();
            assert_eq!(
                stored.iter().filter(|index| index.name == "a_idx").count(),
                2
            );
            for value in ROWS_PER_FRAGMENT..2 * ROWS_PER_FRAGMENT {
                assert_eq!(indexed_matches(&dataset, value).await, 1, "a = {value}");
            }
            assert_each_value_once(&dataset, 0..4 * ROWS_PER_FRAGMENT).await;
        }
    }
}
