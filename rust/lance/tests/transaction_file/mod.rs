// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reading a committed transaction file through the public commit API.

use arrow_array::record_batch;
use lance::dataset::InsertBuilder;
use lance::io::commit::read_transaction_file;
use lance_core::utils::tempfile::TempStrDir;
use lance_io::object_store::ObjectStore;

#[tokio::test]
async fn test_read_transaction_file_matches_dataset_transaction() {
    let dir = TempStrDir::default();
    let batch = record_batch!(("id", Int32, [1, 2])).unwrap();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![batch])
        .await
        .unwrap();

    let transaction_file = dataset
        .manifest()
        .transaction_file
        .as_deref()
        .expect("a committed version names its transaction file");
    let (object_store, base_path) = ObjectStore::from_uri(dataset.uri()).await.unwrap();
    let from_file = read_transaction_file(&object_store, &base_path, transaction_file)
        .await
        .unwrap();

    let expected = dataset.read_transaction().await.unwrap().unwrap();
    assert_eq!(from_file.uuid, expected.uuid);
    assert_eq!(from_file.read_version, expected.read_version);
}
