// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use arrow_array::{RecordBatch, cast::AsArray, record_batch, types::UInt64Type};
use arrow_select::concat::concat_batches;
use futures::TryStreamExt;
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_index::{IndexType, scalar::ScalarIndexParams};
use lance_io::object_store::ObjectStoreParams;
use lance_table::io::commit::ManifestNamingScheme;
use mock_instant::thread_local::MockClock;
use tokio::sync::oneshot;

mod payload;
mod store;
use store::{ReadGate, Request};

use lance::Dataset;
use lance::dataset::{
    builder::DatasetBuilder,
    optimize::compact_files,
    scanner::{ColumnOrdering, Scanner},
    write::{InsertBuilder, WriteMode, WriteParams},
};
use lance::index::DatasetIndexExt;
use lance::session::Session;

fn base_rows() -> RecordBatch {
    record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5]),
        ("value", Int32, [10, 11, 12, 13, 14, 15])
    )
    .unwrap()
}

fn replacement() -> RecordBatch {
    record_batch!(("name", Utf8, ["a", "b", "c", "d", "e", "f"])).unwrap()
}

fn object_uri(dir: &TempStrDir) -> String {
    let path = url::Url::from_directory_path(dir.as_str()).unwrap();
    path.as_str().replacen("file:", "file-object-store:", 1)
}

async fn write(uri: &str, batch: RecordBatch, mode: WriteMode, rows_per_file: usize) -> Dataset {
    InsertBuilder::new(uri)
        .with_params(&WriteParams {
            mode,
            max_rows_per_file: rows_per_file,
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap()
}

fn with_gate(uri: &str, gate: &ReadGate, session: Arc<Session>) -> DatasetBuilder {
    DatasetBuilder::from_uri(uri)
        .with_session(session)
        .with_store_params(ObjectStoreParams {
            object_store_wrapper: Some(Arc::new(gate.clone())),
            ..Default::default()
        })
}

fn fragment_gate(ds: &Dataset) -> ReadGate {
    assert_eq!(ds.fragments().len(), 3);
    ReadGate::new(Request::File(ds.fragments()[1].files[0].path.clone()))
}

fn observe_stream(
    mut scan: Scanner,
    gate: &ReadGate,
    expected: &RecordBatch,
    change: impl Future<Output = ()>,
) -> impl Future<Output = ()> {
    // Keep the combined scanner and writer futures off the test task's stack.
    Box::pin(async move {
        scan.scan_in_order(true)
            .target_parallelism(1)
            .batch_size(2)
            .fragment_readahead(1)
            .batch_readahead(1);
        gate.open.send_replace(false);
        let (sent_first, got_first) = oneshot::channel();
        let read = async {
            let mut stream = scan.try_into_stream().await.unwrap();
            let first = stream.try_next().await.unwrap().expect("first fragment");
            assert!((1..expected.num_rows()).contains(&first.num_rows()));
            assert_eq!(first, expected.slice(0, first.num_rows()));
            sent_first.send(()).unwrap();
            let mut batches = vec![first];
            while let Some(batch) = stream.try_next().await.unwrap() {
                assert_eq!(batch.schema(), expected.schema());
                batches.push(batch);
            }
            assert_eq!(
                concat_batches(&expected.schema(), batches.iter()).unwrap(),
                *expected
            );
        };
        tokio::time::timeout(Duration::from_secs(30), async {
            tokio::join!(read, async {
                got_first.await.expect("reader must deliver a prefix");
                gate.entered.notified().await;
                change.await;
                gate.open.send_replace(true);
            })
        })
        .await
        .expect("reader must deliver a prefix and request the held fragment");
    })
}

#[derive(Clone, Copy, Debug)]
enum Change {
    Append,
    Delete,
    Overwrite,
    Restore,
}

#[rstest::rstest]
#[case::append(Change::Append)]
#[case::delete(Change::Delete)]
#[case::overwrite(Change::Overwrite)]
#[case::restore(Change::Restore)]
#[tokio::test]
async fn stream_across_commit(#[case] change: Change) {
    let dir = TempStrDir::default();
    let uri = object_uri(&dir);
    if matches!(change, Change::Restore) {
        write(&uri, replacement(), WriteMode::Create, 2).await;
    }
    let mode = if matches!(change, Change::Restore) {
        WriteMode::Overwrite
    } else {
        WriteMode::Create
    };
    let mut writer = write(&uri, base_rows(), mode, 2).await;
    let version = writer.version_id();
    let gate = fragment_gate(&writer);
    let reader = with_gate(&uri, &gate, Arc::default()).load().await.unwrap();
    let old = base_rows();
    observe_stream(reader.scan(), &gate, &old, async {
        let expected = match change {
            Change::Append => {
                let markers =
                    record_batch!(("id", Int32, [6, 7]), ("value", Int32, [26, 27])).unwrap();
                let result = write(&uri, markers.clone(), WriteMode::Append, 1).await;
                assert_eq!(result.fragments().len(), 5);
                concat_batches(&old.schema(), [&old, &markers]).unwrap()
            }
            Change::Delete => {
                writer.delete("id IN (2,4,5)").await.unwrap();
                assert_eq!(writer.fragments().len(), 2);
                assert!(writer.fragments()[1].deletion_file.is_some());
                record_batch!(("id", Int32, [0, 1, 3]), ("value", Int32, [10, 11, 13])).unwrap()
            }
            Change::Overwrite => {
                write(&uri, replacement(), WriteMode::Overwrite, 2).await;
                replacement()
            }
            Change::Restore => {
                let mut prior = writer.checkout_version(1).await.unwrap();
                prior.restore().await.unwrap();
                replacement()
            }
        };
        let latest = Dataset::open(&uri).await.unwrap();
        assert_eq!(latest.version_id(), version + 1);
        assert_eq!(latest.scan().try_into_batch().await.unwrap(), expected);
    })
    .await;
    assert_eq!(reader.version_id(), version);
    assert_eq!(reader.scan().try_into_batch().await.unwrap(), old);
}

#[rstest::rstest]
#[case::v1_physical_cold(false, false, false)]
#[case::v1_stable_warm(false, true, true)]
#[case::v2_stable_cold(true, true, false)]
#[case::v2_physical_warm(true, false, true)]
#[tokio::test]
async fn fresh_open_across_overwrite(#[case] v2: bool, #[case] stable: bool, #[case] warm: bool) {
    let dir = TempStrDir::default();
    let uri = object_uri(&dir);
    let base = InsertBuilder::new(uri.as_str())
        .with_params(&WriteParams {
            enable_v2_manifest_paths: v2,
            enable_stable_row_ids: stable,
            ..Default::default()
        })
        .execute(vec![base_rows()])
        .await
        .unwrap();
    let naming = if v2 {
        ManifestNamingScheme::V2
    } else {
        ManifestNamingScheme::V1
    };
    assert_eq!(base.manifest_location().naming_scheme, naming);
    assert_eq!(base.manifest().uses_stable_row_ids(), stable);
    let gate = ReadGate::new(Request::Versions);
    let session = Arc::new(Session::default());
    let control = with_gate(&uri, &gate, session.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(control.version_id(), base.version_id());
    assert_eq!(control.scan().try_into_batch().await.unwrap(), base_rows());
    let session = if warm { session } else { Arc::default() };
    gate.open.send_replace(false);
    let open = with_gate(&uri, &gate, session.clone());
    let (racing, ()) = tokio::time::timeout(Duration::from_secs(30), async {
        tokio::join!(open.load(), async {
            gate.entered.notified().await;
            write(&uri, replacement(), WriteMode::Overwrite, 2).await;
            gate.open.send_replace(true);
        })
    })
    .await
    .expect("ordinary latest open must reach version discovery");
    let racing = racing.unwrap();
    let expected = match racing.version_id() {
        1 => base_rows(),
        2 => replacement(),
        v => panic!("unexpected version {v}"),
    };
    assert_eq!(racing.scan().try_into_batch().await.unwrap(), expected);
    let latest = with_gate(&uri, &gate, session).load().await.unwrap();
    assert_eq!(latest.version_id(), 2);
    assert_eq!(latest.scan().try_into_batch().await.unwrap(), replacement());
    assert_eq!(control.scan().try_into_batch().await.unwrap(), base_rows());
}

#[rstest::rstest]
#[tokio::test]
async fn stream_across_compaction(#[values(false, true)] stable: bool) {
    let dir = TempStrDir::default();
    let uri = object_uri(&dir);
    let mut writer = InsertBuilder::new(uri.as_str())
        .with_params(&WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: stable,
            ..Default::default()
        })
        .execute(vec![base_rows()])
        .await
        .unwrap();
    let gate = fragment_gate(&writer);
    let expected = writer
        .scan()
        .with_row_id()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    let plain = base_rows();
    assert_eq!(expected["id"].as_ref(), plain["id"].as_ref());
    assert_eq!(expected["value"].as_ref(), plain["value"].as_ref());
    let addresses: Vec<u64> = writer
        .fragments()
        .iter()
        .flat_map(|f| [f.id << 32, (f.id << 32) + 1])
        .collect();
    assert_eq!(
        expected[ROW_ADDR]
            .as_primitive::<UInt64Type>()
            .values()
            .as_ref(),
        addresses
    );
    let reader = with_gate(&uri, &gate, Arc::default()).load().await.unwrap();
    let mut scan = reader.scan();
    scan.with_row_id().with_row_address();
    observe_stream(scan, &gate, &expected, async {
        compact_files(&mut writer, Default::default(), None)
            .await
            .unwrap();
        let fresh = Dataset::open(&uri).await.unwrap();
        assert!(fresh.version_id() > reader.version_id());
        assert_eq!(fresh.fragments().len(), 1);
        let rows = fresh
            .scan()
            .with_row_id()
            .with_row_address()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(rows["id"].as_ref(), expected["id"].as_ref());
        assert_eq!(rows["value"].as_ref(), expected["value"].as_ref());
        assert_ne!(rows[ROW_ADDR].as_ref(), expected[ROW_ADDR].as_ref());
        if stable {
            assert_eq!(rows[ROW_ID].as_ref(), expected[ROW_ID].as_ref());
        }
    })
    .await;
}

#[tokio::test]
async fn tagged_stream_across_cleanup() {
    let dir = TempStrDir::default();
    let uri = object_uri(&dir);
    MockClock::set_system_time(Duration::from_secs(1));
    let writer = write(&uri, base_rows(), WriteMode::Create, 2).await;
    writer.tags().create("keep", 1).await.unwrap();
    let gate = fragment_gate(&writer);
    let tagged = with_gate(&uri, &gate, Arc::default())
        .load()
        .await
        .unwrap()
        .checkout_version("keep")
        .await
        .unwrap();
    MockClock::set_system_time(Duration::from_secs(2));
    write(&uri, replacement(), WriteMode::Overwrite, 2).await;
    observe_stream(tagged.scan(), &gate, &base_rows(), async {
        MockClock::set_system_time(Duration::from_secs(3));
        let current = write(
            &uri,
            record_batch!(("marker", Int32, [99])).unwrap(),
            WriteMode::Overwrite,
            2,
        )
        .await;
        MockClock::set_system_time(Duration::from_secs(4));
        current
            .cleanup_old_versions(chrono::TimeDelta::zero(), Some(false), Some(false))
            .await
            .unwrap();
        let fresh = Dataset::open(&uri).await.unwrap();
        let versions: Vec<_> = fresh
            .versions()
            .await
            .unwrap()
            .into_iter()
            .map(|v| v.version)
            .collect();
        assert_eq!(versions, [1, 3]);
        assert_eq!(
            fresh.scan().try_into_batch().await.unwrap(),
            record_batch!(("marker", Int32, [99])).unwrap()
        );
        assert_eq!(
            fresh
                .checkout_version("keep")
                .await
                .unwrap()
                .scan()
                .try_into_batch()
                .await
                .unwrap(),
            base_rows()
        );
    })
    .await;
}

#[tokio::test]
async fn filtered_stream_across_index_publication() {
    const FILTER: &str = "id IN (0, 1, 2, 4)";
    let dir = TempStrDir::default();
    let uri = object_uri(&dir);
    let mut writer = write(&uri, base_rows(), WriteMode::Create, 2).await;
    let gate = fragment_gate(&writer);
    let reader = with_gate(&uri, &gate, Arc::default()).load().await.unwrap();
    let mut scan = reader.scan();
    scan.filter(FILTER).unwrap();
    let expected = record_batch!(
        ("id", Int32, [0, 1, 2, 4]),
        ("value", Int32, [10, 11, 12, 14])
    )
    .unwrap();
    observe_stream(scan, &gate, &expected, async {
        let params = ScalarIndexParams::default();
        let segment = writer
            .index_segment_builder(&["id"], IndexType::BTree, &params)
            .execute()
            .await
            .unwrap();
        let staged = Dataset::open(&uri).await.unwrap();
        assert_eq!(staged.version_id(), 1);
        assert!(staged.load_indices().await.unwrap().is_empty());
        assert_eq!(
            staged
                .scan()
                .filter(FILTER)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
            expected
        );
        writer
            .commit_existing_index_segments("id_idx", "id", vec![segment])
            .await
            .unwrap();
        let fresh = Dataset::open(&uri).await.unwrap();
        assert_eq!(fresh.version_id(), 2);
        let indices = fresh.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].name, "id_idx");
        let mut indexed = fresh.scan();
        indexed
            .filter(FILTER)
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_last("id".into())]))
            .unwrap();
        let plan = indexed.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndex"), "{plan}");
        assert_eq!(indexed.try_into_batch().await.unwrap(), expected);
        assert_eq!(
            indexed
                .use_scalar_index(false)
                .try_into_batch()
                .await
                .unwrap(),
            expected
        );
    })
    .await;
    assert!(reader.load_indices().await.unwrap().is_empty());
}

#[tokio::test]
async fn historical_transaction_during_append() {
    let dir = TempStrDir::default();
    let uri = object_uri(&dir);
    let base = write(&uri, base_rows(), WriteMode::Create, 2).await;
    let first = base.read_transaction().await.unwrap().unwrap().uuid;
    let gate = ReadGate::new(Request::File(
        base.manifest_location().path.filename().unwrap().to_owned(),
    ));
    let marker = record_batch!(("id", Int32, [6]), ("value", Int32, [66])).unwrap();
    let last = record_batch!(("id", Int32, [7]), ("value", Int32, [77])).unwrap();
    let second = write(&uri, marker.clone(), WriteMode::Append, 2)
        .await
        .read_transaction()
        .await
        .unwrap()
        .unwrap()
        .uuid;
    let reader = with_gate(&uri, &gate, Arc::default()).load().await.unwrap();
    assert_eq!(reader.version_id(), 2);
    gate.open.send_replace(false);
    let (past, third) = tokio::time::timeout(Duration::from_secs(30), async {
        tokio::join!(reader.read_transaction_by_version(1), async {
            gate.entered.notified().await;
            let latest = write(&uri, last.clone(), WriteMode::Append, 2).await;
            let uuid = latest.read_transaction().await.unwrap().unwrap().uuid;
            gate.open.send_replace(true);
            uuid
        })
    })
    .await
    .expect("explicit lookup must read the historical manifest");
    assert_ne!(first, second);
    assert_ne!(second, third);
    assert_ne!(first, third);
    assert_eq!(past.unwrap().unwrap().uuid, first);
    assert_eq!(
        reader
            .checkout_version(1)
            .await
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap(),
        base_rows()
    );
    let fresh = Dataset::open(&uri).await.unwrap();
    assert_eq!(fresh.version_id(), 3);
    assert_eq!(fresh.read_transaction().await.unwrap().unwrap().uuid, third);
    let initial = base_rows();
    assert_eq!(
        reader.scan().try_into_batch().await.unwrap(),
        concat_batches(&initial.schema(), [&initial, &marker]).unwrap()
    );
    assert_eq!(
        fresh.scan().try_into_batch().await.unwrap(),
        concat_batches(&initial.schema(), [&initial, &marker, &last]).unwrap()
    );
}
