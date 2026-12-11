// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[tokio::test]
async fn rejects_short_and_oversized_bodies() {
    let path = Path::from("wal/entry.arrow");
    for len in [3, 5] {
        let body = stream::iter([Ok(Bytes::from(vec![0u8; len]))]).boxed();
        assert!(collect_entry(body, 4, &path, Uuid::nil()).await.is_err());
    }
}

#[cfg(feature = "aws")]
mod s3 {
    use std::collections::HashMap;
    use std::time::Duration;

    use arrow_array::{ArrayRef, Int32Array, RecordBatch};
    use futures::TryStreamExt;
    use lance_io::object_store::{
        ObjectStore, ObjectStoreParams, ObjectStoreProvider, ObjectStoreRegistry,
        StorageOptionsAccessor,
    };
    use object_store::memory::InMemory;
    use rstest::rstest;
    use serial_test::serial;
    use url::Url;
    use wiremock::matchers::{header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::dataset::mem_wal::wal::{serialize_appender_batches, serialize_fence_sentinel};

    const ETAG: &str = "\"valid-etag\"";

    struct MockWal {
        server: MockServer,
        tailer: WalTailer,
    }

    impl MockWal {
        async fn new() -> Self {
            let server = MockServer::start().await;
            let options = HashMap::from([
                ("endpoint".into(), server.uri()),
                ("region".into(), "us-east-1".into()),
                ("access_key_id".into(), "test-key".into()),
                ("secret_access_key".into(), "test-secret".into()),
                ("allow_http".into(), "true".into()),
                ("use_opendal".into(), "false".into()),
                ("client_max_retries".into(), "0".into()),
                ("lance_aimd_max_retries".into(), "0".into()),
            ]);
            let params = ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(options),
                )),
                ..Default::default()
            };
            let (store, base) = ObjectStore::from_uri_and_params_for_authorized_read(
                Arc::new(ObjectStoreRegistry::default()),
                "s3://wal-prefetch-test/table",
                &params,
            )
            .await
            .unwrap();
            let tailer = WalTailer::new(store, base, "", Uuid::new_v4());
            assert!(can_prefetch(&tailer));
            Self { server, tailer }
        }

        fn key(&self, position: u64) -> String {
            format!(
                "/wal-prefetch-test/{}",
                self.tailer
                    .wal_dir
                    .clone()
                    .join(wal_entry_filename(position))
            )
        }

        async fn head(&self, position: u64, size: u64) {
            Mock::given(method("HEAD"))
                .and(path(self.key(position)))
                .respond_with(
                    metadata(200).insert_header("content-length", size.to_string().as_str()),
                )
                .mount(&self.server)
                .await;
        }

        async fn get(&self, position: u64, bytes: Vec<u8>, ranged: bool, delay: Duration) {
            let mut get = Mock::given(method("GET")).and(path(self.key(position)));
            let response = if ranged {
                let len = bytes.len();
                get = get
                    .and(header("if-match", ETAG))
                    .and(header("range", format!("bytes=0-{}", len - 1).as_str()));
                metadata(206).insert_header(
                    "content-range",
                    format!("bytes 0-{}/{len}", len - 1).as_str(),
                )
            } else {
                metadata(200)
            };
            get.respond_with(response.set_body_bytes(bytes).set_delay(delay))
                .mount(&self.server)
                .await;
        }

        async fn prefetched(&self, position: u64, bytes: Vec<u8>, delay: Duration) {
            self.head(position, bytes.len() as u64).await;
            self.get(position, bytes, true, delay).await;
        }

        async fn range_requests(&self) -> usize {
            self.server
                .received_requests()
                .await
                .unwrap()
                .iter()
                .filter(|request| request.headers.contains_key("range"))
                .count()
        }
    }

    fn metadata(status: u16) -> ResponseTemplate {
        ResponseTemplate::new(status)
            .insert_header("last-modified", "Tue, 01 Dec 2026 00:00:00 GMT")
            .insert_header("etag", ETAG)
    }

    fn entry(position: u64) -> Vec<u8> {
        let ids = Arc::new(Int32Array::from(vec![position as i32])) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("id", ids)]).unwrap();
        serialize_appender_batches(&[batch], 1, None, None).unwrap()
    }

    fn id(entry: &WalReadEntry) -> i32 {
        entry.batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .value(0)
    }

    #[derive(Debug)]
    struct MemoryS3Provider(Option<ObjectStore>);

    #[lance_derive::async_trait]
    impl ObjectStoreProvider for MemoryS3Provider {
        async fn new_store(&self, location: Url, _: &ObjectStoreParams) -> Result<ObjectStore> {
            let memory = Arc::new(InMemory::new());
            if let Some(mut native) = self.0.clone() {
                // Preserve the original lister and replace the object reader.
                // Registry instrumentation must not restore the native proof.
                native.inner = memory;
                Ok(native)
            } else {
                ObjectStore::try_new(memory, location, None, None, false, true, 1, 0, None)
            }
        }
    }

    #[rstest]
    #[case::registered_provider(false)]
    #[case::replaced_native_backend(true)]
    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn registered_custom_s3_reads_serially(#[case] replace_native: bool) {
        let native = if replace_native {
            Some(MockWal::new().await)
        } else {
            None
        };
        let registry = Arc::new(ObjectStoreRegistry::default());
        registry.insert(
            "s3",
            Arc::new(MemoryS3Provider(
                native
                    .as_ref()
                    .map(|wal| wal.tailer.object_store.as_ref().clone()),
            )),
        );
        let (store, base) = ObjectStore::from_uri_and_params_for_authorized_read(
            registry,
            "s3://wal-prefetch-test/table",
            &ObjectStoreParams::default(),
        )
        .await
        .unwrap();
        assert!(store.commit_handler_type().is_some());
        assert!(store.list_is_lexically_ordered);
        let tailer = WalTailer::new(store.clone(), base, "", Uuid::new_v4());
        assert!(
            store
                .try_read_dir_all_with_first_page_limit(tailer.wal_dir.clone(), NonZeroUsize::MIN)
                .is_none()
        );
        for position in 1..=5 {
            let path = tailer.wal_dir.clone().join(wal_entry_filename(position));
            let body = if position == 5 {
                serialize_fence_sentinel(2).unwrap()
            } else {
                entry(position)
            };
            store.put(&path, &body).await.unwrap();
        }
        store.io_stats_incremental();
        let used = AtomicBool::new(false);
        let mut reader = WalReplayReader::new(&tailer, 1, Some(5), &used);
        for position in 1..5 {
            assert_eq!(
                id(&reader.read_entry(position).await.unwrap().unwrap()),
                position as i32
            );
        }
        assert!(
            reader
                .read_entry(5)
                .await
                .unwrap()
                .unwrap()
                .batches
                .is_empty()
        );
        assert!(reader.read_entry(6).await.unwrap().is_none());
        assert!(!used.load(Ordering::Relaxed));
        let requests = store.io_stats_incremental().requests;
        assert!(requests.iter().all(|request| request.method == "get_opts"));
        // Both the provider and the registry can track the same request.
        let mut paths: Vec<_> = requests.into_iter().map(|request| request.path).collect();
        paths.dedup();
        let expected: Vec<_> = (1..=5)
            .map(|position| tailer.wal_dir.clone().join(wal_entry_filename(position)))
            .collect();
        assert_eq!(paths, expected);
    }

    #[tokio::test]
    async fn authorized_native_s3_listing_limits_only_the_first_page() {
        let wal = MockWal::new().await;
        let dir = &wal.tailer.wal_dir;
        let expected = [
            dir.clone().join("first.arrow"),
            dir.clone().join("second.arrow"),
        ];
        let list_request = || {
            Mock::given(method("GET"))
                .and(query_param("list-type", "2"))
                .and(query_param("prefix", format!("{dir}/")))
        };
        let list_page = |key: &Path, truncated, next_token: &str| {
            ResponseTemplate::new(200).set_body_raw(
                format!(
                    "<ListBucketResult><IsTruncated>{truncated}</IsTruncated>{next_token}\
                     <Contents><Key>{key}</Key><LastModified>2026-12-01T00:00:00Z</LastModified>\
                     <ETag>{ETAG}</ETag><Size>1</Size></Contents></ListBucketResult>"
                ),
                "application/xml",
            )
        };
        list_request()
            .and(query_param("max-keys", "1"))
            .respond_with(list_page(
                &expected[0],
                true,
                "<NextContinuationToken>next-page</NextContinuationToken>",
            ))
            .expect(1)
            .mount(&wal.server)
            .await;
        list_request()
            .and(query_param("continuation-token", "next-page"))
            .and(|request: &wiremock::Request| {
                !request.url.query_pairs().any(|(key, _)| key == "max-keys")
            })
            .respond_with(list_page(&expected[1], false, ""))
            .expect(1)
            .mount(&wal.server)
            .await;

        let listed: Vec<_> = wal
            .tailer
            .object_store
            .try_read_dir_all_with_first_page_limit(dir.clone(), NonZeroUsize::MIN)
            .unwrap()
            .map_ok(|meta| meta.location)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(listed, expected);
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn overlaps_real_keys_and_consumes_in_position_order() {
        let wal = MockWal::new().await;
        for position in 1..5 {
            let delay = if position == 1 {
                Duration::from_millis(120)
            } else {
                Duration::ZERO
            };
            wal.prefetched(position, entry(position), delay).await;
        }
        wal.get(
            5,
            serialize_fence_sentinel(2).unwrap(),
            false,
            Duration::ZERO,
        )
        .await;
        let used = AtomicBool::new(false);
        let mut reader = WalReplayReader::new(&wal.tailer, 1, Some(5), &used);

        assert_eq!(id(&reader.read_entry(1).await.unwrap().unwrap()), 1);
        assert_eq!(
            wal.range_requests().await,
            4,
            "GETs must overlap the delayed first response"
        );
        for position in 2..5 {
            assert_eq!(
                id(&reader.read_entry(position).await.unwrap().unwrap()),
                position as i32
            );
        }
        let sentinel = reader.read_entry(5).await.unwrap().unwrap();
        assert_eq!(sentinel.writer_epoch, 2);
        assert!(sentinel.batches.is_empty());
        assert!(reader.read_entry(6).await.unwrap().is_none());
        assert!(used.load(Ordering::Relaxed));
    }

    #[rstest]
    #[case::gap(false)]
    #[case::entry_visible_by_point_read(true)]
    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn a_head_miss_is_rechecked_in_order(#[case] present: bool) {
        let wal = MockWal::new().await;
        wal.prefetched(1, entry(1), Duration::from_millis(60)).await;
        // Position 2 has no HEAD response. Position 3 is already available to
        // prefetch, but decoding it before the point read would fail recovery.
        wal.prefetched(3, vec![1, 2, 3, 4], Duration::ZERO).await;
        if present {
            wal.get(2, entry(2), false, Duration::ZERO).await;
        }
        let used = AtomicBool::new(false);
        let mut reader = WalReplayReader::new(&wal.tailer, 1, Some(5), &used);
        assert_eq!(id(&reader.read_entry(1).await.unwrap().unwrap()), 1);
        let slot = reader.read_entry(2).await.unwrap();
        assert_eq!(slot.as_ref().map(id), present.then_some(2));
        assert!(reader.window.is_none());
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
        assert!(used.load(Ordering::Relaxed));
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn oversized_entry_uses_serial_read_and_releases_slots() {
        let wal = MockWal::new().await;
        // Advertise an oversized object without making the test allocate it.
        wal.head(1, MAX_ENTRY_BYTES + 1).await;
        wal.get(1, entry(1), false, Duration::ZERO).await;
        let used = AtomicBool::new(false);
        let other_used = AtomicBool::new(false);
        let mut reader = WalReplayReader::new(&wal.tailer, 1, Some(5), &used);
        let other = WalReplayReader::new(&wal.tailer, 1, Some(5), &other_used);
        assert!(other.window.is_none());
        assert_eq!(id(&reader.read_entry(1).await.unwrap().unwrap()), 1);
        assert_eq!(wal.range_requests().await, 0);
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn corrupt_entry_fails_when_consumed() {
        let wal = MockWal::new().await;
        wal.prefetched(1, entry(1), Duration::from_millis(60)).await;
        wal.prefetched(2, vec![1, 2, 3, 4], Duration::ZERO).await;
        let used = AtomicBool::new(false);
        let mut reader = WalReplayReader::new(&wal.tailer, 1, Some(5), &used);
        assert_eq!(id(&reader.read_entry(1).await.unwrap().unwrap()), 1);
        assert!(reader.read_entry(2).await.is_err());
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn cancellation_releases_process_slots() {
        let wal = MockWal::new().await;
        for position in 1..5 {
            wal.prefetched(position, entry(position), Duration::from_secs(10))
                .await;
        }
        let used = AtomicBool::new(false);
        let mut reader = WalReplayReader::new(&wal.tailer, 1, Some(5), &used);
        {
            let reading = reader.read_entry(1);
            tokio::select! {
                _ = reading => panic!("the delayed response completed before cancellation"),
                result = tokio::time::timeout(Duration::from_secs(2), async {
                    while wal.range_requests().await < PREFETCH_WIDTH {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                }) => result.unwrap(),
            }
        }
        assert_eq!(PREFETCH_SLOTS.available_permits(), 0);
        drop(reader);
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }
}
