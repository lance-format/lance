// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod fragment_lookup;
mod offset_deletions;

use std::num::NonZeroU32;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::record_batch;
use arrow_array::types::{Int8Type, Int32Type, UInt64Type};
use arrow_array::{ArrayRef, DictionaryArray, RecordBatch, StringArray};
use arrow_schema::DataType;
use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_core::{
    Error, ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION, ROW_OFFSET,
    datatypes::{Projection, Schema},
};
use lance_file::version::ConcreteFileVersion;
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::format::{DataStorageFormat, Fragment, Manifest, RowIdMeta};
use lance_table::io::deletion::{deletion_file_path, write_deletion_file};
use lance_table::rowids::{RowIdSequence, write_row_ids};
use rstest::rstest;
use tempfile::TempDir;

use super::{
    MissingRowPolicy, TakeOptions, TakeProjection, TakeSelection, row_offsets_to_row_addresses,
};
use crate::Table;
use crate::test_util::{publish_manifest, write_file};

mod row_ids;
mod scan;

async fn number_table(
    row_id_starts: Option<&[u64]>,
    fragment_deletions: &[&[u32]],
) -> (TempDir, Table) {
    const ROWS_PER_FRAGMENT: usize = 4;
    let dir = tempfile::tempdir().unwrap();
    let base = Path::from_absolute_path(dir.path()).unwrap();
    let store = Storage::local();
    let version = ConcreteFileVersion::V2_1;
    let mut fragments = Vec::with_capacity(fragment_deletions.len());
    for slot in 0..fragment_deletions.len() {
        let rows = (slot * ROWS_PER_FRAGMENT..(slot + 1) * ROWS_PER_FRAGMENT)
            .map(|value| value as i32)
            .collect::<Vec<_>>();
        let batch = record_batch!(("i", Int32, rows)).unwrap();
        let data_file = write_file(&store, &base, &format!("{slot}.lance"), &batch, version).await;
        let fragment = Fragment {
            files: vec![data_file],
            physical_rows: Some(ROWS_PER_FRAGMENT),
            row_id_meta: row_id_starts.map(|starts| {
                let start = starts[slot];
                RowIdMeta::Inline(
                    write_row_ids(&RowIdSequence::from(
                        start..start + ROWS_PER_FRAGMENT as u64,
                    ))
                    .into(),
                )
            }),
            ..Fragment::new(slot as u64)
        };
        fragments.push(fragment);
    }
    let schema_batch = record_batch!(("i", Int32, [0])).unwrap();
    let mut manifest = Manifest::new(
        Schema::try_from(schema_batch.schema_ref().as_ref()).unwrap(),
        Arc::new(fragments),
        DataStorageFormat::new(version),
        Default::default(),
    );
    manifest.next_row_id = row_id_starts
        .and_then(|starts| starts.iter().max())
        .map_or(0, |start| start + ROWS_PER_FRAGMENT as u64);
    publish_manifest(&store, &base, &mut manifest).await;
    if fragment_deletions.iter().any(|deleted| !deleted.is_empty()) {
        manifest.version += 1;
        for (fragment, deleted) in Arc::make_mut(&mut manifest.fragments)
            .iter_mut()
            .zip(fragment_deletions)
        {
            fragment.deletion_file = write_deletion_file(
                &base,
                fragment.id,
                manifest.version,
                &DeletionVector::from_iter(deleted.iter().copied()),
                &store,
                0,
            )
            .await
            .unwrap();
        }
        publish_manifest(&store, &base, &mut manifest).await;
    }
    let table = Table::open(dir.path().to_str().unwrap()).await.unwrap();
    (dir, table)
}

fn deletion_reads(table: &Table) -> Vec<Path> {
    table
        .state
        .storage
        .io_stats_incremental()
        .requests
        .into_iter()
        .map(|request| request.path)
        .filter(|path| path.parts().any(|part| part.as_ref() == "_deletions"))
        .collect()
}

fn deletion_path(table: &Table, slot: usize) -> Path {
    let fragment = &table.manifest().fragments[slot];
    deletion_file_path(
        &table.state.base,
        fragment.id,
        fragment.deletion_file.as_ref().unwrap(),
    )
}

fn values(batch: &RecordBatch) -> &[i32] {
    batch["i"].as_primitive::<Int32Type>().values().as_ref()
}

#[tokio::test]
async fn test_offset_mapping_skips_wholly_deleted_fragment() {
    // Dataset deletion normally removes wholly deleted fragments from the manifest.
    let (_dir, table) = number_table(None, &[&[], &[0, 1, 2, 3], &[]]).await;
    table.state.storage.io_stats_incremental();
    let addresses = row_offsets_to_row_addresses(&table.get_fragments(), &[4, 3, 4, 8])
        .await
        .unwrap();
    let third_fragment = u64::from(RowAddress::new_from_parts(2, 0));
    assert_eq!(
        addresses,
        [third_fragment, 3, third_fragment, RowAddress::TOMBSTONE_ROW]
    );
    assert!(deletion_reads(&table).is_empty());
}

#[rstest]
#[case::past_end(&[7], 7)]
#[case::after_valid_index(&[0, 8], 8)]
#[case::first_invalid_in_request_order(&[10, 1, 9], 10)]
#[tokio::test]
async fn test_take_index_out_of_bounds(#[case] indices: &[u64], #[case] reported: u64) {
    // Two fragments of four rows with one deletion leave seven live rows.
    let (_dir, table) = number_table(None, &[&[1], &[]]).await;
    let error = table.take(indices, &Schema::default()).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains(&format!(
            "take index {reported} is out of bounds for a table with 7 rows"
        )),
        "{error}"
    );
}

#[rstest]
#[case::last_fragment(&[23], &[31], &[7], true, true)]
#[case::duplicates_unordered(&[23, 21, 23, 22], &[31, 29, 31, 30], &[7], true, true)]
#[case::multiple_fragments(&[23, 0, 22, 3, 23], &[31, 1, 30, 5, 31], &[0, 1, 7], true, true)]
#[case::empty(&[], &[], &[], true, true)]
#[case::empty_missing_deletion_counts(&[], &[], &[], true, false)]
#[case::no_deletions(&[31, 28, 31, 0], &[31, 28, 31, 0], &[], false, true)]
#[case::missing_deletion_counts(&[23], &[31], &[0, 1, 2, 3, 4, 5, 6, 7], true, false)]
#[tokio::test]
async fn test_take_selected_deletion_reads(
    #[case] offsets: &[u64],
    #[case] expected_values: &[i32],
    #[case] expected_deletion_fragments: &[usize],
    #[case] has_deletions: bool,
    #[case] has_deletion_counts: bool,
    #[values(false, true)] with_row_offset: bool,
) {
    let deleted: &[u32] = if has_deletions { &[0] } else { &[] };
    let (_dir, mut table) = number_table(None, &[deleted; 8]).await;
    if !has_deletion_counts {
        let manifest = Arc::make_mut(&mut table.manifest);
        for fragment in Arc::make_mut(&mut manifest.fragments) {
            fragment.deletion_file.as_mut().unwrap().num_deleted_rows = None;
        }
    }
    let mut expected_paths: Vec<_> = expected_deletion_fragments
        .iter()
        .map(|&slot| deletion_path(&table, slot))
        .collect();
    table.state.storage.io_stats_incremental();

    let columns: &[&str] = if with_row_offset {
        &["i", ROW_OFFSET]
    } else {
        &["i"]
    };
    let projection = table
        .schema()
        .project_preserve_system_columns(columns)
        .unwrap();
    let batch = table.take(offsets, &projection).await.unwrap();
    assert_eq!(values(&batch), expected_values);
    if with_row_offset {
        assert_eq!(
            batch[ROW_OFFSET].as_primitive::<UInt64Type>().values(),
            offsets
        );
    }
    if offsets.is_empty() {
        assert_eq!(table.state.storage.io_stats_snapshot().read_iops, 0);
    }
    let mut actual_paths = deletion_reads(&table);
    actual_paths.sort_unstable();
    expected_paths.sort_unstable();
    assert_eq!(actual_paths, expected_paths);
}

#[tokio::test]
async fn test_stable_point_take_reads_candidate_deletions() {
    let starts = [0, 4, 8, 12, 16, 20, 24, 28];
    let (_dir, table) = number_table(Some(&starts), &[&[0][..]; 8]).await;
    let expected_path = deletion_path(&table, 7);
    let schema = table.schema();
    table.state.storage.io_stats_incremental();

    assert_eq!(values(&table.take_rows(&[31], schema).await.unwrap()), [31]);
    assert_eq!(deletion_reads(&table), [expected_path]);
    assert_eq!(values(&table.take_rows(&[31], schema).await.unwrap()), [31]);
    assert!(deletion_reads(&table).is_empty());
    let projection = TakeProjection::try_new(Arc::new(table.clone()), schema).unwrap();
    for missing in [28, u64::MAX] {
        assert!(values(&table.take_rows(&[missing], schema).await.unwrap()).is_empty());
        let error = table
            .take_with_options(
                TakeSelection::RowIds(&[missing]),
                &projection,
                TakeOptions {
                    missing_row_policy: MissingRowPolicy::Error,
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains(&format!(
                "1 of 1 requested row IDs are deleted or unknown; first missing: [{missing}]"
            )),
            "{error}"
        );
    }
    assert!(deletion_reads(&table).is_empty());
    let ignored = table
        .take_with_options(
            TakeSelection::RowIds(&[28]),
            &projection,
            TakeOptions {
                ignore_deletions: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(values(&ignored), [28]);
    assert_eq!(
        values(&table.take_rows(&[31, 28, 2, 31], schema).await.unwrap()),
        [31, 2, 31]
    );

    let original = table.checkout_version(1).await.unwrap();
    assert_eq!(
        values(&original.take_rows(&[28], original.schema()).await.unwrap()),
        [28]
    );
}

#[tokio::test]
async fn test_stable_point_take_checks_each_candidate_copy() {
    // Both fragments cover row ID 2, but only fragment 1 has it tombstoned.
    let (_dir, mut table) = number_table(Some(&[0, 2, 8, 12]), &[&[0][..]; 4]).await;
    table.state.manifest_location.e_tag = None;
    let mut expected = [deletion_path(&table, 0), deletion_path(&table, 1)];
    expected.sort();
    table.state.storage.io_stats_incremental();
    let projection = TakeProjection::try_new(Arc::new(table.clone()), table.schema()).unwrap();
    let ignore = TakeOptions {
        ignore_deletions: true,
        ..Default::default()
    };
    let table_ref = &table;
    let projection = &projection;
    let take = |id| async move {
        table_ref
            .take_with_options(TakeSelection::RowIds(&[id]), projection, ignore)
            .await
    };
    assert_eq!(values(&take(2).await.unwrap()), [2]);
    let mut paths = deletion_reads(&table);
    paths.sort();
    assert_eq!(paths, expected);
    assert_eq!(take(0).await.unwrap().num_rows(), 0);
    for error in [
        take(3).await.unwrap_err(),
        table.take_rows(&[3], table.schema()).await.unwrap_err(),
    ] {
        assert!(matches!(error, Error::Internal { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("stable row id 3 is live in multiple fragments"),
            "{error}"
        );
    }
}

#[tokio::test]
async fn test_take_duplicates_with_system_and_empty_projections() {
    let (_dir, table) = number_table(Some(&[10, 20]), &[&[1], &[]]).await;
    let columns = [
        ROW_OFFSET,
        ROW_CREATED_AT_VERSION,
        "i",
        ROW_ADDR,
        ROW_LAST_UPDATED_AT_VERSION,
        ROW_ID,
    ];
    let projection = table
        .schema()
        .project_preserve_system_columns(&columns)
        .unwrap();
    let batch = table
        .take_with_io_parallelism(&[4, 0, 4, 2], &projection, NonZeroU32::new(2))
        .await
        .unwrap();
    assert_eq!(
        batch
            .schema_ref()
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect::<Vec<_>>(),
        columns
    );
    let system = |name: &str| batch[name].as_primitive::<UInt64Type>().values().as_ref();
    let second_fragment = u64::from(RowAddress::new_from_parts(1, 1));
    assert_eq!(values(&batch), [5, 0, 5, 3]);
    assert_eq!(system(ROW_OFFSET), [4, 0, 4, 2]);
    assert_eq!(system(ROW_ADDR), [second_fragment, 0, second_fragment, 3]);
    assert_eq!(system(ROW_ID), [21, 10, 21, 13]);
    assert_eq!(system(ROW_CREATED_AT_VERSION), [1, 1, 1, 1]);
    assert_eq!(system(ROW_LAST_UPDATED_AT_VERSION), [1, 1, 1, 1]);

    let empty = Schema::default();
    table.state.storage.io_stats_incremental();
    let batch = table.take_rows(&[21, 11, 10, 21], &empty).await.unwrap();
    assert_eq!((batch.num_rows(), batch.num_columns()), (3, 0));
    let batch = table.take(&[4, 0, 4, 2], &empty).await.unwrap();
    assert_eq!((batch.num_rows(), batch.num_columns()), (4, 0));
    assert!(
        table
            .state
            .storage
            .io_stats_incremental()
            .requests
            .iter()
            .all(|request| !request.path.parts().any(|part| part.as_ref() == "data"))
    );
}

#[rstest]
#[tokio::test]
async fn test_take_merges_dictionaries_that_fit_the_key_type(
    #[values(ConcreteFileVersion::V2_0, ConcreteFileVersion::V2_1)] version: ConcreteFileVersion,
) {
    // An `Int8` key addresses 128 values. Every fragment has the same 120, in an
    // order of its own, for which Arrow's merge reports an overflow.
    const FRAGMENTS: u64 = 4;
    const VALUES: u64 = 120;
    let tag = |fragment: u64, offset: u64| format!("tag-{}", (offset * 7 + fragment * 13) % VALUES);
    let dir = tempfile::tempdir().unwrap();
    let base = Path::from_absolute_path(dir.path()).unwrap();
    let store = Storage::local();
    let mut fragments = Vec::new();
    let mut schema = None;
    for fragment in 0..FRAGMENTS {
        let tags = (0..VALUES)
            .map(|offset| tag(fragment, offset))
            .collect::<Vec<_>>();
        let tags = tags
            .iter()
            .map(|tag| tag.as_str())
            .collect::<DictionaryArray<Int8Type>>();
        let batch = RecordBatch::try_from_iter([("tag", Arc::new(tags) as ArrayRef)]).unwrap();
        let name = format!("{fragment}.lance");
        let data_file = write_file(&store, &base, &name, &batch, version).await;
        fragments.push(Fragment {
            files: vec![data_file],
            physical_rows: Some(VALUES as usize),
            ..Fragment::new(fragment)
        });
        schema = Some(batch.schema());
    }
    let mut manifest = Manifest::new(
        Schema::try_from(schema.unwrap().as_ref()).unwrap(),
        Arc::new(fragments),
        DataStorageFormat::new(version),
        Default::default(),
    );
    publish_manifest(&store, &base, &mut manifest).await;
    let table = Table::open(dir.path().to_str().unwrap()).await.unwrap();

    let sorted = (0..FRAGMENTS * VALUES).collect::<Vec<_>>();
    let reversed = sorted.iter().rev().copied().collect::<Vec<_>>();
    for indices in [sorted, reversed] {
        let batch = table.take(&indices, table.schema()).await.unwrap();
        assert_eq!(
            batch["tag"].data_type(),
            &DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8))
        );
        let tags = batch["tag"].as_dictionary::<Int8Type>();
        let tags = tags.downcast_dict::<StringArray>().unwrap();
        let tags = tags.into_iter().flatten().collect::<Vec<_>>();
        let expected = indices
            .iter()
            .map(|index| tag(index / VALUES, index % VALUES))
            .collect::<Vec<_>>();
        assert_eq!(tags, expected);
    }
}

#[tokio::test]
async fn test_take_physical_unsorted_addresses_do_not_leak_row_addr() {
    let (_dir, table) = number_table(None, &[&[], &[]]).await;
    let projection = Projection::from_schema(
        Arc::new(table.clone()),
        &table.schema().project(&["i"]).unwrap(),
    )
    .unwrap();
    let second_fragment_row0 = u64::from(RowAddress::new_from_parts(1, 0));
    for (addresses, expected) in [
        (&[0_u64, 3][..], &[0_i32, 3][..]), // ascending within one fragment
        (&[0_u64, second_fragment_row0][..], &[0_i32, 4][..]), // ascending across fragments
        (&[3_u64, 0][..], &[3_i32, 0][..]), // unsorted within one fragment
        (&[second_fragment_row0, 0_u64][..], &[4_i32, 0][..]), // unsorted across fragments
    ] {
        let batch = table
            .take_physical(
                TakeSelection::RowAddresses(addresses),
                &projection,
                false,
                TakeOptions::default(),
            )
            .await
            .unwrap()
            .unwrap();
        assert!(
            batch.column_by_name(ROW_ADDR).is_none(),
            "take {addresses:?} leaked _rowaddr into schema {:?}",
            batch.schema_ref().fields()
        );
        assert_eq!(values(&batch), expected);
    }
}

#[tokio::test]
async fn test_legacy_untrusted_physical_rows_and_clean_offsets_io() {
    let (_dir, clean_table) = number_table(None, &[&[], &[]]).await;
    clean_table.state.storage.io_stats_incremental();
    let clean_offsets = clean_table.fragment_row_offsets().await.unwrap();
    assert_eq!(clean_offsets[&0].row_offset, 0);
    assert!(clean_offsets[&0].deletion_vector.is_none());
    assert_eq!(clean_offsets[&1].row_offset, 4);
    assert!(clean_offsets[&1].deletion_vector.is_none());
    assert!(
        clean_table
            .state
            .storage
            .io_stats_incremental()
            .requests
            .is_empty()
    );

    let (_dir, table) = number_table(None, &[&[1], &[]]).await;
    let mut legacy_manifest = (*table.manifest).clone();
    legacy_manifest.writer_version = None;
    for fragment in Arc::make_mut(&mut legacy_manifest.fragments).iter_mut() {
        fragment.physical_rows = Some(100);
        if let Some(deletion_file) = fragment.deletion_file.as_mut() {
            deletion_file.num_deleted_rows = None;
        }
    }
    let legacy_table = Table::from_parts(
        table.state.clone(),
        Arc::new(legacy_manifest),
        table.refs.clone(),
    );

    let batch = legacy_table
        .take(&[5, 0, 2], legacy_table.schema())
        .await
        .unwrap();
    assert_eq!(values(&batch), [6, 0, 3]);

    let offsets = legacy_table.fragment_row_offsets().await.unwrap();
    assert_eq!(offsets[&0].row_offset, 0);
    assert_eq!(
        offsets[&0].deletion_vector.as_ref(),
        Some(&Arc::new(DeletionVector::from_iter([1])))
    );
    assert_eq!(offsets[&1].row_offset, 3);
    assert!(offsets[&1].deletion_vector.is_none());
}

#[tokio::test]
async fn test_take_shares_scheduler_across_fragments_without_deadlock() {
    use crate::FragReadConfig;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};

    // 16 fragments x 4 rows = 64 rows. Reading across all fragments via default
    // `table.take` (io_parallelism: None) and via a tiny shared `io_buffer_size`
    // must complete deadlock-free and preserve exact row values.
    let (_dir, table) = number_table(None, &[&[][..]; 16]).await;
    let indices: Vec<u64> = (0..16).map(|frag| frag * 4 + (frag % 4)).collect();
    let expected: Vec<i32> = indices.iter().map(|&idx| idx as i32).collect();

    let batch = table.take(&indices, table.schema()).await.unwrap();
    assert_eq!(values(&batch), expected.as_slice());

    // Exercise `take_fragment_groups` directly with a tiny 1-byte `io_buffer_size`
    // to verify reader_priority ordering prevents head-of-line deadlock under
    // extreme backpressure.
    let tiny_scheduler = ScanScheduler::new(table.state.storage.clone(), SchedulerConfig::new(1));
    let read_config = FragReadConfig::default().with_scan_scheduler(tiny_scheduler);
    let row_addrs: Vec<u64> = (0..16u32)
        .map(|frag| u64::from(RowAddress::new_from_parts(frag, frag % 4)))
        .collect();
    let view = table.view();
    let batch = view
        .take_fragment_groups(&row_addrs, table.schema(), read_config, 8, false, None)
        .await
        .unwrap();
    assert_eq!(values(&batch), expected.as_slice());
}

#[rstest]
#[case::io_1(1)]
#[case::io_2(2)]
#[case::io_4(4)]
#[case::io_64_explicit(64)]
#[tokio::test]
async fn test_cloud_take_low_io_parallelism_does_not_exceed_store_cap(#[case] io_limit: usize) {
    run_cloud_take_concurrency_test(Some(io_limit), None).await;
}

#[tokio::test]
async fn test_cloud_take_default_64_caps_per_file_while_scaling_across_fragments() {
    run_cloud_take_concurrency_test(None, None).await;
}

#[tokio::test]
async fn test_cloud_take_explicit_option_cap_below_explicit_store_cap() {
    run_cloud_take_concurrency_test(Some(256), NonZeroU32::new(128)).await;
}

async fn run_cloud_take_concurrency_test(
    explicit_io_limit: Option<usize>,
    take_io_parallelism: Option<NonZeroU32>,
) {
    use std::collections::HashMap;
    use std::fmt;
    use std::ops::Range;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use arrow_array::FixedSizeBinaryArray;
    use bytes::Bytes;
    use futures::stream::BoxStream;
    use lance_io::storage::{
        BackendConfig, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PaginatedListOptions, PaginatedListResult, PutMultipartOptions, PutOptions, PutPayload,
        PutResult, RenameOptions, Result as StorageResult, StorageBackend,
    };
    use lance_io::storage::{
        DEFAULT_CLOUD_IO_PARALLELISM, StorageParams, StorageProvider,
        providers::local::FileStoreProvider,
    };
    use lance_io::utils::testing::TestStorageProvider;
    use url::Url;

    #[derive(Debug, Default)]
    struct FileReadStats {
        active: usize,
        peak: usize,
        total: usize,
    }

    #[derive(Debug)]
    struct DelayedCountingStore {
        inner: Arc<dyn StorageBackend>,
        delay: Duration,
        active: Arc<AtomicUsize>,
        peak: Arc<AtomicUsize>,
        per_file: Arc<Mutex<HashMap<Path, FileReadStats>>>,
    }

    impl DelayedCountingStore {
        fn enter_read(&self, location: &Path) {
            let cur = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(cur, Ordering::SeqCst);
            let mut map = self.per_file.lock().unwrap();
            let entry = map.entry(location.clone()).or_default();
            entry.active += 1;
            entry.peak = entry.peak.max(entry.active);
            entry.total += 1;
        }

        fn exit_read(&self, location: &Path) {
            self.active.fetch_sub(1, Ordering::SeqCst);
            let mut map = self.per_file.lock().unwrap();
            if let Some(entry) = map.get_mut(location) {
                entry.active -= 1;
            }
        }
    }

    impl fmt::Display for DelayedCountingStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "DelayedCountingStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl StorageBackend for DelayedCountingStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> StorageResult<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
            let track = location.as_ref().contains(".lance");
            if track {
                self.enter_read(location);
                tokio::time::sleep(self.delay).await;
            }
            let res = self.inner.get_opts(location, options).await;
            if track {
                self.exit_read(location);
            }
            res
        }
        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[Range<u64>],
        ) -> StorageResult<Vec<Bytes>> {
            let track = location.as_ref().contains(".lance");
            if track {
                self.enter_read(location);
                tokio::time::sleep(self.delay).await;
            }
            let res = self.inner.get_ranges(location, ranges).await;
            if track {
                self.exit_read(location);
            }
            res
        }
        fn delete_stream(
            &self,
            locations: BoxStream<'static, StorageResult<Path>>,
        ) -> BoxStream<'static, StorageResult<Path>> {
            self.inner.delete_stream(locations)
        }
        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list(prefix)
        }
        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }
        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            opts: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, opts).await
        }
        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> StorageResult<()> {
            self.inner.copy_opts(from, to, options).await
        }
        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            options: RenameOptions,
        ) -> StorageResult<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    const NUM_FRAGS: usize = 16;
    const HEAVY_DISJOINT_READS: usize = 160;
    const STRIDE: usize = 3; // 2 * 4 KiB = 8 KiB gap > 4 KiB explicit block_size -> independent GETs
    const ROWS_PER_FRAG: usize = HEAVY_DISJOINT_READS * STRIDE;
    const ROW_BYTES: usize = 4096;

    let dir = tempfile::tempdir().unwrap();
    let base = Path::from_absolute_path(dir.path()).unwrap();
    let write_store = Storage::local();
    let version = ConcreteFileVersion::V2_1;
    let mut fragments = Vec::with_capacity(NUM_FRAGS);
    for slot in 0..NUM_FRAGS {
        let payloads: Vec<Vec<u8>> = (0..ROWS_PER_FRAG)
            .map(|row| {
                // Non-compressible per-row bytes so Lance V2.1 keeps each 4 KiB
                // row uncompressed and strided offsets exceed `block_size`.
                let mut state =
                    ((slot as u64 + 1) << 32) ^ (row as u64 + 1) ^ 0x9e37_79b9_7f4a_7c15;
                let mut buf = vec![0u8; ROW_BYTES];
                for chunk in buf.as_chunks_mut::<8>().0 {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    *chunk = state.to_le_bytes();
                }
                buf
            })
            .collect();
        let arr =
            FixedSizeBinaryArray::try_from_iter(payloads.iter().map(|v| v.as_slice())).unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
                "payload",
                arrow_schema::DataType::FixedSizeBinary(ROW_BYTES as i32),
                false,
            )])),
            vec![Arc::new(arr)],
        )
        .unwrap();
        let data_file = write_file(
            &write_store,
            &base,
            &format!("{slot}.lance"),
            &batch,
            version,
        )
        .await;
        fragments.push(Fragment {
            files: vec![data_file],
            physical_rows: Some(ROWS_PER_FRAG),
            ..Fragment::new(slot as u64)
        });
    }
    let schema = Schema::try_from(&arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "payload",
        arrow_schema::DataType::FixedSizeBinary(ROW_BYTES as i32),
        false,
    )]))
    .unwrap();
    let mut manifest = Manifest::new(
        schema,
        Arc::new(fragments),
        DataStorageFormat::new(version),
        Default::default(),
    );
    publish_manifest(&write_store, &base, &mut manifest).await;
    let local_table = Table::open(dir.path().to_str().unwrap()).await.unwrap();

    // Use local files for the bytes, but keep the cloud default distinct from an
    // explicit limit of 64. The file-object-store provider defaults to 8.
    let local = FileStoreProvider
        .new_backend(
            Url::from_directory_path(dir.path()).unwrap(),
            &Default::default(),
        )
        .await
        .unwrap();
    let active_reads = Arc::new(AtomicUsize::new(0));
    let peak_reads = Arc::new(AtomicUsize::new(0));
    let per_file = Arc::new(Mutex::new(HashMap::<Path, FileReadStats>::new()));
    let delayed = Arc::new(DelayedCountingStore {
        inner: local.backend,
        delay: Duration::from_millis(if explicit_io_limit == Some(1) { 2 } else { 10 }),
        active: active_reads.clone(),
        peak: peak_reads.clone(),
        per_file: per_file.clone(),
    });
    let provider = TestStorageProvider(BackendConfig::new(delayed, "s3"));
    let tracked_store = Arc::new(provider.build(
        Url::parse("s3://bucket/").unwrap(),
        &StorageParams {
            // Keep strided 4 KiB rows as independent GETs.
            block_size: Some(4096),
            io_parallelism: explicit_io_limit,
            ..Default::default()
        },
    ));
    let expected_store_io = explicit_io_limit.unwrap_or(DEFAULT_CLOUD_IO_PARALLELISM);
    let expected_per_file_cap = take_io_parallelism
        .map(|cap| cap.get() as usize)
        .map_or(expected_store_io, |cap| cap.min(expected_store_io));
    assert!(tracked_store.is_cloud());
    assert_eq!(tracked_store.io_parallelism(), expected_store_io);

    let mut state = local_table.state.clone();
    state.storage = tracked_store;
    let table = Table::from_parts(
        state,
        local_table.manifest.clone(),
        local_table.refs.clone(),
    );

    // Unbalanced multi-fragment workload: fragment 0 requests a single row and
    // finishes immediately, fragment 1 requests more independent disjoint GETs
    // than `expected_per_file_cap`, and remaining fragments request multiple
    // disjoint ranges each.
    let heavy_count = if expected_per_file_cap >= 128 {
        HEAVY_DISJOINT_READS
    } else if expected_per_file_cap >= 64 {
        80
    } else {
        16
    };
    let light_count = if explicit_io_limit.is_none() { 8 } else { 2 };
    let mut indices = Vec::new();
    indices.push(0u64); // fragment 0: 1 row
    for step in 0..heavy_count {
        indices.push((ROWS_PER_FRAG + step * STRIDE) as u64); // fragment 1: heavy file
    }
    for frag in 2..NUM_FRAGS {
        for step in 0..light_count {
            indices.push((frag * ROWS_PER_FRAG + step * STRIDE) as u64);
        }
    }
    let batch = match take_io_parallelism {
        Some(cap) => {
            let projection =
                TakeProjection::try_new(Arc::new(table.clone()), table.schema()).unwrap();
            table
                .take_with_options(
                    TakeSelection::Indices(&indices),
                    &projection,
                    TakeOptions {
                        io_parallelism: Some(cap),
                        ..Default::default()
                    },
                )
                .await
                .unwrap()
        }
        None => table.take(&indices, table.schema()).await.unwrap(),
    };
    assert_eq!(batch.num_rows(), indices.len());
    assert_eq!(active_reads.load(Ordering::SeqCst), 0);

    let per_file_map = per_file.lock().unwrap();
    let frag1_stats = per_file_map
        .iter()
        .find(|(path, _)| path.filename() == Some("1.lance"))
        .map(|(_, stats)| stats)
        .expect("expected reads against heavy fragment 1.lance");
    let min_expected_heavy_reads = if expected_per_file_cap >= 128 {
        130
    } else if expected_per_file_cap >= 64 {
        65
    } else {
        8
    };
    assert!(
        frag1_stats.total >= min_expected_heavy_reads,
        "expected heavy fragment 1.lance to issue >= {min_expected_heavy_reads} independent GETs, got {}",
        frag1_stats.total
    );
    for (path, stats) in per_file_map.iter() {
        assert_eq!(stats.active, 0, "leaked active read count for {path}");
        assert!(
            stats.peak <= expected_per_file_cap,
            "per-file concurrent GETs {} on {path} exceeded cap {expected_per_file_cap}",
            stats.peak
        );
    }
    if let Some(cap) = take_io_parallelism {
        let cap = cap.get() as usize;
        assert!(
            peak_reads.load(Ordering::SeqCst) <= cap,
            "explicit take io_parallelism={cap} must not be amplified (observed global peak={})",
            peak_reads.load(Ordering::SeqCst)
        );
    } else {
        match explicit_io_limit {
            Some(limit) => {
                assert!(
                    peak_reads.load(Ordering::SeqCst) <= limit,
                    "explicit io_parallelism={limit} must not be amplified (observed global peak={})",
                    peak_reads.load(Ordering::SeqCst)
                );
            }
            None => {
                assert!(
                    peak_reads.load(Ordering::SeqCst) > DEFAULT_CLOUD_IO_PARALLELISM,
                    "unmodified default cloud store should scale aggregate GETs across fragments (observed global peak={})",
                    peak_reads.load(Ordering::SeqCst)
                );
            }
        }
    }
}
