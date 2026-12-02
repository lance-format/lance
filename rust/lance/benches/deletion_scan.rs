// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Run on Linux with `cargo bench --locked -p lance --bench deletion_scan
//! --profile release-with-debug`. Output is CSV. Set `LANCE_DELETION_SCAN_SAMPLES`
//! to change the number of samples per arm from the default of 12.

#![allow(clippy::print_stderr, clippy::print_stdout)]

use std::collections::HashSet;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use arrow_array::{ArrayRef, BooleanArray, Int64Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::scanner::Scanner;
use lance::dataset::transaction::Operation;
use lance::dataset::{Dataset, WriteParams};
use lance::session::Session;
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::tempfile::TempStrDir;
use lance_file::version::LanceFileVersion;
use lance_io::object_store::ObjectStore;
use lance_table::format::{DeletionFileType, Fragment};
use lance_table::io::deletion::{deletion_file_path, read_deletion_file, write_deletion_file};

const ROWS_PER_FRAGMENT: u64 = 1_000_000;
const FRAGMENTS: u64 = 4;
const BATCH_SIZE: usize = 8192;
const PAYLOAD_COLUMNS: usize = 8;

#[derive(Clone, Copy, Debug)]
enum Layout {
    Scattered,
    Clustered,
}

impl Layout {
    fn is_deleted(self, offset: u64, count: u64) -> bool {
        match self {
            Self::Scattered => {
                (offset + 1) * count / ROWS_PER_FRAGMENT != offset * count / ROWS_PER_FRAGMENT
            }
            Self::Clustered => {
                let start = (ROWS_PER_FRAGMENT - count) / 2;
                (start..start + count).contains(&offset)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Query {
    Narrow,
    Wide,
    Predicate,
}

impl Query {
    fn scanner(self, dataset: &Dataset) -> Scanner {
        let mut scanner = dataset.scan();
        scanner.batch_size(BATCH_SIZE).scan_in_order(true);
        if !matches!(self, Self::Wide) {
            scanner.project(&["id", "p0"]).unwrap();
        } else {
            let mut columns = vec!["id".to_string()];
            columns.extend((0..PAYLOAD_COLUMNS).map(|column| format!("p{column}")));
            scanner.project(&columns).unwrap();
        }
        if matches!(self, Self::Predicate) {
            scanner.filter("id % 7 < 3").unwrap();
        }
        scanner
    }

    fn selects(self, id: u64) -> bool {
        !matches!(self, Self::Predicate) || id % 7 < 3
    }
}

fn payload(id: u64, column: usize) -> i64 {
    id.wrapping_add(column as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .rotate_left(23) as i64
}

async fn write_fixture(uri: &str, layout: Layout, deleted: u64, dense: bool) -> Dataset {
    let mut fields = vec![Field::new("id", DataType::Int64, false)];
    fields
        .extend((0..PAYLOAD_COLUMNS).map(|i| Field::new(format!("p{i}"), DataType::Int64, false)));
    fields.push(Field::new("deleted", DataType::Boolean, false));
    let schema = Arc::new(Schema::new(fields));
    let batch_schema = schema.clone();
    let batches = (0..FRAGMENTS).map(move |fragment| {
        let ids = || {
            (0..ROWS_PER_FRAGMENT)
                .filter(move |offset| !dense || !layout.is_deleted(*offset, deleted))
                .map(move |offset| fragment * ROWS_PER_FRAGMENT + offset)
        };
        let mut arrays: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(
            ids().map(|id| id as i64),
        ))];
        arrays.extend((0..PAYLOAD_COLUMNS).map(|column| {
            Arc::new(Int64Array::from_iter_values(
                ids().map(move |id| payload(id, column)),
            )) as ArrayRef
        }));
        arrays.push(Arc::new(BooleanArray::from_iter(ids().map(|id| {
            Some(layout.is_deleted(id % ROWS_PER_FRAGMENT, deleted))
        }))));
        RecordBatch::try_new(batch_schema.clone(), arrays)
    });
    Dataset::write(
        RecordBatchIterator::new(batches, schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: (ROWS_PER_FRAGMENT - if dense { deleted } else { 0 }) as usize,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn open(uri: &str, version: u64) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_version(version)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap()
}

async fn forced_version(
    uri: &str,
    source_fragments: &[Fragment],
    previous_version: u64,
    vector: &DeletionVector,
    inline: bool,
) -> Dataset {
    let (store, base) = ObjectStore::from_uri(uri).await.unwrap();
    let mut fragments = source_fragments.to_vec();
    for fragment in &mut fragments {
        let file = write_deletion_file(
            &base,
            fragment.id,
            previous_version,
            vector,
            &store,
            if inline { 4096 } else { 0 },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(file.inline.is_some(), inline);
        assert_eq!(file.num_deleted_rows, Some(vector.len()));
        assert_eq!(
            file.file_type,
            if matches!(vector, DeletionVector::Set(_)) {
                DeletionFileType::Array
            } else {
                DeletionFileType::Bitmap
            }
        );
        fragment.deletion_file = Some(file);
    }
    Dataset::commit(
        uri,
        Operation::Delete {
            updated_fragments: fragments,
            deleted_fragment_ids: vec![],
            predicate: "deleted = true".into(),
        },
        Some(previous_version),
        None,
        None,
        Arc::new(Session::default()),
        true,
    )
    .await
    .unwrap()
}

async fn verify(dataset: &Dataset, layout: Layout, deleted: u64, query: Query) -> (usize, usize) {
    let mut expected = (0..FRAGMENTS * ROWS_PER_FRAGMENT)
        .filter(|id| !layout.is_deleted(id % ROWS_PER_FRAGMENT, deleted) && query.selects(*id));
    let mut stream = query.scanner(dataset).try_into_stream().await.unwrap();
    let mut rows = 0;
    let mut batches = 0;
    while let Some(batch) = stream.try_next().await.unwrap() {
        let columns: Vec<_> = batch
            .columns()
            .iter()
            .map(|column| column.as_any().downcast_ref::<Int64Array>().unwrap())
            .collect();
        let expected_columns = if matches!(query, Query::Wide) {
            PAYLOAD_COLUMNS + 1
        } else {
            2
        };
        assert_eq!(columns.len(), expected_columns);
        for row in 0..batch.num_rows() {
            let id = expected.next().unwrap();
            assert_eq!(columns[0].value(row), id as i64);
            for (column, values) in columns[1..].iter().enumerate() {
                assert_eq!(values.value(row), payload(id, column));
            }
        }
        rows += batch.num_rows();
        batches += 1;
    }
    assert!(expected.next().is_none());
    (rows, batches)
}

async fn measure(dataset: &Dataset, query: Query) -> (u128, usize, usize) {
    let start = Instant::now();
    let mut stream = query.scanner(dataset).try_into_stream().await.unwrap();
    let mut rows = 0;
    let mut batches = 0;
    while let Some(batch) = stream.try_next().await.unwrap() {
        rows += black_box(batch).num_rows();
        batches += 1;
    }
    (start.elapsed().as_nanos(), rows, batches)
}

async fn run_case(layout: Layout, deleted: u64, samples: usize) {
    let dir = TempStrDir::default();
    let uri = format!("{}/source", dir.as_str());
    let dense_uri = format!("{}/dense", dir.as_str());
    let base = write_fixture(&uri, layout, deleted, false).await;
    let dense = write_fixture(&dense_uri, layout, deleted, true).await;
    assert_eq!(base.fragments().len(), FRAGMENTS as usize);
    assert_eq!(dense.fragments().len(), FRAGMENTS as usize);
    let mut ordinary = base.clone();
    ordinary.delete("deleted = true").await.unwrap();
    let offsets = || {
        (0..ROWS_PER_FRAGMENT)
            .filter(|offset| layout.is_deleted(*offset, deleted))
            .map(|offset| offset as u32)
    };
    let array = DeletionVector::Set(offsets().collect::<HashSet<_>>());
    let bitmap = roaring::RoaringBitmap::from_sorted_iter(offsets()).unwrap();
    assert_eq!(bitmap.len(), deleted);
    let deleted_matching_predicate = (0..FRAGMENTS)
        .map(|fragment| {
            offsets()
                .filter(|offset| {
                    Query::Predicate.selects(fragment * ROWS_PER_FRAGMENT + u64::from(*offset))
                })
                .count()
        })
        .sum::<usize>();
    assert!(deleted_matching_predicate > 0);
    let fits_inline = bitmap.serialized_size() <= 4096;
    let bitmap = DeletionVector::Bitmap(bitmap);
    let array_version = forced_version(
        &uri,
        base.fragments(),
        ordinary.version().version,
        &array,
        false,
    )
    .await;
    let bitmap_version = forced_version(
        &uri,
        base.fragments(),
        array_version.version().version,
        &bitmap,
        false,
    )
    .await;
    let mut versions = vec![
        ("default", uri.as_str(), ordinary),
        ("array", uri.as_str(), array_version),
        ("bitmap", uri.as_str(), bitmap_version),
    ];
    if fits_inline {
        let latest = versions.last().unwrap().2.version().version;
        versions.push((
            "inline",
            uri.as_str(),
            forced_version(&uri, base.fragments(), latest, &bitmap, true).await,
        ));
    }
    versions.push(("dense", dense_uri.as_str(), dense));
    let (store, base_path) = ObjectStore::from_uri(&uri).await.unwrap();
    for (arm, _, dataset) in &versions {
        for fragment in dataset.fragments().iter() {
            if *arm != "dense" {
                assert_eq!(fragment.files, base.fragments()[fragment.id as usize].files);
                let file = fragment.deletion_file.as_ref().unwrap();
                assert_eq!(file.num_deleted_rows, Some(deleted as usize));
                let syntax = if let Some(bytes) = &file.inline {
                    ("inline", bytes.len())
                } else {
                    let path = deletion_file_path(&base_path, fragment.id, file);
                    let data = store.read_one_all(&path).await.unwrap();
                    ("sidecar", data.len())
                };
                let decoded = read_deletion_file(fragment.id, file, &base_path, &store)
                    .await
                    .unwrap();
                assert!(decoded.to_sorted_iter().eq(offsets()));
                eprintln!(
                    "fixture {layout:?} {deleted} {arm} {} {:?} {} {}",
                    fragment.id, file.file_type, syntax.0, syntax.1
                );
            } else {
                assert!(fragment.deletion_file.is_none());
            }
        }
    }
    for query in [Query::Narrow, Query::Wide, Query::Predicate] {
        let mut warm = Vec::new();
        for (arm, arm_uri, dataset) in &versions {
            let dataset = open(arm_uri, dataset.version().version).await;
            let checked = verify(&dataset, layout, deleted, query).await;
            eprintln!(
                "oracle {layout:?} {deleted} {arm} {query:?} {} {}",
                checked.0, checked.1
            );
            if deleted == 10 && matches!(layout, Layout::Scattered) {
                eprintln!(
                    "plan {arm} {query:?}\n{}",
                    query.scanner(&dataset).explain_plan(false).await.unwrap()
                );
            }
            warm.push((dataset, checked.0));
        }
        for sample in 0..samples {
            for position in 0..versions.len() {
                let index = if sample % 2 == 0 {
                    position
                } else {
                    versions.len() - 1 - position
                };
                let (arm, arm_uri, version) = &versions[index];
                let (warm_dataset, expected) = &warm[index];
                let fresh = open(arm_uri, version.version().version).await;
                let decoded = open(arm_uri, version.version().version).await;
                for fragment in decoded.get_fragments() {
                    assert_eq!(
                        fragment.get_deletion_vector().await.unwrap().is_some(),
                        *arm != "dense"
                    );
                }
                let arms = [
                    ("warm", warm_dataset),
                    ("fresh", &fresh),
                    ("decoded", &decoded),
                ];
                for cache_position in 0..arms.len() {
                    let (cache, dataset) = arms[(sample + cache_position) % arms.len()];
                    let (ns, rows, batches) = measure(dataset, query).await;
                    assert_eq!(rows, *expected);
                    println!(
                        "{layout:?},{deleted},{query:?},{arm},{cache},{sample},{ns},{rows},{batches}"
                    );
                }
            }
        }
    }
}

#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn main() {
    let samples = std::env::var("LANCE_DELETION_SCAN_SAMPLES")
        .map_or(12, |value| value.parse::<usize>().unwrap());
    assert!(samples > 0);
    println!("layout,deleted_per_fragment,query,arm,session,sample,ns,visible_rows,batches");
    for deleted in [10, 4999, 5000, 5001, 50_000, 300_000] {
        for layout in [Layout::Scattered, Layout::Clustered] {
            run_case(layout, deleted, samples).await;
        }
    }
}
