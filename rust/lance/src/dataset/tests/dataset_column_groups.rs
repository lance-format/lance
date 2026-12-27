// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! End-to-end tests for the unstable column-group manifest path.
//!
//! The logical manifest stays complete in memory; only the persisted root is
//! split. These tests reopen the dataset (which reassembles the groups) and
//! compare it with a plain dataset built by the same operations.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, Int8DictionaryArray, Int32Array, ListArray,
    RecordBatch, RecordBatchIterator, StringArray, StructArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
use futures::TryStreamExt;
use prost::Message;

use lance_core::Error;

use crate::Dataset;
use crate::dataset::CommitBuilder;
use crate::dataset::ProjectedDataset;
use crate::dataset::WriteDestination;
use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::{DataOverlayGroup, Operation, Transaction};
use crate::dataset::{
    BatchUDF, ColumnGroupKey, ColumnGroupMode, ColumnGroupSpec, ColumnGroupWriteMode,
    CreateColumnGroupSpec, NewColumnTransform, RegroupColumnGroupsRequest, RegroupGroup, WriteMode,
    WriteParams,
};
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;
use crate::utils::test::FailingProxyStore;
use lance_arrow::FixedSizeListArrayExt;
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_file::writer::FileWriterOptions;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_io::storage::StorageParams;
use lance_io::utils::CachedFileSize;
use lance_io::utils::tracking_store::IOTracker;
use lance_linalg::distance::MetricType;
use lance_table::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
use lance_table::format::{
    BasePath, ColumnGroupDefinition, ColumnManifest, ColumnManifestRef, DataFile,
    file_top_level_fields, top_level_owner_map,
};
use lance_table::io::column_manifest::{
    read_column_manifest_checked, resolve_column_manifest_path,
};
use lance_table::io::manifest::read_manifest_indexes;
use lance_table::transaction::action::{Action, CompositeOperation, DropIndex, UserStep};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use roaring::RoaringBitmap;

const BASE_COLUMNS: usize = 8;
const LABELS: usize = 24;
const FRAGMENTS: usize = 32;
const ROWS: usize = 16;

// W1-G: a greenfield table starts with base columns only; every later label
// batch is a new named group written directly to B or C (never root -> move).
// Keep the defaults small enough to run in a debug build; the point is a fixed,
// repeatable workload with per-bucket evidence, not a release benchmark.
const W1G_BASE_COLUMNS: usize = 64;
const W1G_BASE_GROUP_WIDTH: usize = 16;
const W1G_BATCHES: usize = 4;
const W1G_COLUMNS_PER_BATCH: usize = 16;
const W1G_FRAGMENTS: usize = 16;

// W1: the table starts with base columns and an initial label batch in root/A;
// every later refresh is a new named group written to B. This is the "old
// batches were already written before the multi-bucket switch" case.
const W1_BASE_COLUMNS: usize = 32;
const W1_INITIAL_LABELS: usize = 32;
const W1_GROUP_WIDTH: usize = 16;
const W1_BATCHES: usize = 4;
const W1_COLUMNS_PER_BATCH: usize = 16;
const W1_FRAGMENTS: usize = 16;

/// Authorize cross-store bases when the OSS smoke env vars are set.
///
/// Upstream current main refuses registered bases outside the dataset's storage
/// authority unless they are explicitly granted. Local `file://` bases stay on
/// the default authority path, so these helpers are no-ops for local runs.
fn oss_base_store_params() -> Option<HashMap<String, StorageParams>> {
    let mut params = HashMap::new();
    for key in ["LANCE_OSS_BASE_1", "LANCE_OSS_BASE_2"] {
        if let Ok(base) = std::env::var(key) {
            params.insert(base, StorageParams::default());
        }
    }
    (!params.is_empty()).then_some(params)
}

fn with_oss_base_authorization(mut builder: DatasetBuilder) -> DatasetBuilder {
    if let Some(params) = oss_base_store_params() {
        for (base, store_params) in params {
            builder = builder.with_base_store_params(base, store_params);
        }
    }
    builder
}

async fn open_oss_authorized(uri: &str) -> lance_core::Result<Dataset> {
    with_oss_base_authorization(DatasetBuilder::from_uri(uri))
        .load()
        .await
}

/// Count and total-byte audit for a local base directory. This is the physical
/// object evidence behind the per-bucket assertions; it deliberately walks the
/// base directory rather than reading manifest bookkeeping.
fn local_object_audit(base: &std::path::Path) -> (usize, u64) {
    fn walk(dir: &std::path::Path, objects: &mut usize, bytes: &mut u64) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let metadata = entry.metadata().unwrap();
            if metadata.is_dir() {
                walk(&entry.path(), objects, bytes);
            } else {
                *objects += 1;
                *bytes += metadata.len();
            }
        }
    }
    let mut objects = 0;
    let mut bytes = 0;
    walk(base, &mut objects, &mut bytes);
    (objects, bytes)
}

fn tracked_base_store_params(tracker: &Arc<IOTracker>) -> StorageParams {
    StorageParams {
        backend_wrappers: vec![tracker.clone()],
        ..Default::default()
    }
}

fn w1_initial_batches() -> (Arc<ArrowSchema>, Vec<RecordBatch>) {
    let columns = W1_BASE_COLUMNS + W1_INITIAL_LABELS;
    let schema = Arc::new(ArrowSchema::new(
        (0..columns)
            .map(|column| {
                let name = if column < W1_BASE_COLUMNS {
                    format!("col_{column}")
                } else {
                    format!("init_label_{}", column - W1_BASE_COLUMNS)
                };
                ArrowField::new(name, DataType::Int32, true)
            })
            .collect::<Vec<_>>(),
    ));
    let batches = (0..W1_FRAGMENTS)
        .map(|fragment| {
            let arrays = (0..columns)
                .map(|column| {
                    Arc::new(Int32Array::from_iter_values(
                        (0..ROWS).map(|row| ((fragment * 100 + column + row) % 1_000) as i32),
                    )) as ArrayRef
                })
                .collect::<Vec<_>>();
            RecordBatch::try_new(schema.clone(), arrays).unwrap()
        })
        .collect::<Vec<_>>();
    (schema, batches)
}

fn w5_mixed_batches(fragments: usize, rows: usize) -> (Arc<ArrowSchema>, Vec<RecordBatch>) {
    const NUM_I: usize = 48;
    const NUM_S: usize = 48;
    const NUM_L: usize = 48;
    const NUM_ST: usize = 48;
    const NUM_EMB: usize = 64;
    const EMB_DIM: i32 = 8;

    let list_item = Arc::new(ArrowField::new("item", DataType::Int32, true));
    let struct_fields = Fields::from(vec![
        ArrowField::new("x", DataType::Int32, true),
        ArrowField::new("y", DataType::Float32, true),
    ]);
    let emb_item = Arc::new(ArrowField::new("item", DataType::Float32, true));
    let mut fields = Vec::new();
    fields.extend((0..NUM_I).map(|i| ArrowField::new(format!("i_{i}"), DataType::Int32, true)));
    fields.extend((0..NUM_S).map(|i| ArrowField::new(format!("s_{i}"), DataType::Utf8, true)));
    fields.extend(
        (0..NUM_L)
            .map(|i| ArrowField::new(format!("l_{i}"), DataType::List(list_item.clone()), true)),
    );
    fields.extend((0..NUM_ST).map(|i| {
        ArrowField::new(
            format!("st_{i}"),
            DataType::Struct(struct_fields.clone()),
            true,
        )
    }));
    fields.extend((0..NUM_EMB).map(|i| {
        ArrowField::new(
            format!("emb_{i}"),
            DataType::FixedSizeList(emb_item.clone(), EMB_DIM),
            true,
        )
    }));
    let schema = Arc::new(ArrowSchema::new(fields));

    let batches = (0..fragments)
        .map(|fragment| {
            let mut arrays: Vec<ArrayRef> = Vec::new();
            for column in 0..NUM_I {
                arrays.push(Arc::new(Int32Array::from_iter_values(
                    (0..rows).map(|row| ((fragment * 100 + column * 10 + row) % 1_000) as i32),
                )) as ArrayRef);
            }
            for column in 0..NUM_S {
                arrays.push(Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|row| format!("f{fragment}_s{column}_r{row}")),
                )) as ArrayRef);
            }
            for column in 0..NUM_L {
                let values = Int32Array::from_iter_values(
                    (0..rows * 2).map(|k| ((fragment * 100 + column * 10 + k) % 1_000) as i32),
                );
                let offsets = OffsetBuffer::new(
                    (0..=rows)
                        .map(|row| (row * 2) as i32)
                        .collect::<Vec<_>>()
                        .into(),
                );
                let list = ListArray::new(list_item.clone(), offsets, Arc::new(values), None);
                arrays.push(Arc::new(list));
            }
            for column in 0..NUM_ST {
                let x =
                    Arc::new(Int32Array::from_iter_values((0..rows).map(|row| {
                        ((fragment * 100 + column * 10 + row) % 1_000) as i32
                    }))) as ArrayRef;
                let y = Arc::new(Float32Array::from_iter_values(
                    (0..rows).map(|row| ((fragment * 100 + column + row) % 1_000) as f32),
                )) as ArrayRef;
                let structure =
                    StructArray::try_new(struct_fields.clone(), vec![x, y], None).unwrap();
                arrays.push(Arc::new(structure));
            }
            for column in 0..NUM_EMB {
                let values = Float32Array::from_iter_values(
                    (0..rows * EMB_DIM as usize)
                        .map(|k| ((fragment * 100 + column + k) % 1_000) as f32),
                );
                let vector = FixedSizeListArray::try_new_from_values(values, EMB_DIM).unwrap();
                arrays.push(Arc::new(vector));
            }
            RecordBatch::try_new(schema.clone(), arrays).unwrap()
        })
        .collect::<Vec<_>>();
    (schema, batches)
}

async fn build(uri: &str, grouped: bool) -> Dataset {
    build_sized(uri, grouped, BASE_COLUMNS, LABELS, FRAGMENTS).await
}

async fn build_sized(
    uri: &str,
    grouped: bool,
    base_columns: usize,
    labels: usize,
    fragments: usize,
) -> Dataset {
    let fields = (0..base_columns)
        .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
        .collect::<Vec<_>>();
    let schema = Arc::new(ArrowSchema::new(fields));
    let mut batches = Vec::with_capacity(fragments);
    for fragment in 0..fragments {
        let columns = (0..base_columns)
            .map(|column| {
                Arc::new(Int32Array::from_iter_values(
                    (0..ROWS).map(|row| (fragment * 100 + column * 10 + row) as i32),
                )) as ArrayRef
            })
            .collect::<Vec<_>>();
        batches.push(Ok(RecordBatch::try_new(schema.clone(), columns).unwrap()));
    }
    let reader = RecordBatchIterator::new(batches, schema);
    // The initial layout is chosen at create time: the base columns form one
    // group per eight columns. Every later plain `add_columns` opens one new
    // anonymous root group for its column, never filling an existing group.
    let params = WriteParams {
        max_rows_per_file: ROWS,
        column_groups: if grouped {
            ColumnGroupMode::Fixed(8)
        } else {
            ColumnGroupMode::Disabled
        },
        skip_auto_cleanup: true,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, uri, Some(params)).await.unwrap();

    for label in 0..labels {
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![(
                    format!("label_{label:02}"),
                    "col_0".to_string(),
                )]),
                None,
                None,
            )
            .await
            .unwrap();
    }
    dataset
}

/// Create a grouped table whose base columns form one explicit (anonymous)
/// group, with `pack_size = 8` persisted for later regroup routing.
///
/// A create-time `Fixed(8)` splits 16 base columns into two groups already;
/// tests that need an over-wide initial group express it as an explicit spec.
async fn build_explicit_base_group(
    uri: &str,
    base_columns: usize,
    labels: usize,
    fragments: usize,
) -> Dataset {
    let fields = (0..base_columns)
        .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
        .collect::<Vec<_>>();
    let schema = Arc::new(ArrowSchema::new(fields));
    let mut batches = Vec::with_capacity(fragments);
    for fragment in 0..fragments {
        let columns = (0..base_columns)
            .map(|column| {
                Arc::new(Int32Array::from_iter_values(
                    (0..ROWS).map(|row| (fragment * 100 + column * 10 + row) as i32),
                )) as ArrayRef
            })
            .collect::<Vec<_>>();
        batches.push(Ok(RecordBatch::try_new(schema.clone(), columns).unwrap()));
    }
    let reader = RecordBatchIterator::new(batches, schema);
    let params = WriteParams {
        max_rows_per_file: ROWS,
        column_groups: ColumnGroupMode::Fixed(8),
        column_group_specs: vec![CreateColumnGroupSpec {
            name: None,
            version: None,
            columns: (0..base_columns).map(|idx| format!("col_{idx}")).collect(),
            base_id: None,
        }],
        skip_auto_cleanup: true,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, uri, Some(params)).await.unwrap();
    for label in 0..labels {
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![(
                    format!("label_{label:02}"),
                    "col_0".to_string(),
                )]),
                None,
                None,
            )
            .await
            .unwrap();
    }
    dataset
}

fn file_signature(dataset: &Dataset) -> Vec<(u64, Vec<Vec<i32>>)> {
    // Data file names are random per dataset, so compare the physical shape:
    // which top-level fields each fragment's files cover.
    let mut fragments = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| {
            let mut files = fragment
                .files
                .iter()
                .map(|file| file.fields.to_vec())
                .collect::<Vec<_>>();
            files.sort();
            (fragment.id, files)
        })
        .collect::<Vec<_>>();
    fragments.sort();
    fragments
}

async fn single_column_values(dataset: &Dataset, column: &str) -> Vec<i32> {
    let batches = dataset
        .scan()
        .project(&[column])
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    batches
        .into_iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect()
}

async fn write_grouped(uri: &str, columns: usize, fragments: usize) -> Dataset {
    let fields = (0..columns)
        .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
        .collect::<Vec<_>>();
    let schema = Arc::new(ArrowSchema::new(fields));
    let mut batches = Vec::with_capacity(fragments);
    for fragment in 0..fragments {
        let columns = (0..columns)
            .map(|column| {
                Arc::new(Int32Array::from_iter_values(
                    (0..ROWS).map(|row| (fragment * 100 + column * 10 + row) as i32),
                )) as ArrayRef
            })
            .collect::<Vec<_>>();
        batches.push(Ok(RecordBatch::try_new(schema.clone(), columns).unwrap()));
    }
    let reader = RecordBatchIterator::new(batches, schema);
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(8),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn create_writes_one_file_per_column_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = write_grouped(uri, 64, FRAGMENTS).await;
    let expected = dataset.scan().try_into_batch().await.unwrap();

    // One file per group, and the create commit is the only version: the
    // create-time regroup finds the fragments already aligned and writes
    // nothing.
    let group_count = dataset.manifest().column_manifests.len();
    assert_eq!(group_count, 8);
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() == group_count)
    );
    assert_eq!(dataset.versions().await.unwrap().len(), 1);

    // No file spans groups: each one belongs to exactly one group.
    let owners = top_level_owner_map(&dataset.schema().fields);
    for fragment in dataset.manifest().fragments.iter() {
        for file in &fragment.files {
            let tops = file_top_level_fields(file, &owners).expect("known fields");
            let matches = dataset
                .manifest()
                .column_groups
                .iter()
                .filter(|definition| {
                    tops.iter()
                        .all(|field| definition.field_ids.contains(field))
                })
                .count();
            assert_eq!(matches, 1, "file {:?} must belong to one group", file.path);
        }
    }

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.manifest().column_manifests.len(), group_count);
    let actual = reopened.scan().try_into_batch().await.unwrap();
    assert_same_batches(&actual, &expected);
}

/// A table created without rows still commits its explicit initial layout: the
/// create persists the definitions and empty (S2) group objects, and the first
/// write fills those groups instead of collapsing every column into one group.
/// A pack size configured on a plain table does not derive a layout: the first
/// write stays on the single-file path.
#[tokio::test]
async fn empty_table_groups_its_first_write() {
    // Created empty with an explicit width.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, _) = bench_batches(64, 1);
    let empty: Vec<Result<RecordBatch, arrow_schema::ArrowError>> = Vec::new();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(empty, schema.clone()),
        uri,
        Some(WriteParams {
            column_groups: ColumnGroupMode::Fixed(8),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // Eight groups of eight columns are defined at create, with no data yet.
    assert_eq!(dataset.manifest().column_groups.len(), 8);
    assert_eq!(dataset.manifest().column_manifests.len(), 8);
    assert_eq!(dataset.manifest().max_column_group_id, Some(7));
    assert!(dataset.manifest().fragments.is_empty());
    assert_eq!(dataset.versions().await.unwrap().len(), 1);
    for (index, definition) in dataset.manifest().column_groups.iter().enumerate() {
        assert_eq!(definition.group_id, index as u32);
        assert_eq!(definition.field_ids.len(), 8);
        let reference = dataset
            .manifest()
            .column_manifests
            .iter()
            .find(|reference| reference.group_id == definition.group_id)
            .expect("every definition has a reference");
        let (store, path) = crate::dataset::group_manifest_location(
            dataset.table_state.storage.as_ref(),
            &dataset.table_state.base,
            &dataset.manifest,
            reference,
        )
        .await
        .unwrap();
        let object = read_column_manifest_checked(
            store.as_ref(),
            &path,
            &reference.manifest_path,
            reference.manifest_size,
        )
        .await
        .unwrap();
        assert_eq!(object.field_ids, definition.field_ids);
        assert!(
            object.fragments.is_empty(),
            "empty group is persisted as S2"
        );
    }

    let (_, batches) = bench_batches(64, 1);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    dataset.append(reader, None).await.unwrap();

    // The append fills the existing definitions: no group is created or
    // rewritten, and the files land one per group.
    assert_eq!(dataset.manifest().column_groups.len(), 8);
    assert_eq!(dataset.manifest().column_manifests.len(), 8);
    assert_eq!(dataset.versions().await.unwrap().len(), 2);
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() == 8)
    );
    let fragment = dataset.manifest().fragments.first().unwrap();
    for file in &fragment.files {
        assert_eq!(file.fields.len(), 8, "each file covers one group");
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.manifest().column_manifests.len(), 8);
    assert_eq!(single_column_values(&reopened, "col_3").await.len(), ROWS);

    // A width configured on a plain (L0) table no longer derives groups: the
    // first write stays on the single-file path. An empty grouped table is
    // created with an explicit layout (as above), never from a config value.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, _) = bench_batches(64, 1);
    let empty: Vec<Result<RecordBatch, arrow_schema::ArrowError>> = Vec::new();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(empty, schema.clone()),
        uri,
        Some(WriteParams {
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .update_config([("lance.column_groups.pack_size", "8")])
        .await
        .unwrap();
    assert!(dataset.manifest().column_manifests.is_empty());

    let (_, batches) = bench_batches(64, 1);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    dataset.append(reader, None).await.unwrap();
    assert!(
        dataset.manifest().column_manifests.is_empty(),
        "a configured pack size must not derive groups for a plain table"
    );
    assert!(!dataset.manifest().has_column_groups());
    assert_eq!(dataset.manifest().fragments.len(), 1);
    assert_eq!(dataset.manifest().fragments[0].files.len(), 1);
}

/// A width that yields more files than the old 64-per-fragment fallback used to
/// allow must now be written directly: 544 columns at width 8 is 68 groups.
#[tokio::test]
async fn wide_fixed_width_writes_groups_directly() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(544, 4);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(8),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert_eq!(dataset.manifest().column_manifests.len(), 68);
    // Written once: no create-time regroup commit.
    assert_eq!(dataset.versions().await.unwrap().len(), 1);
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() == 68)
    );

    let (_, batches) = bench_batches(544, 1);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    dataset.append(reader, None).await.unwrap();
    assert_eq!(dataset.versions().await.unwrap().len(), 2);
    let last = dataset.manifest().fragments.last().unwrap();
    assert_eq!(last.files.len(), 68, "appends keep the persisted groups");
}

/// A derived layout above the writer budget fails loudly instead of silently
/// falling back to one all-column file.
#[tokio::test]
async fn fixed_width_beyond_the_writer_limit_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(544, 1);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let error = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(1),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .expect_err("544 groups per fragment must be rejected");
    assert!(error.to_string().contains("exceeds the limit"), "{error}");
}

/// An explicit regroup must not create a layout the writer would refuse to
/// maintain later, and a rejected plan publishes nothing.
#[tokio::test]
async fn regroup_rejects_more_groups_than_the_writer_limit() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(544, 1);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(32),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // Split every source group into one-column result groups: 544 groups,
    // above the 256-file-per-fragment writer limit.
    let mut request = RegroupColumnGroupsRequest::new();
    for group in dataset.list_column_groups().unwrap() {
        request.source_groups.push(group.group_id);
        for (position, field_id) in group.field_ids.iter().enumerate() {
            let name = dataset
                .schema()
                .field_by_id(*field_id)
                .unwrap()
                .name
                .clone();
            if position == 0 {
                request
                    .groups
                    .push(RegroupGroup::retain(group.group_id, [name]));
            } else {
                request.groups.push(RegroupGroup::new([name]));
            }
        }
    }
    assert_eq!(request.groups.len(), 544);
    let version_before = dataset.version_id();
    let definitions_before = dataset.manifest().column_groups.clone();
    let error = dataset
        .regroup_column_groups(request)
        .await
        .expect_err("544 groups per fragment must be rejected");
    assert!(error.to_string().contains("above the limit"), "{error}");
    assert!(error.to_string().contains("regroup"), "{error}");
    assert_eq!(
        dataset.version_id(),
        version_before,
        "a rejected regroup must not publish a version"
    );
    assert_eq!(dataset.manifest().column_groups, definitions_before);
}

/// A plain add that would take the layout over the writer limit is refused with
/// an actionable error and leaves the table untouched. At the limit, later
/// writes honor the persisted layout (one file per group per fragment).
#[tokio::test]
async fn persisted_layout_at_the_writer_limit_is_honored() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        true,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..ROWS as i32))],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(1),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // The create layout gives the base `id` column its own group; a plain
    // (L0) table would not derive one from a configured pack size.
    assert_eq!(dataset.manifest().column_groups.len(), 1);
    let version_before = dataset.version_id();

    // One base group plus 260 fixed-width groups exceeds the 256-group limit.
    let expressions: Vec<(String, String)> = (0..260)
        .map(|index| (format!("c{index}"), "id".to_string()))
        .collect();
    let error = dataset
        .add_columns_with_group_mode(
            NewColumnTransform::SqlExpressions(expressions),
            None,
            None,
            ColumnGroupMode::Fixed(1),
        )
        .await
        .expect_err("a batch that exceeds the group limit must be rejected");
    assert!(error.to_string().contains("limit"), "{error}");
    assert!(error.to_string().contains("regroup"), "{error}");
    assert_eq!(
        dataset.version_id(),
        version_before,
        "no version may publish"
    );
    assert_eq!(dataset.manifest().column_manifests.len(), 1);
    assert!(dataset.schema().field("c0").is_none());

    // One base group plus 255 fixed-width groups fits exactly at the limit.
    let expressions: Vec<(String, String)> = (0..255)
        .map(|index| (format!("c{index}"), "id".to_string()))
        .collect();
    dataset
        .add_columns_with_group_mode(
            NewColumnTransform::SqlExpressions(expressions),
            None,
            None,
            ColumnGroupMode::Fixed(1),
        )
        .await
        .unwrap();
    let groups = dataset.manifest().column_manifests.len();
    assert_eq!(groups, 256, "base group plus 255 new groups");
    assert_eq!(dataset.manifest().column_groups.len(), 256);
    assert_eq!(dataset.manifest().max_column_group_id, Some(255));

    // Writes follow the persisted layout even above the limit.
    let arrow_schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let arrays = (0..arrow_schema.fields().len())
        .map(|_| Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef)
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(arrow_schema.clone(), arrays).unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch)], arrow_schema),
            None,
        )
        .await
        .unwrap();
    let last_files = dataset.manifest().fragments.last().unwrap().files.len();
    assert_eq!(last_files, groups, "one file per persisted group");

    // The columns added in one batch are readable after reopening.
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        single_column_values(&reopened, "c100").await.len(),
        2 * ROWS
    );
}

fn group_refs(dataset: &Dataset) -> Vec<(u32, Vec<i32>, String)> {
    let manifest = dataset.manifest();
    manifest
        .column_manifests
        .iter()
        .map(|reference| {
            (
                reference.group_id,
                manifest.group_field_ids(reference.group_id).unwrap(),
                reference.manifest_path.clone(),
            )
        })
        .collect()
}

/// The authoritative definition and pointer reference of the group owning
/// `field_name`.
fn group_for_field<'a>(
    dataset: &'a Dataset,
    field_name: &str,
) -> (ColumnGroupDefinition, &'a ColumnManifestRef) {
    let field_id = dataset
        .schema()
        .field(field_name)
        .unwrap_or_else(|| panic!("missing field {field_name}"))
        .id;
    let manifest = dataset.manifest();
    let definition = manifest
        .column_groups
        .iter()
        .find(|definition| definition.field_ids.contains(&field_id))
        .unwrap_or_else(|| panic!("no column group owns field {field_name}"))
        .clone();
    let reference = manifest
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == definition.group_id)
        .expect("every definition has a reference");
    (definition, reference)
}

/// Snapshot of every group's authoritative definition plus its pointer path.
fn group_versions(dataset: &Dataset) -> HashMap<u32, (Vec<i32>, String)> {
    let manifest = dataset.manifest();
    manifest
        .column_groups
        .iter()
        .map(|definition| {
            let reference = manifest
                .column_manifests
                .iter()
                .find(|reference| reference.group_id == definition.group_id)
                .expect("every definition has a reference");
            (
                definition.group_id,
                (
                    definition.field_ids.clone(),
                    reference.manifest_path.clone(),
                ),
            )
        })
        .collect()
}

/// Read a group object from the storage layout at the group's definition base.
async fn read_group_object(dataset: &Dataset, group_id: u32) -> ColumnManifest {
    let reference = dataset
        .manifest()
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == group_id)
        .expect("every definition has a reference");
    let (store, path) = crate::dataset::group_manifest_location(
        dataset.table_state.storage.as_ref(),
        &dataset.table_state.base,
        &dataset.manifest,
        reference,
    )
    .await
    .unwrap();
    read_column_manifest_checked(
        store.as_ref(),
        &path,
        &reference.manifest_path,
        reference.manifest_size,
    )
    .await
    .unwrap()
}

fn new_group_spec(columns: &[&str], mode: ColumnGroupWriteMode) -> ColumnGroupSpec {
    ColumnGroupSpec {
        key: ColumnGroupKey {
            name: "traffic_light".to_string(),
            version: "2026-12".to_string(),
        },
        mode,
        columns: columns.iter().map(|column| column.to_string()).collect(),
        base_id: None,
    }
}

/// A business group is written as one file per fragment, and creating a new
/// group leaves every existing group untouched.
#[tokio::test]
async fn add_columns_places_a_batch_in_a_named_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(1000, 4);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let before = group_refs(&dataset);
    let definitions_before = dataset.manifest().column_groups.clone();
    let high_water_before = dataset.manifest().max_column_group_id;
    let files_before = dataset.manifest().fragments.first().unwrap().files.len();

    let labels = ["tl_red", "tl_yellow", "tl_green"];
    let expressions = labels
        .iter()
        .map(|label| (label.to_string(), "col_0".to_string()))
        .collect();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(expressions),
            None,
            None,
            new_group_spec(&labels, ColumnGroupWriteMode::NewGeneration),
        )
        .await
        .unwrap();

    let after = group_refs(&dataset);
    assert_eq!(after.len(), before.len() + 1);
    let after_map: std::collections::HashMap<u32, (Vec<i32>, String)> = after
        .iter()
        .map(|(id, fields, path)| (*id, (fields.clone(), path.clone())))
        .collect();
    for (id, fields, path) in &before {
        let (new_fields, new_path) = after_map.get(id).unwrap();
        assert_eq!(fields, new_fields, "existing group {id} changed fields");
        assert_eq!(path, new_path, "existing group {id} changed object");
    }

    // The definitions are the authority: the existing groups keep their ids,
    // keys, bases and members, and the new group is allocated from the
    // high-water mark with an explicit key and root base. Field metadata is
    // compatibility only and is not what defines the group.
    let definitions = dataset.manifest().column_groups.clone();
    assert_eq!(definitions.len(), definitions_before.len() + 1);
    for old in &definitions_before {
        let new = definitions
            .iter()
            .find(|definition| definition.group_id == old.group_id)
            .unwrap_or_else(|| panic!("existing definition {old:?} disappeared"));
        assert_eq!(old, new, "existing definition {old:?} changed");
    }
    let new_field_ids: Vec<i32> = labels
        .iter()
        .map(|label| dataset.schema().field(label).unwrap().id)
        .collect();
    let new_definition = definitions
        .iter()
        .find(|definition| !definitions_before.contains(definition))
        .expect("new definition");
    assert_eq!(new_definition.name, "traffic_light");
    assert_eq!(new_definition.version, "2026-12");
    assert_eq!(new_definition.base_id, None);
    assert_eq!(new_definition.field_ids, new_field_ids);
    assert_eq!(
        new_definition.group_id,
        high_water_before.unwrap_or(0) + 1,
        "the new group id comes from the high-water mark"
    );
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(new_definition.group_id)
    );
    let object = read_group_object(&dataset, new_definition.group_id).await;
    assert_eq!(
        object.field_ids, new_definition.field_ids,
        "the group object membership must match its definition"
    );
    let new_group = after
        .iter()
        .find(|(id, _, _)| *id == new_definition.group_id)
        .expect("the new group has a reference");
    assert_eq!(new_group.1, new_field_ids);
    assert!(
        !new_group.2.is_empty(),
        "the new group has a persisted object path"
    );
    let fragment = dataset.manifest().fragments.first().unwrap();
    assert_eq!(fragment.files.len(), files_before + 1);
    assert!(
        fragment
            .files
            .iter()
            .any(|file| file.fields.len() == labels.len() && file.base_id.is_none()),
        "one file should hold the three new labels"
    );

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.manifest().column_manifests.len(), after.len());
}

/// Appending to an existing business group changes only that group; the other
/// groups keep their objects and files.
#[tokio::test]
async fn append_to_a_named_group_touches_only_that_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(1000, 4);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let first = ["tl_red", "tl_yellow", "tl_green"];
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(
                first
                    .iter()
                    .map(|label| (label.to_string(), "col_0".to_string()))
                    .collect(),
            ),
            None,
            None,
            new_group_spec(&first, ColumnGroupWriteMode::NewGeneration),
        )
        .await
        .unwrap();
    let after_first = group_refs(&dataset);
    let definitions_after_first = dataset.manifest().column_groups.clone();
    let high_water_after_first = dataset.manifest().max_column_group_id;
    let files_after_first = dataset.manifest().fragments.first().unwrap().files.len();

    // The persisted definitions address the group, so append works after a
    // reopen without reading field metadata.
    let mut dataset = Dataset::open(uri).await.unwrap();
    let second = ["tl_red_p", "tl_yellow_p"];
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(
                second
                    .iter()
                    .map(|label| (label.to_string(), "col_0".to_string()))
                    .collect(),
            ),
            None,
            None,
            new_group_spec(&second, ColumnGroupWriteMode::Append),
        )
        .await
        .unwrap();

    let after_second = group_refs(&dataset);
    assert_eq!(after_second.len(), after_first.len());
    let first_map: std::collections::HashMap<u32, (Vec<i32>, String)> = after_first
        .iter()
        .map(|(id, fields, path)| (*id, (fields.clone(), path.clone())))
        .collect();
    let mut changed = 0usize;
    for (id, fields, path) in &after_second {
        let (old_fields, old_path) = first_map.get(id).unwrap();
        if old_fields != fields || old_path != path {
            changed += 1;
            assert_eq!(fields.len(), first.len() + second.len());
        } else {
            assert_eq!(fields, old_fields);
        }
    }
    assert_eq!(changed, 1, "only the target group should change");
    // The appended-to group keeps its id, key, base and object identity; only
    // its members grow. The other definitions and the high-water mark stay.
    let target_before = definitions_after_first
        .iter()
        .find(|definition| definition.name == "traffic_light")
        .expect("named group");
    let target_after = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.group_id == target_before.group_id)
        .expect("target group still exists");
    assert_eq!(target_after.name, "traffic_light");
    assert_eq!(target_after.version, "2026-12");
    assert_eq!(target_after.base_id, None);
    let appended_ids: Vec<i32> = second
        .iter()
        .map(|column| dataset.schema().field(column).unwrap().id)
        .collect();
    let mut expected_members = target_before.field_ids.clone();
    expected_members.extend(appended_ids.clone());
    assert_eq!(target_after.field_ids, expected_members);
    for old in &definitions_after_first {
        if old.group_id == target_before.group_id {
            continue;
        }
        let new = dataset
            .manifest()
            .column_groups
            .iter()
            .find(|definition| definition.group_id == old.group_id)
            .expect("unchanged group still exists");
        assert_eq!(old, new, "unrelated group {old:?} changed");
    }
    assert_eq!(
        dataset.manifest().max_column_group_id,
        high_water_after_first,
        "append must not advance the high-water mark"
    );
    let object = read_group_object(&dataset, target_before.group_id).await;
    assert_eq!(
        object.field_ids, expected_members,
        "the group object must reflect the appended members"
    );
    assert_eq!(
        dataset.manifest().fragments.first().unwrap().files.len(),
        files_after_first + 1
    );
}

/// `Ensure` creates the group when missing and appends once it exists; an
/// empty `columns` list means every new column of the call.
#[tokio::test]
async fn ensure_and_empty_columns_place_the_batch() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let groups_before = dataset.manifest().column_manifests.len();
    let high_water_before = dataset.manifest().max_column_group_id;

    let mut spec = new_group_spec(&["tl_red"], ColumnGroupWriteMode::Ensure);
    spec.columns.clear();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            spec,
        )
        .await
        .unwrap();
    assert_eq!(dataset.manifest().column_manifests.len(), groups_before + 1);
    let created = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == "traffic_light")
        .expect("Ensure must create a missing group")
        .clone();
    assert_eq!(created.group_id, high_water_before.unwrap_or(0) + 1);
    assert_eq!(created.version, "2026-12");
    assert_eq!(created.base_id, None, "Ensure defaults a new group to root");
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(created.group_id)
    );
    let high_water_after_create = dataset.manifest().max_column_group_id;

    let mut spec = new_group_spec(&["tl_yellow"], ColumnGroupWriteMode::Ensure);
    spec.columns.clear();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_yellow".into(), "col_0".into())]),
            None,
            None,
            spec,
        )
        .await
        .unwrap();
    assert_eq!(dataset.manifest().column_manifests.len(), groups_before + 1);
    let group = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == "traffic_light")
        .expect("both columns should share one group");
    assert_eq!(
        group.group_id, created.group_id,
        "Ensure must not re-mint the id"
    );
    assert_eq!(
        dataset.manifest().max_column_group_id,
        high_water_after_create,
        "appending through Ensure must not advance the high-water mark"
    );
    let expected_members: Vec<i32> = ["tl_red", "tl_yellow"]
        .iter()
        .map(|column| dataset.schema().field(column).unwrap().id)
        .collect();
    assert_eq!(group.field_ids, expected_members);
    let object = read_group_object(&dataset, group.group_id).await;
    assert_eq!(object.field_ids, expected_members);
}

/// A legacy `add_columns` call (no spec) must not land in a business group
/// that happens to have room.
#[tokio::test]
async fn plain_add_columns_does_not_fill_a_named_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            new_group_spec(&["tl_red"], ColumnGroupWriteMode::NewGeneration),
        )
        .await
        .unwrap();
    let before = group_refs(&dataset);
    let high_water_before = dataset.manifest().max_column_group_id;
    let named = before
        .iter()
        .find(|(_, fields, _)| {
            fields
                .iter()
                .any(|id| dataset.schema().field_by_id(*id).unwrap().name == "tl_red")
        })
        .map(|(id, fields, path)| (*id, fields.clone(), path.clone()))
        .unwrap();

    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("unrelated".into(), "col_0".into())]),
            None,
            None,
        )
        .await
        .unwrap();

    let after = group_refs(&dataset);
    assert_eq!(after.len(), before.len() + 1);
    let after_named = after
        .iter()
        .find(|(id, _, _)| *id == named.0)
        .expect("named group must still exist");
    assert_eq!(after_named.1, named.1, "named group fields changed");
    assert_eq!(after_named.2, named.2, "named group object changed");
    // Plain add never fills an existing group, even a named one with room: it
    // mints one anonymous dataset-root group covering exactly the new column.
    let unrelated_id = dataset.schema().field("unrelated").unwrap().id;
    let new_definition = dataset
        .manifest()
        .column_groups
        .iter()
        .filter(|definition| definition.group_id != named.0)
        .find(|definition| definition.field_ids.contains(&unrelated_id))
        .expect("plain add must create a new group for the column");
    assert_eq!(new_definition.name, "");
    assert_eq!(new_definition.version, "");
    assert_eq!(new_definition.base_id, None);
    assert_eq!(new_definition.field_ids, vec![unrelated_id]);
    assert_eq!(
        new_definition.group_id,
        high_water_before.unwrap_or(0) + 1,
        "the anonymous group id comes from the high-water mark"
    );
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(new_definition.group_id)
    );
}

/// Two business groups can live on two different registered bases (two
/// object stores). The group objects stay at the dataset root; only their data
/// files move.
#[tokio::test]
async fn named_groups_can_use_different_bases() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    // Default is two local file bases (an OSS stand-in). Set
    // LANCE_OSS_BASE_1/2 to run against real object stores, e.g.
    // oss://bucket/prefix-a and oss://bucket/prefix-b.
    let base1_env = std::env::var("LANCE_OSS_BASE_1").ok();
    let base2_env = std::env::var("LANCE_OSS_BASE_2").ok();
    let local_base1 = base1_env.is_none().then(|| tempfile::tempdir().unwrap());
    let local_base2 = base2_env.is_none().then(|| tempfile::tempdir().unwrap());
    let base1_path = base1_env
        .unwrap_or_else(|| format!("file://{}", local_base1.as_ref().unwrap().path().display()));
    let base2_path = base2_env
        .unwrap_or_else(|| format!("file://{}", local_base2.as_ref().unwrap().path().display()));
    let bases_are_local = local_base1.is_some() && local_base2.is_some();

    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("labels-a".into()), false),
                BasePath::new(2, base2_path, Some("labels-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            base_store_params: oss_base_store_params(),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let add = |name: &str, version: &str, column: &str, base_id: u32| {
        let spec = ColumnGroupSpec {
            key: ColumnGroupKey {
                name: name.to_string(),
                version: version.to_string(),
            },
            mode: ColumnGroupWriteMode::NewGeneration,
            columns: vec![column.to_string()],
            base_id: Some(base_id),
        };
        let transform =
            NewColumnTransform::SqlExpressions(vec![(column.to_string(), "col_0".to_string())]);
        (transform, spec)
    };

    let (transform, spec) = add("traffic_light", "2026-12", "tl_red", 1);
    dataset
        .add_columns_with_groups(transform, None, None, spec)
        .await
        .unwrap();
    let (transform, spec) = add("weather", "2026-12", "rain", 2);
    dataset
        .add_columns_with_groups(transform, None, None, spec)
        .await
        .unwrap();

    let mut seen = Vec::new();
    for definition in &dataset.manifest().column_groups {
        let is_ours = definition.field_ids.iter().any(|id| {
            let field = dataset.schema().field_by_id(*id).unwrap();
            field.name == "tl_red" || field.name == "rain"
        });
        if !is_ours {
            continue;
        }
        let reference = dataset
            .manifest()
            .column_manifests
            .iter()
            .find(|reference| reference.group_id == definition.group_id)
            .expect("every definition has a reference");
        let (group_store, path) = crate::dataset::group_manifest_location(
            dataset.table_state.storage.as_ref(),
            &dataset.table_state.base,
            &dataset.manifest,
            reference,
        )
        .await
        .unwrap();
        let group = read_column_manifest_checked(
            group_store.as_ref(),
            &path,
            &reference.manifest_path,
            reference.manifest_size,
        )
        .await
        .unwrap();
        let bases: Vec<Option<u32>> = group
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter().map(|file| file.base_id))
            .collect();
        assert!(!bases.is_empty());
        assert!(
            bases.iter().all(|base| base.is_some()),
            "group files should be on a non-primary base: {bases:?}"
        );
        seen.push(bases[0].unwrap());
    }
    seen.sort_unstable();
    assert_eq!(seen, vec![1, 2], "two groups should use two bases");
    if bases_are_local {
        for (base, label) in [
            (local_base1.as_ref().unwrap().path(), "base 1"),
            (local_base2.as_ref().unwrap().path(), "base 2"),
        ] {
            let files = std::fs::read_dir(base)
                .unwrap()
                .filter_map(Result::ok)
                .filter(|entry| entry.path().is_file())
                .count();
            assert!(files > 0, "{label} should physically hold group data files");
        }
    }

    let reopened = open_oss_authorized(uri).await.unwrap();
    let listed = reopened.list_column_groups().unwrap();
    for (name, base_id) in [("traffic_light", 1), ("weather", 2)] {
        let group = listed
            .iter()
            .find(|group| group.name.as_deref() == Some(name))
            .unwrap();
        assert_eq!(group.base_id, Some(base_id));
    }
    let mut scan = reopened.scan();
    scan.project(&["tl_red", "rain"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_columns(), 2);
    assert_eq!(batch.num_rows(), 2 * ROWS);
}

#[tokio::test]
async fn list_and_drop_a_named_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![
                ("tl_red".into(), "col_0".into()),
                ("tl_yellow".into(), "col_0".into()),
            ]),
            None,
            None,
            new_group_spec(
                &["tl_red", "tl_yellow"],
                ColumnGroupWriteMode::NewGeneration,
            ),
        )
        .await
        .unwrap();

    let listed = dataset.list_column_groups().unwrap();
    let named = listed
        .iter()
        .find(|group| group.name.as_deref() == Some("traffic_light"))
        .expect("named group should be listed");
    assert_eq!(named.version.as_deref(), Some("2026-12"));
    assert_eq!(named.field_names, vec!["tl_red", "tl_yellow"]);

    let old_refs: Vec<(u32, String)> = dataset
        .manifest()
        .column_manifests
        .iter()
        .filter(|reference| reference.group_id != named.group_id)
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect();
    dataset
        .drop_column_group("traffic_light", "2026-12")
        .await
        .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    assert!(reopened.schema().field("tl_red").is_none());
    assert!(reopened.schema().field("tl_yellow").is_none());
    assert!(
        reopened
            .list_column_groups()
            .unwrap()
            .iter()
            .all(|group| group.name.as_deref() != Some("traffic_light"))
    );
    let after: std::collections::HashMap<u32, String> = reopened
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect();
    for (group_id, path) in old_refs {
        assert_eq!(after.get(&group_id), Some(&path), "group {group_id} moved");
    }
    assert_eq!(
        single_column_values(&reopened, "col_0").await.len(),
        2 * ROWS
    );
}

#[tokio::test]
async fn name_an_anonymous_group_and_append() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let group_id = dataset.list_column_groups().unwrap()[0].group_id;
    dataset
        .name_column_group(group_id, "legacy_labels", "v1")
        .await
        .unwrap();
    let listed = dataset.list_column_groups().unwrap();
    let named = listed
        .iter()
        .find(|group| group.group_id == group_id)
        .unwrap();
    assert_eq!(named.name.as_deref(), Some("legacy_labels"));
    assert_eq!(named.version.as_deref(), Some("v1"));

    let before = listed.len();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("legacy_extra".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "legacy_labels".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::Append,
                columns: vec!["legacy_extra".to_string()],
                base_id: None,
            },
        )
        .await
        .unwrap();
    let after = dataset.list_column_groups().unwrap();
    assert_eq!(after.len(), before);
    let named = after
        .iter()
        .find(|group| group.group_id == group_id)
        .unwrap();
    assert!(named.field_names.contains(&"legacy_extra".to_string()));
}

/// An existing group can be copied to another registered base and committed
/// without changing rows or field ids.
#[tokio::test]
async fn move_an_existing_group_to_another_base() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1_env = std::env::var("LANCE_OSS_BASE_1").ok();
    let base2_env = std::env::var("LANCE_OSS_BASE_2").ok();
    let local_base1 = base1_env.is_none().then(|| tempfile::tempdir().unwrap());
    let local_base2 = base2_env.is_none().then(|| tempfile::tempdir().unwrap());
    let base1_path = base1_env
        .unwrap_or_else(|| format!("file://{}", local_base1.as_ref().unwrap().path().display()));
    let base2_path = base2_env
        .unwrap_or_else(|| format!("file://{}", local_base2.as_ref().unwrap().path().display()));

    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("move-a".into()), false),
                BasePath::new(2, base2_path, Some("move-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            base_store_params: oss_base_store_params(),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let add = |name: &str, column: &str, base_id: u32| ColumnGroupSpec {
        key: ColumnGroupKey {
            name: name.to_string(),
            version: "v1".to_string(),
        },
        mode: ColumnGroupWriteMode::NewGeneration,
        columns: vec![column.to_string()],
        base_id: Some(base_id),
    };
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            add("traffic_light", "tl_red", 1),
        )
        .await
        .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("rain".into(), "col_0".into())]),
            None,
            None,
            add("weather", "rain", 2),
        )
        .await
        .unwrap();

    let other_path = dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.name.as_deref() == Some("weather"))
        .unwrap()
        .manifest_path;

    dataset
        .move_column_group("traffic_light", "v1", 2)
        .await
        .unwrap();

    let reopened = open_oss_authorized(uri).await.unwrap();
    let groups = reopened.list_column_groups().unwrap();
    let moved = groups
        .iter()
        .find(|group| group.name.as_deref() == Some("traffic_light"))
        .unwrap();
    let other = groups
        .iter()
        .find(|group| group.name.as_deref() == Some("weather"))
        .unwrap();
    assert_eq!(other.manifest_path, other_path, "unrelated group moved");

    let moved_ref = reopened
        .manifest()
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == moved.group_id)
        .unwrap();
    let (group_store, path) = crate::dataset::group_manifest_location(
        reopened.table_state.storage.as_ref(),
        &reopened.table_state.base,
        &reopened.manifest,
        moved_ref,
    )
    .await
    .unwrap();
    let group = read_column_manifest_checked(
        group_store.as_ref(),
        &path,
        &moved_ref.manifest_path,
        moved_ref.manifest_size,
    )
    .await
    .unwrap();
    let bases: Vec<Option<u32>> = group
        .fragments
        .iter()
        .flat_map(|fragment| fragment.files.iter().map(|file| file.base_id))
        .collect();
    assert!(!bases.is_empty());
    assert!(
        bases.iter().all(|base| *base == Some(2)),
        "moved group should be on base 2: {bases:?}"
    );

    let mut scan = reopened.scan();
    scan.project(&["tl_red", "rain"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_columns(), 2);
    assert_eq!(batch.num_rows(), 2 * ROWS);
}

/// An index built on a group must stay valid when that group's data files
/// move to another base: index files stay at the root, row addresses do not
/// change, and the reader resolves the moved data files through base_id.
#[tokio::test]
async fn index_survives_group_move_across_bases() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1_env = std::env::var("LANCE_OSS_BASE_1").ok();
    let base2_env = std::env::var("LANCE_OSS_BASE_2").ok();
    let local_base1 = base1_env.is_none().then(|| tempfile::tempdir().unwrap());
    let local_base2 = base2_env.is_none().then(|| tempfile::tempdir().unwrap());
    let base1_path = base1_env
        .unwrap_or_else(|| format!("file://{}", local_base1.as_ref().unwrap().path().display()));
    let base2_path = base2_env
        .unwrap_or_else(|| format!("file://{}", local_base2.as_ref().unwrap().path().display()));
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("idx-a".into()), false),
                BasePath::new(2, base2_path, Some("idx-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            base_store_params: oss_base_store_params(),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(1),
            },
        )
        .await
        .unwrap();

    dataset
        .create_index(
            &["tl_red"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let indices_before = dataset.describe_indices(None).await.unwrap().len();
    assert!(indices_before > 0);
    let rows_before = filtered_rows(&dataset, "tl_red = 0").await;
    assert!(rows_before > 0);

    dataset
        .move_column_group("traffic_light", "v1", 2)
        .await
        .unwrap();

    let reopened = open_oss_authorized(uri).await.unwrap();
    assert_eq!(
        reopened.describe_indices(None).await.unwrap().len(),
        indices_before,
        "moving data files must not drop the index"
    );
    assert_eq!(
        filtered_rows(&reopened, "tl_red = 0").await,
        rows_before,
        "the same indexed filter should return the same rows"
    );

    let mut scan = reopened.scan();
    scan.project(&["tl_red"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 2 * ROWS);
}

fn count_files_recursive(dir: &std::path::Path) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .map(|entry| {
            if entry.path().is_dir() {
                count_files_recursive(&entry.path())
            } else {
                1
            }
        })
        .sum()
}

async fn base_index_dir_entries(dataset: &Dataset, base_id: u32) -> Vec<String> {
    let store = dataset.storage(Some(base_id)).await.unwrap();
    let root = dataset.index_dir_for_base(Some(base_id)).unwrap();
    store.read_dir(root).await.unwrap()
}

async fn filtered_rows(dataset: &Dataset, filter: &str) -> usize {
    let batches = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    batches.iter().map(|batch| batch.num_rows()).sum()
}

/// P3a: index files can be written to a separate base while the index
/// metadata stays in the root manifest.
#[tokio::test]
async fn index_files_can_live_on_a_base() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1_env = std::env::var("LANCE_OSS_BASE_1").ok();
    let base2_env = std::env::var("LANCE_OSS_BASE_2").ok();
    let local_base1 = base1_env.is_none().then(|| tempfile::tempdir().unwrap());
    let local_base2 = base2_env.is_none().then(|| tempfile::tempdir().unwrap());
    let base1_path = base1_env
        .unwrap_or_else(|| format!("file://{}", local_base1.as_ref().unwrap().path().display()));
    let base2_path = base2_env
        .unwrap_or_else(|| format!("file://{}", local_base2.as_ref().unwrap().path().display()));
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("idx-a".into()), false),
                BasePath::new(2, base2_path, Some("idx-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            base_store_params: oss_base_store_params(),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(1),
            },
        )
        .await
        .unwrap();

    let metadata = dataset
        .create_index_on_base(
            &["col_0"],
            IndexType::BTree,
            Some("col_0_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    assert_eq!(metadata.base_id, Some(2));
    let root_index_dir = std::path::Path::new(uri)
        .join("_indices")
        .join(metadata.uuid.to_string());
    assert!(
        !root_index_dir.exists(),
        "direct build must not stage index files under the dataset root"
    );

    if let Some(local_base2) = &local_base2 {
        let index_dir = local_base2.path().join(metadata.uuid.to_string());
        let files = std::fs::read_dir(&index_dir)
            .unwrap()
            .filter_map(Result::ok)
            .count();
        assert!(files > 0, "index files should be on base 2");
    }

    let bitmap = dataset
        .create_index_on_base(
            &["col_0"],
            IndexType::Bitmap,
            Some("col_0_bitmap".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    assert_eq!(bitmap.base_id, Some(2));
    let bitmap_root = std::path::Path::new(uri)
        .join("_indices")
        .join(bitmap.uuid.to_string());
    assert!(
        !bitmap_root.exists(),
        "non-BTree direct build must not stage under the dataset root"
    );

    let reopened = open_oss_authorized(uri).await.unwrap();
    let loaded = reopened.load_indices_by_name("col_0_idx").await.unwrap();
    assert!(loaded.iter().all(|index| index.base_id == Some(2)));
    assert!(filtered_rows(&reopened, "col_0 = 0").await > 0);
}

/// P3b/Q4: an index whose files live on the group's base is stored in the group
/// manifest, not in the root index section, and follows the group when it moves.
#[tokio::test]
async fn group_manifest_owns_colocated_index() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1_env = std::env::var("LANCE_OSS_BASE_1").ok();
    let base2_env = std::env::var("LANCE_OSS_BASE_2").ok();
    let local_base1 = base1_env.is_none().then(|| tempfile::tempdir().unwrap());
    let local_base2 = base2_env.is_none().then(|| tempfile::tempdir().unwrap());
    let base1_path = base1_env
        .unwrap_or_else(|| format!("file://{}", local_base1.as_ref().unwrap().path().display()));
    let base2_path = base2_env
        .unwrap_or_else(|| format!("file://{}", local_base2.as_ref().unwrap().path().display()));
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("idx-a".into()), false),
                BasePath::new(2, base2_path, Some("idx-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            base_store_params: oss_base_store_params(),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(2),
            },
        )
        .await
        .unwrap();
    dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();

    let reopened = open_oss_authorized(uri).await.unwrap();
    let (definition, reference) = group_for_field(&reopened, "tl_red");
    assert_eq!(definition.base_id, Some(2));
    assert_eq!(
        reference.has_indices,
        Some(true),
        "the indexed group reference must advertise its index metadata"
    );
    assert!(
        reopened
            .manifest()
            .column_manifests
            .iter()
            .filter(|other| other.group_id != reference.group_id)
            .all(|other| other.has_indices == Some(false)),
        "unindexed group references must be marked so commits can skip them"
    );
    let (store, path) = crate::dataset::group_manifest_location(
        reopened.table_state.storage.as_ref(),
        &reopened.table_state.base,
        &reopened.manifest,
        reference,
    )
    .await
    .unwrap();
    let group = read_column_manifest_checked(
        store.as_ref(),
        &path,
        &reference.manifest_path,
        reference.manifest_size,
    )
    .await
    .unwrap();
    assert_eq!(group.indices.len(), 1);
    assert_eq!(group.indices[0].base_id, Some(2));
    assert_eq!(group.indices[0].name, "tl_red_idx");

    assert_ne!(
        reopened.manifest().reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        0,
        "group-owned index metadata is gated by the B layout flag"
    );
    assert_ne!(
        reopened.manifest().writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        0,
        "the layout flag must be paired"
    );
    let loaded = reopened.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].base_id, Some(2));
    assert_eq!(reopened.describe_indices(None).await.unwrap().len(), 1);
    assert!(filtered_rows(&reopened, "tl_red = 0").await > 0);

    let mut compacted = open_oss_authorized(uri).await.unwrap();
    compact_files(
        &mut compacted,
        CompactionOptions {
            target_rows_per_fragment: 1,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let reopened = open_oss_authorized(uri).await.unwrap();
    assert_eq!(
        reopened
            .load_indices_by_name("tl_red_idx")
            .await
            .unwrap()
            .len(),
        1,
        "compaction must keep the group-owned index"
    );
    assert!(filtered_rows(&reopened, "tl_red = 0").await > 0);

    let version_before_move = reopened.version_id();
    let rows_before_move = filtered_rows(&reopened, "tl_red = 0").await;

    // A later move takes the group-owned index files and metadata with it.
    let mut moved = open_oss_authorized(uri).await.unwrap();
    moved
        .move_column_group("traffic_light", "v1", 1)
        .await
        .unwrap();
    let reopened = open_oss_authorized(uri).await.unwrap();
    let loaded = reopened.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(loaded.len(), 1, "group index metadata must survive a move");
    assert_eq!(
        loaded[0].base_id,
        Some(1),
        "a group-owned index must follow its group to the new base"
    );
    assert_eq!(
        filtered_rows(&reopened, "tl_red = 0").await,
        rows_before_move
    );
    let root_indices = read_manifest_indexes(
        reopened.table_state.storage.as_ref(),
        reopened.manifest_location(),
        reopened.manifest(),
    )
    .await
    .unwrap();
    assert!(
        root_indices.iter().all(|index| index.name != "tl_red_idx"),
        "a moved group index must not also remain in the root index section"
    );

    let (moved_definition, moved_reference) = group_for_field(&reopened, "tl_red");
    assert_eq!(moved_definition.base_id, Some(1));
    let (group_store, group_path) = crate::dataset::group_manifest_location(
        reopened.table_state.storage.as_ref(),
        &reopened.table_state.base,
        &reopened.manifest,
        moved_reference,
    )
    .await
    .unwrap();
    let moved_group = read_column_manifest_checked(
        group_store.as_ref(),
        &group_path,
        &moved_reference.manifest_path,
        moved_reference.manifest_size,
    )
    .await
    .unwrap();
    assert_eq!(moved_group.indices.len(), 1);
    assert_eq!(moved_group.indices[0].base_id, Some(1));
    assert!(
        moved_group
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .all(|file| file.base_id == Some(1)),
        "the moved group's data must stay on its new base"
    );

    let old = reopened
        .checkout_version(version_before_move)
        .await
        .unwrap();
    let old_loaded = old.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(old_loaded.len(), 1);
    assert_eq!(
        old_loaded[0].base_id,
        Some(2),
        "old versions must keep reading the index from the old base"
    );
    assert_eq!(
        filtered_rows(&old, "tl_red = 0").await,
        rows_before_move,
        "old versions must remain queryable through the old bucket"
    );

    assert_eq!(
        reopened.version_id(),
        version_before_move + 2,
        "a group move with a co-located index should commit data and index relocation"
    );
    let intermediate = reopened
        .checkout_version(version_before_move + 1)
        .await
        .unwrap();
    let intermediate_root_indices = read_manifest_indexes(
        intermediate.table_state.storage.as_ref(),
        intermediate.manifest_location(),
        intermediate.manifest(),
    )
    .await
    .unwrap();
    assert!(
        intermediate_root_indices
            .iter()
            .all(|index| index.name != "tl_red_idx"),
        "a group index must not be duplicated into the root index section"
    );
    let intermediate_loaded = intermediate
        .load_indices_by_name("tl_red_idx")
        .await
        .unwrap();
    assert_eq!(
        intermediate_loaded[0].base_id,
        Some(2),
        "the intermediate version keeps the index on the old base"
    );
    assert_eq!(
        filtered_rows(&intermediate, "tl_red = 0").await,
        rows_before_move
    );

    let version_after_move = reopened.version_id();
    let mut again = open_oss_authorized(uri).await.unwrap();
    again
        .move_column_group("traffic_light", "v1", 1)
        .await
        .unwrap();
    let reopened_again = open_oss_authorized(uri).await.unwrap();
    assert_eq!(
        reopened_again.version_id(),
        version_after_move,
        "repeating a completed group move must not create another version"
    );
    let loaded_again = reopened_again
        .load_indices_by_name("tl_red_idx")
        .await
        .unwrap();
    assert_eq!(loaded_again.len(), 1);
    assert_eq!(loaded_again[0].base_id, Some(1));

    let index_uuid = loaded_again[0].uuid.to_string();
    assert!(
        base_index_dir_entries(&reopened_again, 2)
            .await
            .contains(&index_uuid),
        "old base must still hold the index files for old versions"
    );
    assert!(
        base_index_dir_entries(&reopened_again, 1)
            .await
            .contains(&index_uuid),
        "new base must hold the moved index files"
    );

    let current_version = reopened_again.version_id();
    crate::dataset::cleanup::cleanup_old_versions(
        &reopened_again,
        crate::dataset::cleanup::CleanupPolicy {
            before_version: Some(current_version),
            delete_unverified: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let after_cleanup = open_oss_authorized(uri).await.unwrap();
    let cleaned_loaded = after_cleanup
        .load_indices_by_name("tl_red_idx")
        .await
        .unwrap();
    assert_eq!(cleaned_loaded.len(), 1);
    assert_eq!(cleaned_loaded[0].base_id, Some(1));
    assert_eq!(
        filtered_rows(&after_cleanup, "tl_red = 0").await,
        rows_before_move
    );
    assert!(
        !base_index_dir_entries(&after_cleanup, 2)
            .await
            .contains(&index_uuid),
        "cleanup should reclaim old-base index files once old versions are gone"
    );
    assert!(
        base_index_dir_entries(&after_cleanup, 1)
            .await
            .contains(&index_uuid),
        "cleanup must keep the new-base index files"
    );

    let mut dropped = open_oss_authorized(uri).await.unwrap();
    dropped.drop_index("tl_red_idx").await.unwrap();
    let reopened = open_oss_authorized(uri).await.unwrap();
    assert!(
        reopened
            .load_indices_by_name("tl_red_idx")
            .await
            .unwrap()
            .is_empty(),
        "dropping a group-owned index must remove its metadata"
    );
    // The B layout flag is sticky: dropping the last group-owned index clears
    // the per-ref hints but never downgrades the table to L0.
    assert_ne!(
        reopened.manifest().reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        0,
        "the layout flag must stay set when no group owns an index"
    );
    assert_ne!(
        reopened.manifest().writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        0,
        "the layout flag must stay paired when no group owns an index"
    );
    assert!(
        reopened
            .manifest()
            .column_manifests
            .iter()
            .all(|reference| reference.has_indices == Some(false)),
        "all group references must clear the index hint"
    );
}

#[tokio::test]
async fn move_group_moves_all_colocated_indices_in_one_index_commit() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let base2_path = format!("file://{}", base2.path().display());
    let (schema, batches) = bench_batches(8, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(4),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("multi-a".into()), false),
                BasePath::new(2, base2_path, Some("multi-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![
                ("tl_red".into(), "col_0".into()),
                ("tl_green".into(), "col_0".into()),
            ]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string(), "tl_green".to_string()],
                base_id: Some(2),
            },
        )
        .await
        .unwrap();
    dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    dataset
        .create_index_on_base(
            &["tl_green"],
            IndexType::Bitmap,
            Some("tl_green_bitmap".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();

    let version_before_move = dataset.version_id();
    dataset
        .move_column_group("traffic_light", "v1", 1)
        .await
        .unwrap();
    assert_eq!(
        dataset.version_id(),
        version_before_move + 2,
        "the data move and all group indices should commit as two versions"
    );

    let reopened = Dataset::open(uri).await.unwrap();
    for name in ["tl_red_idx", "tl_green_bitmap"] {
        let loaded = reopened.load_indices_by_name(name).await.unwrap();
        assert_eq!(loaded.len(), 1, "{name} should survive the group move");
        assert_eq!(loaded[0].base_id, Some(1), "{name} should follow the group");
    }
    let root_indices = read_manifest_indexes(
        reopened.table_state.storage.as_ref(),
        reopened.manifest_location(),
        reopened.manifest(),
    )
    .await
    .unwrap();
    assert!(
        root_indices.is_empty(),
        "both moved indices must live only in the group manifest"
    );
    assert!(filtered_rows(&reopened, "tl_red = 0").await > 0);
    assert!(filtered_rows(&reopened, "tl_green = 0").await > 0);
}

#[tokio::test]
async fn cleanup_removes_group_index_files() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1_env = std::env::var("LANCE_OSS_BASE_1").ok();
    let base2_env = std::env::var("LANCE_OSS_BASE_2").ok();
    let local_base1 = base1_env.is_none().then(|| tempfile::tempdir().unwrap());
    let local_base2 = base2_env.is_none().then(|| tempfile::tempdir().unwrap());
    let base1_path = base1_env
        .unwrap_or_else(|| format!("file://{}", local_base1.as_ref().unwrap().path().display()));
    let base2_path = base2_env
        .unwrap_or_else(|| format!("file://{}", local_base2.as_ref().unwrap().path().display()));
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("gc-a".into()), false),
                BasePath::new(2, base2_path, Some("gc-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            base_store_params: oss_base_store_params(),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(2),
            },
        )
        .await
        .unwrap();
    let index = dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    let index_uuid = index.uuid;
    let local_index_dir = local_base2
        .as_ref()
        .map(|base| base.path().join(index_uuid.to_string()));
    if let Some(index_dir) = &local_index_dir {
        assert!(index_dir.exists());
    }

    let manifest_count_before = std::fs::read_dir(
        local_base2
            .as_ref()
            .map(|base| base.path().join("_column_manifests"))
            .unwrap_or_default(),
    )
    .map(|entries| entries.filter_map(Result::ok).count())
    .unwrap_or(0);
    dataset.drop_index("tl_red_idx").await.unwrap();
    let reopened = open_oss_authorized(uri).await.unwrap();
    let current = reopened.version_id();
    crate::dataset::cleanup::cleanup_old_versions(
        &reopened,
        crate::dataset::cleanup::CleanupPolicy {
            before_version: Some(current),
            delete_unverified: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    if let Some(index_dir) = &local_index_dir {
        assert!(
            !index_dir.exists(),
            "cleanup should remove unreferenced group index files from the base"
        );
        let manifest_root = local_base2
            .as_ref()
            .unwrap()
            .path()
            .join("_column_manifests");
        assert!(manifest_count_before > 0);
        assert_eq!(
            count_files_recursive(&manifest_root),
            1,
            "cleanup should keep only the current group manifest on the base"
        );
    } else {
        let store = reopened.storage(Some(2)).await.unwrap();
        let root = reopened.index_dir_for_base(Some(2)).unwrap();
        let entries = store.read_dir(root).await.unwrap();
        assert!(
            !entries.contains(&index_uuid.to_string()),
            "cleanup should remove the index UUID directory from the OSS base"
        );
    }
}

/// P3d: a root/global index and a group-owned index coexist; the merged
/// listing exposes both and each filter still works.
#[tokio::test]
async fn group_and_global_indices_coexist() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1_env = std::env::var("LANCE_OSS_BASE_1").ok();
    let base2_env = std::env::var("LANCE_OSS_BASE_2").ok();
    let local_base1 = base1_env.is_none().then(|| tempfile::tempdir().unwrap());
    let local_base2 = base2_env.is_none().then(|| tempfile::tempdir().unwrap());
    let base1_path = base1_env
        .unwrap_or_else(|| format!("file://{}", local_base1.as_ref().unwrap().path().display()));
    let base2_path = base2_env
        .unwrap_or_else(|| format!("file://{}", local_base2.as_ref().unwrap().path().display()));
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("idx-a".into()), false),
                BasePath::new(2, base2_path, Some("idx-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            base_store_params: oss_base_store_params(),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(2),
            },
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset.move_index_to_base("tl_red_idx", 2).await.unwrap();
    dataset
        .create_index(
            &["col_0"],
            IndexType::BTree,
            Some("col_0_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let reopened = open_oss_authorized(uri).await.unwrap();
    let mut names: Vec<String> = reopened
        .load_indices()
        .await
        .unwrap()
        .iter()
        .map(|index| index.name.clone())
        .collect();
    names.sort();
    assert_eq!(names, vec!["col_0_idx", "tl_red_idx"]);
    assert_eq!(reopened.describe_indices(None).await.unwrap().len(), 2);
    assert!(filtered_rows(&reopened, "tl_red = 0").await > 0);
    assert!(filtered_rows(&reopened, "col_0 = 0").await > 0);

    let mut dropped = open_oss_authorized(uri).await.unwrap();
    dropped.drop_index("col_0_idx").await.unwrap();
    let reopened = open_oss_authorized(uri).await.unwrap();
    let names: Vec<String> = reopened
        .load_indices()
        .await
        .unwrap()
        .iter()
        .map(|index| index.name.clone())
        .collect();
    assert_eq!(names, vec!["tl_red_idx"]);
}

/// Ownership and placement are independent: a group-owned index may live on a
/// false base other than its group's data base (an explicit fast base), and a
/// root/global index may move between the dataset root and any registered
/// false base. Ownership, UUID and content digest survive relocation; true and
/// unregistered bases, a non-root group's return to the root, and an explicit
/// owner that does not cover the index's fields are all refused.
#[tokio::test]
async fn index_base_may_differ_from_group_base_on_false_bases() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let true_base = tempfile::tempdir().unwrap();
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(
                    1,
                    format!("file://{}", base1.path().display()),
                    Some("idx-a".into()),
                    false,
                ),
                BasePath::new(
                    2,
                    format!("file://{}", base2.path().display()),
                    Some("idx-b".into()),
                    false,
                ),
                BasePath::new(
                    3,
                    format!("file://{}", true_base.path().display()),
                    Some("other-root".into()),
                    true,
                ),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(1),
            },
        )
        .await
        .unwrap();
    let (traffic_group, _) = group_for_field(&dataset, "tl_red");
    assert_eq!(traffic_group.base_id, Some(1));
    // A root group (no data base) for the root-return case and as a wrong owner.
    let (root_group, _) = group_for_field(&dataset, "col_1");
    assert_eq!(root_group.base_id, None);
    assert_ne!(root_group.group_id, traffic_group.group_id);

    // 1) Explicit fast base: the group's data base is 1, the index lives on 2
    //    and stays owned by the group.
    let fast = dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    assert_eq!(fast.column_group_id, Some(traffic_group.group_id));
    assert_eq!(fast.base_id, Some(2));
    let fast_uuid = fast.uuid;
    let fast_digest = fast
        .content_digest
        .clone()
        .expect("a new B segment records a digest");
    assert!(
        base2.path().join(fast_uuid.to_string()).is_dir(),
        "the explicit fast base must hold the index files"
    );
    assert!(
        !base1.path().join(fast_uuid.to_string()).exists(),
        "the fast placement must not also materialize the files on the group's data base"
    );

    let reopened = open_oss_authorized(uri).await.unwrap();
    let (definition, _) = group_for_field(&reopened, "tl_red");
    assert_eq!(definition.base_id, Some(1));
    let group = read_group_object(&reopened, definition.group_id).await;
    let recorded = group
        .indices
        .iter()
        .find(|index| index.name == "tl_red_idx")
        .expect("the group object records the fast-base index");
    assert_eq!(recorded.column_group_id, Some(definition.group_id));
    assert_eq!(recorded.base_id, Some(2));
    assert_eq!(recorded.uuid, fast_uuid);
    assert_eq!(recorded.content_digest, Some(fast_digest.clone()));
    let root_indices = read_manifest_indexes(
        reopened.table_state.storage.as_ref(),
        reopened.manifest_location(),
        reopened.manifest(),
    )
    .await
    .unwrap();
    assert!(
        root_indices.iter().all(|index| index.name != "tl_red_idx"),
        "a group-owned index must not be duplicated into the root index section"
    );
    assert!(filtered_rows(&reopened, "tl_red = 0").await > 0);

    // 2) Relocation keeps the owner, UUID and content identity: move the
    //    group-owned index back to its co-located base and out again.
    let mut moved = open_oss_authorized(uri).await.unwrap();
    moved.move_index_to_base("tl_red_idx", 1).await.unwrap();
    let colocated = moved.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(colocated.len(), 1);
    assert_eq!(colocated[0].column_group_id, Some(definition.group_id));
    assert_eq!(colocated[0].base_id, Some(1));
    assert_eq!(colocated[0].uuid, fast_uuid);
    assert_eq!(colocated[0].content_digest, Some(fast_digest.clone()));
    moved.move_index_to_base("tl_red_idx", 2).await.unwrap();
    let fast_again = moved.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(fast_again[0].column_group_id, Some(definition.group_id));
    assert_eq!(fast_again[0].base_id, Some(2));
    assert_eq!(fast_again[0].uuid, fast_uuid);
    assert_eq!(fast_again[0].content_digest, Some(fast_digest));
    assert!(
        base_index_dir_entries(&moved, 2)
            .await
            .contains(&fast_uuid.to_string()),
        "the explicit fast base must still hold the relocated index directory"
    );

    // 3) A root/global index keeps owner `None` when moved to a false base and
    //    back to the dataset root.
    let global = moved
        .create_index(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_global".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(global.column_group_id, None);
    assert_eq!(global.base_id, None);
    let global_uuid = global.uuid;
    let global_digest = global.content_digest.clone().expect("digest");
    moved.move_index_to_base("tl_red_global", 2).await.unwrap();
    let global_on_base = moved.load_indices_by_name("tl_red_global").await.unwrap();
    assert_eq!(global_on_base[0].column_group_id, None);
    assert_eq!(global_on_base[0].base_id, Some(2));
    assert_eq!(global_on_base[0].uuid, global_uuid);
    assert_eq!(
        global_on_base[0].content_digest,
        Some(global_digest.clone())
    );
    moved.move_index_to_root("tl_red_global").await.unwrap();
    let global_at_root = moved.load_indices_by_name("tl_red_global").await.unwrap();
    assert_eq!(global_at_root[0].column_group_id, None);
    assert_eq!(global_at_root[0].base_id, None);
    assert_eq!(global_at_root[0].uuid, global_uuid);
    assert_eq!(global_at_root[0].content_digest, Some(global_digest));

    // 4) A root group may place its index on a false base and return it to the
    //    dataset root while keeping its owner.
    let root_owned = moved
        .create_index_on_base(
            &["col_1"],
            IndexType::BTree,
            Some("col_1_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    assert_eq!(root_owned.column_group_id, Some(root_group.group_id));
    assert_eq!(root_owned.base_id, Some(2));
    let root_uuid = root_owned.uuid;
    let root_digest = root_owned.content_digest.clone().expect("digest");
    moved.move_index_to_root("col_1_idx").await.unwrap();
    let root_at_root = moved.load_indices_by_name("col_1_idx").await.unwrap();
    assert_eq!(root_at_root[0].column_group_id, Some(root_group.group_id));
    assert_eq!(root_at_root[0].base_id, None);
    assert_eq!(root_at_root[0].uuid, root_uuid);
    assert_eq!(root_at_root[0].content_digest, Some(root_digest));

    // 5) Negatives: a non-root group's index cannot return to the root, true
    //    and unregistered bases are refused, and an explicit owner that does
    //    not cover the index's fields is rejected without committing.
    let version_before = moved.version_id();
    let error = moved.move_index_to_root("tl_red_idx").await.unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("non-root column group"),
        "{error}"
    );
    let error = moved.move_index_to_base("tl_red_idx", 3).await.unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("is_dataset_root=true"),
        "{error}"
    );
    let error = moved
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_true".to_string()),
            &ScalarIndexParams::default(),
            true,
            3,
        )
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("is_dataset_root=true"),
        "{error}"
    );
    let error = moved
        .move_index_to_base("tl_red_idx", 99)
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("not registered"), "{error}");
    let error = moved
        .create_group_index(
            root_group.group_id,
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_wrong_owner".to_string()),
            &ScalarIndexParams::default(),
            true,
            Some(1),
        )
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("is not a member of column group"),
        "{error}"
    );
    assert_eq!(
        moved.version_id(),
        version_before,
        "rejected moves and owner requests must not commit"
    );
    assert!(
        std::fs::read_dir(true_base.path())
            .map(|mut entries| entries.next().is_none())
            .unwrap_or(true),
        "a true base must never receive index files"
    );
    let stayed = moved.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(stayed[0].column_group_id, Some(traffic_group.group_id));
    assert_eq!(stayed[0].base_id, Some(2));
}

#[tokio::test]
async fn named_group_requires_existing_column_groups() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(10, 1);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let error = dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("a".into(), "col_0".into())]),
            None,
            None,
            new_group_spec(&["a"], ColumnGroupWriteMode::NewGeneration),
        )
        .await
        .expect_err("a plain table cannot accept a business group");
    assert!(
        error.to_string().contains("already has column groups"),
        "{error}"
    );
}

#[tokio::test]
async fn named_group_specs_are_validated() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Append to a key that does not exist.
    let error = dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("a".into(), "col_0".into())]),
            None,
            None,
            new_group_spec(&["a"], ColumnGroupWriteMode::Append),
        )
        .await
        .expect_err("append to a missing group must fail");
    assert!(error.to_string().contains("does not exist"), "{error}");

    // Columns not assigned to the single spec.
    let error = dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![
                ("a".into(), "col_0".into()),
                ("b".into(), "col_0".into()),
            ]),
            None,
            None,
            new_group_spec(&["a"], ColumnGroupWriteMode::NewGeneration),
        )
        .await
        .expect_err("uncovered new column must fail");
    assert!(error.to_string().contains("not assigned"), "{error}");

    // Create the group, then refuse a second NewGeneration with the same key.
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("a".into(), "col_0".into())]),
            None,
            None,
            new_group_spec(&["a"], ColumnGroupWriteMode::NewGeneration),
        )
        .await
        .unwrap();
    let error = dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("b".into(), "col_0".into())]),
            None,
            None,
            new_group_spec(&["b"], ColumnGroupWriteMode::NewGeneration),
        )
        .await
        .expect_err("duplicate NewGeneration must fail");
    assert!(error.to_string().contains("already exists"), "{error}");
}

fn bench_batches(columns: usize, fragments: usize) -> (Arc<ArrowSchema>, Vec<RecordBatch>) {
    let schema = Arc::new(ArrowSchema::new(
        (0..columns)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>(),
    ));
    let batches = (0..fragments)
        .map(|fragment| {
            let arrays = (0..columns)
                .map(|column| {
                    Arc::new(Int32Array::from_iter_values(
                        (0..ROWS).map(|row| ((fragment * 100 + column + row) % 1_000) as i32),
                    )) as ArrayRef
                })
                .collect::<Vec<_>>();
            RecordBatch::try_new(schema.clone(), arrays).unwrap()
        })
        .collect::<Vec<_>>();
    (schema, batches)
}

// Measurement output is the point of this benchmark helper.
#[allow(clippy::print_stdout)]
async fn bench_reads(uri: &str, tag: &str) {
    let start = std::time::Instant::now();
    let full = Dataset::open(uri).await.unwrap();
    let open_full_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let stats = full.table_state.storage.as_ref().io_stats_snapshot();

    let start = std::time::Instant::now();
    let projected = ProjectedDataset::open(uri, &["col_0"]).await.unwrap();
    let open_projected_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let projected_stats = projected
        .dataset()
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot();
    let before_scan = projected_stats.read_bytes;
    let start = std::time::Instant::now();
    let batch = projected
        .scan(&["col_0"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let scan_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let after_scan = projected
        .dataset()
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot()
        .read_bytes;

    println!(
        "BENCH tag={tag} open_full_ms={open_full_ms:.1} open_full_bytes={} open_full_iops={} \
         open_projected_ms={open_projected_ms:.1} open_projected_bytes={} open_projected_iops={} \
         scan_projected_ms={scan_ms:.1} scan_rows={} scan_bytes={}",
        stats.read_bytes,
        stats.read_iops,
        projected_stats.read_bytes,
        projected_stats.read_iops,
        batch.num_rows(),
        after_scan.saturating_sub(before_scan),
    );
}

#[ignore = "column-group benchmark; run with --ignored --nocapture"]
// Measurement output is the point of this benchmark.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn column_group_benchmark() {
    for (columns, fragments) in [(544usize, 64usize), (1056, 64)] {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let (schema, batches) = bench_batches(columns, fragments);
        let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
        let start = std::time::Instant::now();
        Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                max_rows_per_file: ROWS,
                skip_auto_cleanup: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        println!(
            "BENCH case={columns}x{fragments} w=plain path=plain create_ms={:.1}",
            start.elapsed().as_secs_f64() * 1_000.0
        );
        bench_reads(uri, &format!("{columns}x{fragments}-plain")).await;
    }

    for (columns, fragments, pack_size) in [
        (544usize, 64usize, 16usize),
        (544, 64, 64),
        (544, 256, 64),
        (1056, 64, 32),
        (1056, 64, 128),
    ] {
        // New path: the grouped writer produces the final files directly.
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let (schema, batches) = bench_batches(columns, fragments);
        let reader = RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema.clone());
        let start = std::time::Instant::now();
        let dataset = Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                max_rows_per_file: ROWS,
                column_groups: ColumnGroupMode::Fixed(pack_size),
                skip_auto_cleanup: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let create_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let stats = dataset.table_state.storage.as_ref().io_stats_snapshot();
        let groups = dataset.manifest().column_manifests.len();
        let files = dataset
            .manifest()
            .fragments
            .first()
            .map(|fragment| fragment.files.len())
            .unwrap_or_default();
        let versions = dataset.versions().await.unwrap().len();
        println!(
            "BENCH case={columns}x{fragments} w={pack_size} path=new create_ms={create_ms:.1} \
             write_bytes={} write_iops={} groups={groups} files_per_fragment={files} versions={versions}",
            stats.written_bytes, stats.write_iops
        );
        bench_reads(uri, &format!("{columns}x{fragments}-w{pack_size}")).await;
        drop(dir);

        // Regroup path: begin from a coarse single-group layout (one
        // all-column file per fragment), then rebuild the layout with the
        // target width through an explicit-spec overwrite. The implicit
        // plain-to-B regroup was removed in WP4-M4 and explicit-spec overwrite
        // now requires an already column-grouped dataset, so the baseline is a
        // single all-column group (`Fixed(columns)`) instead of a plain table.
        // The output label stays `path=old` so existing benchmark logs remain
        // comparable; the measurement is still "all-column file -> target
        // width" rebuild cost.
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let (schema, batches) = bench_batches(columns, fragments);
        let reader = RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema.clone());
        let plain = Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                max_rows_per_file: ROWS,
                column_groups: ColumnGroupMode::Fixed(columns),
                skip_auto_cleanup: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(
            plain.manifest().column_manifests.len(),
            1,
            "regroup baseline should be a single all-column group"
        );
        drop(plain);
        let start = std::time::Instant::now();
        let specs = (0..columns)
            .collect::<Vec<_>>()
            .chunks(pack_size)
            .map(|chunk| CreateColumnGroupSpec {
                name: None,
                version: None,
                columns: chunk.iter().map(|column| format!("col_{column}")).collect(),
                base_id: None,
            })
            .collect::<Vec<_>>();
        let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
        let dataset = Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                max_rows_per_file: ROWS,
                column_group_specs: specs,
                skip_auto_cleanup: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let regroup_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let stats = dataset.table_state.storage.as_ref().io_stats_snapshot();
        let groups = dataset.manifest().column_manifests.len();
        assert_eq!(
            groups,
            columns.div_ceil(pack_size),
            "explicit-spec overwrite should rebuild the target group count"
        );
        println!(
            "BENCH case={columns}x{fragments} w={pack_size} path=old regroup_ms={regroup_ms:.1} \
             total_write_bytes={} total_write_iops={} groups={groups}",
            stats.written_bytes, stats.write_iops
        );
        drop(dir);
    }
}

#[ignore = "W1-G greenfield multi-bucket benchmark; run with --ignored --nocapture"]
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn w1_greenfield_multibucket_benchmark() {
    let root = tempfile::tempdir().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let base2_path = format!("file://{}", base2.path().display());
    // Local file stores share one process-wide store/tracker, so use explicit
    // per-base wrappers when we want per-bucket IO evidence.
    let tracker1 = Arc::new(IOTracker::default());
    let tracker2 = Arc::new(IOTracker::default());
    let base_store_params = || {
        Some(HashMap::from([
            (
                base1_path.clone(),
                StorageParams {
                    backend_wrappers: vec![tracker1.clone()],
                    ..Default::default()
                },
            ),
            (
                base2_path.clone(),
                StorageParams {
                    backend_wrappers: vec![tracker2.clone()],
                    ..Default::default()
                },
            ),
        ]))
    };

    let (schema, batches) = bench_batches(W1G_BASE_COLUMNS, W1G_FRAGMENTS);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let start = std::time::Instant::now();
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(W1G_BASE_GROUP_WIDTH),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path.clone(), Some("w1g-b1".into()), false),
                BasePath::new(2, base2_path.clone(), Some("w1g-b2".into()), false),
            ]),
            base_store_params: base_store_params(),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let create_ms = start.elapsed().as_secs_f64() * 1_000.0;
    assert_eq!(local_object_audit(base1.path()), (0usize, 0u64));
    assert_eq!(local_object_audit(base2.path()), (0usize, 0u64));
    println!(
        "W1G create base_columns={} fragments={} batches={} columns_per_batch={} create_ms={create_ms:.1}",
        W1G_BASE_COLUMNS, W1G_FRAGMENTS, W1G_BATCHES, W1G_COLUMNS_PER_BATCH
    );

    let mut previous_refs = group_versions(&dataset);
    let mut previous_base_counts = [(0usize, 0u64); 2];

    for batch_idx in 0..W1G_BATCHES {
        let target_base = if batch_idx % 2 == 0 { 1 } else { 2 };
        let other_base = if target_base == 1 { 2 } else { 1 };
        let columns: Vec<String> = (0..W1G_COLUMNS_PER_BATCH)
            .map(|column| format!("w1g_b{batch_idx}_{column}"))
            .collect();
        let expressions = columns
            .iter()
            .map(|column| (column.clone(), "col_0".to_string()))
            .collect();
        let spec = ColumnGroupSpec {
            key: ColumnGroupKey {
                name: "w1g_labels".to_string(),
                version: format!("v{}", batch_idx + 1),
            },
            mode: ColumnGroupWriteMode::NewGeneration,
            columns: columns.clone(),
            base_id: Some(target_base),
        };

        let before_objects: [usize; 2] = [
            local_object_audit(base1.path()).0,
            local_object_audit(base2.path()).0,
        ];
        assert_eq!(
            before_objects,
            [previous_base_counts[0].0, previous_base_counts[1].0],
            "base object counts moved before the batch"
        );

        let root_store = dataset.table_state.storage.clone();
        let _ = tracker1.incremental_stats();
        let _ = tracker2.incremental_stats();
        let _ = root_store.as_ref().io_stats_incremental();

        let start = std::time::Instant::now();
        dataset
            .add_columns_with_groups(
                NewColumnTransform::SqlExpressions(expressions),
                None,
                None,
                spec,
            )
            .await
            .unwrap();
        let add_ms = start.elapsed().as_secs_f64() * 1_000.0;

        let base1_io = tracker1.incremental_stats();
        let base2_io = tracker2.incremental_stats();
        let root_io = root_store.as_ref().io_stats_incremental();
        let (target_write_bytes, target_write_iops) = if target_base == 1 {
            (base1_io.written_bytes, base1_io.write_iops)
        } else {
            (base2_io.written_bytes, base2_io.write_iops)
        };
        let (other_write_bytes, other_write_iops) = if other_base == 1 {
            (base1_io.written_bytes, base1_io.write_iops)
        } else {
            (base2_io.written_bytes, base2_io.write_iops)
        };
        assert!(
            target_write_bytes > 0,
            "batch {batch_idx} wrote no bytes to target base {target_base}"
        );
        assert_eq!(
            other_write_bytes, 0,
            "batch {batch_idx} wrote {other_write_bytes} bytes to the non-target base {other_base}"
        );

        let after_objects = [
            local_object_audit(base1.path()),
            local_object_audit(base2.path()),
        ];
        assert_eq!(
            after_objects[(other_base - 1) as usize].0,
            before_objects[(other_base - 1) as usize],
            "batch {batch_idx} changed non-target base {other_base} objects"
        );
        previous_base_counts = after_objects;

        let after_refs = group_versions(&dataset);
        for (group_id, (fields, path)) in &previous_refs {
            assert_eq!(
                after_refs.get(group_id),
                Some(&(fields.clone(), path.clone())),
                "batch {batch_idx} rewrote existing group {group_id}"
            );
        }
        let new_groups: Vec<_> = dataset
            .manifest()
            .column_manifests
            .iter()
            .filter(|reference| !previous_refs.contains_key(&reference.group_id))
            .collect();
        assert_eq!(new_groups.len(), 1, "one new group per batch");
        let new_ref = new_groups[0];
        let new_definition = dataset
            .manifest()
            .group_by_id(new_ref.group_id)
            .unwrap()
            .expect("new reference has a definition");
        assert_eq!(new_definition.base_id, Some(target_base));
        assert_eq!(new_definition.field_ids.len(), W1G_COLUMNS_PER_BATCH);
        previous_refs = after_refs;

        let version = dataset.versions().await.unwrap().pop().unwrap();
        let root_bytes = version.manifest_size.unwrap_or(0);
        let group_bytes: u64 = dataset
            .manifest()
            .column_manifests
            .iter()
            .filter_map(|reference| reference.manifest_size)
            .sum();
        let group_count = dataset.manifest().column_manifests.len();
        let old_groups_reused = group_count - 1;
        println!(
            "W1G batch={batch_idx} target_base={target_base} add_ms={add_ms:.1} \
             root_bytes={root_bytes} group_bytes={group_bytes} groups={group_count} \
             old_groups_reused={old_groups_reused} base1_objects={} base1_bytes={} \
             base2_objects={} base2_bytes={} target_write_bytes={target_write_bytes} \
             target_write_iops={target_write_iops} other_write_bytes={other_write_bytes} \
             other_write_iops={other_write_iops} root_write_bytes={} root_write_iops={}",
            after_objects[0].0,
            after_objects[0].1,
            after_objects[1].0,
            after_objects[1].1,
            root_io.written_bytes,
            root_io.write_iops
        );

        // After the first batch, every later batch must leave an older label
        // group's base untouched during a projected read.
        if batch_idx > 0 {
            let old_column = format!("w1g_b{}_0", batch_idx - 1);
            let old_base = if (batch_idx - 1) % 2 == 0 { 1 } else { 2 };
            assert_ne!(old_base, target_base);

            let _ = tracker1.incremental_stats();
            let _ = tracker2.incremental_stats();

            let start = std::time::Instant::now();
            let projected = DatasetBuilder::from_uri(uri)
                .with_base_store_params(
                    &base1_path,
                    StorageParams {
                        backend_wrappers: vec![tracker1.clone()],
                        ..Default::default()
                    },
                )
                .with_base_store_params(
                    &base2_path,
                    StorageParams {
                        backend_wrappers: vec![tracker2.clone()],
                        ..Default::default()
                    },
                )
                .load_projected(&[old_column.as_str()])
                .await
                .unwrap();
            let open_ms = start.elapsed().as_secs_f64() * 1_000.0;
            let open_base1 = tracker1.incremental_stats();
            let open_base2 = tracker2.incremental_stats();

            let start = std::time::Instant::now();
            let old_batch = projected
                .scan(&[old_column.as_str()])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let scan_ms = start.elapsed().as_secs_f64() * 1_000.0;
            let scan_base1 = tracker1.incremental_stats();
            let scan_base2 = tracker2.incremental_stats();
            assert_eq!(old_batch.num_rows(), W1G_FRAGMENTS * ROWS);
            let old_base_read = if old_base == 1 {
                scan_base1.read_bytes
            } else {
                scan_base2.read_bytes
            };
            let new_base_read = if target_base == 1 {
                scan_base1.read_bytes
            } else {
                scan_base2.read_bytes
            };
            assert!(
                old_base_read > 0,
                "old projection read no bytes from old base {old_base}"
            );
            assert_eq!(
                new_base_read, 0,
                "old projection read {new_base_read} bytes from newer base {target_base}"
            );
            println!(
                "W1G read batch={batch_idx} old_col={old_column} old_base={old_base} \
                 open_ms={open_ms:.1} scan_ms={scan_ms:.1} open_b1_read={} open_b2_read={} \
                 scan_b1_read={} scan_b2_read={} scan_b1_iops={} scan_b2_iops={}",
                open_base1.read_bytes,
                open_base2.read_bytes,
                scan_base1.read_bytes,
                scan_base2.read_bytes,
                scan_base1.read_iops,
                scan_base2.read_iops
            );
        }
    }

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.manifest().column_manifests.len(),
        previous_refs.len()
    );
    let expected = single_column_values(&reopened, "col_0").await;
    let first_label = single_column_values(&reopened, "w1g_b0_0").await;
    assert_eq!(first_label, expected);
    println!(
        "W1G final groups={} base1_objects={} base2_objects={} values_checked={}",
        reopened.manifest().column_manifests.len(),
        local_object_audit(base1.path()).0,
        local_object_audit(base2.path()).0,
        expected.len()
    );
}

#[ignore = "W1 batch-refresh isolation benchmark; run with --ignored --nocapture"]
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn w1_batch_refresh_benchmark() {
    let root = tempfile::tempdir().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let tracker1 = Arc::new(IOTracker::default());

    let (schema, batches) = w1_initial_batches();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let start = std::time::Instant::now();
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(W1_GROUP_WIDTH),
            initial_bases: Some(vec![BasePath::new(
                1,
                base1_path.clone(),
                Some("w1-b1".into()),
                false,
            )]),
            base_store_params: Some(HashMap::from([(
                base1_path.clone(),
                tracked_base_store_params(&tracker1),
            )])),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let create_ms = start.elapsed().as_secs_f64() * 1_000.0;
    assert_eq!(local_object_audit(base1.path()), (0usize, 0u64));
    let initial_values = single_column_values(&dataset, "init_label_0").await;
    assert_eq!(initial_values.len(), W1_FRAGMENTS * ROWS);
    let initial_root_bytes = dataset
        .versions()
        .await
        .unwrap()
        .pop()
        .unwrap()
        .manifest_size
        .unwrap_or(0);
    let initial_group_bytes: u64 = dataset
        .manifest()
        .column_manifests
        .iter()
        .filter_map(|reference| reference.manifest_size)
        .sum();
    let initial_groups = dataset.manifest().column_manifests.len();
    println!(
        "W1 create base_columns={} initial_labels={} fragments={} batches={} columns_per_batch={} \
         create_ms={create_ms:.1} root_bytes={initial_root_bytes} group_bytes={initial_group_bytes} \
         groups={initial_groups}",
        W1_BASE_COLUMNS, W1_INITIAL_LABELS, W1_FRAGMENTS, W1_BATCHES, W1_COLUMNS_PER_BATCH
    );

    let mut previous_refs = group_versions(&dataset);
    let mut previous_base_objects = 0usize;

    for batch_idx in 0..W1_BATCHES {
        let columns: Vec<String> = (0..W1_COLUMNS_PER_BATCH)
            .map(|column| format!("w1_b{batch_idx}_{column}"))
            .collect();
        let expressions = columns
            .iter()
            .map(|column| (column.clone(), "col_0".to_string()))
            .collect();
        let spec = ColumnGroupSpec {
            key: ColumnGroupKey {
                name: "w1_labels".to_string(),
                version: format!("v{}", batch_idx + 1),
            },
            mode: ColumnGroupWriteMode::NewGeneration,
            columns: columns.clone(),
            base_id: Some(1),
        };

        assert_eq!(
            local_object_audit(base1.path()).0,
            previous_base_objects,
            "base1 object count moved before batch {batch_idx}"
        );
        let root_store = dataset.table_state.storage.clone();
        let _ = tracker1.incremental_stats();
        let _ = root_store.as_ref().io_stats_incremental();

        let start = std::time::Instant::now();
        dataset
            .add_columns_with_groups(
                NewColumnTransform::SqlExpressions(expressions),
                None,
                None,
                spec,
            )
            .await
            .unwrap();
        let add_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let base1_io = tracker1.incremental_stats();
        let root_io = root_store.as_ref().io_stats_incremental();
        assert!(base1_io.written_bytes > 0);
        assert!(root_io.written_bytes > 0);

        let base1_objects = local_object_audit(base1.path());
        assert!(
            base1_objects.0 > previous_base_objects,
            "batch {batch_idx} wrote no objects to base1"
        );
        previous_base_objects = base1_objects.0;

        let after_refs = group_versions(&dataset);
        for (group_id, (fields, path)) in &previous_refs {
            assert_eq!(
                after_refs.get(group_id),
                Some(&(fields.clone(), path.clone())),
                "batch {batch_idx} rewrote existing group {group_id}"
            );
        }
        let new_groups: Vec<_> = dataset
            .manifest()
            .column_manifests
            .iter()
            .filter(|reference| !previous_refs.contains_key(&reference.group_id))
            .collect();
        assert_eq!(new_groups.len(), 1, "one new group per batch");
        let new_definition = dataset
            .manifest()
            .group_by_id(new_groups[0].group_id)
            .unwrap()
            .expect("new reference has a definition");
        assert_eq!(new_definition.base_id, Some(1));
        assert_eq!(new_definition.field_ids.len(), W1_COLUMNS_PER_BATCH);
        previous_refs = after_refs;

        let version = dataset.versions().await.unwrap().pop().unwrap();
        let root_bytes = version.manifest_size.unwrap_or(0);
        let group_bytes: u64 = dataset
            .manifest()
            .column_manifests
            .iter()
            .filter_map(|reference| reference.manifest_size)
            .sum();
        let group_count = dataset.manifest().column_manifests.len();
        println!(
            "W1 batch={batch_idx} add_ms={add_ms:.1} root_bytes={root_bytes} group_bytes={group_bytes} \
             groups={group_count} old_groups_reused={} base1_objects={} base1_bytes={} \
             base1_write_bytes={} base1_write_iops={} root_write_bytes={} root_write_iops={}",
            group_count - 1,
            base1_objects.0,
            base1_objects.1,
            base1_io.written_bytes,
            base1_io.write_iops,
            root_io.written_bytes,
            root_io.write_iops
        );

        // The initial label group lives in root/A. Every refresh must leave it
        // readable without touching B.
        let _ = tracker1.incremental_stats();
        let _ = dataset.table_state.storage.as_ref().io_stats_incremental();
        let start = std::time::Instant::now();
        let projected = DatasetBuilder::from_uri(uri)
            .with_base_store_params(&base1_path, tracked_base_store_params(&tracker1))
            .load_projected(&["init_label_0"])
            .await
            .unwrap();
        let open_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let root_open = projected
            .dataset()
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();
        let base_open = tracker1.incremental_stats();

        let start = std::time::Instant::now();
        let old_batch = projected
            .scan(&["init_label_0"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let scan_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let root_scan = projected
            .dataset()
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();
        let base_scan = tracker1.incremental_stats();
        assert_eq!(old_batch.num_rows(), W1_FRAGMENTS * ROWS);
        let old_values = old_batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(old_values, initial_values);
        assert_eq!(base_open.read_bytes, 0);
        assert_eq!(base_scan.read_bytes, 0);
        assert!(root_open.read_bytes + root_scan.read_bytes > 0);
        println!(
            "W1 read batch={batch_idx} column=init_label_0 open_ms={open_ms:.1} scan_ms={scan_ms:.1} \
             root_open_read_bytes={} root_scan_read_bytes={} base1_open_read_bytes={} \
             base1_scan_read_bytes={} root_scan_iops={} base1_scan_iops={}",
            root_open.read_bytes,
            root_scan.read_bytes,
            base_open.read_bytes,
            base_scan.read_bytes,
            root_scan.read_iops,
            base_scan.read_iops
        );
    }

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.manifest().column_manifests.len(),
        previous_refs.len()
    );
    assert_eq!(
        single_column_values(&reopened, "init_label_0").await,
        initial_values
    );
    println!(
        "W1 final groups={} base1_objects={} values_checked={}",
        reopened.manifest().column_manifests.len(),
        local_object_audit(base1.path()).0,
        initial_values.len()
    );
}

#[ignore = "W5 scale benchmark; run with --ignored --nocapture"]
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn w5_scale_benchmark() {
    for (columns, fragments) in [(1_000usize, 16usize), (10_000, 16), (10_000, 64)] {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let (schema, batches) = bench_batches(columns, fragments);
        let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
        let start = std::time::Instant::now();
        let mut dataset = Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                max_rows_per_file: ROWS,
                column_groups: ColumnGroupMode::Auto,
                skip_auto_cleanup: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let create_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let version = dataset.versions().await.unwrap().pop().unwrap();
        let root_bytes = version.manifest_size.unwrap_or(0);
        let group_count = dataset.manifest().column_manifests.len();
        let group_bytes: u64 = dataset
            .manifest()
            .column_manifests
            .iter()
            .filter_map(|reference| reference.manifest_size)
            .sum();
        println!(
            "W5 create columns={columns} fragments={fragments} rows={} create_ms={create_ms:.1} \
             root_bytes={root_bytes} groups={group_count} group_bytes={group_bytes}",
            fragments * ROWS
        );

        let start = std::time::Instant::now();
        let full = Dataset::open(uri).await.unwrap();
        let full_open_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let full_bytes = full
            .table_state
            .storage
            .as_ref()
            .io_stats_snapshot()
            .read_bytes;
        drop(full);

        let start = std::time::Instant::now();
        let projected = ProjectedDataset::open(uri, &["col_0"]).await.unwrap();
        let proj_open_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let proj_open_bytes = projected
            .dataset()
            .table_state
            .storage
            .as_ref()
            .io_stats_snapshot()
            .read_bytes;
        let start = std::time::Instant::now();
        let batch = projected
            .scan(&["col_0"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let scan_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let scan_bytes = projected
            .dataset()
            .table_state
            .storage
            .as_ref()
            .io_stats_snapshot()
            .read_bytes
            .saturating_sub(proj_open_bytes);
        println!(
            "W5 read columns={columns} fragments={fragments} full_open_ms={full_open_ms:.1} \
             full_bytes={full_bytes} proj_open_ms={proj_open_ms:.1} proj_open_bytes={proj_open_bytes} \
             proj_scan_ms={scan_ms:.1} scan_bytes={scan_bytes} rows={}",
            batch.num_rows()
        );
        drop(projected);

        let before_groups = group_refs(&dataset);
        let new_columns = 200usize;
        let names: Vec<String> = (0..new_columns)
            .map(|index| format!("new_{index:03}"))
            .collect();
        let expressions = names
            .iter()
            .map(|name| (name.clone(), "col_0".to_string()))
            .collect();
        let start = std::time::Instant::now();
        dataset
            .add_columns_with_groups(
                NewColumnTransform::SqlExpressions(expressions),
                None,
                None,
                ColumnGroupSpec {
                    key: ColumnGroupKey {
                        name: "w5_batch".to_string(),
                        version: "v1".to_string(),
                    },
                    mode: ColumnGroupWriteMode::NewGeneration,
                    columns: names,
                    base_id: None,
                },
            )
            .await
            .unwrap();
        let add_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let after_groups = group_refs(&dataset);
        let reused_groups = before_groups
            .iter()
            .filter(|(group_id, _, path)| {
                after_groups
                    .iter()
                    .any(|(other_id, _, other_path)| group_id == other_id && path == other_path)
            })
            .count();
        let version = dataset.versions().await.unwrap().pop().unwrap();
        let root_after = version.manifest_size.unwrap_or(0);
        println!(
            "W5 add columns={columns} fragments={fragments} new_columns={new_columns} \
             add_ms={add_ms:.1} groups={} reused_groups={reused_groups} root_bytes={root_after}",
            after_groups.len()
        );

        let start = std::time::Instant::now();
        let old_projected = ProjectedDataset::open(uri, &["col_0"]).await.unwrap();
        let old_proj_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let old_proj_bytes = old_projected
            .dataset()
            .table_state
            .storage
            .as_ref()
            .io_stats_snapshot()
            .read_bytes;
        drop(old_projected);
        let start = std::time::Instant::now();
        let new_projected = ProjectedDataset::open(uri, &["new_000"]).await.unwrap();
        let new_proj_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let new_proj_bytes = new_projected
            .dataset()
            .table_state
            .storage
            .as_ref()
            .io_stats_snapshot()
            .read_bytes;
        println!(
            "W5 postadd columns={columns} fragments={fragments} \
             old_proj_open_ms={old_proj_ms:.1} old_proj_bytes={old_proj_bytes} \
             new_proj_open_ms={new_proj_ms:.1} new_proj_bytes={new_proj_bytes}"
        );
        drop(new_projected);
    }
}

#[ignore = "W5 mixed-schema benchmark; run with --ignored --nocapture"]
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn w5_mixed_schema_benchmark() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = w5_mixed_batches(8, ROWS);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let start = std::time::Instant::now();
    let dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Auto,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let create_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let version = dataset.versions().await.unwrap().pop().unwrap();
    let root_bytes = version.manifest_size.unwrap_or(0);
    let group_count = dataset.manifest().column_manifests.len();
    let group_bytes: u64 = dataset
        .manifest()
        .column_manifests
        .iter()
        .filter_map(|reference| reference.manifest_size)
        .sum();
    println!(
        "W5_MIXED create columns=256 fragments=8 rows={} create_ms={create_ms:.1} \
         root_bytes={root_bytes} groups={group_count} group_bytes={group_bytes}",
        8 * ROWS
    );
    for (projection, tag) in [
        ("s_0", "string"),
        ("st_0", "struct"),
        ("emb_0", "embedding"),
    ] {
        let start = std::time::Instant::now();
        let projected = ProjectedDataset::open(uri, &[projection]).await.unwrap();
        let open_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let open_bytes = projected
            .dataset()
            .table_state
            .storage
            .as_ref()
            .io_stats_snapshot()
            .read_bytes;
        let start = std::time::Instant::now();
        let batch = projected
            .scan(&[projection])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let scan_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let scan_bytes = projected
            .dataset()
            .table_state
            .storage
            .as_ref()
            .io_stats_snapshot()
            .read_bytes
            .saturating_sub(open_bytes);
        println!(
            "W5_MIXED read type={tag} projection={projection} open_ms={open_ms:.1} \
             open_bytes={open_bytes} scan_ms={scan_ms:.1} scan_bytes={scan_bytes} rows={}",
            batch.num_rows()
        );
        drop(projected);
    }
}

#[ignore = "W5 production-like mixed schema/rows benchmark; run with --ignored --nocapture"]
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn w5_production_like_benchmark() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let fragments = 16usize;
    let rows = 1_024usize;
    let (schema, batches) = w5_mixed_batches(fragments, rows);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let start = std::time::Instant::now();
    let dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: rows,
            max_rows_per_group: rows,
            column_groups: ColumnGroupMode::Auto,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let create_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let version = dataset.versions().await.unwrap().pop().unwrap();
    let root_bytes = version.manifest_size.unwrap_or(0);
    let group_count = dataset.manifest().column_manifests.len();
    let group_bytes: u64 = dataset
        .manifest()
        .column_manifests
        .iter()
        .filter_map(|reference| reference.manifest_size)
        .sum();
    println!(
        "W5_PROD create columns=256 fragments={fragments} rows={} create_ms={create_ms:.1} \
         root_bytes={root_bytes} groups={group_count} group_bytes={group_bytes}",
        fragments * rows
    );
    let start = std::time::Instant::now();
    let full = Dataset::open(uri).await.unwrap();
    let full_open_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let full_bytes = full
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot()
        .read_bytes;
    println!(
        "W5_PROD read full_open_ms={full_open_ms:.1} full_bytes={full_bytes} rows={}",
        fragments * rows
    );
    drop(full);
    for (projection, tag) in [
        ("s_0", "string"),
        ("st_0", "struct"),
        ("emb_0", "embedding"),
    ] {
        let start = std::time::Instant::now();
        let projected = ProjectedDataset::open(uri, &[projection]).await.unwrap();
        let open_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let open_bytes = projected
            .dataset()
            .table_state
            .storage
            .as_ref()
            .io_stats_snapshot()
            .read_bytes;
        let start = std::time::Instant::now();
        let batch = projected
            .scan(&[projection])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let scan_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let scan_bytes = projected
            .dataset()
            .table_state
            .storage
            .as_ref()
            .io_stats_snapshot()
            .read_bytes
            .saturating_sub(open_bytes);
        println!(
            "W5_PROD read type={tag} projection={projection} open_ms={open_ms:.1} \
             open_bytes={open_bytes} scan_ms={scan_ms:.1} scan_bytes={scan_bytes} rows={}",
            batch.num_rows()
        );
        drop(projected);
    }
}

#[ignore = "W5 65k group-limit probe; run with --ignored --nocapture"]
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn w5_65k_group_limit_probe() {
    // 1) Default Auto grouping: 65k columns should exceed the per-fragment
    // group-file limit.
    let auto_dir = tempfile::tempdir().unwrap();
    let auto_uri = auto_dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(65_000, 1);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let start = std::time::Instant::now();
    let auto = Dataset::write(
        reader,
        auto_uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Auto,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await;
    match auto {
        Ok(dataset) => {
            let version = dataset.versions().await.unwrap().pop().unwrap();
            println!(
                "W5_65K auto_ok create_ms={:.1} root_bytes={} groups={}",
                start.elapsed().as_secs_f64() * 1_000.0,
                version.manifest_size.unwrap_or(0),
                dataset.manifest().column_manifests.len()
            );
        }
        Err(error) => {
            println!(
                "W5_65K auto_err create_ms={:.1} error={error}",
                start.elapsed().as_secs_f64() * 1_000.0
            );
        }
    }

    // 2) Explicit 256-column groups: 65k / 256 = 254 groups, just under the
    // per-fragment limit. This is the feasible boundary, if any.
    let fixed_dir = tempfile::tempdir().unwrap();
    let fixed_uri = fixed_dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(65_000, 1);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let start = std::time::Instant::now();
    match Dataset::write(
        reader,
        fixed_uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(256),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    {
        Ok(dataset) => {
            let create_ms = start.elapsed().as_secs_f64() * 1_000.0;
            let version = dataset.versions().await.unwrap().pop().unwrap();
            let group_bytes: u64 = dataset
                .manifest()
                .column_manifests
                .iter()
                .filter_map(|reference| reference.manifest_size)
                .sum();
            println!(
                "W5_65K fixed256_ok create_ms={create_ms:.1} root_bytes={} groups={} group_bytes={group_bytes}",
                version.manifest_size.unwrap_or(0),
                dataset.manifest().column_manifests.len()
            );
            let start = std::time::Instant::now();
            let dataset = Dataset::open(fixed_uri).await.unwrap();
            let full_open_ms = start.elapsed().as_secs_f64() * 1_000.0;
            let full_bytes = dataset
                .table_state
                .storage
                .as_ref()
                .io_stats_snapshot()
                .read_bytes;
            let start = std::time::Instant::now();
            let projected = ProjectedDataset::open(fixed_uri, &["col_0"]).await.unwrap();
            let proj_open_ms = start.elapsed().as_secs_f64() * 1_000.0;
            let proj_bytes = projected
                .dataset()
                .table_state
                .storage
                .as_ref()
                .io_stats_snapshot()
                .read_bytes;
            println!(
                "W5_65K fixed256_read full_open_ms={full_open_ms:.1} full_bytes={full_bytes} \
                 proj_open_ms={proj_open_ms:.1} proj_bytes={proj_bytes} rows={}",
                ROWS
            );
            drop(projected);
        }
        Err(error) => {
            println!(
                "W5_65K fixed256_err create_ms={:.1} error={error}",
                start.elapsed().as_secs_f64() * 1_000.0
            );
        }
    }
}

#[ignore = "OSS multi-bucket benchmark; requires LANCE_OSS_ROOT/LANCE_OSS_BASE_1/2"]
// Measurement and skip-reason output are the point of this benchmark.
#[allow(clippy::print_stdout, clippy::print_stderr)]
#[tokio::test]
async fn oss_multibucket_benchmark() {
    let Ok(root_uri) = std::env::var("LANCE_OSS_ROOT") else {
        eprintln!("skipped: LANCE_OSS_ROOT is not set");
        return;
    };
    let base1_path = std::env::var("LANCE_OSS_BASE_1").expect("LANCE_OSS_BASE_1 must be set");
    let base2_path = std::env::var("LANCE_OSS_BASE_2").expect("LANCE_OSS_BASE_2 must be set");
    let tracker1 = Arc::new(IOTracker::default());
    let tracker2 = Arc::new(IOTracker::default());
    let base_store_params = || {
        Some(HashMap::from([
            (base1_path.clone(), tracked_base_store_params(&tracker1)),
            (base2_path.clone(), tracked_base_store_params(&tracker2)),
        ]))
    };

    let (schema, batches) = bench_batches(64, 16);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let start = std::time::Instant::now();
    let mut dataset = Dataset::write(
        reader,
        root_uri.as_str(),
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(16),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path.clone(), Some("oss-perf-b1".into()), false),
                BasePath::new(2, base2_path.clone(), Some("oss-perf-b2".into()), false),
            ]),
            base_store_params: base_store_params(),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let create_ms = start.elapsed().as_secs_f64() * 1_000.0;
    println!(
        "OSS_MB create root={root_uri} base1={base1_path} base2={base2_path} \
         base_columns=64 fragments=16 batches=4 columns_per_batch=16 create_ms={create_ms:.1}"
    );
    let mut previous_refs = group_versions(&dataset);

    for batch_idx in 0..4usize {
        let target_base = if batch_idx % 2 == 0 { 1 } else { 2 };
        let columns: Vec<String> = (0..16)
            .map(|column| format!("oss_b{batch_idx}_{column}"))
            .collect();
        let expressions = columns
            .iter()
            .map(|column| (column.clone(), "col_0".to_string()))
            .collect();
        let spec = ColumnGroupSpec {
            key: ColumnGroupKey {
                name: "oss_labels".to_string(),
                version: format!("v{}", batch_idx + 1),
            },
            mode: ColumnGroupWriteMode::NewGeneration,
            columns: columns.clone(),
            base_id: Some(target_base),
        };
        let root_store = dataset.table_state.storage.clone();
        let _ = tracker1.incremental_stats();
        let _ = tracker2.incremental_stats();
        let _ = root_store.as_ref().io_stats_incremental();

        let start = std::time::Instant::now();
        dataset
            .add_columns_with_groups(
                NewColumnTransform::SqlExpressions(expressions),
                None,
                None,
                spec,
            )
            .await
            .unwrap();
        let add_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let base1_io = tracker1.incremental_stats();
        let base2_io = tracker2.incremental_stats();
        let root_io = root_store.as_ref().io_stats_incremental();
        let (target_write_bytes, target_write_iops, other_write_bytes, other_write_iops) =
            if target_base == 1 {
                (
                    base1_io.written_bytes,
                    base1_io.write_iops,
                    base2_io.written_bytes,
                    base2_io.write_iops,
                )
            } else {
                (
                    base2_io.written_bytes,
                    base2_io.write_iops,
                    base1_io.written_bytes,
                    base1_io.write_iops,
                )
            };
        assert!(target_write_bytes > 0);
        assert_eq!(other_write_bytes, 0);

        let after_refs = group_versions(&dataset);
        for (group_id, (fields, path)) in &previous_refs {
            assert_eq!(
                after_refs.get(group_id),
                Some(&(fields.clone(), path.clone())),
                "batch {batch_idx} rewrote existing group {group_id}"
            );
        }
        let new_groups: Vec<_> = dataset
            .manifest()
            .column_manifests
            .iter()
            .filter(|reference| !previous_refs.contains_key(&reference.group_id))
            .collect();
        assert_eq!(new_groups.len(), 1);
        let new_definition = dataset
            .manifest()
            .group_by_id(new_groups[0].group_id)
            .unwrap()
            .expect("new reference has a definition");
        assert_eq!(new_definition.base_id, Some(target_base));
        assert_eq!(new_definition.field_ids.len(), 16);
        previous_refs = after_refs;
        println!(
            "OSS_MB batch={batch_idx} target_base={target_base} add_ms={add_ms:.1} \
             target_write_bytes={} target_write_iops={} other_write_bytes={} \
             other_write_iops={} root_write_bytes={} root_write_iops={} groups={}",
            target_write_bytes,
            target_write_iops,
            other_write_bytes,
            other_write_iops,
            root_io.written_bytes,
            root_io.write_iops,
            previous_refs.len()
        );
        println!(
            "OSS_MB batch={batch_idx} base1_write={}/{} base2_write={}/{}",
            base1_io.written_bytes,
            base1_io.write_iops,
            base2_io.written_bytes,
            base2_io.write_iops
        );

        if batch_idx > 0 {
            let old_column = format!("oss_b{}_0", batch_idx - 1);
            let old_base = if (batch_idx - 1) % 2 == 0 { 1 } else { 2 };
            assert_ne!(old_base, target_base);
            let _ = tracker1.incremental_stats();
            let _ = tracker2.incremental_stats();
            let _ = dataset.table_state.storage.as_ref().io_stats_incremental();
            let start = std::time::Instant::now();
            let projected = DatasetBuilder::from_uri(&root_uri)
                .with_base_store_params(&base1_path, tracked_base_store_params(&tracker1))
                .with_base_store_params(&base2_path, tracked_base_store_params(&tracker2))
                .load_projected(&[old_column.as_str()])
                .await
                .unwrap();
            let open_ms = start.elapsed().as_secs_f64() * 1_000.0;
            let root_open = projected
                .dataset()
                .table_state
                .storage
                .as_ref()
                .io_stats_incremental();
            let base1_open = tracker1.incremental_stats();
            let base2_open = tracker2.incremental_stats();
            let start = std::time::Instant::now();
            let old_batch = projected
                .scan(&[old_column.as_str()])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let scan_ms = start.elapsed().as_secs_f64() * 1_000.0;
            let root_scan = projected
                .dataset()
                .table_state
                .storage
                .as_ref()
                .io_stats_incremental();
            let base1_scan = tracker1.incremental_stats();
            let base2_scan = tracker2.incremental_stats();
            assert_eq!(old_batch.num_rows(), 16 * ROWS);
            let old_base_read = if old_base == 1 {
                base1_open.read_bytes + base1_scan.read_bytes
            } else {
                base2_open.read_bytes + base2_scan.read_bytes
            };
            let new_base_read = if target_base == 1 {
                base1_open.read_bytes + base1_scan.read_bytes
            } else {
                base2_open.read_bytes + base2_scan.read_bytes
            };
            assert!(old_base_read > 0);
            assert_eq!(new_base_read, 0);
            println!(
                "OSS_MB read batch={batch_idx} old_col={old_column} old_base={old_base} \
                 open_ms={open_ms:.1} scan_ms={scan_ms:.1} root_open_bytes={} root_scan_bytes={} \
                 base1_open_bytes={} base1_scan_bytes={} base2_open_bytes={} base2_scan_bytes={}",
                root_open.read_bytes,
                root_scan.read_bytes,
                base1_open.read_bytes,
                base1_scan.read_bytes,
                base2_open.read_bytes,
                base2_scan.read_bytes
            );
        }
    }

    let reopened = DatasetBuilder::from_uri(&root_uri)
        .with_base_store_params(&base1_path, tracked_base_store_params(&tracker1))
        .with_base_store_params(&base2_path, tracked_base_store_params(&tracker2))
        .load()
        .await
        .unwrap();
    assert_eq!(
        reopened.manifest().column_manifests.len(),
        previous_refs.len()
    );
    println!(
        "OSS_MB final groups={} base1={} base2={}",
        reopened.manifest().column_manifests.len(),
        base1_path,
        base2_path
    );
}

async fn concurrent_add_batch(mut dataset: Dataset, batch_idx: usize) -> lance_core::Result<()> {
    let columns: Vec<String> = (0..16)
        .map(|column| format!("conc_b{batch_idx}_{column}"))
        .collect();
    let expressions = columns
        .iter()
        .map(|column| (column.clone(), "col_0".to_string()))
        .collect();
    let spec = ColumnGroupSpec {
        key: ColumnGroupKey {
            name: "conc_batch".to_string(),
            version: format!("v{}", batch_idx + 1),
        },
        mode: ColumnGroupWriteMode::NewGeneration,
        columns,
        base_id: Some(if batch_idx.is_multiple_of(2) { 1 } else { 2 }),
    };
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(expressions),
            None,
            None,
            spec,
        )
        .await
}

#[ignore = "W1-G concurrent-write benchmark; run with --ignored --nocapture"]
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn w1g_concurrent_benchmark() {
    let root = tempfile::tempdir().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let base2_path = format!("file://{}", base2.path().display());
    let (schema, batches) = bench_batches(64, 16);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(16),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("conc-b1".into()), false),
                BasePath::new(2, base2_path, Some("conc-b2".into()), false),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let initial_groups = dataset.manifest().column_manifests.len();

    let d0 = Dataset::open(uri).await.unwrap();
    let d1 = Dataset::open(uri).await.unwrap();
    let d2 = Dataset::open(uri).await.unwrap();
    let d3 = Dataset::open(uri).await.unwrap();
    let start = std::time::Instant::now();
    let (r0, r1, r2, r3) = tokio::join!(
        concurrent_add_batch(d0, 0),
        concurrent_add_batch(d1, 1),
        concurrent_add_batch(d2, 2),
        concurrent_add_batch(d3, 3),
    );
    let join_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let results = [r0, r1, r2, r3];
    let first_ok = results.iter().filter(|result| result.is_ok()).count();
    let mut retried = 0usize;
    let mut already_present = 0usize;
    let mut retry_ms = 0.0;
    for (batch_idx, result) in results.into_iter().enumerate() {
        if result.is_ok() {
            continue;
        }
        let latest = Dataset::open(uri).await.unwrap();
        if latest
            .schema()
            .field(&format!("conc_b{batch_idx}_0"))
            .is_some()
        {
            already_present += 1;
            continue;
        }
        let start = std::time::Instant::now();
        concurrent_add_batch(latest, batch_idx).await.unwrap();
        retry_ms += start.elapsed().as_secs_f64() * 1_000.0;
        retried += 1;
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.manifest().column_manifests.len(),
        initial_groups + 4
    );
    for batch_idx in 0..4 {
        assert!(
            reopened
                .schema()
                .field(&format!("conc_b{batch_idx}_0"))
                .is_some()
        );
    }
    println!(
        "CONC tasks=4 first_ok={first_ok} retried={retried} already_present={already_present} \
         join_ms={join_ms:.1} retry_ms={retry_ms:.1} groups={}",
        reopened.manifest().column_manifests.len()
    );
}

#[ignore = "W1-G failure/retry benchmark; run with --ignored --nocapture"]
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn w1g_failure_retry_benchmark() {
    let root = tempfile::tempdir().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let base2_path = format!("file://{}", base2.path().display());
    let failing = Arc::new(FailingProxyStore::new());
    let (schema, batches) = bench_batches(64, 16);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(16),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("fail-b1".into()), false),
                BasePath::new(2, base2_path, Some("fail-b2".into()), false),
            ]),
            base_store_params: Some(HashMap::from([(
                format!("file://{}", base2.path().display()),
                StorageParams {
                    backend_wrappers: vec![failing.clone()],
                    ..Default::default()
                },
            )])),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let groups_before = dataset.manifest().column_manifests.len();
    let base2_before = local_object_audit(base2.path());
    for method in ["put", "put_multipart", "put_opts"] {
        failing.fail_when(method, ".lance", "injected base2 data write failure");
    }
    let columns: Vec<String> = (0..16).map(|column| format!("fail_b_{column}")).collect();
    let expressions: Vec<(String, String)> = columns
        .iter()
        .map(|column| (column.clone(), "col_0".to_string()))
        .collect();
    let spec = ColumnGroupSpec {
        key: ColumnGroupKey {
            name: "fail_group".to_string(),
            version: "v1".to_string(),
        },
        mode: ColumnGroupWriteMode::NewGeneration,
        columns: columns.clone(),
        base_id: Some(2),
    };
    let start = std::time::Instant::now();
    let result = dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(expressions.clone()),
            None,
            None,
            spec.clone(),
        )
        .await;
    let fail_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let error = result.expect_err("injected failure should fail the write");
    assert_eq!(dataset.manifest().column_manifests.len(), groups_before);
    let base2_after_fail = local_object_audit(base2.path());
    for method in ["put", "put_multipart", "put_opts"] {
        failing.clear_fail_when(method, ".lance");
    }
    let mut retry_dataset = Dataset::open(uri).await.unwrap();
    let start = std::time::Instant::now();
    retry_dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(expressions),
            None,
            None,
            spec,
        )
        .await
        .unwrap();
    let retry_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.manifest().column_manifests.len(),
        groups_before + 1
    );
    let base2_after_retry = local_object_audit(base2.path());
    assert!(base2_after_retry.0 > base2_after_fail.0);
    println!(
        "FAILURE fail_ms={fail_ms:.1} retry_ms={retry_ms:.1} groups={} \
         base2_before={} base2_after_fail={} base2_after_retry={} error={error}",
        reopened.manifest().column_manifests.len(),
        base2_before.0,
        base2_after_fail.0,
        base2_after_retry.0
    );
}

#[ignore = "W5 history migration/update benchmark; run with --ignored --nocapture"]
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn w5_history_update_benchmark() {
    // Grouped historical table: name and move every initial group to B/C.
    let root = tempfile::tempdir().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let base2_path = format!("file://{}", base2.path().display());
    let (schema, batches) = bench_batches(128, 16);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut grouped = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(16),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("hist-b1".into()), false),
                BasePath::new(2, base2_path, Some("hist-b2".into()), false),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let groups = grouped.list_column_groups().unwrap();
    let group_ids: Vec<u32> = groups.iter().map(|group| group.group_id).collect();
    let start = std::time::Instant::now();
    for (index, group_id) in group_ids.iter().enumerate() {
        grouped
            .name_column_group(*group_id, &format!("hist_{index}"), "v1")
            .await
            .unwrap();
    }
    let name_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let old_version = grouped.version_id();
    let base1_before = local_object_audit(base1.path());
    let base2_before = local_object_audit(base2.path());
    let start = std::time::Instant::now();
    for (index, _) in group_ids.iter().enumerate() {
        let target = if index % 2 == 0 { 1 } else { 2 };
        grouped
            .move_column_group(&format!("hist_{index}"), "v1", target)
            .await
            .unwrap();
    }
    let move_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let moved_groups = grouped.list_column_groups().unwrap();
    assert_eq!(moved_groups.len(), group_ids.len());
    assert!(
        grouped
            .manifest()
            .column_groups
            .iter()
            .all(|definition| definition.base_id.is_some())
    );
    let historical = grouped.checkout_version(old_version).await.unwrap();
    assert_eq!(
        historical.manifest().column_manifests.len(),
        group_ids.len()
    );
    assert!(
        historical
            .manifest()
            .column_groups
            .iter()
            .all(|definition| definition.base_id.is_none())
    );
    let base1_after = local_object_audit(base1.path());
    let base2_after = local_object_audit(base2.path());
    println!(
        "HIST grouped groups={} name_ms={name_ms:.1} move_ms={move_ms:.1} \
         base1_objects={}->{} base2_objects={}->{}",
        group_ids.len(),
        base1_before.0,
        base1_after.0,
        base2_before.0,
        base2_after.0
    );

    // Coarse single-group layout turned into a target-width grouped layout
    // through an explicit-spec overwrite. The legacy implicit plain-to-B
    // regroup is gone (explicit-spec overwrite requires an already-grouped
    // dataset since WP4-M4), so the baseline is one all-column group
    // (`Fixed(64)`); the measurement is still "coarse layout -> target width"
    // rebuild cost.
    let regroup_dir = tempfile::tempdir().unwrap();
    let regroup_uri = regroup_dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(64, 16);
    let reader = RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema.clone());
    let coarse = Dataset::write(
        reader,
        regroup_uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(64),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(
        coarse.manifest().column_manifests.len(),
        1,
        "regroup baseline should be a single all-column group"
    );
    drop(coarse);
    let start = std::time::Instant::now();
    let specs = (0..64usize)
        .collect::<Vec<_>>()
        .chunks(16)
        .map(|chunk| CreateColumnGroupSpec {
            name: None,
            version: None,
            columns: chunk.iter().map(|column| format!("col_{column}")).collect(),
            base_id: None,
        })
        .collect::<Vec<_>>();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let regrouped = Dataset::write(
        reader,
        regroup_uri,
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            max_rows_per_file: ROWS,
            column_group_specs: specs,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let regroup_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let groups = regrouped.manifest().column_manifests.len();
    assert_eq!(groups, 4, "explicit-spec overwrite should rebuild 4 groups");
    println!("HIST grouped_to_regrouped groups={groups} overwrite_ms={regroup_ms:.1}");

    // Current UpdateBuilder path (RewriteRows) on a grouped table.
    let update_dir = tempfile::tempdir().unwrap();
    let update_uri = update_dir.path().to_str().unwrap();
    let dataset = build(update_uri, true).await;
    let groups_before = dataset.list_column_groups().unwrap().len();
    let start = std::time::Instant::now();
    let updated = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
        .update_where("col_0 >= 0")
        .unwrap()
        .set("label_17", "label_17 + 1")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    let update_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let updated = Arc::try_unwrap(updated).unwrap_or_else(|dataset| dataset.as_ref().clone());
    println!(
        "HIST update update_ms={update_ms:.1} groups_before={groups_before} groups_after={}",
        updated.list_column_groups().unwrap().len()
    );
}

#[tokio::test]
async fn dictionary_columns_survive_grouping() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dict_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("d", dict_type, true),
        ArrowField::new("x", DataType::Int32, true),
    ]));
    let mut batches = Vec::new();
    for fragment in 0..4 {
        let id: ArrayRef = Arc::new(Int32Array::from_iter_values(
            (0..ROWS as i32).map(|row| fragment * 100 + row),
        ));
        let keys = arrow_array::Int8Array::from_iter_values((0..ROWS as i8).map(|row| row % 3));
        let values = Arc::new(StringArray::from(vec!["a", "b", "c"]));
        let dictionary = Int8DictionaryArray::try_new(keys, values).unwrap();
        let x: ArrayRef = Arc::new(Int32Array::from_iter_values(
            (0..ROWS as i32).map(|row| row * 2),
        ));
        batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![id, Arc::new(dictionary), x],
        )
        .unwrap()));
    }
    let reader = RecordBatchIterator::new(batches, schema);
    // A dictionary-typed schema keeps the single-file write path, so create
    // records the definitions with one all-column root file. Later writes to
    // this grouped table are refused because a dictionary write cannot be
    // split per group (see column_group_m6b_guards.rs).
    let dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(1),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.manifest().column_manifests.len(), 3);

    // Schema sharding is not used for dictionaries, and the table still opens.
    let mut dataset = Dataset::open(uri).await.unwrap();
    dataset
        .update_config([("lance.column_groups.shard_schema", "true")])
        .await
        .unwrap();
    let reopened = Dataset::open(uri).await.unwrap();

    let batch = reopened
        .scan()
        .project(&["d"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let column = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int8DictionaryArray>()
        .expect("dictionary column");
    assert_eq!(column.len(), 4 * ROWS);
    let keys = column.keys();
    let values = column
        .values()
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("dictionary values");
    assert_eq!(values.value(keys.value(0) as usize), "a");
    assert_eq!(values.value(keys.value(1) as usize), "b");
}

#[tokio::test]
async fn append_and_compaction_write_grouped_fragments() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_grouped(uri, 64, FRAGMENTS).await;
    let groups = dataset.manifest().column_manifests.len();
    assert_eq!(groups, 8);
    let definitions_before = dataset.manifest().column_groups.clone();

    // An append to a grouped table writes one file per group as well.
    let arrow_schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let columns = (0..64)
        .map(|column| {
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS as i32).map(|row| column * 7 + row),
            )) as ArrayRef
        })
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(arrow_schema.clone(), columns).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], arrow_schema);
    let version_before_append = dataset.version_id();
    dataset.append(reader, None).await.unwrap();
    assert_eq!(
        dataset.version_id(),
        version_before_append + 1,
        "an append publishes exactly one version"
    );
    assert_eq!(dataset.manifest().column_groups, definitions_before);
    let appended = dataset
        .manifest()
        .fragments
        .iter()
        .max_by_key(|fragment| fragment.id)
        .unwrap();
    assert_eq!(appended.files.len(), groups);

    // Compaction rewrites fragments through the grouped writer: the rewritten
    // ones stay one file per group, no file spans groups, and the definitions,
    // ids and bases do not change.
    let version_before_compact = dataset.version_id();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: ROWS * 4,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    // A compaction that rewrites fragments publishes upstream compaction's two
    // versions: the fragment-id reservation (`ReserveFragments`), then the
    // `Rewrite` that already writes one file per group. The layout assertions
    // below pin that both versions leave the groups unchanged.
    let compact_versions = dataset.version_id() - version_before_compact;
    assert_eq!(
        compact_versions, 2,
        "compaction publishes the fragment-id reservation and the rewrite"
    );
    let reserve = dataset
        .read_transaction_by_version(version_before_compact + 1)
        .await
        .unwrap()
        .expect("the reservation version carries a transaction");
    let rewrite = dataset
        .read_transaction_by_version(version_before_compact + 2)
        .await
        .unwrap()
        .expect("the rewrite version carries a transaction");
    assert_eq!(
        (reserve.operation.name(), rewrite.operation.name()),
        ("ReserveFragments", "Rewrite"),
        "compaction publishes the fragment-id reservation and the rewrite"
    );
    assert_eq!(
        dataset.manifest().column_groups,
        definitions_before,
        "compaction must not split, merge or rebase a group"
    );
    let definitions = &dataset.manifest().column_groups;
    let owners = top_level_owner_map(&dataset.schema().fields);
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(
            fragment.files.len(),
            groups,
            "fragment {} must hold one file per group",
            fragment.id
        );
        for file in &fragment.files {
            let tops = file_top_level_fields(file, &owners).expect("known fields");
            let matching: Vec<_> = definitions
                .iter()
                .filter(|definition| {
                    tops.iter()
                        .all(|field| definition.field_ids.contains(field))
                })
                .collect();
            assert_eq!(
                matching.len(),
                1,
                "file {:?} spans column groups",
                file.path
            );
            assert_eq!(
                tops.len(),
                matching[0].field_ids.len(),
                "file {:?} must cover exactly its group's fields",
                file.path
            );
            assert_eq!(
                file.base_id, matching[0].base_id,
                "file {:?} left its group's base",
                file.path
            );
        }
    }

    let previous = dataset
        .checkout_version(version_before_compact)
        .await
        .unwrap();
    assert_eq!(
        previous.count_rows(None).await.unwrap(),
        (FRAGMENTS + 1) * ROWS
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.count_rows(None).await.unwrap(),
        (FRAGMENTS + 1) * ROWS
    );
}

// Measurement output is the point of this test.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn grouped_manifest_roundtrips_and_shrinks_root() {
    let grouped_dir = tempfile::tempdir().unwrap();
    let plain_dir = tempfile::tempdir().unwrap();
    let grouped_uri = grouped_dir.path().to_str().unwrap();
    let plain_uri = plain_dir.path().to_str().unwrap();

    let grouped = build(grouped_uri, true).await;
    let plain = build(plain_uri, false).await;

    // The full in-memory manifest must be identical to the plain one.
    assert_eq!(file_signature(&grouped), file_signature(&plain));
    assert!(!grouped.manifest().column_manifests.is_empty());

    // Reopen: this forces the root + group manifests through the read path and
    // reassembles them before the caller sees a manifest.
    let reopened = Dataset::open(grouped_uri).await.unwrap();
    assert_eq!(file_signature(&reopened), file_signature(&plain));
    assert_eq!(
        single_column_values(&reopened, "label_17").await,
        single_column_values(&plain, "label_17").await
    );
    assert_eq!(
        single_column_values(&reopened, "col_3").await,
        single_column_values(&plain, "col_3").await
    );

    let grouped_versions = reopened.versions().await.unwrap();
    let plain_versions = plain.versions().await.unwrap();
    let root_bytes = grouped_versions.last().unwrap().manifest_size.unwrap_or(0);
    let plain_bytes = plain_versions.last().unwrap().manifest_size.unwrap_or(0);
    let group_bytes = reopened
        .manifest()
        .column_manifests
        .iter()
        .filter_map(|reference| reference.manifest_size)
        .sum::<u64>();
    let group_count = reopened.manifest().column_manifests.len();

    let location = reopened.manifest_location().clone();
    let root_pb = lance_table::io::manifest::read_manifest_proto(
        reopened.table_state.storage.as_ref(),
        &location.path,
        location.size,
    )
    .await
    .unwrap();
    let plain_location = plain.manifest_location().clone();
    let plain_pb = lance_table::io::manifest::read_manifest_proto(
        plain.table_state.storage.as_ref(),
        &plain_location.path,
        plain_location.size,
    )
    .await
    .unwrap();
    let root_pb_len = root_pb.encoded_len();
    let plain_pb_len = plain_pb.encoded_len();

    println!(
        "COLUMN_GROUPS root_pb={root_pb_len} plain_pb={plain_pb_len} root_object={root_bytes} plain_object={plain_bytes} groups={group_bytes} groups_count={group_count}"
    );
    assert!(group_bytes > 0);
    assert!(group_count > 1);
    for reference in &reopened.manifest().column_manifests {
        let path = std::path::Path::new(grouped_uri).join(&reference.manifest_path);
        assert!(
            path.is_file(),
            "group manifest {} must live at its dataset-relative path",
            reference.manifest_path
        );
    }
    assert!(
        root_pb_len * 2 < plain_pb_len,
        "grouped root protobuf {root_pb_len} should be less than half of plain {plain_pb_len}"
    );
    // The object size also carries the inline transaction at this fixture size;
    // it still has to be smaller than the plain manifest object.
    assert!(
        root_bytes < plain_bytes,
        "grouped root object {root_bytes} should be smaller than plain {plain_bytes}"
    );
    assert!(
        root_bytes * 10 < plain_bytes,
        "the delta transaction should keep the grouped manifest object an order of \
         magnitude smaller ({root_bytes} vs {plain_bytes})"
    );
}

/// Compaction keeps the persisted groups: the grouped writer already emits one
/// file per group, so the rewrite needs no repair commit. It publishes upstream
/// compaction's fragment-id reservation version and rewrite version, with the
/// definitions, ids and bases unchanged.
// Measurement output is the point of this test.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn compaction_keeps_groups_and_writes_one_file_per_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build(uri, true).await;
    let expected = single_column_values(&dataset, "col_3").await;
    let definitions_before = dataset.manifest().column_groups.clone();
    let version_before = dataset.version_id();

    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    // A compaction that rewrites fragments publishes upstream compaction's two
    // versions: the fragment-id reservation (`ReserveFragments`), then the
    // `Rewrite` that already writes one file per group. The layout assertions
    // below pin that both versions leave the groups unchanged.
    let compact_versions = dataset.version_id() - version_before;
    assert_eq!(
        compact_versions, 2,
        "compaction publishes the fragment-id reservation and the rewrite"
    );
    let reserve = dataset
        .read_transaction_by_version(version_before + 1)
        .await
        .unwrap()
        .expect("the reservation version carries a transaction");
    let rewrite = dataset
        .read_transaction_by_version(version_before + 2)
        .await
        .unwrap()
        .expect("the rewrite version carries a transaction");
    assert_eq!(
        (reserve.operation.name(), rewrite.operation.name()),
        ("ReserveFragments", "Rewrite"),
        "compaction publishes the fragment-id reservation and the rewrite"
    );
    assert_eq!(
        dataset.manifest().column_groups,
        definitions_before,
        "compaction must not split, merge or rebase a group"
    );

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(single_column_values(&reopened, "col_3").await, expected);
    assert_eq!(reopened.manifest().column_groups, definitions_before);
    let definitions = &reopened.manifest().column_groups;
    let total_files: usize = reopened
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.files.len())
        .sum();
    println!(
        "COLUMN_GROUP_COMPACT groups_after={} files={total_files}",
        definitions.len()
    );
    assert_eq!(
        reopened.manifest().fragments.len(),
        1,
        "default compaction merges every fragment"
    );
    assert_eq!(
        total_files,
        definitions.len(),
        "one file per group after compaction"
    );
    let owners = top_level_owner_map(&reopened.schema().fields);
    for fragment in reopened.manifest().fragments.iter() {
        assert_eq!(fragment.files.len(), definitions.len());
        for file in &fragment.files {
            let tops = file_top_level_fields(file, &owners).expect("known fields");
            let matching: Vec<_> = definitions
                .iter()
                .filter(|definition| {
                    tops.iter()
                        .all(|field| definition.field_ids.contains(field))
                })
                .collect();
            assert_eq!(matching.len(), 1, "file should belong to exactly one group");
            assert_eq!(
                tops.len(),
                matching[0].field_ids.len(),
                "file {} must cover exactly its group's fields",
                file.path
            );
            assert_eq!(file.base_id, matching[0].base_id);
        }
    }
    let previous = reopened.checkout_version(version_before).await.unwrap();
    assert_eq!(
        previous.count_rows(None).await.unwrap(),
        FRAGMENTS * ROWS,
        "the version before compaction stays readable"
    );
}

// Measurement output is the point of this test.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn compact_files_consolidates_files_within_a_column_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    // One base group of eight columns plus a named label group that receives
    // one appended column per call, leaving eight files per fragment in that
    // group until compaction consolidates them.
    let mut dataset = write_grouped(uri, 8, FRAGMENTS).await;
    for index in 0..8 {
        let column = format!("label_{index:02}");
        dataset
            .add_columns_with_groups(
                NewColumnTransform::SqlExpressions(vec![(column.clone(), "col_0".to_string())]),
                None,
                None,
                ColumnGroupSpec {
                    key: ColumnGroupKey {
                        name: "labels".to_string(),
                        version: "v1".to_string(),
                    },
                    mode: ColumnGroupWriteMode::Ensure,
                    columns: vec![column],
                    base_id: None,
                },
            )
            .await
            .unwrap();
    }
    let expected = single_column_values(&dataset, "label_07").await;
    let groups_before: Vec<Vec<i32>> = dataset
        .manifest()
        .column_groups
        .iter()
        .map(|definition| definition.field_ids.clone())
        .collect();
    let files_before = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.files.len())
        .max()
        .unwrap();
    assert!(
        files_before > groups_before.len(),
        "fixture should have several files per group per fragment"
    );
    let definitions_before = dataset.manifest().column_groups.clone();
    let version_id_before_compact = dataset.version_id();
    let version_before = dataset.versions().await.unwrap().pop().unwrap();
    let manifest_before = version_before.manifest_size.unwrap_or(0);
    let group_before: u64 = dataset
        .manifest()
        .column_manifests
        .iter()
        .filter_map(|reference| reference.manifest_size)
        .sum();
    let projected_before = ProjectedDataset::open(uri, &["label_07"]).await.unwrap();
    let projected_before_bytes = projected_before
        .dataset()
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot()
        .read_bytes;

    // A target of one row leaves every fragment above the row target, so the
    // plan holds no rewrite tasks and the only work is group consolidation.
    let options = CompactionOptions {
        target_rows_per_fragment: 1,
        max_data_files_per_column_group: Some(8),
        ..Default::default()
    };
    let metrics = compact_files(&mut dataset, options.clone(), None)
        .await
        .unwrap();
    assert!(metrics.files_removed > 0);
    assert_eq!(
        dataset.version_id(),
        version_id_before_compact + 1,
        "consolidation publishes one data-replacement version and keeps the groups"
    );
    assert_eq!(
        dataset.manifest().column_groups,
        definitions_before,
        "consolidation must not split, merge or rebase a group"
    );

    let files_after = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.files.len())
        .max()
        .unwrap();
    let version_after = dataset.versions().await.unwrap().pop().unwrap();
    let manifest_after = version_after.manifest_size.unwrap_or(0);
    let group_after: u64 = dataset
        .manifest()
        .column_manifests
        .iter()
        .filter_map(|reference| reference.manifest_size)
        .sum();
    let projected_after = ProjectedDataset::open(uri, &["label_07"]).await.unwrap();
    let projected_after_bytes = projected_after
        .dataset()
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot()
        .read_bytes;
    println!(
        "COLUMN_GROUP_CONSOLIDATE files_before={files_before} files_after={files_after} \
         added={} removed={} group_before={group_before} group_after={group_after} \
         manifest_before={manifest_before} manifest_after={manifest_after} \
         projected_before={projected_before_bytes} projected_after={projected_after_bytes}",
        metrics.files_added, metrics.files_removed
    );
    assert!(group_after < group_before);
    assert!(projected_after_bytes < projected_before_bytes);
    assert_eq!(
        files_after,
        groups_before.len(),
        "each group should hold one file per fragment after consolidation"
    );
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() == groups_before.len()),
        "every fragment keeps one file per group after consolidation"
    );
    let groups_after: Vec<Vec<i32>> = dataset
        .manifest()
        .column_groups
        .iter()
        .map(|definition| definition.field_ids.clone())
        .collect();
    assert_eq!(
        groups_before, groups_after,
        "group definitions must not change"
    );
    assert_eq!(single_column_values(&dataset, "label_07").await, expected);
    let owners = top_level_owner_map(&dataset.schema().fields);
    let definitions = &dataset.manifest().column_groups;
    for fragment in dataset.manifest().fragments.iter() {
        for file in &fragment.files {
            let tops = file_top_level_fields(file, &owners).expect("known fields");
            let matching: Vec<_> = definitions
                .iter()
                .filter(|definition| {
                    tops.iter()
                        .all(|field| definition.field_ids.contains(field))
                })
                .collect();
            assert_eq!(matching.len(), 1, "file {} spans column groups", file.path);
            assert_eq!(tops.len(), matching[0].field_ids.len());
            assert_eq!(file.base_id, matching[0].base_id);
        }
    }
    let previous = dataset
        .checkout_version(version_id_before_compact)
        .await
        .unwrap();
    assert_eq!(
        single_column_values(&previous, "label_07").await,
        expected,
        "the version before consolidation stays readable"
    );
    assert_eq!(previous.manifest().column_groups, definitions_before);

    // A second pass has nothing left to consolidate.
    let again = compact_files(&mut dataset, options, None).await.unwrap();
    assert_eq!(again.files_added, 0);
    assert_eq!(again.files_removed, 0);
}

#[tokio::test]
async fn compact_files_respects_column_group_consolidation_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build(uri, true).await;
    let files_before = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.files.len())
        .max()
        .unwrap();

    // Eight files per group is below a threshold of sixteen; nothing moves.
    let options = CompactionOptions {
        target_rows_per_fragment: 1,
        max_data_files_per_column_group: Some(16),
        ..Default::default()
    };
    let metrics = compact_files(&mut dataset, options, None).await.unwrap();
    assert_eq!(metrics.files_added, 0);
    assert_eq!(metrics.files_removed, 0);
    assert_eq!(
        dataset
            .manifest()
            .fragments
            .iter()
            .map(|fragment| fragment.files.len())
            .max()
            .unwrap(),
        files_before
    );

    // `None` disables consolidation entirely.
    let options = CompactionOptions {
        target_rows_per_fragment: 1,
        max_data_files_per_column_group: None,
        ..Default::default()
    };
    let metrics = compact_files(&mut dataset, options, None).await.unwrap();
    assert_eq!(metrics.files_added, 0);
}

// Measurement output is the point of this test.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn regroup_splits_oversized_base_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    // 16 base columns in one explicit group, plus four anonymous label
    // groups (high-water mark 4). An explicit plan splits the base group into
    // two without moving rows:
    // * the retained half keeps the source id and its anonymous key;
    // * the new half gets a fresh id above the high-water mark, not the
    //   smallest field id (8) the legacy regroup derived.
    let mut dataset = build_explicit_base_group(uri, 16, 4, FRAGMENTS).await;
    let base_id = dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.field_ids.len() == 16)
        .expect("the explicit 16-column group stays whole")
        .group_id;
    let high_water = dataset
        .manifest()
        .max_column_group_id
        .expect("four label groups have allocated ids");
    assert!(high_water >= 4);
    let version_before = dataset.version_id();
    let left_ids: Vec<i32> = (0..8)
        .map(|index| dataset.schema().field(&format!("col_{index}")).unwrap().id)
        .collect();
    let min_new_field_id = dataset.schema().field("col_8").unwrap().id;
    let left: Vec<String> = (0..8).map(|index| format!("col_{index}")).collect();
    let right: Vec<String> = (8..16).map(|index| format!("col_{index}")).collect();
    let values = single_column_values(&dataset, "col_15").await;

    let request = RegroupColumnGroupsRequest {
        source_groups: vec![base_id],
        groups: vec![
            RegroupGroup::retain(base_id, left),
            RegroupGroup::new(right).with_key("split_base", "v1"),
        ],
    };
    let metrics = dataset
        .regroup_column_groups(request)
        .await
        .unwrap()
        .unwrap();
    println!(
        "COLUMN_GROUP_REGROUP fragments={} added={} removed={}",
        metrics.fragments, metrics.files_added, metrics.files_removed,
    );
    assert_eq!(metrics.fragments, FRAGMENTS);
    assert!(metrics.files_added > 0);
    assert_eq!(dataset.version_id(), version_before + 1);
    assert_eq!(dataset.manifest().max_column_group_id, Some(high_water + 1));
    let groups = dataset.list_column_groups().unwrap();
    let retained = groups
        .iter()
        .find(|group| group.group_id == base_id)
        .expect("the retained half keeps the source group id");
    assert_eq!(
        retained.field_ids, left_ids,
        "the retained half keeps the first eight base columns"
    );
    let split = groups
        .iter()
        .find(|group| group.name.as_deref() == Some("split_base"))
        .expect("the new half is minted with its explicit key");
    assert_eq!(
        split.group_id,
        high_water + 1,
        "a new group gets the next high-water id"
    );
    assert_ne!(
        split.group_id, min_new_field_id as u32,
        "the new group must not reuse the smallest member field id"
    );
    assert!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .all(|definition| definition.field_ids.len() <= 8),
        "no group stays wider than the explicit target width"
    );

    // The previous version still reads its original 16-column group.
    let previous = dataset.checkout_version(version_before).await.unwrap();
    assert!(
        previous
            .manifest()
            .column_groups
            .iter()
            .any(|definition| definition.group_id == base_id && definition.field_ids.len() == 16)
    );
    assert_eq!(single_column_values(&previous, "col_15").await, values);

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(single_column_values(&reopened, "col_15").await, values);
    assert!(
        reopened
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() >= 6),
        "two split halves plus four label groups"
    );
}

// Measurement output is the point of this test.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn grouped_version_refresh_reads_less_than_plain() {
    let grouped_dir = tempfile::tempdir().unwrap();
    let plain_dir = tempfile::tempdir().unwrap();
    let grouped_uri = grouped_dir.path().to_str().unwrap();
    let plain_uri = plain_dir.path().to_str().unwrap();
    build(grouped_uri, true).await;
    build(plain_uri, false).await;

    let mut grouped_reader = Dataset::open(grouped_uri).await.unwrap();
    let mut plain_reader = Dataset::open(plain_uri).await.unwrap();
    let mut grouped_writer = Dataset::open(grouped_uri).await.unwrap();
    let mut plain_writer = Dataset::open(plain_uri).await.unwrap();

    for writer in [&mut grouped_writer, &mut plain_writer] {
        writer
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![(
                    "refresh_col".to_string(),
                    "col_0".to_string(),
                )]),
                None,
                None,
            )
            .await
            .unwrap();
    }

    grouped_reader
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental();
    grouped_reader.checkout_latest().await.unwrap();
    let grouped_read = grouped_reader
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental()
        .read_bytes;

    plain_reader
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental();
    plain_reader.checkout_latest().await.unwrap();
    let plain_read = plain_reader
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental()
        .read_bytes;

    println!("COLUMN_GROUP_REFRESH_READ grouped={grouped_read} plain={plain_read}");
    assert!(
        grouped_read < plain_read,
        "grouped refresh read {grouped_read} should be smaller than plain {plain_read}"
    );
}

// Measurement output is the point of this test.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn add_column_reuses_unchanged_group_objects() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build(uri, true).await;

    let before = dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect::<std::collections::HashMap<_, _>>();

    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![(
                "label_final".to_string(),
                "col_0".to_string(),
            )]),
            None,
            None,
        )
        .await
        .unwrap();

    let after = dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect::<std::collections::HashMap<_, _>>();
    let reused = before
        .iter()
        .filter(|(group_id, path)| after.get(group_id) == Some(path))
        .count();
    println!(
        "COLUMN_GROUP_REUSE before={} after={} reused={reused}",
        before.len(),
        after.len()
    );
    assert!(
        reused >= before.len() - 1,
        "adding one column should rewrite at most one existing group"
    );

    // Reopen and make sure the reused paths still resolve to full data.
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        single_column_values(&reopened, "label_final").await,
        single_column_values(&dataset, "label_final").await
    );
}

#[tokio::test]
async fn batch_add_columns_writes_one_file_per_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    // Eight base columns fill one group; the next sixteen columns form two
    // more groups of eight.
    let mut dataset = build_sized(uri, true, 8, 0, FRAGMENTS).await;
    let before = dataset.manifest().column_groups.clone();
    let high_water_before = dataset.manifest().max_column_group_id;
    let expected = single_column_values(&dataset, "col_0").await;

    let expressions = (0..16)
        .map(|index| (format!("batch_{index:02}"), "col_0".to_string()))
        .collect::<Vec<_>>();
    dataset
        .add_columns_with_group_mode(
            NewColumnTransform::SqlExpressions(expressions),
            None,
            None,
            ColumnGroupMode::Fixed(8),
        )
        .await
        .unwrap();

    let definitions = dataset.manifest().column_groups.clone();
    assert_eq!(definitions.len(), 3, "base group plus two batch groups");
    for definition in &definitions {
        assert_eq!(definition.field_ids.len(), 8);
    }
    // The base group is untouched; the two new groups are anonymous root
    // groups allocated from the high-water mark.
    assert_eq!(
        definitions[0], before[0],
        "the existing group must not change"
    );
    let high_water = high_water_before.unwrap_or(0);
    for (offset, definition) in definitions[1..].iter().enumerate() {
        assert!(
            definition.name.is_empty() && definition.version.is_empty(),
            "plain add mints anonymous groups"
        );
        assert_eq!(
            definition.base_id, None,
            "plain add groups live at the root"
        );
        assert_eq!(definition.group_id, high_water + 1 + offset as u32);
    }
    assert_eq!(dataset.manifest().max_column_group_id, Some(high_water + 2));

    // The sixteen new columns span two groups. A single file would span both
    // and stay in the root; the writer must emit one file per group instead.
    let fragment = &dataset.manifest().fragments[0];
    assert_eq!(
        fragment.files.len(),
        3,
        "one base file plus one file per batch group"
    );
    for file in &fragment.files {
        let matching = definitions
            .iter()
            .filter(|definition| {
                file.fields
                    .iter()
                    .all(|field| definition.field_ids.contains(field))
            })
            .count();
        assert_eq!(matching, 1, "each file must belong to exactly one group");
    }
    // Every batch column lands in one of those files.
    for index in [0usize, 7, 8, 15] {
        assert_eq!(
            single_column_values(&dataset, &format!("batch_{index:02}")).await,
            expected
        );
    }

    // Reopening reassembles the split files.
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(single_column_values(&reopened, "batch_15").await, expected);
    assert_eq!(reopened.manifest().column_manifests.len(), 3);
}

#[tokio::test]
async fn create_dataset_derives_column_group_pack_size() {
    fn wide_batch(columns: usize) -> (RecordBatch, Arc<ArrowSchema>) {
        let fields = (0..columns)
            .map(|idx| ArrowField::new(format!("c{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>();
        let schema = Arc::new(ArrowSchema::new(fields));
        let arrays = (0..columns)
            .map(|idx| Arc::new(Int32Array::from(vec![idx as i32; 4])) as ArrayRef)
            .collect::<Vec<_>>();
        (
            RecordBatch::try_new(schema.clone(), arrays).unwrap(),
            schema,
        )
    }

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (batch, schema) = wide_batch(64);
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            column_groups: ColumnGroupMode::Auto,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // 64 top-level columns target 8 groups, so the derived width is 8, and
    // creation applies it to the initial all-column files.
    assert_eq!(
        dataset.manifest().column_groups_pack_size().unwrap(),
        Some(8)
    );
    assert_eq!(dataset.manifest().column_manifests.len(), 8);
    assert!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .all(|definition| definition.field_ids.len() <= 8)
    );

    let fixed_dir = tempfile::tempdir().unwrap();
    let fixed_uri = fixed_dir.path().to_str().unwrap();
    let (batch, schema) = wide_batch(64);
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        fixed_uri,
        Some(WriteParams {
            column_groups: ColumnGroupMode::Fixed(16),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(
        dataset.manifest().column_groups_pack_size().unwrap(),
        Some(16)
    );
}

// Measurement output is the point of this test.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn sharded_schema_roundtrips_and_projects() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build(uri, true).await;
    let expected = single_column_values(&dataset, "label_17").await;
    let schema_fields = dataset.schema().fields.len();
    let before_len = lance_table::format::pb::Manifest::from(dataset.manifest()).encoded_len();

    // The same commit that enables sharding moves the field definitions into
    // the group objects and leaves only the ordered directory in the root.
    dataset
        .update_config([("lance.column_groups.shard_schema", "true")])
        .await
        .unwrap();
    let after_len = lance_table::format::pb::Manifest::from(dataset.manifest()).encoded_len();
    println!(
        "COLUMN_GROUP_SHARD schema_fields={schema_fields} manifest_before={before_len} \
         manifest_after={after_len}"
    );
    assert!(after_len < before_len);

    // The root-only view carries no schema, only the directory.
    let lazy = Dataset::open_lazy(uri).await.unwrap();
    let root = lazy.dataset().manifest();
    assert_ne!(root.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
    assert_ne!(root.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
    assert!(root.schema.fields.is_empty());
    assert_eq!(root.schema_directory.len(), schema_fields);
    assert!(root.directory_field_id("label_17").is_some());

    // Eager open rebuilds the full schema from the group shards.
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.schema().fields.len(), schema_fields);
    assert_eq!(single_column_values(&reopened, "label_17").await, expected);

    // Projection-scoped open loads only the projected group's schema.
    let projected = ProjectedDataset::open(uri, &["label_17"]).await.unwrap();
    assert_eq!(projected.schema().fields.len(), 1);
    assert_eq!(
        projected.count_rows().await.unwrap(),
        reopened.count_rows(None).await.unwrap()
    );
    let projected_values = projected
        .scan(&["label_17"])
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .into_iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    assert_eq!(projected_values, expected);

    // Lazy scan resolves the name through the directory, then assembles only
    // the projected schema.
    let lazy_values = lazy
        .scan(&["label_17"])
        .await
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .into_iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    assert_eq!(lazy_values, expected);

    // A later commit keeps the root sharded and the assembled schema complete.
    let mut reopened = Dataset::open(uri).await.unwrap();
    reopened
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![(
                "after_shard".to_string(),
                "col_0".to_string(),
            )]),
            None,
            None,
        )
        .await
        .unwrap();
    let after = Dataset::open(uri).await.unwrap();
    assert_eq!(after.schema().fields.len(), schema_fields + 1);
    assert_eq!(
        single_column_values(&after, "after_shard").await,
        single_column_values(&after, "col_0").await
    );
    let lazy_after = Dataset::open_lazy(uri).await.unwrap();
    assert!(lazy_after.dataset().manifest().schema.fields.is_empty());
    assert_ne!(
        lazy_after.dataset().manifest().reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        0
    );

    // Maintenance rewrites keep the sharded layout and the assembled schema.
    let mut compacted = Dataset::open(uri).await.unwrap();
    compact_files(
        &mut compacted,
        CompactionOptions {
            target_rows_per_fragment: 1,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let after_compact = Dataset::open(uri).await.unwrap();
    assert_eq!(after_compact.schema().fields.len(), schema_fields + 1);
    assert_eq!(
        single_column_values(&after_compact, "label_17").await,
        expected
    );
    let lazy_compact = Dataset::open_lazy(uri).await.unwrap();
    assert!(lazy_compact.dataset().manifest().schema.fields.is_empty());

    // Dropping a column removes it from the directory and from the groups.
    let mut after_compact = Dataset::open(uri).await.unwrap();
    after_compact.drop_columns(&["label_00"]).await.unwrap();
    let after_drop = Dataset::open(uri).await.unwrap();
    assert!(after_drop.schema().field("label_00").is_none());
    assert_eq!(after_drop.schema().fields.len(), schema_fields);
    assert_eq!(
        single_column_values(&after_drop, "label_17").await,
        expected
    );
}

#[tokio::test]
async fn sharded_schema_preserves_struct_columns() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build(uri, true).await;
    dataset
        .update_config([("lance.column_groups.shard_schema", "true")])
        .await
        .unwrap();
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![(
                "s".to_string(),
                "named_struct('a', col_0, 'b', col_1)".to_string(),
            )]),
            None,
            None,
        )
        .await
        .unwrap();

    // The struct's children must survive the group-manifest field
    // serialization; otherwise assembly would produce a leaf-only schema.
    let reopened = Dataset::open(uri).await.unwrap();
    let field = reopened.schema().field("s").expect("struct column");
    assert_eq!(field.children.len(), 2);
    assert_eq!(reopened.schema().fields.len(), 33);

    let lazy = Dataset::open_lazy(uri).await.unwrap();
    assert!(lazy.dataset().manifest().directory_field_id("s").is_some());
}

fn nested_schema() -> ArrowSchema {
    ArrowSchema::new(vec![
        ArrowField::new("c0", DataType::Int32, true),
        ArrowField::new("c1", DataType::Int32, true),
        ArrowField::new(
            "s",
            DataType::Struct(arrow_schema::Fields::from(vec![
                ArrowField::new("a", DataType::Int32, true),
                ArrowField::new("b", DataType::Int32, true),
            ])),
            true,
        ),
        ArrowField::new(
            "l",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
            true,
        ),
    ])
}

fn nested_batch(rows: usize) -> RecordBatch {
    let schema = Arc::new(nested_schema());
    let c0: ArrayRef = Arc::new(Int32Array::from_iter_values(0..rows as i32));
    let c1: ArrayRef = Arc::new(Int32Array::from_iter_values(
        (0..rows as i32).map(|v| v * 10),
    ));
    let a = Int32Array::from_iter_values((0..rows as i32).map(|v| v * 2));
    let b = Int32Array::from_iter_values((0..rows as i32).map(|v| v * 3));
    let s = StructArray::new(
        arrow_schema::Fields::from(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]),
        vec![Arc::new(a) as ArrayRef, Arc::new(b) as ArrayRef],
        None,
    );
    let values = Arc::new(Int32Array::from_iter_values(0..(rows * 2) as i32)) as ArrayRef;
    let l = ListArray::new(
        Arc::new(ArrowField::new("item", DataType::Int32, true)),
        OffsetBuffer::from_lengths(std::iter::repeat_n(2, rows)),
        values,
        None,
    );
    RecordBatch::try_new(schema, vec![c0, c1, Arc::new(s), Arc::new(l)]).unwrap()
}

async fn write_nested(uri: &str, column_groups: ColumnGroupMode) -> Dataset {
    let batch = nested_batch(ROWS * 4);
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

fn assert_same_batches(actual: &RecordBatch, expected: &RecordBatch) {
    assert_eq!(actual.num_rows(), expected.num_rows());
    assert_eq!(actual.num_columns(), expected.num_columns());
    for (actual, expected) in actual.columns().iter().zip(expected.columns()) {
        assert_eq!(actual.to_data(), expected.to_data());
    }
}

#[tokio::test]
async fn create_with_nested_schema_groups_the_nested_columns() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = write_nested(uri, ColumnGroupMode::Fixed(2)).await;
    let expected = dataset.scan().try_into_batch().await.unwrap();
    drop(dataset);

    let reopened = Dataset::open(uri).await.unwrap();
    let manifest = reopened.manifest();
    assert!(!manifest.column_manifests.is_empty());
    assert_eq!(reopened.schema().field("s").unwrap().children.len(), 2);

    // Every top-level field, nested ones included, belongs to exactly one group.
    let mut grouped: Vec<i32> = manifest
        .column_groups
        .iter()
        .flat_map(|definition| definition.field_ids.iter().copied())
        .collect();
    grouped.sort_unstable();
    let mut top_level: Vec<i32> = reopened
        .schema()
        .fields
        .iter()
        .map(|field| field.id)
        .collect();
    top_level.sort_unstable();
    assert_eq!(grouped, top_level);
    assert!(
        manifest
            .column_groups
            .iter()
            .all(|definition| definition.field_ids.len() <= 2),
        "the fixed width should cap each group"
    );

    // The initial write is one file per fragment covering every column, so
    // nothing may stay in the persisted root once groups are derived from the
    // files. `open_lazy` exposes the root without reassembling the groups.
    let lazy = Dataset::open_lazy(uri).await.unwrap();
    let root = lazy.dataset().manifest();
    assert!(
        root.fragments
            .iter()
            .all(|fragment| fragment.files.is_empty()),
        "nested columns must move into their groups, not stay in the root"
    );
    assert_eq!(root.column_manifests.len(), 2);

    let actual = reopened.scan().try_into_batch().await.unwrap();
    assert_same_batches(&actual, &expected);

    // A projection of the struct reads the struct's group only.
    let projected = ProjectedDataset::open(uri, &["s"]).await.unwrap();
    let batch = projected
        .scan(&["s"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.column(0).to_data(), expected.column(2).to_data());
}

#[tokio::test]
async fn sharded_nested_table_reopens_and_projects() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = write_nested(uri, ColumnGroupMode::Fixed(2)).await;
    let expected = dataset.scan().try_into_batch().await.unwrap();
    drop(dataset);

    let mut dataset = Dataset::open(uri).await.unwrap();
    dataset
        .update_config([("lance.column_groups.shard_schema", "true")])
        .await
        .unwrap();
    // Commit once more so the storage split writes the sharded root.
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("c2".to_string(), "c0 + 1".to_string())]),
            None,
            None,
        )
        .await
        .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    let struct_field = reopened.schema().field("s").expect("struct column");
    assert_eq!(struct_field.children.len(), 2);
    assert!(reopened.schema().field("l").is_some());

    let manifest = reopened.manifest();
    assert!(!manifest.column_manifests.is_empty());
    // The sharded root carries one directory entry per top-level field.
    assert_eq!(
        manifest.schema_directory.len(),
        reopened.schema().fields.len()
    );
    assert!(
        manifest
            .schema_directory
            .iter()
            .any(|(name, _)| name == "s")
    );

    let actual = reopened
        .scan()
        .project(&["c0", "c1", "s", "l"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_same_batches(&actual, &expected);
}

#[tokio::test]
async fn compact_files_consolidates_nested_column_groups() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_nested(uri, ColumnGroupMode::Fixed(4)).await;
    let expected = dataset.scan().try_into_batch().await.unwrap();

    // Two struct backfills are placed in the same explicit group (`Ensure`
    // creates it for the first call and appends the second), so that group
    // ends with two files per fragment until compaction merges them. A plain
    // `add_columns` would never fill the group created by the first call.
    let nested_spec = || ColumnGroupSpec {
        key: ColumnGroupKey {
            name: "nested_extra".to_string(),
            version: "v1".to_string(),
        },
        mode: ColumnGroupWriteMode::Ensure,
        columns: Vec::new(),
        base_id: None,
    };
    for column in ["s2", "s3"] {
        dataset
            .add_columns_with_groups(
                NewColumnTransform::SqlExpressions(vec![(
                    column.to_string(),
                    "named_struct('a', c0, 'b', c1)".to_string(),
                )]),
                None,
                None,
                nested_spec(),
            )
            .await
            .unwrap();
    }
    let files_before = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.files.len())
        .max()
        .unwrap_or(0);
    assert_eq!(
        files_before, 3,
        "two appends put one file each in the group"
    );

    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1,
            max_data_files_per_column_group: Some(2),
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        metrics.files_removed > 0,
        "the nested group was consolidated"
    );

    let group_count = dataset.manifest().column_manifests.len();
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() == group_count),
        "each fragment should hold one file per column group"
    );

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.schema().field("s2").unwrap().children.len(), 2);
    let actual = reopened
        .scan()
        .project(&["c0", "c1", "s", "l"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_same_batches(&actual, &expected);
}

#[tokio::test]
async fn compaction_keeps_an_oversized_group_instead_of_splitting_it() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    // The base columns form one explicit group of 16 columns, wider than the
    // width an explicit regroup later splits to.
    let mut dataset = build_explicit_base_group(uri, 16, 0, FRAGMENTS).await;
    let expected = dataset.scan().try_into_batch().await.unwrap();

    // The base group is an explicit 16-column group; only an explicit regroup
    // may split it. The two added columns share one explicit group, so that
    // group holds two files per fragment (a plain add would mint one anonymous
    // group per call).
    let extra_spec = |column: &str| ColumnGroupSpec {
        key: ColumnGroupKey {
            name: "extra".to_string(),
            version: "v1".to_string(),
        },
        mode: ColumnGroupWriteMode::Ensure,
        columns: vec![column.to_string()],
        base_id: None,
    };
    for column in ["e1", "e2"] {
        dataset
            .add_columns_with_groups(
                NewColumnTransform::SqlExpressions(vec![(column.to_string(), "col_0".into())]),
                None,
                None,
                extra_spec(column),
            )
            .await
            .unwrap();
    }
    let widest = |dataset: &Dataset| {
        dataset
            .manifest()
            .column_groups
            .iter()
            .map(|definition| definition.field_ids.len())
            .max()
            .unwrap_or(0)
    };
    assert_eq!(
        widest(&dataset),
        16,
        "the explicit base group holds 16 columns"
    );
    let definitions_before_compact = dataset.manifest().column_groups.clone();
    let version_before_compact = dataset.version_id();

    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1,
            max_data_files_per_column_group: Some(2),
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(metrics.files_removed > 0);
    assert_eq!(
        widest(&dataset),
        16,
        "routine compaction must not split the explicit base group"
    );
    assert_eq!(
        dataset.version_id(),
        version_before_compact + 1,
        "compaction publishes one version; it keeps the groups without a repair commit"
    );
    assert_eq!(
        dataset.manifest().column_groups,
        definitions_before_compact,
        "routine compaction must not split, merge or rebase a group"
    );
    let owners = top_level_owner_map(&dataset.schema().fields);
    let definitions = &dataset.manifest().column_groups;
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(
            fragment.files.len(),
            2,
            "fragment {} keeps its base-group and extra-group files",
            fragment.id
        );
        for file in &fragment.files {
            let tops = file_top_level_fields(file, &owners).expect("known fields");
            let matching: Vec<_> = definitions
                .iter()
                .filter(|definition| {
                    tops.iter()
                        .all(|field| definition.field_ids.contains(field))
                })
                .collect();
            assert_eq!(matching.len(), 1, "file {} spans column groups", file.path);
            assert_eq!(tops.len(), matching[0].field_ids.len());
            assert_eq!(file.base_id, matching[0].base_id);
        }
    }

    // An explicit regroup is allowed to split it down to the target width.
    let base_group = dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.field_ids.len() == 16)
        .expect("the anchored base group holds all 16 base columns");
    let extra_group = dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.name.as_deref() == Some("extra"))
        .expect("the extra group survives compaction");
    let high_water_before_regroup = dataset.manifest().max_column_group_id;
    let version_before_regroup = dataset.version_id();
    let base_group_id = base_group.group_id;
    let base_columns: Vec<String> = (0..16).map(|index| format!("col_{index}")).collect();
    let mut request = RegroupColumnGroupsRequest::new();
    request.source_groups.push(base_group.group_id);
    for (position, chunk) in base_columns.chunks(4).enumerate() {
        if position == 0 {
            request
                .groups
                .push(RegroupGroup::retain(base_group.group_id, chunk.to_vec()));
        } else {
            request.groups.push(RegroupGroup::new(chunk.to_vec()));
        }
    }
    dataset
        .regroup_column_groups(request)
        .await
        .unwrap()
        .unwrap();
    assert!(
        widest(&dataset) <= 4,
        "explicit regroup splits the oversized group"
    );
    assert_eq!(
        dataset.version_id(),
        version_before_regroup + 1,
        "the explicit regroup commits one version"
    );
    assert!(
        dataset.manifest().max_column_group_id > high_water_before_regroup,
        "the split mints new group ids above the high-water mark"
    );
    let groups_after = dataset.list_column_groups().unwrap();
    assert_eq!(
        groups_after.len(),
        5,
        "four split chunks plus the extra group"
    );
    let retained = groups_after
        .iter()
        .find(|group| group.group_id == base_group_id)
        .expect("the retained chunk keeps the source group id");
    assert_eq!(
        retained.field_ids.len(),
        4,
        "the retained chunk keeps 4 fields"
    );
    let extra_after = groups_after
        .iter()
        .find(|group| group.group_id == extra_group.group_id)
        .expect("the extra group keeps its identity");
    assert_eq!(extra_after.field_ids, extra_group.field_ids);
    assert_eq!(extra_after.name.as_deref(), Some("extra"));
    let definitions = &dataset.manifest().column_groups;
    let owners = top_level_owner_map(&dataset.schema().fields);
    for fragment in dataset.manifest().fragments.iter() {
        for file in &fragment.files {
            let tops = file_top_level_fields(file, &owners).expect("known fields");
            let matching: Vec<_> = definitions
                .iter()
                .filter(|definition| {
                    tops.iter()
                        .all(|field| definition.field_ids.contains(field))
                })
                .collect();
            assert_eq!(matching.len(), 1, "file {} spans column groups", file.path);
            assert_eq!(tops.len(), matching[0].field_ids.len());
            assert_eq!(file.base_id, matching[0].base_id);
        }
    }
    let previous = dataset
        .checkout_version(version_before_regroup)
        .await
        .unwrap();
    assert!(
        previous
            .manifest()
            .column_groups
            .iter()
            .any(|definition| definition.field_ids.len() == 16),
        "the version before the explicit split keeps the anchored group"
    );

    let reopened = Dataset::open(uri).await.unwrap();
    let actual = reopened
        .scan()
        .project(&["col_0", "col_15", "e1", "e2"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(actual.num_rows(), expected.num_rows());
}

#[tokio::test]
async fn all_null_columns_get_a_group_before_schema_sharding() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build(uri, true).await;

    // An all-null column is metadata-only: no fragment holds a file for it, so
    // its group is an explicit empty (S2) definition rather than something a
    // split could derive from the physical layout.
    let null_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "nn",
        DataType::Int32,
        true,
    )]));
    dataset
        .add_columns(NewColumnTransform::AllNulls(null_schema), None, None)
        .await
        .unwrap();

    // Schema sharding requires every top-level field to belong to a group; the
    // all-null column's S2 definition already covers it.
    dataset
        .update_config([("lance.column_groups.shard_schema", "true")])
        .await
        .unwrap();
    // A data commit under sharding must keep every field covered by a group.
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("extra".to_string(), "col_0".to_string())]),
            None,
            None,
        )
        .await
        .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    let null_field = reopened.schema().field("nn").expect("null column").id;
    let grouped: HashSet<i32> = reopened
        .manifest()
        .column_groups
        .iter()
        .flat_map(|definition| definition.field_ids.iter().copied())
        .collect();
    assert!(
        grouped.contains(&null_field),
        "every top-level field needs a group once the schema is sharded"
    );

    let batches = reopened
        .scan()
        .project(&["nn"])
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let total: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    let nulls: usize = batches
        .iter()
        .map(|batch| batch.column(0).null_count())
        .sum();
    assert_eq!(total, nulls, "the column reads back as all nulls");
}

#[tokio::test]
async fn delete_and_drop_on_grouped_dataset_keep_refs() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build(uri, true).await;
    let before = dataset.count_rows(None).await.unwrap();
    dataset.delete("col_0 = 0").await.unwrap();
    let after = dataset.count_rows(None).await.unwrap();
    assert!(after < before, "delete should remove rows");

    let mut reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.count_rows(None).await.unwrap(), after);
    assert!(!reopened.manifest().column_manifests.is_empty());
    let label_field = reopened.schema().field("label_00").unwrap().id;
    let values = single_column_values(&reopened, "label_17").await;

    reopened.drop_columns(&["label_00"]).await.unwrap();
    let reopened = Dataset::open(uri).await.unwrap();
    assert!(reopened.schema().field("label_00").is_none());
    assert!(
        reopened
            .manifest()
            .column_groups
            .iter()
            .all(|definition| !definition.field_ids.contains(&label_field))
    );
    assert_eq!(single_column_values(&reopened, "label_17").await, values);
}

#[tokio::test]
async fn append_with_regroup_option_keeps_group_files() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build(uri, true).await;
    let definitions_before = dataset.manifest().column_groups.clone();
    let arrow_schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let columns = (0..arrow_schema.fields().len())
        .map(|_| Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef)
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(arrow_schema.clone(), columns).unwrap();

    // Automatic regrouping is gone: appending with the legacy flag to a grouped
    // table is refused before any data is written.
    let version_before = dataset.version_id();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], arrow_schema);
    let error = dataset
        .append(
            reader,
            Some(WriteParams {
                regroup_column_groups: true,
                ..Default::default()
            }),
        )
        .await
        .expect_err("automatic regrouping must be refused on a grouped table");
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(
        error.to_string().contains("RegroupColumnGroupsRequest"),
        "{error}"
    );
    assert_eq!(
        dataset.version_id(),
        version_before,
        "a refused append must publish nothing"
    );

    // A plain append still writes one file per group through the grouped
    // writer; groups are kept and nothing is regrouped implicitly.
    let arrow_schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let columns = (0..arrow_schema.fields().len())
        .map(|_| Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef)
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(arrow_schema.clone(), columns).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], arrow_schema);
    dataset.append(reader, None).await.unwrap();
    assert_eq!(dataset.version_id(), version_before + 1);
    assert_eq!(
        dataset.manifest().column_groups,
        definitions_before,
        "a plain append must not change the persisted groups"
    );
    let definitions = &dataset.manifest().column_groups;
    assert_eq!(definitions.len(), 25);
    let owners = top_level_owner_map(&dataset.schema().fields);
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(
            fragment.files.len(),
            definitions.len(),
            "one file per persisted group: base group plus 24 label groups"
        );
        for file in &fragment.files {
            let tops = file_top_level_fields(file, &owners).expect("known fields");
            let matching: Vec<_> = definitions
                .iter()
                .filter(|definition| {
                    tops.iter()
                        .all(|field| definition.field_ids.contains(field))
                })
                .collect();
            assert_eq!(matching.len(), 1, "file {} spans column groups", file.path);
            assert_eq!(tops.len(), matching[0].field_ids.len());
            assert_eq!(file.base_id, matching[0].base_id);
        }
    }

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.manifest().column_groups, definitions_before);
    assert!(
        reopened
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() >= 25),
        "one file per persisted group: base group plus 24 label groups"
    );
}

#[tokio::test]
async fn overwrite_with_explicit_specs_rebuilds_groups() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = build(uri, true).await;
    let old_definitions = dataset.manifest().column_groups.clone();
    let old_high_water = dataset
        .manifest()
        .max_column_group_id
        .expect("a grouped table has a high-water mark");
    let old_version = dataset.version_id();
    let old_refs: Vec<(u32, String)> = dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect();
    assert!(!old_definitions.is_empty());
    assert_eq!(old_refs.len(), old_definitions.len());
    assert_eq!(old_high_water as usize + 1, old_definitions.len());
    drop(dataset);

    // Overwrite the full schema (8 base columns + 24 labels) with four explicit
    // anonymous root groups of eight top-level columns each. The old layout and
    // its regroup option are gone: the explicit specs are the whole new layout.
    let full = Dataset::open(uri).await.unwrap();
    let arrow_schema = Arc::new(ArrowSchema::from(full.schema()));
    let column_names: Vec<String> = arrow_schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    assert_eq!(column_names.len(), 32);
    let columns = (0..column_names.len())
        .map(|column| {
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS).map(|row| (5000 + column * 10 + row) as i32),
            )) as ArrayRef
        })
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(arrow_schema.clone(), columns).unwrap();
    let specs = column_names
        .chunks(8)
        .map(|chunk| CreateColumnGroupSpec {
            name: None,
            version: None,
            columns: chunk.to_vec(),
            base_id: None,
        })
        .collect::<Vec<_>>();
    assert_eq!(specs.len(), 4);
    let reader = RecordBatchIterator::new(vec![Ok(batch)], arrow_schema);
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            column_group_specs: specs,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    let manifest = reopened.manifest();
    assert_eq!(manifest.column_groups.len(), 4);
    let new_ids: Vec<u32> = manifest
        .column_groups
        .iter()
        .map(|definition| definition.group_id)
        .collect();
    assert_eq!(
        new_ids,
        (old_high_water + 1..=old_high_water + 4).collect::<Vec<_>>(),
        "new groups take ids above the retained high-water mark"
    );
    assert_eq!(manifest.max_column_group_id, Some(old_high_water + 4));
    assert!(
        new_ids
            .iter()
            .all(|id| !old_definitions.iter().any(|old| old.group_id == *id)),
        "an overwritten group must not reuse an old group id"
    );

    // Members follow the specs: eight top-level columns per group, in order.
    let new_field_ids: HashMap<&str, i32> = reopened
        .schema()
        .fields
        .iter()
        .map(|field| (field.name.as_str(), field.id))
        .collect();
    for (group, chunk) in manifest.column_groups.iter().zip(column_names.chunks(8)) {
        let expected: Vec<i32> = chunk
            .iter()
            .map(|name| new_field_ids[name.as_str()])
            .collect();
        assert_eq!(group.field_ids, expected);
        assert_eq!(group.base_id, None);
    }
    assert!(
        new_field_ids.values().all(|id| *id > 31),
        "the reset mints fresh field ids above the old high-water mark"
    );

    // New refs point at new group objects; old refs are gone.
    assert_eq!(manifest.column_manifests.len(), 4);
    for reference in &manifest.column_manifests {
        assert!(!reference.manifest_path.is_empty());
        assert!(reference.manifest_size.is_some());
        assert!(new_ids.contains(&reference.group_id));
    }
    let old_paths: HashSet<&str> = old_refs.iter().map(|(_, path)| path.as_str()).collect();
    assert!(
        manifest
            .column_manifests
            .iter()
            .all(|reference| !old_paths.contains(reference.manifest_path.as_str()))
    );
    for group_id in &new_ids {
        let object = read_group_object(&reopened, *group_id).await;
        assert_eq!(object.group_id, *group_id);
        assert_eq!(object.fragments.len(), 1);
        assert!(!object.fragments[0].files.is_empty());
    }

    // One file per group per fragment; the data is the rewritten rows.
    assert_eq!(manifest.fragments.len(), 1);
    assert_eq!(manifest.fragments[0].files.len(), 4);
    let expected_column = |name: &str| -> Vec<i32> {
        let index = column_names
            .iter()
            .position(|column| column == name)
            .unwrap();
        (0..ROWS)
            .map(|row| (5000 + index * 10 + row) as i32)
            .collect()
    };
    assert_eq!(
        single_column_values(&reopened, "col_1").await,
        expected_column("col_1")
    );
    assert_eq!(
        single_column_values(&reopened, "label_00").await,
        expected_column("label_00")
    );

    // The old version keeps its own definitions, refs and data.
    let historical = Dataset::open(uri)
        .await
        .unwrap()
        .checkout_version(old_version)
        .await
        .unwrap();
    assert_eq!(historical.manifest().column_groups, old_definitions);
    assert_eq!(
        historical.manifest().max_column_group_id,
        Some(old_high_water)
    );
    let historical_refs: Vec<(u32, String)> = historical
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect();
    assert_eq!(historical_refs, old_refs);
    assert_eq!(historical.manifest().fragments.len(), FRAGMENTS);
}

// Measurement output is the point of this test.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn concurrent_add_columns_retry_keeps_both() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    build(uri, true).await;

    let mut left = Dataset::open(uri).await.unwrap();
    let mut right = Dataset::open(uri).await.unwrap();
    let groups_before = left.manifest().column_groups.len();
    let left_add = left.add_columns(
        NewColumnTransform::SqlExpressions(vec![(
            "concurrent_left".to_string(),
            "col_0".to_string(),
        )]),
        None,
        None,
    );
    let right_add = right.add_columns(
        NewColumnTransform::SqlExpressions(vec![(
            "concurrent_right".to_string(),
            "col_0".to_string(),
        )]),
        None,
        None,
    );
    let (left_result, right_result) = tokio::join!(left_add, right_add);
    println!(
        "COLUMN_GROUP_CONCURRENT left_ok={} right_ok={}",
        left_result.is_ok(),
        right_result.is_ok()
    );
    assert!(
        left_result.is_ok() || right_result.is_ok(),
        "at least one concurrent add should commit: {left_result:?} / {right_result:?}"
    );

    // The loser sees a retryable conflict; a client retries against the latest
    // version. Both columns must survive and the group layout must stay valid.
    let mut latest = Dataset::open(uri).await.unwrap();
    if latest.schema().field("concurrent_left").is_none() {
        latest
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![(
                    "concurrent_left".to_string(),
                    "col_0".to_string(),
                )]),
                None,
                None,
            )
            .await
            .unwrap();
    }
    if latest.schema().field("concurrent_right").is_none() {
        latest
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![(
                    "concurrent_right".to_string(),
                    "col_0".to_string(),
                )]),
                None,
                None,
            )
            .await
            .unwrap();
    }

    let reopened = Dataset::open(uri).await.unwrap();
    assert!(reopened.schema().field("concurrent_left").is_some());
    assert!(reopened.schema().field("concurrent_right").is_some());
    assert!(!reopened.manifest().column_manifests.is_empty());
    // Both commits allocated group ids from the same high-water lineage without
    // colliding: each new column owns its own anonymous root group, ids are
    // unique and the high-water mark is the largest allocated id.
    let definitions = &reopened.manifest().column_groups;
    assert_eq!(
        definitions.len(),
        groups_before + 2,
        "each retried add must mint one group"
    );
    let mut ids: Vec<u32> = definitions
        .iter()
        .map(|definition| definition.group_id)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), definitions.len(), "group ids must be unique");
    assert_eq!(reopened.manifest().max_column_group_id, ids.last().copied());
    for (column, expected_id) in [
        (
            "concurrent_left",
            reopened.schema().field("concurrent_left").unwrap().id,
        ),
        (
            "concurrent_right",
            reopened.schema().field("concurrent_right").unwrap().id,
        ),
    ] {
        let definition = definitions
            .iter()
            .find(|definition| definition.field_ids.contains(&expected_id))
            .unwrap_or_else(|| panic!("{column} must be owned by a group"));
        assert_eq!(definition.field_ids, vec![expected_id], "{column} group");
        assert!(definition.name.is_empty() && definition.version.is_empty());
        assert_eq!(definition.base_id, None);
        let object = read_group_object(&reopened, definition.group_id).await;
        assert_eq!(object.field_ids, definition.field_ids);
    }
    assert_eq!(
        single_column_values(&reopened, "concurrent_left").await,
        single_column_values(&reopened, "concurrent_right").await
    );
}

#[tokio::test]
#[ignore = "large wide-table benchmark; run explicitly with --ignored"]
// Measurement output is the point of this benchmark.
#[allow(clippy::print_stdout)]
async fn large_wide_table_metrics() {
    let grouped_dir = tempfile::tempdir().unwrap();
    let plain_dir = tempfile::tempdir().unwrap();
    let grouped_uri = grouped_dir.path().to_str().unwrap();
    let plain_uri = plain_dir.path().to_str().unwrap();
    let grouped = build_sized(grouped_uri, true, 512, 32, 64).await;
    let plain = build_sized(plain_uri, false, 512, 32, 64).await;

    let plain_version = plain.versions().await.unwrap().pop().unwrap();
    let grouped_version = grouped.versions().await.unwrap().pop().unwrap();
    let root_object = grouped_version.manifest_size.unwrap_or(0);
    let plain_object = plain_version.manifest_size.unwrap_or(0);
    let group_count = grouped.manifest().column_manifests.len();
    let group_bytes: u64 = grouped
        .manifest()
        .column_manifests
        .iter()
        .filter_map(|reference| reference.manifest_size)
        .sum();
    println!(
        "COLUMN_GROUP_LARGE root_object={root_object} plain_object={plain_object} groups={group_bytes} group_count={group_count}"
    );
    assert!(group_count > 1);
    // At 512 base columns the root still carries the O(columns) schema and the
    // root transaction, so use a looser bound than the 32-column fixture.
    assert!(
        root_object * 3 < plain_object,
        "large fixture root {root_object} vs plain {plain_object}"
    );
}

/// Break the persisted root manifest into its O(columns) and O(fragments)
/// parts, and compare a full open with a projection-scoped open.
///
/// This is the measurement behind "schema sharding": once the schema dominates
/// the root, moving field definitions into the group objects is what makes a
/// narrow read cheap. Run explicitly:
///
/// ```text
/// cargo test -p lance --lib root_metadata_composition -- --ignored --nocapture
/// ```
#[tokio::test]
#[ignore = "metadata composition measurement; run explicitly with --ignored --nocapture"]
// Measurement output is the point of this benchmark.
#[allow(clippy::print_stdout)]
async fn root_metadata_composition() {
    for (base_columns, fragments) in [(512usize, 64usize), (1024, 64)] {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let mut dataset = build_sized(uri, true, base_columns, 32, fragments).await;

        let version = dataset.versions().await.unwrap().pop().unwrap();
        let root_object = version.manifest_size.unwrap_or(0);
        let manifest = dataset.manifest();
        let pb = lance_table::format::pb::Manifest::from(manifest);
        let pb_total = pb.encoded_len();
        let fields_bytes: usize = pb.fields.iter().map(|field| field.encoded_len()).sum();
        let schema_metadata_bytes: usize = pb
            .schema_metadata
            .iter()
            .map(|(key, value)| key.len() + value.len())
            .sum();
        let fragment_bytes: usize = pb
            .fragments
            .iter()
            .map(|fragment| fragment.encoded_len())
            .sum();
        let ref_bytes: usize = pb
            .column_manifests
            .iter()
            .map(|reference| reference.encoded_len())
            .sum();
        let config_bytes: usize = pb
            .config
            .iter()
            .map(|(key, value)| key.len() + value.len())
            .sum();
        let group_count = manifest.column_manifests.len();
        let group_bytes: u64 = manifest
            .column_manifests
            .iter()
            .filter_map(|reference| reference.manifest_size)
            .sum();

        let full = Dataset::open(uri).await.unwrap();
        let full_bytes = full
            .table_state
            .storage
            .as_ref()
            .io_stats_snapshot()
            .read_bytes;
        let projected = ProjectedDataset::open(uri, &["label_00"]).await.unwrap();
        let projected_bytes = projected
            .dataset()
            .table_state
            .storage
            .as_ref()
            .io_stats_snapshot()
            .read_bytes;

        // The root-only manifest (no group reassembly) is what every open pays
        // for before it can start loading groups.
        let lazy = Dataset::open_lazy(uri).await.unwrap();
        let root_pb = lance_table::format::pb::Manifest::from(lazy.dataset().manifest());
        let root_total = root_pb.encoded_len();
        let root_fields: usize = root_pb.fields.iter().map(|field| field.encoded_len()).sum();
        let root_fragments: usize = root_pb
            .fragments
            .iter()
            .map(|fragment| fragment.encoded_len())
            .sum();
        let root_refs: usize = root_pb
            .column_manifests
            .iter()
            .map(|reference| reference.encoded_len())
            .sum();
        let root_files: usize = root_pb
            .fragments
            .iter()
            .map(|fragment| fragment.files.len())
            .sum();

        println!(
            "ROOT_COMPOSITION columns={} fragments={fragments} root_object={root_object} \
             pb_total={pb_total} fields={fields_bytes} schema_metadata={schema_metadata_bytes} \
             fragments_pb={fragment_bytes} refs={ref_bytes} config={config_bytes} \
             group_count={group_count} group_bytes={group_bytes} \
             full_open={full_bytes} projected_open={projected_bytes} \
             root_pb_total={root_total} root_fields={root_fields} \
             root_fragments={root_fragments} root_refs={root_refs} root_files={root_files}",
            base_columns + 32
        );

        // Measure the same fixture after consolidating group files, then with
        // the field definitions sharded into the group objects. Only the
        // 544-column case keeps the run short.
        if base_columns == 512 {
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 1,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            let projected = ProjectedDataset::open(uri, &["label_00"]).await.unwrap();
            let projected_consolidated = projected
                .dataset()
                .table_state
                .storage
                .as_ref()
                .io_stats_snapshot()
                .read_bytes;
            println!(
                "ROOT_COMPOSITION_CONSOLIDATED columns=544 projected_open={projected_consolidated}"
            );

            dataset
                .update_config([("lance.column_groups.shard_schema", "true")])
                .await
                .unwrap();
            let version = dataset.versions().await.unwrap().pop().unwrap();
            let root_object = version.manifest_size.unwrap_or(0);
            let lazy = Dataset::open_lazy(uri).await.unwrap();
            let root_pb = lance_table::format::pb::Manifest::from(lazy.dataset().manifest());
            let root_pb_len = root_pb.encoded_len();
            let full = Dataset::open(uri).await.unwrap();
            let full_sharded = full
                .table_state
                .storage
                .as_ref()
                .io_stats_snapshot()
                .read_bytes;
            let projected = ProjectedDataset::open(uri, &["label_00"]).await.unwrap();
            let projected_sharded = projected
                .dataset()
                .table_state
                .storage
                .as_ref()
                .io_stats_snapshot()
                .read_bytes;
            println!(
                "ROOT_COMPOSITION_SHARDED_CONSOLIDATED columns=544 root_object={root_object} \
                 root_pb={root_pb_len} full_open={full_sharded} projected_open={projected_sharded}"
            );
        }
    }
}

// Measurement output is the point of this test.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn lazy_open_defers_groups_until_a_scan() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    build(uri, true).await;

    let full = Dataset::open(uri).await.unwrap();
    let full_bytes = full
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot()
        .read_bytes;
    let expected = single_column_values(&full, "label_17").await;

    let lazy = Dataset::open_lazy(uri).await.unwrap();
    let via_builder = crate::dataset::builder::DatasetBuilder::from_uri(uri)
        .load_lazy()
        .await
        .unwrap();
    assert_eq!(via_builder.version(), lazy.version());
    let open_bytes = lazy
        .dataset()
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot()
        .read_bytes;
    assert_eq!(
        lazy.count_rows().await.unwrap(),
        full.count_rows(None).await.unwrap()
    );

    let scanner = lazy.scan(&["label_17"]).await.unwrap();
    let batches = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let values = batches
        .into_iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    assert_eq!(values, expected);

    let outside_filter = lazy
        .scan_with_filter(&["label_17"], "label_00 = 0")
        .await
        .unwrap()
        .try_into_stream()
        .await;
    assert!(
        outside_filter.is_err(),
        "a lazy filter outside the scan projection must fail at planning"
    );

    let scanned_bytes = lazy
        .dataset()
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot()
        .read_bytes;
    let filtered = lazy
        .scan_with_filter(&["label_17"], "label_17 >= 0")
        .await
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        filtered.iter().map(|batch| batch.num_rows()).sum::<usize>(),
        values.len()
    );

    println!("COLUMN_GROUP_LAZY full={full_bytes} open={open_bytes} scanned={scanned_bytes}");
    assert!(
        open_bytes * 2 < full_bytes,
        "lazy open read {open_bytes} bytes, full open read {full_bytes}"
    );
    assert!(
        scanned_bytes < full_bytes,
        "lazy scan read {scanned_bytes} bytes, full open read {full_bytes}"
    );
}

// Measurement output is the point of this test.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn projected_open_reads_only_the_needed_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    build(uri, true).await;

    let full = Dataset::open(uri).await.unwrap();
    let full_bytes = full
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot()
        .read_bytes;
    let expected = single_column_values(&full, "label_17").await;

    let projected = ProjectedDataset::open(uri, &["label_17"]).await.unwrap();
    let projected_bytes = projected
        .dataset()
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot()
        .read_bytes;
    assert_eq!(
        projected.count_rows().await.unwrap(),
        full.count_rows(None).await.unwrap()
    );

    let scanner = projected.scan(&["label_17"]).unwrap();
    let batches = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let values = batches
        .into_iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    assert_eq!(values, expected);
    assert!(projected.scan(&["label_00"]).is_err());
    let outside_filter = projected
        .scan(&["label_17"])
        .unwrap()
        .filter("label_00 = 0")
        .unwrap()
        .try_into_stream()
        .await;
    assert!(
        outside_filter.is_err(),
        "a filter on a non-projected column must fail at planning"
    );
    println!("COLUMN_GROUP_PROJECTED full={full_bytes} projected={projected_bytes}");
    assert!(
        projected_bytes * 2 < full_bytes,
        "projection open read {projected_bytes} bytes, full open read {full_bytes}"
    );
}

#[tokio::test]
async fn projected_load_through_builder_is_projection_scoped() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = build(uri, true).await;
    let version = dataset.manifest().version;
    let expected = single_column_values(&dataset, "label_17").await;

    let full = Dataset::open(uri).await.unwrap();
    let full_bytes = full
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot()
        .read_bytes;

    // The builder form is the configurable entry point (version, session,
    // storage options), so a projected view does not have to go through
    // `ProjectedDataset::open` and lose those settings.
    let projected = crate::dataset::builder::DatasetBuilder::from_uri(uri)
        .with_version(version)
        .load_projected(&["label_17"])
        .await
        .unwrap();
    let projected_bytes = projected
        .dataset()
        .table_state
        .storage
        .as_ref()
        .io_stats_snapshot()
        .read_bytes;

    assert!(projected_bytes < full_bytes);
    assert_eq!(projected.dataset().manifest().version, version);

    let batches = projected
        .scan_with_filter(&["label_17"], "label_17 >= 0")
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let values = batches
        .into_iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    assert_eq!(values, expected);

    // A filter on a column outside the projection must not resolve. The
    // scanner parses the SQL eagerly but resolves columns during planning, so
    // the failure surfaces when the stream is built (same contract as
    // `ProjectedDataset::scan` + `filter`).
    let outside = projected
        .scan_with_filter(&["label_17"], "label_00 = 0")
        .expect("SQL parse should succeed");
    assert!(
        outside.try_into_stream().await.is_err(),
        "a filter on a non-projected column must fail before planning"
    );
}

#[tokio::test]
async fn index_and_filter_on_grouped_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build(uri, true).await;
    dataset
        .create_index(
            &["col_0"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    assert!(!reopened.manifest().column_manifests.is_empty());
    let batches = reopened
        .scan()
        .filter("col_0 = 0")
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert!(rows > 0, "the indexed filter should return rows");
}

#[tokio::test]
async fn restore_grouped_version_roundtrips() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build(uri, true).await;
    let v1 = dataset.version().version;
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![(
                "restore_extra".to_string(),
                "col_0".to_string(),
            )]),
            None,
            None,
        )
        .await
        .unwrap();

    let mut old = dataset.checkout_version(v1).await.unwrap();
    old.restore().await.unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    assert!(reopened.schema().field("restore_extra").is_none());
    assert!(!reopened.manifest().column_manifests.is_empty());
}

#[tokio::test]
async fn branch_of_grouped_dataset_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build(uri, true).await;
    let error = dataset
        .create_branch("grouped-branch", 1, None)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("column-group"),
        "unexpected error: {error}"
    );
}

#[tokio::test]
async fn grouped_dataset_root_is_droppable() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = build(uri, true).await;
    crate::dataset::validate_dataset_root_for_drop(
        dataset.table_state.storage.as_ref(),
        &dataset.table_state.base,
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn cleanup_keeps_column_group_data_files() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = build(uri, true).await;
    let latest = dataset.version().version;
    let expected = single_column_values(&dataset, "label_17").await;

    // A fake orphan from a failed commit: no manifest references it, so cleanup
    // may delete it once `delete_unverified` is set.
    let live_ref = dataset.manifest().column_manifests[0].manifest_path.clone();
    let live_path = resolve_column_manifest_path(&dataset.table_state.base, &live_ref);
    let bytes = dataset
        .table_state
        .storage
        .read_one_all(&live_path)
        .await
        .unwrap();
    let orphan_path = resolve_column_manifest_path(
        &dataset.table_state.base,
        "_column_manifests/zz/orphan.manifest",
    );
    dataset
        .table_state
        .storage
        .put(&orphan_path, &bytes)
        .await
        .unwrap();

    let policy = crate::dataset::cleanup::CleanupPolicy {
        before_version: Some(latest),
        delete_unverified: true,
        ..Default::default()
    };
    let stats = crate::dataset::cleanup::cleanup_old_versions(&dataset, policy)
        .await
        .unwrap();
    assert!(
        stats.column_manifests_removed > 0,
        "the orphan group manifest should be removed"
    );
    assert!(
        dataset
            .table_state
            .storage
            .stat(&orphan_path)
            .await
            .is_err(),
        "orphan group manifest should be gone"
    );

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(single_column_values(&reopened, "label_17").await, expected);
}

#[tokio::test]
async fn blob_v2_dataset_keeps_blob_files_in_the_root() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let blob_field = complete_blob_v2_field("blob", true);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("col_0", DataType::Int32, true),
        blob_field,
    ]));
    let blob = complete_blob_v2_array(
        (0..ROWS).map(|_| Some(b"hello".to_vec())).collect(),
        vec![None; ROWS],
        vec![None; ROWS],
        vec![None; ROWS],
        None,
    );
    let column = Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef;
    let batch = RecordBatch::try_new(schema.clone(), vec![column, blob]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: ROWS,
            // Create-time layout: the groupable column forms one group, while
            // the blob column stays ungrouped at the root.
            column_groups: ColumnGroupMode::Fixed(8),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![(
                "label_blob".to_string(),
                "col_0".to_string(),
            )]),
            None,
            None,
        )
        .await
        .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    assert!(!reopened.manifest().column_manifests.is_empty());
    assert_eq!(
        single_column_values(&reopened, "col_0").await,
        (0..ROWS as i32).collect::<Vec<_>>()
    );
    let blob_batch = reopened
        .scan()
        .project(&["blob"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(blob_batch.num_rows(), ROWS);
}

#[tokio::test]
async fn data_overlay_on_grouped_dataset_is_visible() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = build(uri, true).await;
    let original = single_column_values(&dataset, "label_17").await;
    let fragment_id = dataset.get_fragments()[0].id() as u64;
    let field_id = dataset.schema().field("label_17").unwrap().id;

    let overlay_schema = dataset.schema().project_by_ids(&[field_id], true);
    let path = dataset
        .table_state
        .base
        .clone()
        .join("data")
        .join("overlay.lance");
    let object_writer = dataset.table_state.storage.create(&path).await.unwrap();
    let mut writer = lance_file::versions::v2_1::create_writer(
        object_writer,
        overlay_schema,
        FileWriterOptions::default(),
    )
    .unwrap();
    writer
        .write_column(0, Arc::new(Int32Array::from(vec![999])) as ArrayRef)
        .await
        .unwrap();
    let summary = writer.finish().await.unwrap();
    let mut data_file =
        DataFile::new_unstarted("overlay.lance".to_string(), ConcreteFileVersion::V2_1);
    data_file.fields = vec![field_id].into();
    data_file.column_indices = vec![0].into();
    data_file.file_size_bytes = CachedFileSize::new(summary.size_bytes);

    let overlaid = Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset.clone())),
        Operation::DataOverlay {
            groups: vec![DataOverlayGroup {
                fragment_id,
                overlays: vec![DataOverlayFile {
                    data_file,
                    coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
                    committed_version: 0,
                }],
            }],
        },
        Some(dataset.version().version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap();
    assert!(!overlaid.manifest().column_manifests.is_empty());

    let reopened = Dataset::open(uri).await.unwrap();
    let mut expected = original;
    expected[0] = 999;
    assert_eq!(single_column_values(&reopened, "label_17").await, expected);
}

/// An update on a grouped table rewrites fragments through the grouped writer:
/// it publishes one version (the repair pass is a no-op), keeps every group's
/// id, members, key and base, leaves no cross-group file and keeps the previous
/// version readable.
#[tokio::test]
async fn update_on_grouped_dataset_keeps_refs() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = build(uri, true).await;
    let original = single_column_values(&dataset, "label_17").await;
    let expected = original
        .iter()
        .map(|value| value + 1000)
        .collect::<Vec<_>>();
    let definitions_before = dataset.manifest().column_groups.clone();
    let version_before = dataset.version_id();
    let rows_before = dataset.count_rows(None).await.unwrap();

    let updated = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
        .update_where("col_0 >= 0")
        .unwrap()
        .set("label_17", "label_17 + 1000")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    let updated = Arc::try_unwrap(updated).unwrap_or_else(|dataset| dataset.as_ref().clone());
    assert_eq!(
        updated.version_id(),
        version_before + 1,
        "a grouped update publishes one version; the repair pass is a no-op"
    );
    assert!(!updated.manifest().column_manifests.is_empty());
    assert_eq!(
        updated.manifest().column_groups,
        definitions_before,
        "an update must not change a group's id, members, key or base"
    );
    assert_eq!(updated.count_rows(None).await.unwrap(), rows_before);

    let definitions = &updated.manifest().column_groups;
    let owners = top_level_owner_map(&updated.schema().fields);
    for fragment in updated.manifest().fragments.iter() {
        assert_eq!(
            fragment.files.len(),
            definitions.len(),
            "fragment {} must hold one file per group after the update",
            fragment.id
        );
        for file in &fragment.files {
            let tops = file_top_level_fields(file, &owners).expect("known fields");
            let matching: Vec<_> = definitions
                .iter()
                .filter(|definition| {
                    tops.iter()
                        .all(|field| definition.field_ids.contains(field))
                })
                .collect();
            assert_eq!(
                matching.len(),
                1,
                "file {} spans column groups after the update",
                file.path
            );
            assert_eq!(
                tops.len(),
                matching[0].field_ids.len(),
                "file {} must cover exactly its group's fields",
                file.path
            );
            assert_eq!(file.base_id, matching[0].base_id);
        }
    }

    let previous = updated.checkout_version(version_before).await.unwrap();
    assert_eq!(
        single_column_values(&previous, "label_17").await,
        original,
        "the version before the update stays readable"
    );
    assert_eq!(previous.manifest().column_groups, definitions_before);

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(single_column_values(&reopened, "label_17").await, expected);
}

#[tokio::test]
async fn stable_row_ids_group_and_read() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let fields = (0..8)
        .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
        .collect::<Vec<_>>();
    let schema = Arc::new(ArrowSchema::new(fields));
    let columns = (0..8)
        .map(|column| {
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS).map(|row| (column * 10 + row) as i32),
            )) as ArrayRef
        })
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
            data_storage_version: Some(LanceFileVersion::Stable),
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(4),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![(
                "label_stable".to_string(),
                "col_3".to_string(),
            )]),
            None,
            None,
        )
        .await
        .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    assert!(reopened.manifest().uses_stable_row_ids());
    assert!(!reopened.manifest().column_manifests.is_empty());
    assert_eq!(
        single_column_values(&reopened, "col_3").await,
        single_column_values(&reopened, "label_stable").await
    );
}

#[tokio::test]
async fn manual_multifile_fragment_can_be_committed() {
    use lance_file::versions::v2_1;
    use lance_table::format::Fragment;

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = build(uri, true).await;
    let full_schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let mut columns = Vec::new();
    for (idx, field) in full_schema.fields().iter().enumerate() {
        let array: ArrayRef = match field.data_type() {
            DataType::Int32 => Arc::new(Int32Array::from_iter_values([idx as i32])),
            other => panic!("unexpected test column type {other:?}"),
        };
        columns.push(array);
    }
    let batch = RecordBatch::try_new(full_schema.clone(), columns).unwrap();

    let mut files = Vec::new();
    for (group_idx, definition) in dataset.manifest().column_groups.iter().enumerate() {
        let group_schema = dataset.schema().project_by_ids(&definition.field_ids, true);
        let arrow_schema = Arc::new(ArrowSchema::from(&group_schema));
        let arrays = definition
            .field_ids
            .iter()
            .map(|field_id| {
                let position = dataset
                    .schema()
                    .fields
                    .iter()
                    .position(|field| field.id == *field_id)
                    .unwrap();
                batch.column(position).clone()
            })
            .collect::<Vec<_>>();
        let group_batch = RecordBatch::try_new(arrow_schema, arrays).unwrap();

        let relative = format!("data/manual-group-{group_idx}.lance");
        let path = dataset.table_state.base.clone().join(relative.as_str());
        let object_writer = dataset.table_state.storage.create(&path).await.unwrap();
        let mut writer =
            v2_1::create_writer(object_writer, group_schema, FileWriterOptions::default()).unwrap();
        for (column_idx, array) in group_batch.columns().iter().enumerate() {
            writer
                .write_column(column_idx, array.clone())
                .await
                .unwrap();
        }
        let summary = writer.finish().await.unwrap();

        let mut data_file = DataFile::new_unstarted(relative, ConcreteFileVersion::V2_1);
        data_file.fields = definition.field_ids.clone().into();
        data_file.column_indices = (0..definition.field_ids.len() as i32)
            .collect::<Vec<_>>()
            .into();
        data_file.file_size_bytes = CachedFileSize::new(summary.size_bytes);
        files.push(data_file);
    }

    let mut fragment = Fragment::new(0);
    fragment.physical_rows = Some(1);
    fragment.files = files;
    let committed = Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset.clone())),
        Operation::Append {
            fragments: vec![fragment],
        },
        Some(dataset.version().version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap();
    assert!(!committed.manifest().column_manifests.is_empty());

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.count_rows(None).await.unwrap(),
        ROWS * FRAGMENTS + 1
    );
}

#[tokio::test]
async fn legacy_v1_files_group_and_read() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let fields = (0..8)
        .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
        .collect::<Vec<_>>();
    let schema = Arc::new(ArrowSchema::new(fields));
    let columns = (0..8)
        .map(|column| {
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS).map(|row| (column * 10 + row) as i32),
            )) as ArrayRef
        })
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            max_rows_per_file: ROWS,
            // Create-time layout: the legacy V1 all-column file spans the two
            // groups and stays at the root; the new column forms its own group.
            column_groups: ColumnGroupMode::Fixed(4),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("label_v1".to_string(), "col_3".to_string())]),
            None,
            None,
        )
        .await
        .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    assert!(!reopened.manifest().column_manifests.is_empty());
    assert_eq!(
        single_column_values(&reopened, "col_3").await,
        single_column_values(&reopened, "label_v1").await
    );
}

#[tokio::test]
async fn grouped_root_refuses_plain_manifest_reader() {
    // `read_manifest` must refuse a root that it cannot reassemble, rather than
    // returning a manifest whose grouped files look absent.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = build(uri, true).await;
    let location = dataset.manifest_location().clone();
    let err = lance_table::io::manifest::read_manifest(
        dataset.table_state.storage.as_ref(),
        &location.path,
        location.size,
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("column-group"),
        "unexpected error: {err}"
    );
}

/// A multi-group add-columns call writes each named group to its own base in
/// one commit and leaves every pre-existing group object untouched.
#[tokio::test]
async fn add_columns_creates_multiple_groups_atomically() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let base2_path = format!("file://{}", base2.path().display());

    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("multi-a".into()), false),
                BasePath::new(2, base2_path, Some("multi-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let version_before = dataset.version_id();
    let before = group_refs(&dataset);
    let definitions_before = dataset.manifest().column_groups.clone();
    let high_water_before = dataset.manifest().max_column_group_id;
    let refs_before = dataset.manifest().column_manifests.clone();
    let transforms = NewColumnTransform::SqlExpressions(vec![
        ("tl_red".to_string(), "col_0".to_string()),
        ("rain".to_string(), "col_1".to_string()),
    ]);
    dataset
        .add_columns_with_group_specs(
            transforms,
            None,
            None,
            vec![
                ColumnGroupSpec {
                    key: ColumnGroupKey {
                        name: "traffic_light".to_string(),
                        version: "v1".to_string(),
                    },
                    mode: ColumnGroupWriteMode::NewGeneration,
                    columns: vec!["tl_red".to_string()],
                    base_id: Some(1),
                },
                ColumnGroupSpec {
                    key: ColumnGroupKey {
                        name: "weather".to_string(),
                        version: "v1".to_string(),
                    },
                    mode: ColumnGroupWriteMode::NewGeneration,
                    columns: vec!["rain".to_string()],
                    base_id: Some(2),
                },
            ],
        )
        .await
        .unwrap();

    assert_eq!(
        dataset.version_id(),
        version_before + 1,
        "all groups must land in one atomic commit"
    );
    let after = group_refs(&dataset);
    assert_eq!(after.len(), before.len() + 2);
    let after_map: std::collections::HashMap<u32, (Vec<i32>, String)> = after
        .iter()
        .map(|(id, fields, path)| (*id, (fields.clone(), path.clone())))
        .collect();
    for (id, fields, path) in &before {
        let (new_fields, new_path) = after_map.get(id).unwrap();
        assert_eq!(fields, new_fields, "existing group {id} changed fields");
        assert_eq!(path, new_path, "existing group {id} changed object");
    }
    // Both new groups are allocated from the high-water mark in one commit,
    // and existing definitions stay byte-for-byte unchanged.
    let definitions_after = dataset.manifest().column_groups.clone();
    for old in &definitions_before {
        let new = definitions_after
            .iter()
            .find(|definition| definition.group_id == old.group_id)
            .unwrap_or_else(|| panic!("existing definition {old:?} disappeared"));
        assert_eq!(old, new, "existing definition {old:?} changed");
    }
    let high_water = high_water_before.unwrap_or(0);
    let mut new_ids: Vec<u32> = definitions_after
        .iter()
        .filter(|definition| !definitions_before.contains(definition))
        .map(|definition| definition.group_id)
        .collect();
    new_ids.sort_unstable();
    assert_eq!(new_ids, vec![high_water + 1, high_water + 2]);
    assert_eq!(dataset.manifest().max_column_group_id, Some(high_water + 2));
    assert!(
        dataset
            .manifest()
            .column_manifests
            .iter()
            .all(|reference| reference.has_indices == Some(false)),
        "the new groups carry no indices yet"
    );

    for (name, expected_base) in [("tl_red", 1), ("rain", 2)] {
        let (definition, reference) = group_for_field(&dataset, name);
        assert_eq!(definition.base_id, Some(expected_base), "{name} base");
        let (store, path) = crate::dataset::group_manifest_location(
            dataset.table_state.storage.as_ref(),
            &dataset.table_state.base,
            &dataset.manifest,
            reference,
        )
        .await
        .unwrap();
        let group = read_column_manifest_checked(
            store.as_ref(),
            &path,
            &reference.manifest_path,
            reference.manifest_size,
        )
        .await
        .unwrap();
        assert_eq!(group.fragments.len(), 2);
        for fragment in &group.fragments {
            assert_eq!(
                fragment.files.len(),
                1,
                "each group gets one file per fragment"
            );
            assert!(
                fragment
                    .files
                    .iter()
                    .all(|file| file.base_id == Some(expected_base)),
                "{name} files must live on base {expected_base}"
            );
        }
    }
    assert_eq!(
        refs_before.len() + 2,
        dataset.manifest().column_manifests.len()
    );

    let reopened = Dataset::open(uri).await.unwrap();
    let mut scan = reopened.scan();
    scan.project(&["tl_red", "rain"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_columns(), 2);
    assert_eq!(batch.num_rows(), 2 * ROWS);
}

/// The per-ref index hint lets commit bookkeeping skip group manifests that
/// cannot own index metadata. Delete those objects outright: the lookup must
/// not try to open them.
#[tokio::test]
async fn group_index_hint_skips_unindexed_group_manifest_reads() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert!(!dataset.manifest().column_manifests.is_empty());
    assert!(
        dataset
            .manifest()
            .column_manifests
            .iter()
            .all(|reference| reference.has_indices == Some(false)),
        "an index-free grouped dataset must mark every group as index-free"
    );

    for reference in dataset.manifest().column_manifests.clone() {
        let (store, path) = crate::dataset::group_manifest_location(
            dataset.table_state.storage.as_ref(),
            &dataset.table_state.base,
            &dataset.manifest,
            &reference,
        )
        .await
        .unwrap();
        store.as_ref().delete(&path).await.unwrap();
    }

    let previous = crate::dataset::read_group_indices_for_commit(
        dataset.table_state.storage.as_ref(),
        &dataset.table_state.base,
        dataset.manifest(),
        None,
    )
    .await
    .unwrap();
    assert!(
        previous.is_empty(),
        "the commit path must not read groups that the hint says are index-free"
    );
    assert!(
        dataset.load_indices().await.unwrap().is_empty(),
        "index listing must also skip index-free group manifests"
    );
}

/// Vector indexes use the same writer target as scalar indexes and can now be
/// built directly on a group's base without a staging copy under the root.
#[tokio::test]
async fn vector_index_can_be_direct_built_on_a_group_base() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let base2_path = format!("file://{}", base2.path().display());

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..64))],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: 32,
            column_groups: ColumnGroupMode::Fixed(1),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("vec-a".into()), false),
                BasePath::new(2, base2_path, Some("vec-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let vector_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "vec",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            4,
        ),
        true,
    )]));
    let output_schema = vector_schema.clone();
    let mapper = move |batch: &RecordBatch| {
        let num_rows = batch.num_rows();
        let values =
            Float32Array::from_iter_values((0..num_rows * 4).map(|value| (value % 17) as f32));
        let vector = FixedSizeListArray::try_new_from_values(values, 4)?;
        Ok(RecordBatch::try_new(
            output_schema.clone(),
            vec![Arc::new(vector)],
        )?)
    };
    dataset
        .add_columns_with_groups(
            NewColumnTransform::BatchUDF(BatchUDF {
                mapper: Box::new(mapper),
                output_schema: vector_schema,
                result_checkpoint: None,
            }),
            Some(vec!["id".to_string()]),
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "embedding".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["vec".to_string()],
                base_id: Some(2),
            },
        )
        .await
        .unwrap();

    let metadata = dataset
        .create_index_on_base(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::ivf_flat(2, MetricType::L2),
            true,
            2,
        )
        .await
        .unwrap();
    assert_eq!(metadata.base_id, Some(2));
    let root_index_dir = std::path::Path::new(uri)
        .join("_indices")
        .join(metadata.uuid.to_string());
    assert!(
        !root_index_dir.exists(),
        "vector direct build must not stage index files under the dataset root"
    );
    let index_dir = base2.path().join(metadata.uuid.to_string());
    assert!(
        std::fs::read_dir(&index_dir)
            .unwrap()
            .filter_map(Result::ok)
            .count()
            > 0,
        "vector index files should be written to base 2"
    );

    let reopened = Dataset::open(uri).await.unwrap();
    let loaded = reopened.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].base_id, Some(2));
}

/// Appending with an omitted `base_id` must inherit the existing group's base
/// rather than dropping the new file into the dataset root.
#[tokio::test]
async fn append_without_base_id_stays_on_the_group_base() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let base2_path = format!("file://{}", base2.path().display());

    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("append-a".into()), false),
                BasePath::new(2, base2_path, Some("append-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(2),
            },
        )
        .await
        .unwrap();

    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_yellow".into(), "col_1".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::Append,
                columns: vec!["tl_yellow".to_string()],
                base_id: None,
            },
        )
        .await
        .unwrap();

    let (definition, reference) = group_for_field(&dataset, "tl_yellow");
    assert_eq!(definition.base_id, Some(2));
    let (store, path) = crate::dataset::group_manifest_location(
        dataset.table_state.storage.as_ref(),
        &dataset.table_state.base,
        &dataset.manifest,
        reference,
    )
    .await
    .unwrap();
    let group = read_column_manifest_checked(
        store.as_ref(),
        &path,
        &reference.manifest_path,
        reference.manifest_size,
    )
    .await
    .unwrap();
    assert!(
        group
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .all(|file| file.base_id == Some(2)),
        "all group files must remain on base 2"
    );

    let reopened = Dataset::open(uri).await.unwrap();
    let mut scan = reopened.scan();
    scan.project(&["tl_red", "tl_yellow"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_columns(), 2);
    assert_eq!(batch.num_rows(), 2 * ROWS);
}

/// Once a dataset is open, its immutable group manifests are in the metadata
/// cache. A later commit and index listing must reuse those cached manifests
/// instead of re-downloading every indexed group object.
#[tokio::test]
async fn indexed_group_commit_reuses_metadata_cache() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let base2_path = format!("file://{}", base2.path().display());

    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("cache-a".into()), false),
                BasePath::new(2, base2_path, Some("cache-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(2),
            },
        )
        .await
        .unwrap();
    dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();

    // A full open caches every immutable group manifest.
    let mut cached = Dataset::open(uri).await.unwrap();
    for reference in cached.manifest().column_manifests.clone() {
        let (store, path) = crate::dataset::group_manifest_location(
            cached.table_state.storage.as_ref(),
            &cached.table_state.base,
            &cached.manifest,
            &reference,
        )
        .await
        .unwrap();
        store.as_ref().delete(&path).await.unwrap();
    }

    // Both the index listing and the next commit can still reach the indexed
    // group through the cache. Removing the objects above makes any fallback
    // read fail loudly.
    cached.load_indices_by_name("tl_red_idx").await.unwrap();
    cached
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("rain".into(), "col_1".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "weather".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["rain".to_string()],
                base_id: Some(1),
            },
        )
        .await
        .unwrap();

    let loaded = cached.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].base_id, Some(2));
    assert!(
        filtered_rows(&cached, "tl_red = 0").await > 0,
        "the cached group manifest must keep the index usable after commit"
    );
}

#[tokio::test]
async fn compact_preserves_groups_on_multiple_bases() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let base2_path = format!("file://{}", base2.path().display());

    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("compact-a".into()), false),
                BasePath::new(2, base2_path, Some("compact-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for (name, column, base_id) in [("traffic_light", "tl_red", 1), ("weather", "rain", 2)] {
        dataset
            .add_columns_with_groups(
                NewColumnTransform::SqlExpressions(vec![(column.into(), "col_0".into())]),
                None,
                None,
                ColumnGroupSpec {
                    key: ColumnGroupKey {
                        name: name.to_string(),
                        version: "v1".to_string(),
                    },
                    mode: ColumnGroupWriteMode::NewGeneration,
                    columns: vec![column.to_string()],
                    base_id: Some(base_id),
                },
            )
            .await
            .unwrap();
        dataset
            .create_index_on_base(
                &[column],
                IndexType::BTree,
                Some(format!("{column}_idx")),
                &ScalarIndexParams::default(),
                true,
                base_id,
            )
            .await
            .unwrap();
    }

    let definitions_before_compact = dataset.manifest().column_groups.clone();
    let version_before_compact = dataset.version_id();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 2 * ROWS,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    // A compaction that rewrites fragments publishes upstream compaction's two
    // versions: the fragment-id reservation (`ReserveFragments`), then the
    // `Rewrite` that already writes one file per group. The layout assertions
    // below pin that both versions leave the groups unchanged.
    let compact_versions = dataset.version_id() - version_before_compact;
    assert_eq!(
        compact_versions, 2,
        "compaction publishes the fragment-id reservation and the rewrite"
    );
    let reserve = dataset
        .read_transaction_by_version(version_before_compact + 1)
        .await
        .unwrap()
        .expect("the reservation version carries a transaction");
    let rewrite = dataset
        .read_transaction_by_version(version_before_compact + 2)
        .await
        .unwrap()
        .expect("the rewrite version carries a transaction");
    assert_eq!(
        (reserve.operation.name(), rewrite.operation.name()),
        ("ReserveFragments", "Rewrite"),
        "compaction publishes the fragment-id reservation and the rewrite"
    );
    assert_eq!(
        dataset.manifest().column_groups,
        definitions_before_compact,
        "compaction must not split, merge or rebase a group on any base"
    );
    let definitions = &dataset.manifest().column_groups;
    let owners = top_level_owner_map(&dataset.schema().fields);
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(
            fragment.files.len(),
            definitions.len(),
            "fragment {} must hold one file per group",
            fragment.id
        );
        for file in &fragment.files {
            let tops = file_top_level_fields(file, &owners).expect("known fields");
            let matching: Vec<_> = definitions
                .iter()
                .filter(|definition| {
                    tops.iter()
                        .all(|field| definition.field_ids.contains(field))
                })
                .collect();
            assert_eq!(matching.len(), 1, "file {} spans column groups", file.path);
            assert_eq!(tops.len(), matching[0].field_ids.len());
            assert_eq!(
                file.base_id, matching[0].base_id,
                "file {} left its group's base",
                file.path
            );
        }
    }
    let previous = dataset
        .checkout_version(version_before_compact)
        .await
        .unwrap();
    assert_eq!(
        previous.count_rows(None).await.unwrap(),
        2 * ROWS,
        "the version before compaction stays readable"
    );

    for (name, column, expected_base) in [("traffic_light", "tl_red", 1), ("weather", "rain", 2)] {
        let (definition, reference) = group_for_field(&dataset, column);
        assert_eq!(definition.base_id, Some(expected_base), "{name} moved base");
        let (store, path) = crate::dataset::group_manifest_location(
            dataset.table_state.storage.as_ref(),
            &dataset.table_state.base,
            &dataset.manifest,
            reference,
        )
        .await
        .unwrap();
        let group = read_column_manifest_checked(
            store.as_ref(),
            &path,
            &reference.manifest_path,
            reference.manifest_size,
        )
        .await
        .unwrap();
        assert!(
            group
                .fragments
                .iter()
                .flat_map(|fragment| fragment.files.iter())
                .all(|file| file.base_id == Some(expected_base)),
            "{name} data files left their base"
        );
    }

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened
            .load_indices_by_name("tl_red_idx")
            .await
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        reopened
            .load_indices_by_name("rain_idx")
            .await
            .unwrap()
            .len(),
        1
    );
    assert!(filtered_rows(&reopened, "tl_red = 0").await > 0);
    assert!(filtered_rows(&reopened, "rain = 0").await > 0);
}

#[tokio::test]
async fn sharded_schema_named_group_roundtrips() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_grouped(uri, 64, 4).await;
    let version_before = dataset.version_id();

    dataset
        .update_config([("lance.column_groups.shard_schema", "true")])
        .await
        .unwrap();

    let transforms = NewColumnTransform::SqlExpressions(
        (0..16)
            .map(|column| (format!("named_label_{column:02}"), "col_0".to_string()))
            .collect(),
    );
    let columns: Vec<String> = (0..16)
        .map(|column| format!("named_label_{column:02}"))
        .collect();
    dataset
        .add_columns_with_groups(
            transforms,
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "sharded_labels".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns,
                base_id: None,
            },
        )
        .await
        .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    assert!(reopened.version_id() > version_before);
    assert!(reopened.list_column_groups().unwrap().iter().any(|group| {
        group.name.as_deref() == Some("sharded_labels") && group.version.as_deref() == Some("v1")
    }));
    let expected = single_column_values(&reopened, "col_0").await;
    for name in ["named_label_00", "named_label_15"] {
        assert_eq!(single_column_values(&reopened, name).await, expected);
    }
    assert_eq!(single_column_values(&reopened, "col_0").await, expected);
}

// ---------------------------------------------------------------------------
// MB-E15: 100-label historical ETL fixed fixture.
//
// The old table has two base columns and 100 label columns. A fixed seed
// selects 10 labels for base A and 10 for base B; the remaining 80 are kept at
// the root. To preserve the old schema order, all 100 labels are added in one
// multi-group call, which requires assigning every new column to a group; the
// 80 root labels therefore live in a named root group (`etl_unmigrated`). See
// `design/column-group/historical-etl-fixture.md` for this assumption.
// ---------------------------------------------------------------------------

const ETL_LABELS: usize = 100;
const ETL_LABELS_A: usize = 10;
const ETL_LABELS_B: usize = 10;
const ETL_FRAGMENTS: usize = 4;
const ETL_ROWS: usize = 8;
const ETL_GROUP_SEED: u64 = 20_261_221;

fn etl_batches() -> (Arc<ArrowSchema>, Vec<RecordBatch>) {
    let mut fields = vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("asset_time", DataType::Int32, false),
    ];
    fields.extend(
        (0..ETL_LABELS)
            .map(|label| ArrowField::new(format!("label_{label:03}"), DataType::Int32, true)),
    );
    let schema = Arc::new(ArrowSchema::new(fields));
    let batches = (0..ETL_FRAGMENTS)
        .map(|fragment| {
            let mut columns: Vec<ArrayRef> = Vec::with_capacity(ETL_LABELS + 2);
            let ids: Vec<i32> = (0..ETL_ROWS)
                .map(|row| (fragment * ETL_ROWS + row) as i32)
                .collect();
            let asset_times: Vec<i32> = ids.iter().map(|id| 1_700_000_000 + *id).collect();
            columns.push(Arc::new(Int32Array::from(ids)) as ArrayRef);
            columns.push(Arc::new(Int32Array::from(asset_times)) as ArrayRef);
            for label in 0..ETL_LABELS {
                let values: Vec<i32> = (0..ETL_ROWS)
                    .map(|row| (fragment * 10_000 + label * 37 + row * 3) as i32)
                    .collect();
                columns.push(Arc::new(Int32Array::from(values)) as ArrayRef);
            }
            RecordBatch::try_new(schema.clone(), columns).unwrap()
        })
        .collect();
    (schema, batches)
}

fn etl_group_selection() -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut indices: Vec<usize> = (0..ETL_LABELS).collect();
    let mut rng = StdRng::seed_from_u64(ETL_GROUP_SEED);
    indices.shuffle(&mut rng);
    let names = |slice: &[usize]| {
        slice
            .iter()
            .map(|index| format!("label_{index:03}"))
            .collect::<Vec<_>>()
    };
    (
        names(&indices[..ETL_LABELS_A]),
        names(&indices[ETL_LABELS_A..ETL_LABELS_A + ETL_LABELS_B]),
        names(&indices[ETL_LABELS_A + ETL_LABELS_B..]),
    )
}

// Measurement output is the point of this test.
#[allow(clippy::print_stdout)]
#[tokio::test]
async fn mb_e15_historical_etl_100_labels() {
    let dir = tempfile::tempdir().unwrap();
    let source_uri = dir.path().join("source.lance");
    let target_uri = dir.path().join("target.lance");
    let source_uri = source_uri.to_str().unwrap();
    let target_uri = target_uri.to_str().unwrap();

    let (a_names, b_names, control_names) = etl_group_selection();
    assert_eq!(
        etl_group_selection(),
        (a_names.clone(), b_names.clone(), control_names.clone()),
        "the fixed seed must reproduce the same group mapping"
    );
    assert_eq!(a_names.len(), ETL_LABELS_A);
    assert_eq!(b_names.len(), ETL_LABELS_B);
    assert_eq!(
        control_names.len(),
        ETL_LABELS - ETL_LABELS_A - ETL_LABELS_B
    );
    let selected: HashSet<&String> = a_names
        .iter()
        .chain(&b_names)
        .chain(&control_names)
        .collect();
    assert_eq!(selected.len(), ETL_LABELS, "group mapping must be disjoint");
    println!(
        "MB_E15_MAPPING seed={ETL_GROUP_SEED} bucket_a={a_names:?} bucket_b={b_names:?} \
         root_control={} columns",
        control_names.len()
    );

    let (schema, batches) = etl_batches();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let source = Dataset::write(
        reader,
        source_uri,
        Some(WriteParams {
            max_rows_per_file: ETL_ROWS,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let source_before = source.scan().try_into_batch().await.unwrap();
    let source_version = source.version_id();
    assert_eq!(source_before.num_columns(), ETL_LABELS + 2);
    assert_eq!(source_before.num_rows(), ETL_FRAGMENTS * ETL_ROWS);

    let bases_are_local = std::env::var("LANCE_OSS_BASE_1").is_err();
    let base_a_env = std::env::var("LANCE_OSS_BASE_1").ok();
    let base_b_env = std::env::var("LANCE_OSS_BASE_2").ok();
    let local_base_a = base_a_env.is_none().then(|| tempfile::tempdir().unwrap());
    let local_base_b = base_b_env.is_none().then(|| tempfile::tempdir().unwrap());
    let base_a_path = base_a_env
        .unwrap_or_else(|| format!("file://{}", local_base_a.as_ref().unwrap().path().display()));
    let base_b_path = base_b_env
        .unwrap_or_else(|| format!("file://{}", local_base_b.as_ref().unwrap().path().display()));

    let base_names = ["id", "asset_time"];
    let base_batches = source
        .scan()
        .project(&base_names)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let base_schema = base_batches[0].schema();
    let base_reader = RecordBatchIterator::new(base_batches.into_iter().map(Ok), base_schema);
    let mut target = Dataset::write(
        base_reader,
        target_uri,
        Some(WriteParams {
            max_rows_per_file: ETL_ROWS,
            column_groups: ColumnGroupMode::Fixed(2),
            initial_bases: Some(vec![
                BasePath::new(1, base_a_path, Some("etl-a".into()), false),
                BasePath::new(2, base_b_path, Some("etl-b".into()), false),
            ]),
            base_store_params: oss_base_store_params(),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let target_base_version = target.version_id();
    assert_eq!(target.schema().fields.len(), 2);

    let all_label_names: Vec<String> = (0..ETL_LABELS)
        .map(|label| format!("label_{label:03}"))
        .collect();
    let label_refs: Vec<&str> = all_label_names.iter().map(String::as_str).collect();
    let label_batches = source
        .scan()
        .project(&label_refs)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let label_schema = label_batches[0].schema();
    let label_reader = RecordBatchIterator::new(label_batches.into_iter().map(Ok), label_schema);
    target
        .add_columns_with_group_specs(
            NewColumnTransform::Reader(Box::new(label_reader)),
            None,
            None,
            vec![
                ColumnGroupSpec {
                    key: ColumnGroupKey {
                        name: "etl_bucket_a".to_string(),
                        version: "v1".to_string(),
                    },
                    mode: ColumnGroupWriteMode::NewGeneration,
                    columns: a_names.clone(),
                    base_id: Some(1),
                },
                ColumnGroupSpec {
                    key: ColumnGroupKey {
                        name: "etl_bucket_b".to_string(),
                        version: "v1".to_string(),
                    },
                    mode: ColumnGroupWriteMode::NewGeneration,
                    columns: b_names.clone(),
                    base_id: Some(2),
                },
                ColumnGroupSpec {
                    key: ColumnGroupKey {
                        name: "etl_unmigrated".to_string(),
                        version: "v1".to_string(),
                    },
                    mode: ColumnGroupWriteMode::NewGeneration,
                    columns: control_names.clone(),
                    base_id: None,
                },
            ],
        )
        .await
        .unwrap();
    let target_labels_version = target.version_id();

    let source_arrow = ArrowSchema::from(source.schema());
    let target_arrow = ArrowSchema::from(target.schema());
    let schema_shape = |schema: &ArrowSchema| {
        schema
            .fields()
            .iter()
            .map(|field| {
                (
                    field.name().clone(),
                    field.data_type().clone(),
                    field.is_nullable(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        schema_shape(&target_arrow),
        schema_shape(&source_arrow),
        "the target must keep all 102 columns in source order"
    );

    let index_a_column = a_names[0].clone();
    let index_b_column = b_names[0].clone();
    target
        .create_index_on_base(
            &[index_a_column.as_str()],
            IndexType::BTree,
            Some("etl_a_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    target
        .create_index_on_base(
            &[index_b_column.as_str()],
            IndexType::BTree,
            Some("etl_b_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();

    let reopened = open_oss_authorized(target_uri).await.unwrap();
    let listed = reopened.list_column_groups().unwrap();
    let find_group = |name: &str| {
        listed
            .iter()
            .find(|group| group.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("missing group {name}"))
    };
    for (name, expected_base, expected_fields) in [
        ("etl_bucket_a", Some(1u32), &a_names),
        ("etl_bucket_b", Some(2u32), &b_names),
        ("etl_unmigrated", None, &control_names),
    ] {
        let info = find_group(name);
        assert_eq!(info.base_id, expected_base, "{name} base_id");
        let mut actual = info.field_names.clone();
        let mut expected = expected_fields.clone();
        actual.sort();
        expected.sort();
        assert_eq!(actual, expected, "{name} fields");
        let reference = reopened
            .manifest()
            .column_manifests
            .iter()
            .find(|reference| reference.group_id == info.group_id)
            .unwrap();
        assert_eq!(
            reopened.manifest().group_base_id(info.group_id).unwrap(),
            expected_base
        );
        let (store, path) = crate::dataset::group_manifest_location(
            reopened.table_state.storage.as_ref(),
            &reopened.table_state.base,
            &reopened.manifest,
            reference,
        )
        .await
        .unwrap();
        let group = read_column_manifest_checked(
            store.as_ref(),
            &path,
            &reference.manifest_path,
            reference.manifest_size,
        )
        .await
        .unwrap();
        let bases: Vec<Option<u32>> = group
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter().map(|file| file.base_id))
            .collect();
        assert!(!bases.is_empty(), "{name} should have data files");
        assert!(
            bases.iter().all(|base| *base == expected_base),
            "{name} files on unexpected bases: {bases:?}"
        );
    }
    assert_eq!(
        listed.iter().filter(|group| group.name.is_none()).count(),
        1,
        "the base table's anonymous column group should remain"
    );

    for (group_name, index_name, expected_base) in [
        ("etl_bucket_a", "etl_a_idx", 1u32),
        ("etl_bucket_b", "etl_b_idx", 2u32),
    ] {
        let info = find_group(group_name);
        let reference = reopened
            .manifest()
            .column_manifests
            .iter()
            .find(|reference| reference.group_id == info.group_id)
            .unwrap();
        assert_eq!(reference.has_indices, Some(true));
        let (store, path) = crate::dataset::group_manifest_location(
            reopened.table_state.storage.as_ref(),
            &reopened.table_state.base,
            &reopened.manifest,
            reference,
        )
        .await
        .unwrap();
        let group = read_column_manifest_checked(
            store.as_ref(),
            &path,
            &reference.manifest_path,
            reference.manifest_size,
        )
        .await
        .unwrap();
        assert_eq!(group.indices.len(), 1, "{group_name} index count");
        assert_eq!(group.indices[0].name, index_name);
        assert_eq!(group.indices[0].base_id, Some(expected_base));
        let loaded = reopened.load_indices_by_name(index_name).await.unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].base_id, Some(expected_base));
        assert!(
            !base_index_dir_entries(&reopened, expected_base)
                .await
                .is_empty(),
            "base {expected_base} should hold index files"
        );
    }
    let root_indices = read_manifest_indexes(
        reopened.table_state.storage.as_ref(),
        reopened.manifest_location(),
        reopened.manifest(),
    )
    .await
    .unwrap();
    assert!(
        root_indices
            .iter()
            .all(|index| index.name != "etl_a_idx" && index.name != "etl_b_idx"),
        "group-owned indices must not be duplicated in the root index section"
    );
    assert_eq!(reopened.describe_indices(None).await.unwrap().len(), 2);

    let target_batch = reopened.scan().try_into_batch().await.unwrap();
    assert_eq!(target_batch.num_columns(), source_before.num_columns());
    assert_eq!(target_batch.num_rows(), source_before.num_rows());
    for (column, field) in target_arrow.fields().iter().enumerate() {
        assert_eq!(
            target_batch.column(column).as_ref(),
            source_before.column_by_name(field.name()).unwrap().as_ref(),
            "column {} must match the old table",
            field.name()
        );
    }

    let projection = [
        a_names[0].as_str(),
        b_names[0].as_str(),
        control_names[0].as_str(),
    ];
    let projected = reopened
        .scan()
        .project(&projection)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    for (column, name) in projection.iter().enumerate() {
        assert_eq!(
            projected.column(column).as_ref(),
            source_before.column_by_name(name).unwrap().as_ref(),
            "projection of {name}"
        );
    }

    for (index_name, column_name) in [
        ("etl_a_idx", &index_a_column),
        ("etl_b_idx", &index_b_column),
    ] {
        let first_value = source_before
            .column_by_name(column_name)
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .value(0);
        assert!(
            filtered_rows(&reopened, &format!("{column_name} = {first_value}")).await > 0,
            "{index_name} should serve the filter query"
        );
    }

    let source_after = Dataset::open(source_uri).await.unwrap();
    assert_eq!(source_after.version_id(), source_version);
    let source_after_batch = source_after.scan().try_into_batch().await.unwrap();
    for (column, field) in source_arrow.fields().iter().enumerate() {
        assert_eq!(
            source_after_batch.column(column).as_ref(),
            source_before.column_by_name(field.name()).unwrap().as_ref(),
            "old table must stay unchanged"
        );
    }

    let base_old = reopened
        .checkout_version(target_base_version)
        .await
        .unwrap();
    assert_eq!(base_old.schema().fields.len(), 2);
    assert_eq!(
        base_old.scan().try_into_batch().await.unwrap().num_rows(),
        ETL_FRAGMENTS * ETL_ROWS
    );
    let labels_old = reopened
        .checkout_version(target_labels_version)
        .await
        .unwrap();
    assert_eq!(labels_old.schema().fields.len(), ETL_LABELS + 2);
    assert!(
        labels_old.describe_indices(None).await.unwrap().is_empty(),
        "the pre-index version must not have indexes"
    );
    assert_eq!(
        labels_old.scan().try_into_batch().await.unwrap().num_rows(),
        ETL_FRAGMENTS * ETL_ROWS
    );

    if bases_are_local {
        for (local_base, label) in [
            (local_base_a.as_ref().unwrap(), "base A"),
            (local_base_b.as_ref().unwrap(), "base B"),
        ] {
            let (objects, bytes) = local_object_audit(local_base.path());
            assert!(
                objects > 0 && bytes > 0,
                "{label} must hold physical objects"
            );
        }
    }
}

#[tokio::test]
async fn create_index_builder_base_id_routes_to_group_base() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base_dir = tempfile::tempdir().unwrap();
    let base_path = format!("file://{}", base_dir.path().display());
    let (schema, batches) = bench_batches(16, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(8),
            initial_bases: Some(vec![BasePath::new(
                1,
                base_path,
                Some("builder-base".into()),
                false,
            )]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(1),
            },
        )
        .await
        .unwrap();

    dataset
        .create_index_builder(&["tl_red"], IndexType::BTree, &ScalarIndexParams::default())
        .name("tl_red_idx".to_string())
        .replace(true)
        .base_id(Some(1))
        .await
        .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    let (definition, reference) = group_for_field(&reopened, "tl_red");
    assert_eq!(definition.base_id, Some(1));
    assert_eq!(reference.has_indices, Some(true));
    let (store, path) = crate::dataset::group_manifest_location(
        reopened.table_state.storage.as_ref(),
        &reopened.table_state.base,
        &reopened.manifest,
        reference,
    )
    .await
    .unwrap();
    let group = read_column_manifest_checked(
        store.as_ref(),
        &path,
        &reference.manifest_path,
        reference.manifest_size,
    )
    .await
    .unwrap();
    assert_eq!(group.indices.len(), 1);
    assert_eq!(group.indices[0].name, "tl_red_idx");
    assert_eq!(group.indices[0].base_id, Some(1));
    assert!(!base_index_dir_entries(&reopened, 1).await.is_empty());
    let root_indices = read_manifest_indexes(
        reopened.table_state.storage.as_ref(),
        reopened.manifest_location(),
        reopened.manifest(),
    )
    .await
    .unwrap();
    assert!(root_indices.iter().all(|index| index.name != "tl_red_idx"));
    assert!(filtered_rows(&reopened, "tl_red = 0").await > 0);
}

/// P1-8: a base that points at another dataset's root (`is_dataset_root=true`)
/// must not accept column-group data, group manifests, or index files. Cleanup
/// skips dataset-root bases, so objects written there could never be reclaimed.
#[tokio::test]
async fn rejects_dataset_root_base_as_writable_group_target() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let data_base = tempfile::tempdir().unwrap();
    let true_base = tempfile::tempdir().unwrap();
    let data_base_path = format!("file://{}", data_base.path().display());
    let true_base_path = format!("file://{}", true_base.path().display());
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, data_base_path, Some("data-only".into()), false),
                BasePath::new(2, true_base_path, Some("other-root".into()), true),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(dataset.manifest.base_paths[&2].is_dataset_root);
    let true_base_empty = || std::fs::read_dir(true_base.path()).unwrap().count() == 0;
    assert!(true_base_empty());

    // Writing group data / the group object into the true base is rejected
    // before any object is created.
    let err = dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(2),
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("is_dataset_root=true"), "{err}");
    assert!(
        true_base_empty(),
        "rejected add must not write data or group objects to the true base"
    );

    // A supported data-only base still works, giving us a group to try to move
    // into the true base.
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(1),
            },
        )
        .await
        .unwrap();
    let err = dataset
        .move_column_group("traffic_light", "v1", 2)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("is_dataset_root=true"), "{err}");
    assert!(
        true_base_empty(),
        "rejected move must not write group data or objects to the true base"
    );
    let moved_group = dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.name.as_deref() == Some("traffic_light"))
        .unwrap();
    assert_eq!(
        moved_group.base_id,
        Some(1),
        "a rejected move must leave the group on its base"
    );

    // Root-global and group-owned index targets on the true base are rejected.
    for column in ["col_0", "tl_red"] {
        let err = dataset
            .create_index_on_base(
                &[column],
                IndexType::BTree,
                Some(format!("{column}_rejected_idx")),
                &ScalarIndexParams::default(),
                true,
                2,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("is_dataset_root=true"), "{err}");
        assert!(
            true_base_empty(),
            "rejected index build for {column} must not write to the true base"
        );
    }

    // An index on the data-only base cannot be moved to the true base either.
    dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    let err = dataset
        .move_index_to_base("tl_red_idx", 2)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("is_dataset_root=true"), "{err}");
    assert!(
        true_base_empty(),
        "rejected index move must not write to the true base"
    );
    let loaded = dataset.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(
        loaded[0].base_id,
        Some(1),
        "a rejected index move must leave the index on its base"
    );
}

/// P1-6: an explicit regroup must not split a named over-wide group into two
/// refs carrying the same (name, version). Name-based APIs (list/move/drop/
/// append) would then address only one of the duplicate refs.
#[tokio::test]
async fn regroup_keeps_named_overwide_group_unique() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = build_explicit_base_group(uri, 12, 1, 2).await;
    let wide_id = dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.field_ids.len() == 12)
        .expect("the explicit 12-column group stays whole")
        .group_id;
    dataset
        .name_column_group(wide_id, "wide", "v1")
        .await
        .unwrap();
    let refs_before = dataset.manifest().column_manifests.len();
    let version_before = dataset.version_id();
    let wide_columns: Vec<String> = (0..12).map(|index| format!("col_{index}")).collect();

    // An identity plan keeps the named group whole and commits nothing: a
    // named over-wide group is never split implicitly.
    let identity = RegroupColumnGroupsRequest {
        source_groups: vec![wide_id],
        groups: vec![RegroupGroup::retain(wide_id, wide_columns.clone())],
    };
    assert!(
        dataset
            .regroup_column_groups(identity)
            .await
            .unwrap()
            .is_none(),
        "an identity plan must not publish a version"
    );
    assert_eq!(dataset.version_id(), version_before);
    assert_eq!(dataset.manifest().column_manifests.len(), refs_before);
    let groups = dataset.list_column_groups().unwrap();
    let named: Vec<_> = groups
        .iter()
        .filter(|group| group.name.as_deref() == Some("wide"))
        .collect();
    assert_eq!(named.len(), 1, "no duplicate key may be created");
    assert_eq!(
        named[0].field_ids.len(),
        12,
        "the named group keeps all its fields"
    );

    // Splitting the named group into two groups that both keep `wide`/v1 is
    // rejected: name-based APIs could not address the duplicate key.
    let duplicate_key = RegroupColumnGroupsRequest {
        source_groups: vec![wide_id],
        groups: vec![
            RegroupGroup::retain(wide_id, wide_columns[..6].to_vec()),
            RegroupGroup::new(wide_columns[6..].to_vec()).with_key("wide", "v1"),
        ],
    };
    let error = dataset
        .regroup_column_groups(duplicate_key)
        .await
        .expect_err("a duplicate named key must be rejected");
    assert!(error.to_string().contains("unique"), "{error}");
    assert_eq!(
        dataset.version_id(),
        version_before,
        "a rejected plan must publish nothing"
    );

    // An explicit split keeps the retained half's key and id, and gives the new
    // half its own unique key and a high-water id.
    let high_water = dataset
        .manifest()
        .max_column_group_id
        .expect("the named group has an allocated id");
    let split = RegroupColumnGroupsRequest {
        source_groups: vec![wide_id],
        groups: vec![
            RegroupGroup::retain(wide_id, wide_columns[..6].to_vec()),
            RegroupGroup::new(wide_columns[6..].to_vec()).with_key("wide_next", "v1"),
        ],
    };
    let metrics = dataset.regroup_column_groups(split).await.unwrap().unwrap();
    assert_eq!(metrics.fragments, 2);
    let groups = dataset.list_column_groups().unwrap();
    let named: Vec<_> = groups
        .iter()
        .filter(|group| group.name.as_deref() == Some("wide"))
        .collect();
    assert_eq!(named.len(), 1, "the retained half keeps the original key");
    assert_eq!(named[0].group_id, wide_id);
    assert_eq!(named[0].field_ids.len(), 6);
    let next: Vec<_> = groups
        .iter()
        .filter(|group| group.name.as_deref() == Some("wide_next"))
        .collect();
    assert_eq!(next.len(), 1, "the new half gets its explicit key");
    assert_eq!(next[0].field_ids.len(), 6);
    assert_eq!(next[0].group_id, high_water + 1);
    assert_eq!(dataset.manifest().max_column_group_id, Some(high_water + 1));

    // Appending to the named group lands in that one group, not a second ref
    // with the same key.
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("wide_extra".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "wide".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::Append,
                columns: vec!["wide_extra".to_string()],
                base_id: None,
            },
        )
        .await
        .unwrap();
    let groups = dataset.list_column_groups().unwrap();
    let named: Vec<_> = groups
        .iter()
        .filter(|group| group.name.as_deref() == Some("wide"))
        .collect();
    assert_eq!(named.len(), 1, "append must not create a duplicate key");
    assert_eq!(named[0].field_ids.len(), 7);

    let reopened = Dataset::open(uri).await.unwrap();
    let batch = reopened
        .scan()
        .project(&["col_0", "label_00", "wide_extra"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 2 * ROWS);
}

async fn tracked_rows(dataset: &Dataset) -> Vec<(i64, String, String, String)> {
    let mut stream = dataset.tracked_files().await;
    let mut rows = Vec::new();
    while let Some(batch) = stream.try_next().await.unwrap() {
        let versions = batch
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::Int64Array>()
            .unwrap();
        let base_uris = batch
            .column(1)
            .as_any()
            .downcast_ref::<arrow_array::DictionaryArray<arrow_array::types::Int32Type>>()
            .unwrap();
        let base_uri_values = base_uris
            .values()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let paths = batch
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let types = batch
            .column(3)
            .as_any()
            .downcast_ref::<arrow_array::DictionaryArray<arrow_array::types::Int8Type>>()
            .unwrap();
        let type_values = types
            .values()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for row in 0..batch.num_rows() {
            rows.push((
                versions.value(row),
                base_uri_values
                    .value(base_uris.keys().value(row) as usize)
                    .to_string(),
                paths.value(row).to_string(),
                type_values
                    .value(types.keys().value(row) as usize)
                    .to_string(),
            ));
        }
    }
    rows
}

/// P1-2: `tracked_files` must read base-resident group manifests and list
/// index files on the base recorded in each index's metadata (group-owned and
/// root-global), not just root `_indices`.
#[tokio::test]
async fn tracked_files_reads_base_groups_and_base_indices() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let base2_path = format!("file://{}", base2.path().display());
    let (schema, batches) = bench_batches(12, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path.clone(), Some("track-a".into()), false),
                BasePath::new(2, base2_path.clone(), Some("track-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for (name, column, base_id) in [("traffic_light", "tl_red", 1), ("weather", "rain", 2)] {
        dataset
            .add_columns_with_groups(
                NewColumnTransform::SqlExpressions(vec![(column.into(), "col_0".into())]),
                None,
                None,
                ColumnGroupSpec {
                    key: ColumnGroupKey {
                        name: name.to_string(),
                        version: "v1".to_string(),
                    },
                    mode: ColumnGroupWriteMode::NewGeneration,
                    columns: vec![column.to_string()],
                    base_id: Some(base_id),
                },
            )
            .await
            .unwrap();
    }
    let group_index = dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    let base_global_index = dataset
        .create_index_on_base(
            &["col_0"],
            IndexType::BTree,
            Some("col_0_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    let root_index = dataset
        .create_index(
            &["col_1"],
            IndexType::BTree,
            Some("col_1_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(group_index.base_id, Some(1));
    assert_eq!(base_global_index.base_id, Some(2));
    assert_eq!(root_index.base_id, None);

    let rows = tracked_rows(&dataset).await;
    let index_paths_for = |base_uri: &str, uuid: uuid::Uuid, prefix: &str| -> Vec<String> {
        rows.iter()
            .filter(|(_, row_base, path, kind)| {
                kind == "index file"
                    && row_base == base_uri
                    && path.starts_with(&format!("{prefix}{uuid}/"))
            })
            .map(|(_, _, path, _)| path.clone())
            .collect()
    };

    let group_index_paths = index_paths_for(&base1_path, group_index.uuid, "");
    assert!(
        !group_index_paths.is_empty(),
        "group-owned index files on base 1 must be tracked: {rows:?}"
    );
    assert!(
        group_index_paths
            .iter()
            .all(|path| base1.path().join(path).is_file()),
        "group-owned index paths must exist on base 1: {group_index_paths:?}"
    );

    let base_global_paths = index_paths_for(&base2_path, base_global_index.uuid, "");
    assert!(
        !base_global_paths.is_empty(),
        "root-global index files on base 2 must be tracked: {rows:?}"
    );
    assert!(
        base_global_paths
            .iter()
            .all(|path| base2.path().join(path).is_file()),
        "root-global base index paths must exist on base 2: {base_global_paths:?}"
    );

    let root_index_paths = index_paths_for(dataset.uri(), root_index.uuid, "_indices/");
    assert!(
        !root_index_paths.is_empty(),
        "root index files must be tracked under the dataset URI: {rows:?}"
    );
    assert!(
        root_index_paths
            .iter()
            .all(|path| path.starts_with("_indices/")),
        "root index paths are relative to the dataset root: {root_index_paths:?}"
    );

    // Data files from the base-resident groups are emitted with their base URI.
    for (base_path, base_uri) in [
        (base1.path(), base1_path.as_str()),
        (base2.path(), base2_path.as_str()),
    ] {
        let data_rows: Vec<_> = rows
            .iter()
            .filter(|(_, row_base, _, kind)| kind == "data file" && row_base == base_uri)
            .collect();
        assert!(
            !data_rows.is_empty(),
            "base-resident group data files must be tracked for {base_uri}"
        );
        assert!(
            data_rows
                .iter()
                .all(|(_, _, path, _)| base_path.join(path).is_file()),
            "tracked data paths must exist on the base: {data_rows:?}"
        );
    }
}

/// P1-4: a rewrite compaction remaps a base-owned group index. The new segment
/// must be written to the group's base and keep its base/group ownership
/// instead of silently falling back to root.
#[tokio::test]
async fn compaction_remap_preserves_base_group_owned_index() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base1_path = format!("file://{}", base1.path().display());
    let (schema, batches) = bench_batches(12, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![BasePath::new(
                1,
                base1_path,
                Some("remap-base".into()),
                false,
            )]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(1),
            },
        )
        .await
        .unwrap();
    let created = dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    assert_eq!(created.base_id, Some(1));
    let rows_before = filtered_rows(&dataset, "tl_red = 0").await;

    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 2 * ROWS,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    let loaded = reopened.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(
        loaded.len(),
        1,
        "compaction must keep the group-owned index"
    );
    assert_eq!(
        loaded[0].base_id,
        Some(1),
        "a remapped base-owned index must stay on its base"
    );
    assert!(
        base1.path().join(loaded[0].uuid.to_string()).is_dir(),
        "the remapped segment files must be written on the group's base"
    );
    assert!(
        !std::path::Path::new(uri)
            .join("_indices")
            .join(loaded[0].uuid.to_string())
            .exists(),
        "the remapped segment must not be written under the dataset root"
    );

    let definition = reopened
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.base_id == Some(1))
        .expect("the group stays on base 1");
    let reference = reopened
        .manifest()
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == definition.group_id)
        .expect("every definition has a reference");
    let (store, path) = reopened
        .table_view()
        .group_manifest_location(reference)
        .await
        .unwrap();
    let group = read_column_manifest_checked(
        store.as_ref(),
        &path,
        &reference.manifest_path,
        reference.manifest_size,
    )
    .await
    .unwrap();
    assert_eq!(group.indices.len(), 1);
    assert_eq!(group.indices[0].uuid, loaded[0].uuid);
    assert_eq!(group.indices[0].base_id, Some(1));
    let root_indices = read_manifest_indexes(
        reopened.table_state.storage.as_ref(),
        reopened.manifest_location(),
        reopened.manifest(),
    )
    .await
    .unwrap();
    assert!(
        root_indices.iter().all(|index| index.name != "tl_red_idx"),
        "a group-owned index must not remain in the root index section: {root_indices:?}"
    );
    assert_eq!(filtered_rows(&reopened, "tl_red = 0").await, rows_before);
}

/// F-01 residual: a V2 `DropIndex` that removes the only index on a grouped
/// table must not let publish carry the old group-owned index forward from the
/// previous group manifest. The commit's live index list is empty, which is
/// different from "the caller supplied no index list".
#[tokio::test]
async fn composite_drop_index_does_not_revive_group_owned_index() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1_env = std::env::var("LANCE_OSS_BASE_1").ok();
    let base2_env = std::env::var("LANCE_OSS_BASE_2").ok();
    let local_base1 = base1_env.is_none().then(|| tempfile::tempdir().unwrap());
    let local_base2 = base2_env.is_none().then(|| tempfile::tempdir().unwrap());
    let base1_path = base1_env
        .unwrap_or_else(|| format!("file://{}", local_base1.as_ref().unwrap().path().display()));
    let base2_path = base2_env
        .unwrap_or_else(|| format!("file://{}", local_base2.as_ref().unwrap().path().display()));
    let (schema, batches) = bench_batches(100, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(10),
            initial_bases: Some(vec![
                BasePath::new(1, base1_path, Some("drop-a".into()), false),
                BasePath::new(2, base2_path, Some("drop-b".into()), false),
            ]),
            skip_auto_cleanup: true,
            base_store_params: oss_base_store_params(),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "col_0".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(2),
            },
        )
        .await
        .unwrap();
    let metadata = dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    assert_eq!(metadata.base_id, Some(2));

    let before = open_oss_authorized(uri).await.unwrap();
    let (group_def, group_ref) = group_for_field(&before, "tl_red");
    assert_eq!(group_def.base_id, Some(2));
    let group_ref = group_ref.clone();
    assert_eq!(
        group_ref.has_indices,
        Some(true),
        "precondition: the group must own its colocated index"
    );
    assert_eq!(
        before
            .load_indices_by_name("tl_red_idx")
            .await
            .unwrap()
            .len(),
        1
    );

    let txn = Transaction::new(
        dataset.manifest.version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "drop_index",
            vec![Action::DropIndex(DropIndex::try_new("tl_red_idx").unwrap())],
        )])),
        None,
    );
    let committed = CommitBuilder::new(Arc::new(dataset))
        .with_experimental_composite_operations(true)
        .execute(txn)
        .await
        .unwrap();

    assert!(
        committed
            .load_indices_by_name("tl_red_idx")
            .await
            .unwrap()
            .is_empty(),
        "the dropped group-owned index must not be carried forward"
    );
    assert!(
        committed
            .manifest()
            .column_manifests
            .iter()
            .all(|reference| reference.has_indices != Some(true)),
        "no group reference may still advertise indices after the drop"
    );
    // Dropping the last group-owned index keeps the sticky layout flag in
    // both feature words.
    assert_ne!(
        committed.manifest().reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        0
    );
    assert_ne!(
        committed.manifest().writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        0
    );

    let reopened = open_oss_authorized(uri).await.unwrap();
    assert!(
        reopened
            .load_indices_by_name("tl_red_idx")
            .await
            .unwrap()
            .is_empty(),
        "reopening must not show the dropped group-owned index"
    );
    let reopened_ref = reopened
        .manifest()
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == group_ref.group_id)
        .expect("the group reference survives dropping its index");
    assert_eq!(reopened_ref.has_indices, Some(false));
    assert!(reopened.manifest().column_manifests.len() == before.manifest().column_manifests.len());
    assert!(filtered_rows(&reopened, "tl_red = 0").await > 0);
}

/// The persisted definitions are the authoritative group state: identity,
/// members and data base come from `Manifest.column_groups`, while the
/// references are only storage pointers, and write-path changes (naming) update
/// the definitions rather than only the legacy field metadata.
#[tokio::test]
async fn definitions_are_authoritative_for_group_state() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_grouped(uri, 16, 2).await;

    let definitions = {
        let manifest = dataset.manifest();
        assert_eq!(manifest.column_groups.len(), 2);
        assert_eq!(
            manifest.column_groups.len(),
            manifest.column_manifests.len()
        );
        let effective = manifest.effective_column_groups().unwrap();
        assert_eq!(effective, manifest.column_groups);
        for definition in &manifest.column_groups {
            assert_eq!(
                manifest.group_field_ids(definition.group_id).unwrap(),
                definition.field_ids
            );
            assert_eq!(
                manifest.group_base_id(definition.group_id).unwrap(),
                definition.base_id
            );
            let reference = manifest
                .column_manifests
                .iter()
                .find(|reference| reference.group_id == definition.group_id)
                .unwrap();
            assert_eq!(reference.group_id, definition.group_id);
            assert!(!reference.manifest_path.is_empty());
        }
        manifest.column_groups.clone()
    };
    let group_id = definitions[0].group_id;

    // The wire carries the definitions and listing reads them after a reopen.
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.manifest().column_groups, definitions);
    let listed = reopened.list_column_groups().unwrap();
    assert_eq!(listed.len(), 2);
    assert!(
        listed
            .iter()
            .all(|group| group.name.is_none() && group.version.is_none())
    );

    // Naming updates the definition (and the legacy field metadata), and the
    // key survives a reopen even if a later writer regenerates refs.
    dataset
        .name_column_group(group_id, "price", "v1")
        .await
        .unwrap();
    let named = dataset.manifest().group_by_id(group_id).unwrap().unwrap();
    assert_eq!(
        (named.name.as_str(), named.version.as_str()),
        ("price", "v1")
    );
    assert_eq!(named.field_ids, definitions[0].field_ids);
    let reopened = Dataset::open(uri).await.unwrap();
    let listed = reopened.list_column_groups().unwrap();
    let group = listed
        .iter()
        .find(|group| group.group_id == group_id)
        .unwrap();
    assert_eq!(group.name.as_deref(), Some("price"));
    assert_eq!(group.version.as_deref(), Some("v1"));
    assert_eq!(group.field_ids, definitions[0].field_ids);
    assert_eq!(
        reopened
            .manifest()
            .group_by_id(group_id)
            .unwrap()
            .unwrap()
            .name,
        "price"
    );
}
