// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! [`MergeInsertWriteMode::Auto`] choosing between patching columns and moving
//! the matched rows, for a partial-schema merge on an indexed join key.

use super::*;
use crate::dataset::transaction::UpdateMode;
use futures::stream::BoxStream;
use lance_arrow::ARROW_EXT_NAME_KEY;
use lance_arrow::json::ARROW_JSON_EXT_NAME;
use lance_core::ROW_ADDR;
use lance_io::storage::backend::{MultipartUpload, StorageBackend};
use lance_io::storage::path::Path;
use lance_io::storage::{
    CopyOptions, GetOptions, GetResult, ListResult, ObjectMeta, PaginatedListOptions,
    PaginatedListResult, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
    Result as StorageResult,
};
use lance_io::utils::testing::TestBackendWrapper;
use std::ops::Range;
use std::sync::Mutex;

const ROWS_PER_FRAGMENT: i64 = 200;
const FRAGMENTS: i64 = 2;

fn json_field() -> Field {
    Field::new("meta", DataType::Utf8, true).with_metadata(HashMap::from([(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    )]))
}

/// A wide, hard-to-compress value, so the stored size of `payload` dominates
/// the row and a merge that supplies only `payload` is cheaper to move when few
/// rows match.
fn payload(id: i64, tag: &str) -> String {
    let mut state = (id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let noise: String = (0..96)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            char::from(b'a' + (state % 26) as u8)
        })
        .collect();
    format!("{tag}{id:04}{noise}")
}

/// `FRAGMENTS` fragments of `ROWS_PER_FRAGMENT` rows, or more if `params` asks
/// for smaller files, with columns `id` (BTree indexed), `payload` and a JSON
/// `meta`, after deleting the rows with `id < deleted_below`.
async fn indexed_dataset(params: WriteParams, deleted_below: i64) -> Arc<Dataset> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("payload", DataType::Utf8, true),
        json_field(),
    ]));
    let ids = 0..ROWS_PER_FRAGMENT * FRAGMENTS;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(ids.clone())),
            Arc::new(StringArray::from_iter_values(
                ids.clone().map(|id| payload(id, "old")),
            )),
            Arc::new(StringArray::from_iter_values(
                ids.map(|id| format!(r#"{{"id":{id}}}"#)),
            )),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: params.max_rows_per_file.min(ROWS_PER_FRAGMENT as usize),
            ..params
        }),
    )
    .await
    .unwrap();
    if deleted_below > 0 {
        ds.delete(&format!("id < {deleted_below}")).await.unwrap();
    }
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    Arc::new(ds)
}

fn source(ids: &[i64], view: bool) -> RecordBatch {
    let values = ids.iter().map(|id| payload(*id, "new"));
    let (payload_field, payloads): (_, ArrayRef) = if view {
        (
            Field::new("payload", DataType::Utf8View, true),
            Arc::new(arrow_array::StringViewArray::from_iter_values(values)),
        )
    } else {
        (
            Field::new("payload", DataType::Utf8, true),
            Arc::new(StringArray::from_iter_values(values)),
        )
    };
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            payload_field,
        ])),
        vec![Arc::new(Int64Array::from(ids.to_vec())), payloads],
    )
    .unwrap()
}

fn merge_job(ds: &Arc<Dataset>, insert: bool, write_mode: MergeInsertWriteMode) -> MergeInsertJob {
    MergeInsertBuilder::try_new(ds.clone(), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(if insert {
            WhenNotMatched::InsertAll
        } else {
            WhenNotMatched::DoNothing
        })
        .write_mode(write_mode)
        .try_build()
        .unwrap()
}

async fn merge(ds: &Arc<Dataset>, ids: &[i64], write_mode: MergeInsertWriteMode) -> Arc<Dataset> {
    let batch = source(ids, false);
    let schema = batch.schema();
    let (ds, _) = merge_job(ds, false, write_mode)
        .execute_reader(RecordBatchIterator::new([Ok(batch)], schema))
        .await
        .unwrap();
    ds
}

async fn update_mode(ds: &Dataset) -> Option<UpdateMode> {
    match ds.read_transaction().await.unwrap().unwrap().operation {
        Operation::Update { update_mode, .. } => update_mode,
        other => panic!("expected an update, got {other:?}"),
    }
}

/// Every live row holds its original `meta`, and the new `payload` exactly when
/// its id was updated.
async fn assert_rows(ds: &Dataset, deleted_below: i64, updated: &[i64]) {
    let batch = ds.scan().try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<arrow_array::types::Int64Type>();
    let payloads = batch["payload"].as_string::<i32>();
    let metas = batch["meta"].as_string::<i32>();
    let mut live: Vec<_> = (0..batch.num_rows()).collect();
    live.sort_by_key(|row| ids.value(*row));
    let expected_ids: Vec<i64> = (deleted_below..ROWS_PER_FRAGMENT * FRAGMENTS).collect();
    assert_eq!(
        live.iter().map(|row| ids.value(*row)).collect::<Vec<_>>(),
        expected_ids
    );
    for row in live {
        let id = ids.value(row);
        let tag = if updated.contains(&id) { "new" } else { "old" };
        assert_eq!(payloads.value(row), payload(id, tag));
        assert_eq!(metas.value(row), format!(r#"{{"id":{id}}}"#));
    }
}

#[rstest::rstest]
#[case::few_rows(vec![3, 250], 0, Some(UpdateMode::RewriteRows))]
#[case::every_row(vec![], 0, Some(UpdateMode::RewriteColumns))]
// Fragment 0 is fully matched and costs more to move than to patch, but fragment
// 1 saves more than that, so the whole merge moves.
#[case::sum_of_fragments((0..ROWS_PER_FRAGMENT).chain([250]).collect(), 0, Some(UpdateMode::RewriteRows))]
// Rows 0..10 are deleted, so physical and logical offsets differ in fragment 0.
#[case::few_rows_after_deletions(vec![20, 250], 10, Some(UpdateMode::RewriteRows))]
#[tokio::test]
async fn test_auto_picks_cheaper_strategy(
    #[case] updated: Vec<i64>,
    #[case] deleted_below: i64,
    #[case] expected: Option<UpdateMode>,
    #[values(false, true)] view: bool,
) {
    // `every_row` matches every live row.
    let updated = if updated.is_empty() {
        (deleted_below..ROWS_PER_FRAGMENT * FRAGMENTS).collect()
    } else {
        updated
    };
    let ds = indexed_dataset(WriteParams::default(), deleted_below).await;
    let batch = source(&updated, view);
    let schema = batch.schema();
    let job = merge_job(&ds, false, MergeInsertWriteMode::Auto);
    let report = job
        .analyze_plan_report_batches(vec![batch.clone()])
        .await
        .unwrap();
    let expected_report = match expected {
        Some(UpdateMode::RewriteRows) => MergeInsertWriteStrategy::RewriteRows,
        _ => MergeInsertWriteStrategy::RewriteColumns,
    };
    assert_eq!(report.write_mode, expected_report);

    let (merged, stats) = job
        .execute_reader(RecordBatchIterator::new([Ok(batch)], schema))
        .await
        .unwrap();

    assert_eq!(update_mode(&merged).await, expected);
    assert_eq!(stats.num_updated_rows, updated.len() as u64);
    assert_rows(&merged, deleted_below, &updated).await;
}

/// Counts the data files being read. A read takes a few milliseconds, so that
/// reads issued together overlap.
#[derive(Debug, Default)]
struct DataFileReads {
    reading: Mutex<Vec<Path>>,
    peak: AtomicUsize,
}

impl DataFileReads {
    async fn track<T>(&self, location: &Path, read: impl Future<Output = T>) -> T {
        if !location.as_ref().starts_with("data/") {
            return read.await;
        }
        {
            let mut reading = self.reading.lock().unwrap();
            reading.push(location.clone());
            let files = reading.iter().collect::<HashSet<_>>().len();
            self.peak.fetch_max(files, Ordering::Relaxed);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
        let result = read.await;
        let mut reading = self.reading.lock().unwrap();
        let index = reading.iter().position(|path| path == location).unwrap();
        reading.swap_remove(index);
        result
    }
}

#[derive(Debug)]
struct TrackedReads {
    inner: Arc<dyn StorageBackend>,
    reads: Arc<DataFileReads>,
}

impl std::fmt::Display for TrackedReads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TrackedReads({})", self.inner)
    }
}

#[async_trait::async_trait]
impl StorageBackend for TrackedReads {
    async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
        self.reads
            .track(location, self.inner.get_opts(location, options))
            .await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> StorageResult<Vec<bytes::Bytes>> {
        self.reads
            .track(location, self.inner.get_ranges(location, ranges))
            .await
    }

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

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        opts: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, opts).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
        self.inner.copy_opts(from, to, opts).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> StorageResult<()> {
        self.inner.rename_opts(from, to, opts).await
    }
}

/// The omitted columns of a batch are read from all of its fragments at once.
/// Calls the move itself, because the join before it reads the fragments too.
#[tokio::test]
async fn test_moved_rows_read_fragments_concurrently() {
    let rows_per_file = 16;
    let fragments = ROWS_PER_FRAGMENT * FRAGMENTS / rows_per_file;
    let reads = Arc::new(DataFileReads::default());
    let tracked = reads.clone();
    let wrapper = TestBackendWrapper::new(move |inner| {
        let reads = tracked.clone();
        Arc::new(TrackedReads { inner, reads })
    });
    let ds = indexed_dataset(
        WriteParams {
            max_rows_per_file: rows_per_file as usize,
            store_params: Some(StorageParams {
                backend_wrappers: vec![Arc::new(wrapper)],
                ..Default::default()
            }),
            ..Default::default()
        },
        0,
    )
    .await;

    // One row of each fragment as the move receives it: the row address, the
    // columns the source supplies, and the helper column.
    let offset = 3;
    let ids: Vec<i64> = (0..fragments).map(|i| i * rows_per_file + offset).collect();
    let source = source(&ids, false);
    let fragment_ids = 0..fragments as u64;
    let addrs = fragment_ids.clone().map(|id| (id << 32) + offset as u64);
    let rows = RecordBatch::try_from_iter([
        (
            ROW_ADDR,
            Arc::new(UInt64Array::from_iter_values(addrs)) as ArrayRef,
        ),
        ("id", source["id"].clone()),
        ("payload", source["payload"].clone()),
        (
            "_fragment_id",
            Arc::new(UInt64Array::from_iter_values(fragment_ids)),
        ),
    ])
    .unwrap();

    reads.peak.store(0, Ordering::Relaxed);
    let schema = rows.schema();
    super::super::adaptive::move_rows(
        &ds,
        &schema,
        &["id".into()],
        reader_to_stream(Box::new(RecordBatchIterator::new(
            [Ok(rows)],
            schema.clone(),
        ))),
        "_fragment_id",
        super::super::adaptive::MoveRowsTarget {
            write_version: ds.manifest.data_storage_format.lance_file_format(),
            write_params: &WriteParams::default(),
            target_bases_info: &None,
            deletion_write_options: None,
            created_blob_payloads: None,
            pending_data_uploads: None,
        },
    )
    .await
    .unwrap();
    let peak = reads.peak.load(Ordering::Relaxed);
    assert!(peak > 1, "read {peak} of {fragments} fragments at a time");
}

/// The merge numbers the rows by fragment in a helper column. A table column of
/// the same name must keep its values, or take those the source supplies.
#[rstest::rstest]
#[tokio::test]
async fn test_table_column_named_like_the_fragment_helper(
    #[values(false, true)] supplied: bool,
    #[values(
        MergeInsertWriteMode::Auto,
        MergeInsertWriteMode::RewriteColumns,
        MergeInsertWriteMode::RewriteRows
    )]
    write_mode: MergeInsertWriteMode,
) {
    let rows = |ids: &[i64], tag: &str, scale: u64| {
        RecordBatch::try_from_iter([
            ("id", Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef),
            (
                "payload",
                Arc::new(StringArray::from_iter_values(
                    ids.iter().map(|id| payload(*id, tag)),
                )),
            ),
            (
                "_fragment_id",
                Arc::new(UInt64Array::from_iter_values(
                    ids.iter().map(|id| *id as u64 * scale),
                )),
            ),
            ("extra", Arc::new(Int64Array::from(ids.to_vec()))),
        ])
        .unwrap()
    };
    let ids: Vec<i64> = (0..ROWS_PER_FRAGMENT * FRAGMENTS).collect();
    let initial = rows(&ids, "old", 10);
    let schema = initial.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(initial)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAGMENT as usize,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    let columns: &[usize] = if supplied { &[0, 1, 2] } else { &[0, 1] };
    let batch = rows(&[3, 250], "new", 1000).project(columns).unwrap();
    let schema = batch.schema();
    let (merged, _) = merge_job(&Arc::new(ds), false, write_mode)
        .execute_reader(RecordBatchIterator::new([Ok(batch)], schema))
        .await
        .unwrap();

    if write_mode == MergeInsertWriteMode::Auto {
        assert_eq!(update_mode(&merged).await, Some(UpdateMode::RewriteRows));
    }

    let updated = merged
        .scan()
        .filter("id IN (3, 250)")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let scale = if supplied { 1000 } else { 10 };
    let mut values: Vec<_> = updated["_fragment_id"]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    values.sort();
    assert_eq!(values, [3 * scale, 250 * scale]);
}

#[tokio::test]
async fn test_explicit_write_modes_are_not_priced() {
    let ds = indexed_dataset(WriteParams::default(), 0).await;
    // Only `Auto` prices the two strategies; an explicit mode keeps the path it
    // had before, even on an input where Auto would move the few matched rows.
    let columns = merge(&ds, &[3, 250], MergeInsertWriteMode::RewriteColumns).await;
    assert_eq!(
        update_mode(&columns).await,
        Some(UpdateMode::RewriteColumns)
    );
    assert_rows(&columns, 0, &[3, 250]).await;
    let rows = merge(&ds, &[3, 250], MergeInsertWriteMode::RewriteRows).await;
    assert_eq!(update_mode(&rows).await, Some(UpdateMode::RewriteRows));
    assert_rows(&rows, 0, &[3, 250]).await;
}

#[rstest::rstest]
// V1 files have no per-field byte statistics, so both prices are zero: the tie
// must patch.
#[case::v1(WriteParams {
    data_storage_version: Some(LanceFileVersion::Legacy),
    ..Default::default()
}, false)]
#[case::stable_row_ids(WriteParams {
    enable_stable_row_ids: true,
    ..Default::default()
}, false)]
#[case::inserts(WriteParams::default(), true)]
#[tokio::test]
async fn test_auto_stays_on_patch(#[case] params: WriteParams, #[case] insert: bool) {
    let ds = indexed_dataset(params, 0).await;
    let mut ids = vec![3, 250];
    if insert {
        ids.push(ROWS_PER_FRAGMENT * FRAGMENTS);
    }
    let batch = source(&ids, false);
    let schema = batch.schema();
    let (merged, _) = merge_job(&ds, insert, MergeInsertWriteMode::Auto)
        .execute_reader(RecordBatchIterator::new([Ok(batch)], schema))
        .await
        .unwrap();

    assert_eq!(update_mode(&merged).await, Some(UpdateMode::RewriteColumns));
}

/// A blob column or a partially supplied struct cannot be priced, so Auto
/// stays on patch even when moving the few matched rows would be cheaper.
#[rstest::rstest]
#[case::blob(true)]
#[case::partial_struct(false)]
#[tokio::test]
async fn test_auto_stays_on_patch_for_unpriceable_columns(#[case] blob: bool) {
    use arrow_schema::Fields;

    let ids: Vec<i64> = (0..ROWS_PER_FRAGMENT).collect();
    let (extra_field, extra_column): (Field, ArrayRef) = if blob {
        let metadata =
            HashMap::from([(lance_arrow::BLOB_META_KEY.to_string(), "true".to_string())]);
        (
            Field::new("blob", DataType::LargeBinary, true).with_metadata(metadata),
            Arc::new(arrow_array::LargeBinaryArray::from_iter_values(
                ids.iter().map(|id| payload(*id, "blob").into_bytes()),
            )),
        )
    } else {
        let fields: Fields = vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ]
        .into();
        (
            Field::new("info", DataType::Struct(fields.clone()), true),
            Arc::new(StructArray::new(
                fields,
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        ids.iter().map(|id| *id as i32),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        ids.iter().map(|id| *id as i32 * 2),
                    )),
                ],
                None,
            )),
        )
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("payload", DataType::Utf8, true),
        extra_field,
    ]));
    let initial = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ids.clone())),
            Arc::new(StringArray::from_iter_values(
                ids.iter().map(|id| payload(*id, "old")),
            )),
            extra_column,
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(initial)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    let mut source_fields = vec![
        Field::new("id", DataType::Int64, true),
        Field::new("payload", DataType::Utf8, true),
    ];
    let mut source_columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![3])),
        Arc::new(StringArray::from_iter_values([payload(3, "new")])),
    ];
    if !blob {
        // Only one of the two children of `info`, so the column is not supplied
        // whole and the row cannot be assembled from the source.
        let fields: Fields = vec![Field::new("a", DataType::Int32, true)].into();
        source_fields.push(Field::new("info", DataType::Struct(fields.clone()), true));
        source_columns.push(Arc::new(StructArray::new(
            fields,
            vec![Arc::new(Int32Array::from(vec![30]))],
            None,
        )));
    }
    let source_schema = Arc::new(Schema::new(source_fields));
    let batch = RecordBatch::try_new(source_schema.clone(), source_columns).unwrap();
    let (merged, _) = merge_job(&Arc::new(ds), false, MergeInsertWriteMode::Auto)
        .execute_reader(RecordBatchIterator::new([Ok(batch)], source_schema))
        .await
        .unwrap();

    assert_eq!(update_mode(&merged).await, Some(UpdateMode::RewriteColumns));
}

#[tokio::test]
async fn test_moved_rows_conflict_with_concurrent_column_patch() {
    let ds = indexed_dataset(WriteParams::default(), 0).await;
    let batch = source(&[3, 250], false);
    let schema = batch.schema();
    let staged = merge_job(&ds, false, MergeInsertWriteMode::Auto)
        .execute_uncommitted(reader_to_stream(Box::new(RecordBatchIterator::new(
            [Ok(batch)],
            schema,
        ))))
        .await
        .unwrap();
    let Operation::Update { update_mode, .. } = &staged.transaction.operation else {
        panic!("expected an update");
    };
    assert_eq!(*update_mode, Some(UpdateMode::RewriteRows));

    // Another writer patches the payload of a row the staged merge moves.
    merge(&ds, &[3], MergeInsertWriteMode::RewriteColumns).await;

    let result = CommitBuilder::new(ds)
        .with_affected_rows(staged.affected_rows.unwrap())
        .execute(staged.transaction)
        .await;
    assert!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        "{result:?}"
    );
}

/// A `struct<a, b>` value, or a list of one such struct, per id, with the
/// children in the order of `names`. `a` holds the id and `b` holds `100 * id`.
fn nested_values(ids: &[i64], names: [&str; 2], in_list: bool) -> (Field, ArrayRef) {
    let fields: arrow_schema::Fields = names
        .iter()
        .map(|name| Field::new(*name, DataType::Int64, true))
        .collect();
    let children = names
        .iter()
        .map(|name| {
            let scale = if *name == "a" { 1 } else { 100 };
            Arc::new(Int64Array::from_iter_values(
                ids.iter().map(|id| id * scale),
            )) as ArrayRef
        })
        .collect();
    let mut array: ArrayRef = Arc::new(StructArray::new(fields, children, None));
    if in_list {
        let item = Arc::new(Field::new("item", array.data_type().clone(), true));
        let offsets = arrow_buffer::OffsetBuffer::from_lengths(ids.iter().map(|_| 1));
        array = Arc::new(arrow_array::ListArray::new(item, offsets, array, None));
    }
    (Field::new("info", array.data_type().clone(), true), array)
}

/// A source may order struct children differently from the table. Moving the
/// matched rows must still store every child under its own name.
#[rstest::rstest]
#[tokio::test]
async fn test_moved_rows_keep_reordered_struct_children(#[values(false, true)] in_list: bool) {
    let ids: Vec<i64> = (0..ROWS_PER_FRAGMENT).collect();
    let (info_field, info) = nested_values(&ids, ["a", "b"], in_list);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("note", DataType::Utf8, true),
        info_field,
    ]));
    let initial = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ids.clone())),
            Arc::new(StringArray::from_iter_values(
                ids.iter().map(|id| format!("note{id}")),
            )),
            info,
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(initial)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    // Row 3 receives the values of id 7, with `b` before `a`.
    let (source_field, source_info) = nested_values(&[7], ["b", "a"], in_list);
    let source_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        source_field,
    ]));
    let batch = RecordBatch::try_new(
        source_schema.clone(),
        vec![Arc::new(Int64Array::from(vec![3])), source_info],
    )
    .unwrap();
    let (merged, _) = merge_job(&Arc::new(ds), false, MergeInsertWriteMode::Auto)
        .execute_reader(RecordBatchIterator::new([Ok(batch)], source_schema))
        .await
        .unwrap();
    assert_eq!(update_mode(&merged).await, Some(UpdateMode::RewriteRows));

    let row = merged
        .scan()
        .filter("id = 3")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(row.num_rows(), 1);
    assert_eq!(row["note"].as_string::<i32>().value(0), "note3");
    let (_, expected) = nested_values(&[7], ["a", "b"], in_list);
    assert_eq!(&row["info"], &expected);
}
