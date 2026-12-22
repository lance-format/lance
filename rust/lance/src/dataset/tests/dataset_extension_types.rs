// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Extension types Lance does not know, over structs: the name and metadata
//! survive every rewrite, including on a struct with a blob v2 child.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::datatypes::{DurationNanosecondType, Int32Type};
use arrow_array::{
    Array, ArrayRef, DurationNanosecondArray, FixedSizeBinaryArray, Int32Array, RecordBatch,
    RecordBatchIterator, StringArray, StructArray, cast::AsArray,
};
use arrow_schema::{DataType, Field, Fields, Schema, TimeUnit};
use lance_arrow::{ARROW_EXT_META_KEY, ARROW_EXT_NAME_KEY};
use lance_core::utils::tempfile::{TempDir, TempStrDir};
use lance_file::version::LanceFileVersion;

use crate::Dataset;
use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::optimize::compact_files;
use crate::dataset::{ColumnAlteration, NewColumnTransform, UpdateBuilder, WriteMode, WriteParams};

fn with_extension(field: Field, name: &str, metadata: &str) -> Field {
    field.with_metadata(HashMap::from([
        (ARROW_EXT_NAME_KEY.to_string(), name.to_string()),
        (ARROW_EXT_META_KEY.to_string(), metadata.to_string()),
    ]))
}

/// The extension name and metadata of `column`, in the dataset schema and in a
/// scan of it.
async fn assert_extension(dataset: &Dataset, column: &str, name: &str, metadata: &str) {
    let expected = HashMap::from([
        (ARROW_EXT_NAME_KEY.to_string(), name.to_string()),
        (ARROW_EXT_META_KEY.to_string(), metadata.to_string()),
    ]);
    let field = dataset.schema().field(column).unwrap();
    for (key, value) in &expected {
        assert_eq!(field.metadata.get(key), Some(value), "schema of {column}");
    }
    let mut scan = dataset.scan();
    scan.project(&[column]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let scanned = batch.schema().field_with_name(column).unwrap().clone();
    for (key, value) in &expected {
        assert_eq!(scanned.metadata().get(key), Some(value), "scan of {column}");
    }
}

fn tagged_struct_batch(ids: &[i32], tagged: bool) -> RecordBatch {
    let fields = Fields::from(vec![Field::new("a", DataType::Int32, true)]);
    let meta = Field::new("meta", DataType::Struct(fields.clone()), true);
    let meta = if tagged {
        with_extension(meta, "example.unknown", "v1")
    } else {
        meta
    };
    let values = StructArray::new(
        fields,
        vec![Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef],
        None,
    );
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            meta,
        ])),
        vec![Arc::new(Int32Array::from(ids.to_vec())), Arc::new(values)],
    )
    .unwrap()
}

#[tokio::test]
async fn test_unknown_extension_on_struct_survives_rewrites() {
    let dir = TempStrDir::default();
    let batch = tagged_struct_batch(&[1, 2], true);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let check = |dataset: Dataset| async move {
        assert_extension(&dataset, "meta", "example.unknown", "v1").await;
        dataset
    };
    dataset = check(dataset).await;

    // An append whose batch carries the columns in another order.
    let appended = tagged_struct_batch(&[3], true);
    let reordered = appended.project(&[1, 0]).unwrap();
    dataset = Dataset::write(
        RecordBatchIterator::new([Ok(reordered.clone())], reordered.schema()),
        Arc::new(dataset),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset = check(dataset).await;

    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("twice".into(), "id * 2".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    dataset = check(dataset).await;

    dataset
        .alter_columns(&[ColumnAlteration::new("twice".into()).rename("double".into())])
        .await
        .unwrap();
    dataset = check(dataset).await;

    dataset.drop_columns(&["double"]).await.unwrap();
    dataset = check(dataset).await;

    dataset = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 1")
        .unwrap()
        .set("id", "10")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    dataset = check(dataset).await;

    compact_files(&mut dataset, Default::default(), None)
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    let dataset = check(dataset).await;
    assert_eq!(dataset.count_rows(None).await.unwrap(), 3);
}

/// A column that `add_columns` copies with SQL reads back like its source, so
/// JSON stays JSON instead of turning into its stored bytes.
#[tokio::test]
async fn test_add_columns_sql_copy_keeps_extension_type() {
    let uuid = with_extension(
        Field::new("uuid", DataType::FixedSizeBinary(16), true),
        "arrow.uuid",
        "",
    );
    let json = with_extension(Field::new("json", DataType::Utf8, true), "arrow.json", "");
    let uuids: ArrayRef = Arc::new(
        FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            [Some([1u8; 16]), None, Some([3u8; 16])].into_iter(),
            16,
        )
        .unwrap(),
    );
    let documents: ArrayRef =
        Arc::new(StringArray::from(vec![Some(r#"{"a":1}"#), None, Some("2")]));
    let nested = StructArray::new(Fields::from(vec![uuid.clone()]), vec![uuids.clone()], None);
    let schema = Arc::new(Schema::new(vec![
        uuid,
        json,
        Field::new("s", nested.data_type().clone(), true),
    ]));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![uuids, documents, Arc::new(nested)]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let expressions = [
        ("uuid_copy", "uuid"),
        ("json_copy", "json"),
        ("nested_copy", "s.uuid"),
        ("uuid_bytes", "arrow_cast(uuid, 'Binary')"),
    ];
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(
                expressions
                    .iter()
                    .map(|(name, expression)| (name.to_string(), expression.to_string()))
                    .collect(),
            ),
            None,
            None,
        )
        .await
        .unwrap();

    let result = dataset.scan().try_into_batch().await.unwrap();
    let schema = result.schema();
    let extension = |column: &str| {
        let field = schema.field_with_name(column).unwrap();
        field.metadata().get(ARROW_EXT_NAME_KEY).cloned()
    };
    for (copy, source) in [
        ("uuid_copy", "uuid"),
        ("json_copy", "json"),
        ("nested_copy", "uuid"),
    ] {
        assert_eq!(&result[copy], &result[source], "{copy}");
        assert!(extension(source).is_some(), "{source}");
        assert_eq!(extension(copy), extension(source), "{copy}");
    }
    // Converted values are no longer of the extension type.
    assert_eq!(extension("uuid_bytes"), None);
}

const MEDIA: &str = "example.media";

fn media_fields() -> Fields {
    let time = DataType::Duration(TimeUnit::Nanosecond);
    Fields::from(vec![
        blob_field("source", true),
        Field::new("start", time.clone(), true),
        Field::new("end", time, true),
    ])
}

/// `{id, media: example.media {source: blob v2, start, end}}`; each source is a
/// URI or inline bytes.
fn media_batch(ids: &[i32], sources: &[Source<'_>], starts: &[Option<i64>]) -> RecordBatch {
    let mut blobs = BlobArrayBuilder::new(sources.len());
    for source in sources {
        match source {
            Source::Uri(uri) => blobs.push_uri(*uri).unwrap(),
            Source::Bytes(bytes) => blobs.push_bytes(bytes).unwrap(),
        }
    }
    let ends = starts
        .iter()
        .map(|start| start.map(|start| start + 10_000_000_000))
        .collect::<Vec<_>>();
    let media = StructArray::new(
        media_fields(),
        vec![
            blobs.finish().unwrap(),
            Arc::new(DurationNanosecondArray::from(starts.to_vec())) as ArrayRef,
            Arc::new(DurationNanosecondArray::from(ends)) as ArrayRef,
        ],
        None,
    );
    let media_field = with_extension(
        Field::new("media", DataType::Struct(media_fields()), true),
        MEDIA,
        "{}",
    );
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            media_field,
        ])),
        vec![Arc::new(Int32Array::from(ids.to_vec())), Arc::new(media)],
    )
    .unwrap()
}

enum Source<'a> {
    Uri(&'a str),
    Bytes(&'a [u8]),
}

async fn read_sources(dataset: &Arc<Dataset>, rows: &[u64]) -> Vec<Vec<u8>> {
    let blobs = dataset
        .take_blobs_by_indices(rows, "media.source")
        .await
        .unwrap();
    let mut out = Vec::new();
    for blob in blobs {
        out.push(blob.unwrap().read().await.unwrap().to_vec());
    }
    out
}

async fn starts(dataset: &Dataset) -> Vec<(i32, Option<i64>)> {
    let mut scan = dataset.scan();
    scan.project(&["id", "media"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>();
    let start = batch["media"].as_struct()["start"].as_primitive::<DurationNanosecondType>();
    let mut out = (0..batch.num_rows())
        .map(|row| {
            (
                ids.value(row),
                start.is_valid(row).then(|| start.value(row)),
            )
        })
        .collect::<Vec<_>>();
    out.sort();
    out
}

#[tokio::test]
async fn test_extension_struct_with_blob_source_round_trips() {
    let files = TempDir::default();
    let external = files.std_path().join("one.bin");
    std::fs::write(&external, b"external-bytes").unwrap();
    let uri = format!("file://{}", external.display());
    let dir = TempStrDir::default();
    let params = || WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        allow_external_blob_outside_bases: true,
        ..Default::default()
    };

    let batch = media_batch(
        &[0, 1],
        &[Source::Uri(&uri), Source::Bytes(b"inline-bytes")],
        &[Some(41_000_000_000), None],
    );
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(params()),
    )
    .await
    .unwrap();

    let dataset = crate::dataset::blob::test_util::with_legacy_blob_reads(&dataset).await;
    // The struct keeps its name; its blob child keeps blob v2.
    assert_extension(&dataset, "media", MEDIA, "{}").await;
    assert!(dataset.schema().field("media.source").unwrap().is_blob_v2());
    let arrow = Schema::from(dataset.schema());
    assert_eq!(
        arrow
            .field_with_name("media")
            .unwrap()
            .metadata()
            .get(ARROW_EXT_NAME_KEY)
            .map(String::as_str),
        Some(MEDIA)
    );

    // Scan, take, and blob reads of the child.
    assert_eq!(
        starts(&dataset).await,
        vec![(0, Some(41_000_000_000)), (1, None)]
    );
    let taken = dataset
        .take(&[1], dataset.schema().project(&["id", "media"]).unwrap())
        .await
        .unwrap();
    assert_eq!(taken.num_rows(), 1);
    assert_eq!(taken["id"].as_primitive::<Int32Type>().value(0), 1);
    let dataset = Arc::new(dataset);
    assert_eq!(
        read_sources(&dataset, &[0, 1]).await,
        vec![b"external-bytes".to_vec(), b"inline-bytes".to_vec()]
    );

    // Update rewrites whole rows, struct and blob included.
    let dataset = UpdateBuilder::new(dataset)
        .update_where("id = 1")
        .unwrap()
        .set("id", "11")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    assert_eq!(
        starts(&dataset).await,
        vec![(0, Some(41_000_000_000)), (11, None)]
    );
    let mut sources = read_sources(&dataset, &[0, 1]).await;
    sources.sort();
    assert_eq!(
        sources,
        vec![b"external-bytes".to_vec(), b"inline-bytes".to_vec()]
    );

    // Compaction merges fragments without losing either kind of source.
    let appended = media_batch(&[2], &[Source::Bytes(b"appended")], &[Some(5)]);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
        dataset,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..params()
        }),
    )
    .await
    .unwrap();
    compact_files(&mut dataset, Default::default(), None)
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    assert_extension(&dataset, "media", MEDIA, "{}").await;
    assert_eq!(
        starts(&dataset).await,
        vec![(0, Some(41_000_000_000)), (2, Some(5)), (11, None)]
    );
    let dataset = Arc::new(dataset);
    let mut sources = read_sources(&dataset, &[0, 1, 2]).await;
    sources.sort();
    assert_eq!(
        sources,
        vec![
            b"appended".to_vec(),
            b"external-bytes".to_vec(),
            b"inline-bytes".to_vec()
        ]
    );
}
