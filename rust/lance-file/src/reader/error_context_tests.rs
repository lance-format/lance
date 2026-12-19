// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{error::Error as _, sync::Arc};

use arrow_array::RecordBatchIterator;
use futures::{StreamExt, TryStreamExt};
use lance_core::{Error, FieldId};
use lance_encoding::{
    decoder::{DecodeColumnError, DecoderPlugins, FilterExpression, PageEncoding},
    format::pb23::value_plane::Codec,
};
use lance_io::{ReadBatchParams::RangeFull, utils::CachedFileSize};
use object_store::path::Path;
use prost::Message;
use rstest::rstest;

use super::{
    FileReader, FileReaderOptions, ProjectedFileReader, error_context::with_file_context,
    tests::dense_repetition_index_batch,
};
use crate::{
    testing::{FsFixture, test_cache, write_lance_file},
    version::ConcreteFileVersion,
    versions,
    writer::FileWriterOptions,
};

fn check_corruption(error: &Error, file: &Path, section: &str) {
    let Error::CorruptFile { path, source, .. } = error else {
        panic!("expected CorruptFile, got {error}");
    };
    assert_eq!(path.as_ref(), section);
    let message = error.to_string();
    assert_eq!(message.matches(file.as_ref()).count(), 1, "{error}");
    let cause = source.source().expect("missing original decoder error");
    assert!(message.contains(&cause.to_string()), "{error}");
}

pub(super) async fn check_decode_errors(
    reader: FileReader,
    fs: &FsFixture,
    section: &str,
    stream_error: &Error,
) {
    let check = |error: &Error| check_corruption(error, &fs.tmp_path, section);
    check(stream_error);

    // All fixtures have at least three rows. A smaller batch forces buffered decoding.
    let buffered = reader
        .read_stream(RangeFull, 2, 2, FilterExpression::no_filter())
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap_err();
    check(&buffered);

    let mut tasks = reader
        .read_tasks(RangeFull, 1024, None, FilterExpression::no_filter())
        .await
        .unwrap();
    check(&tasks.next().await.unwrap().task.await.unwrap_err());

    let projection =
        versions::reader_projection_from_whole_schema(reader.schema(), reader.version());
    let projected = ProjectedFileReader::try_open(
        fs.scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        Some(projection),
        Arc::new(DecoderPlugins::default()),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let mut tasks = projected
        .read_tasks(RangeFull, 1024, None, FilterExpression::no_filter())
        .await
        .unwrap();
    check(&tasks.next().await.unwrap().task.await.unwrap_err());

    let error = tokio::task::spawn_blocking(move || {
        reader
            .read_stream_projected_blocking(RangeFull, 1024, None, FilterExpression::no_filter())
            .unwrap()
            .next()
            .unwrap()
            .unwrap_err()
    })
    .await
    .unwrap();
    check(&Error::from(error));
}

#[tokio::test]
async fn indexed_metadata_corruption_names_file_during_projection_preparation() {
    let fs = FsFixture::default();
    let batch = dense_repetition_index_batch(19003);
    let schema = batch.schema();
    let version = ConcreteFileVersion::V2_3;
    let written = write_lance_file(
        RecordBatchIterator::new([Ok(batch)], schema),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;
    let open = || async {
        fs.scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap()
    };
    let metadata = FileReader::read_all_metadata(&open().await).await.unwrap();
    let PageEncoding::Planar(layout) = &metadata.column_infos[0].page_infos[0].encoding else {
        panic!("expected a planar list page");
    };
    // Keep the protobuf length and file offsets intact, but exceed the two list layers.
    let mut layout = layout.clone();
    let original = layout.encode_to_vec();
    let Some(Codec::Chunked(values)) = layout.values.as_mut().unwrap().codec.as_mut() else {
        panic!("expected a chunked list page");
    };
    let levels = values.levels.as_mut().unwrap();
    assert!(levels.repetition_index.is_some());
    levels.repetition_index_depth = 3;
    let mut bytes = fs
        .object_store
        .read_one_all(&fs.tmp_path)
        .await
        .unwrap()
        .to_vec();
    let mut positions = bytes
        .windows(original.len())
        .enumerate()
        .filter_map(|(offset, window)| (window == original).then_some(offset));
    let start = positions.next().unwrap();
    assert!(positions.next().is_none());
    bytes[start..start + original.len()].copy_from_slice(&layout.encode_to_vec());
    fs.object_store.put(&fs.tmp_path, &bytes).await.unwrap();

    let section = "miniblock repetition index";
    let all_metadata = FileReader::read_all_metadata(&open().await)
        .await
        .unwrap_err();
    check_corruption(&all_metadata, &fs.tmp_path, section);
    let Err(opened) = FileReader::try_open(
        open().await,
        None,
        Arc::new(DecoderPlugins::default()),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    else {
        panic!("invalid index depth accepted on open");
    };
    check_corruption(&opened, &fs.tmp_path, section);

    let scheduler = open().await;
    let index = Arc::new(FileReader::read_metadata_index(&scheduler).await.unwrap());
    let io = Arc::new(crate::LanceEncodingsIo::new(scheduler));
    let cache = test_cache();
    let reader = ProjectedFileReader::try_open_with_metadata_index(
        io.clone(),
        (*fs.tmp_path).clone(),
        Some(versions::reader_projection_from_whole_schema(
            &written.schema,
            version,
        )),
        Arc::new(DecoderPlugins::default()),
        index.clone(),
        &cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let Err(error) = reader
        .read_tasks(RangeFull, 1024, None, FilterExpression::no_filter())
        .await
    else {
        panic!("invalid index depth accepted");
    };
    let estimate = reader.estimate_read(&[0..1], None).await.unwrap_err();
    let metadata = index
        .read_column_infos(io.as_ref(), &fs.tmp_path, &cache, &[0])
        .await
        .unwrap_err();
    for error in [error, estimate, metadata] {
        assert!(error.to_string().contains("depth=3"), "{error}");
        check_corruption(&error, &fs.tmp_path, "miniblock repetition index");
    }
}

#[test]
fn file_context_preserves_column_error_and_cause() {
    let path = Path::from("data.lance");
    let column = DecodeColumnError {
        field_name: "age".into(),
        field_id: FieldId::from(7),
        source: Error::internal("malformed page"),
    };
    let error = with_file_context(&path, column.into());
    let message = error.to_string();
    assert!(
        message.contains("data.lance")
            && message.contains("column 'age' (id 7)")
            && message.contains("malformed page"),
        "{message}"
    );
    let column = error
        .source()
        .unwrap()
        .source()
        .unwrap()
        .downcast_ref::<DecodeColumnError>()
        .unwrap();
    assert!(matches!(column.source, Error::Internal { .. }));
}

#[test]
fn file_context_is_idempotent_for_corruption() {
    let path = Path::from("data.lance");
    let error = with_file_context(&path, Error::corrupt_file_named("page", "bad offset"));
    check_corruption(&with_file_context(&path, error), &path, "page");
}

/// A batched read hands the same failure to every waiting request as
/// `Error::Shared` while other requests still hold it.
#[test]
fn file_context_names_file_for_shared_errors() {
    let path = Path::from("data.lance");
    let corrupt = Arc::new(Error::corrupt_file_named("page", "truncated metadata read"));
    let _other_waiter = corrupt.clone();
    let error = with_file_context(&path, Error::Shared { source: corrupt });
    check_corruption(&error, &path, "page");
    check_corruption(&with_file_context(&path, error), &path, "page");

    // Once no other request holds it, the error is unwrapped and named directly.
    let sole = Arc::new(Error::corrupt_file_named("page", "truncated metadata read"));
    let error = with_file_context(&path, Error::Shared { source: sole });
    check_corruption(&error, &path, "page");

    let column = Arc::new(Error::from(DecodeColumnError {
        field_name: "age".into(),
        field_id: FieldId::from(7),
        source: Error::internal("malformed page"),
    }));
    let _other_waiter = column.clone();
    let error = with_file_context(&path, Error::Shared { source: column });
    let error = with_file_context(&path, error);
    let message = error.to_string();
    assert_eq!(message.matches("data.lance").count(), 1, "{message}");
    assert!(message.contains("column 'age' (id 7)"), "{message}");
    // The original typed error stays reachable through the source chain.
    let shared = std::iter::successors(error.source(), |&e| e.source())
        .find_map(|e| e.downcast_ref::<Error>())
        .expect("missing shared error in source chain");
    let Error::Wrapped { error: root, .. } = shared.find_root() else {
        panic!("expected the wrapped column error, got {shared:?}");
    };
    assert!(root.is::<DecodeColumnError>());
}

#[test]
fn file_context_keeps_shared_errors_that_already_name_the_file() {
    let path = Path::from("data.lance");
    let named = Arc::new(with_file_context(
        &path,
        Error::corrupt_file_named("page", "bad offset"),
    ));
    let _other_waiter = named.clone();
    let error = with_file_context(&path, Error::Shared { source: named });
    assert!(matches!(error, Error::Shared { .. }), "{error:?}");
    assert_eq!(
        error.to_string().matches("data.lance").count(),
        1,
        "{error}"
    );
}

#[rstest]
#[case::input(Error::invalid_input("bad row"))]
#[case::unsupported(Error::not_supported("layout"))]
#[case::io(Error::io("read failed"))]
#[case::already_named(Error::corrupt_file(Path::from("data.lance"), "bad footer"))]
fn file_context_leaves_unrelated_errors_unchanged(#[case] error: Error) {
    let message = error.to_string();
    let kind = std::mem::discriminant(&error);
    let result = with_file_context(&Path::from("data.lance"), error);
    assert_eq!(std::mem::discriminant(&result), kind);
    assert_eq!(result.to_string(), message);
}
