// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Footer and schema validation, metadata accounting and global buffers.

use super::tests::create_some_file;
use crate::raw_section::RawSectionReader;
use crate::reader::{EncodedBatchReaderExt, FileReader, FileReaderOptions};
use crate::testing::{FsFixture, test_cache, write_lance_file};
use crate::version::ConcreteFileVersion;
use crate::versions;
use crate::writer::{FileWriterOptions, PAGE_BUFFER_ALIGNMENT};
use arrow_array::{ArrayRef, Decimal32Array, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use bytes::Bytes;
use lance_core::datatypes::Schema;
use lance_encoding::{
    decoder::DecoderPlugins,
    encoder::{EncodedBatch, EncodingOptions, encode_batch},
};
use lance_io::utils::CachedFileSize;
use prost::Message;
use rstest::rstest;
use std::sync::Arc;

#[rstest]
#[case::before_metadata_region(90, 5)]
#[case::after_metadata_region(190, 20)]
fn test_decode_cmo_table_rejects_out_of_range_offsets(#[case] position: u64, #[case] length: u64) {
    let mut cmo_table = [0; 16];
    cmo_table[0..8].copy_from_slice(&position.to_le_bytes());
    cmo_table[8..16].copy_from_slice(&length.to_le_bytes());
    let footer = super::Footer {
        column_meta_start: 100,
        column_meta_offsets_start: 200,
        global_buff_offsets_start: 200,
        num_global_buffers: 0,
        num_columns: 1,
        major_version: 2,
        minor_version: 1,
    };

    let err = FileReader::decode_cmo_table(Bytes::copy_from_slice(&cmo_table), &footer)
        .expect_err("out-of-range CMO entries must be rejected");
    assert!(
        matches!(err, lance_core::Error::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );
}

async fn write_file_with_global_buffer(fs: &FsFixture, buffer: Bytes) {
    let lance_schema =
        lance_core::datatypes::Schema::try_from(&ArrowSchema::new(vec![Field::new(
            "foo",
            DataType::Int32,
            true,
        )]))
        .unwrap();

    let mut file_writer = versions::v2_1::create_writer(
        fs.storage.create(&fs.tmp_path).await.unwrap(),
        lance_schema,
        FileWriterOptions::default(),
    )
    .unwrap();

    let buf_index = file_writer.add_global_buffer(buffer).await.unwrap();
    assert_eq!(buf_index, 1);

    file_writer.finish().await.unwrap();
}

#[test]
fn test_decode_footer_reports_actual_magic_bytes_on_mismatch() {
    // decode_footer only reads the trailing FOOTER_LEN bytes, so a buffer of
    // zeros with a bad 4-byte magic at the end is enough to trigger the check.
    let mut footer_bytes = vec![0u8; super::FOOTER_LEN];
    let bad_magic = b"BAD!";
    let len = footer_bytes.len();
    footer_bytes[len - 4..].copy_from_slice(bad_magic);

    let error = FileReader::decode_footer(&Bytes::from(footer_bytes))
        .expect_err("footer with wrong magic must fail to decode");

    let message = error.to_string();
    assert!(
        message.contains(&format!("{:?}", bad_magic.as_slice())),
        "error should report the bytes actually read, got: {message}"
    );
    assert!(
        message.contains(&format!("{:?}", super::MAGIC)),
        "error should still report the expected magic, got: {message}"
    );
}

#[test]
fn test_validate_footer_rejects_out_of_order_offsets() {
    let footer = crate::reader::Footer {
        column_meta_start: 300,
        column_meta_offsets_start: 200,
        global_buff_offsets_start: 400,
        num_global_buffers: 1,
        num_columns: 1,
        major_version: 2,
        minor_version: 2,
    };
    let error = FileReader::validate_footer(&footer, 1024)
        .expect_err("out-of-order footer offsets must fail");
    assert!(
        error
            .to_string()
            .contains("is after the column metadata offsets table start"),
        "unexpected error: {error}"
    );
}

#[test]
fn test_validate_footer_rejects_offset_past_end() {
    let footer = crate::reader::Footer {
        column_meta_start: 100,
        column_meta_offsets_start: 200,
        global_buff_offsets_start: 2048,
        num_global_buffers: 1,
        num_columns: 1,
        major_version: 2,
        minor_version: 2,
    };
    let error = FileReader::validate_footer(&footer, 1024).expect_err("offset past the file end");
    assert!(
        error.to_string().contains("beyond the file size"),
        "unexpected error: {error}"
    );
}

/// Opening a footer-only file whose offsets are out of order or past its end
/// must return an error instead of underflowing when sizing the tail reads.
#[rstest]
#[case::out_of_order(30, 20, 10, "is after the")]
#[case::past_end(0, 0, 1 << 40, "beyond the file size 40")]
#[tokio::test]
async fn test_open_rejects_footer_only_file_with_bad_offsets(
    #[case] column_meta_start: u64,
    #[case] column_meta_offsets_start: u64,
    #[case] global_buff_offsets_start: u64,
    #[case] expected_message: &str,
) {
    let mut footer = Vec::with_capacity(super::FOOTER_LEN);
    footer.extend_from_slice(&column_meta_start.to_le_bytes());
    footer.extend_from_slice(&column_meta_offsets_start.to_le_bytes());
    footer.extend_from_slice(&global_buff_offsets_start.to_le_bytes());
    footer.extend_from_slice(&1u32.to_le_bytes());
    footer.extend_from_slice(&1u32.to_le_bytes());
    footer.extend_from_slice(&2u16.to_le_bytes());
    footer.extend_from_slice(&1u16.to_le_bytes());
    footer.extend_from_slice(super::MAGIC);

    let fs = FsFixture::default();
    fs.storage.put(&fs.tmp_path, &footer).await.unwrap();
    let scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let error = FileReader::read_all_metadata(&scheduler)
        .await
        .expect_err("bad footer offsets must be rejected");
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "expected CorruptFile, got {error:?}"
    );
    assert!(
        error.to_string().contains(expected_message),
        "unexpected error: {error}"
    );
}

#[test]
fn test_decode_schema_rejects_missing_schema() {
    use prost::Message;

    let descriptor = crate::format::pb::FileDescriptor {
        length: 0,
        schema: None,
    };
    let error = FileReader::decode_schema(
        Bytes::from(descriptor.encode_to_vec()),
        ConcreteFileVersion::V2_1,
    )
    .expect_err("a file descriptor without a schema must fail");
    assert!(
        error.to_string().contains("missing its schema"),
        "unexpected error: {error}"
    );
}

/// The schema spec makes a file below version 2.3 whose schema holds a
/// `decimal:32` or `decimal:64` field, at any depth, invalid.
#[rstest]
#[case::v2_0(ConcreteFileVersion::V2_0, true)]
#[case::v2_2(ConcreteFileVersion::V2_2, true)]
#[case::v2_3(ConcreteFileVersion::V2_3, false)]
fn test_decode_schema_rejects_decimal32_and_decimal64_below_v2_3(
    #[case] version: ConcreteFileVersion,
    #[case] is_rejected: bool,
) {
    let item = Arc::new(Field::new("item", DataType::Decimal32(9, 2), true));
    let schema = Schema::try_from(&ArrowSchema::new(vec![Field::new(
        "d",
        DataType::FixedSizeList(item, 2),
        true,
    )]))
    .unwrap();
    let fields_with_meta = crate::datatypes::FieldsWithMeta::from(&schema);
    let descriptor = crate::format::pb::FileDescriptor {
        length: 0,
        schema: Some(crate::format::pb::Schema {
            fields: fields_with_meta.fields.0,
            metadata: fields_with_meta.metadata,
        }),
    };
    let result = FileReader::decode_schema(Bytes::from(descriptor.encode_to_vec()), version);
    if is_rejected {
        let error = result.unwrap_err();
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "{version}: {error}"
        );
        assert!(
            error
                .to_string()
                .contains("which requires file version 2.3 or later"),
            "{version}: {error}"
        );
    } else {
        result.unwrap();
    }
}

/// A caller-supplied schema, taken from the manifest, skips the file's own
/// descriptor, so the file version rule has to apply to it as well.
#[rstest]
#[case::v2_2(ConcreteFileVersion::V2_2, true)]
#[case::v2_3(ConcreteFileVersion::V2_3, false)]
#[tokio::test]
async fn test_known_schema_rejects_decimal32_and_decimal64_below_v2_3(
    #[case] version: ConcreteFileVersion,
    #[case] is_rejected: bool,
) {
    // A 2.2 file cannot hold Decimal32, so that case writes Int32 values and only
    // the known schema says Decimal32.
    let values: ArrayRef = match version {
        ConcreteFileVersion::V2_3 => Arc::new(
            Decimal32Array::from(vec![1, 2, 3])
                .with_precision_and_scale(9, 2)
                .unwrap(),
        ),
        _ => Arc::new(Int32Array::from(vec![1, 2, 3])),
    };
    let batch = RecordBatch::try_from_iter([("d", values)]).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;
    let known_schema = Arc::new(
        Schema::try_from(&ArrowSchema::new(vec![Field::new(
            "d",
            DataType::Decimal32(9, 2),
            true,
        )]))
        .unwrap(),
    );
    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let result =
        FileReader::read_metadata_index_with_schema(&file_scheduler, known_schema, 3).await;
    if !is_rejected {
        result.unwrap();
        return;
    }
    let error = result.expect_err("a 2.2 file cannot hold a Decimal32 field");
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("which requires file version 2.3 or later"),
        "{error}"
    );
}

/// Every entry point that decodes a file's own schema passes that file's footer version
/// to the Decimal32/Decimal64 rule: a 2.3 file relabelled 2.2 is rejected by each.
#[rstest]
#[case::read_all_metadata("read_all_metadata")]
#[case::read_schema("read_schema")]
#[case::read_metadata_index("read_metadata_index")]
#[case::read_managed_blob_columns("read_managed_blob_columns")]
#[case::raw_section_open("raw_section_open")]
#[case::self_described_lance("self_described_lance")]
#[tokio::test]
async fn test_file_version_from_footer_rejects_decimal32_below_v2_3(#[case] entry: &str) {
    let values: ArrayRef = Arc::new(
        Decimal32Array::from(vec![1, 2, 3])
            .with_precision_and_scale(9, 2)
            .unwrap(),
    );
    let batch = RecordBatch::try_from_iter([("d", values)]).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &fs,
        ConcreteFileVersion::V2_3,
        FileWriterOptions::default(),
    )
    .await;
    // The footer ends with the major and minor version (u16 each) and the magic.
    let mut bytes = fs
        .storage
        .read_one_all(&fs.tmp_path)
        .await
        .unwrap()
        .to_vec();
    let minor = bytes.len() - 6;
    assert_eq!(u16::from_le_bytes([bytes[minor], bytes[minor + 1]]), 3);
    bytes[minor..minor + 2].copy_from_slice(&2_u16.to_le_bytes());
    fs.storage.put(&fs.tmp_path, &bytes).await.unwrap();

    let scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let error = match entry {
        "read_all_metadata" => FileReader::read_all_metadata(&scheduler).await.err(),
        "read_schema" => FileReader::read_schema(&scheduler).await.err(),
        "read_metadata_index" => FileReader::read_metadata_index(&scheduler).await.err(),
        "read_managed_blob_columns" => {
            FileReader::read_managed_blob_columns(&scheduler, usize::MAX)
                .await
                .err()
        }
        "raw_section_open" => RawSectionReader::open(
            fs.storage.clone(),
            (*fs.tmp_path).clone(),
            Default::default(),
            None,
        )
        .await
        .err(),
        "self_described_lance" => {
            EncodedBatch::try_from_self_described_lance(Bytes::from(bytes.clone())).err()
        }
        other => panic!("unknown entry point {other}"),
    }
    .expect("a 2.2 footer cannot carry a Decimal32 field");
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "{entry}: {error}"
    );
    assert!(
        error.to_string().contains("File version 2.2 has field 'd'"),
        "{entry}: {error}"
    );
    if entry != "self_described_lance" {
        let message = error.to_string();
        assert_eq!(
            message.matches(fs.tmp_path.as_ref().as_ref()).count(),
            1,
            "{entry}: {error}"
        );
    }
}

/// An out-of-range or non-canonical `decimal:32` stored by another writer fails to
/// open with a schema error rather than a panic in `Field::data_type`.
#[rstest]
#[case::precision_beyond_width("decimal:32:10:2")]
#[case::signed_width("decimal:+32:9:2")]
fn test_decode_schema_rejects_invalid_decimal32_logical_type(#[case] logical_type: &str) {
    let schema = Schema::try_from(&ArrowSchema::new(vec![Field::new(
        "d",
        DataType::Decimal32(9, 2),
        true,
    )]))
    .unwrap();
    let mut fields_with_meta = crate::datatypes::FieldsWithMeta::from(&schema);
    fields_with_meta.fields.0[0].logical_type = logical_type.to_string();
    let descriptor = crate::format::pb::FileDescriptor {
        length: 0,
        schema: Some(crate::format::pb::Schema {
            fields: fields_with_meta.fields.0,
            metadata: fields_with_meta.metadata,
        }),
    };
    let error = FileReader::decode_schema(
        Bytes::from(descriptor.encode_to_vec()),
        ConcreteFileVersion::V2_3,
    )
    .expect_err("an invalid Decimal32 logical type must fail to open");
    assert!(
        matches!(error, lance_core::Error::Schema { .. }),
        "{logical_type}: {error}"
    );
    assert!(
        error.to_string().contains("Invalid logical type"),
        "{logical_type}: {error}"
    );
}

/// A mini-lance file has no schema of its own, so the caller's schema gets the
/// file version rule.
#[tokio::test]
async fn test_mini_lance_rejects_decimal32_and_decimal64_below_v2_3() {
    let data = arrow_array::record_batch!(("d", Int32, [1, 2, 3])).unwrap();
    let int_schema = Arc::new(Schema::try_from(data.schema().as_ref()).unwrap());
    let encoding_options = EncodingOptions {
        cache_bytes_per_column: 4096,
        max_page_bytes: 32 * 1024 * 1024,
        keep_original_array: true,
        buffer_alignment: 64,
    };
    let encoded_batch = encode_batch(
        &data,
        int_schema,
        crate::versions::v2_0::encoding_strategy().as_ref(),
        &encoding_options,
    )
    .await
    .unwrap();
    let bytes = versions::encode_mini_batch(ConcreteFileVersion::V2_0, &encoded_batch).unwrap();
    let decimal_schema = Schema::try_from(&ArrowSchema::new(vec![Field::new(
        "d",
        DataType::Decimal32(9, 2),
        true,
    )]))
    .unwrap();
    let error = EncodedBatch::try_from_mini_lance(bytes, &decimal_schema)
        .expect_err("a 2.0 file cannot hold a Decimal32 field");
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("which requires file version 2.3 or later"),
        "{error}"
    );
}

#[test]
fn test_decode_gbo_table_rejects_impossible_buffer_count() {
    let footer = crate::reader::Footer {
        column_meta_start: 0,
        column_meta_offsets_start: 0,
        global_buff_offsets_start: 0,
        num_global_buffers: u32::MAX,
        num_columns: 0,
        major_version: 2,
        minor_version: 2,
    };
    let error = FileReader::do_decode_gbo_table(&Bytes::new(), &footer)
        .expect_err("an impossible global buffer count must fail before allocating");
    assert!(
        error
            .to_string()
            .contains("Global buffer offsets table has"),
        "unexpected error: {error}"
    );
}

#[derive(Clone, Copy, Debug)]
enum MetadataReadPath {
    Full,
    Indexed,
    Schema,
}

#[derive(Clone, Copy, Debug)]
enum InvalidGboDescriptor {
    Unaligned,
    PastEof,
    Overflowing,
}

#[rstest]
#[case::schema_past_eof(
    MetadataReadPath::Schema,
    InvalidGboDescriptor::PastEof,
    "outside file"
)]
#[case::full_unaligned(MetadataReadPath::Full, InvalidGboDescriptor::Unaligned, "not aligned")]
#[case::full_past_eof(MetadataReadPath::Full, InvalidGboDescriptor::PastEof, "outside file")]
#[case::full_overflowing(MetadataReadPath::Full, InvalidGboDescriptor::Overflowing, "overflows")]
#[case::indexed_unaligned(
    MetadataReadPath::Indexed,
    InvalidGboDescriptor::Unaligned,
    "not aligned"
)]
#[case::indexed_past_eof(
    MetadataReadPath::Indexed,
    InvalidGboDescriptor::PastEof,
    "outside file"
)]
#[case::indexed_overflowing(
    MetadataReadPath::Indexed,
    InvalidGboDescriptor::Overflowing,
    "overflows"
)]
#[tokio::test]
async fn test_metadata_rejects_invalid_gbo_descriptor(
    #[case] read_path: MetadataReadPath,
    #[case] invalid_descriptor: InvalidGboDescriptor,
    #[case] expected_message: &str,
) {
    let fs = FsFixture::default();
    write_file_with_global_buffer(&fs, Bytes::from_static(b"hello")).await;

    let mut file_bytes = fs
        .storage
        .read_one_all(&fs.tmp_path)
        .await
        .unwrap()
        .to_vec();
    let file_len = file_bytes.len() as u64;
    let footer = FileReader::decode_footer(&Bytes::copy_from_slice(&file_bytes)).unwrap();
    let gbo_table_start = usize::try_from(footer.global_buff_offsets_start).unwrap();
    let alignment = PAGE_BUFFER_ALIGNMENT as u64;
    let (position, size) = match invalid_descriptor {
        InvalidGboDescriptor::Unaligned => (1, 0),
        InvalidGboDescriptor::PastEof => (((file_len + alignment) / alignment) * alignment, 0),
        InvalidGboDescriptor::Overflowing => (u64::MAX - (u64::MAX % alignment), alignment),
    };
    file_bytes[gbo_table_start..gbo_table_start + 8].copy_from_slice(&position.to_le_bytes());
    file_bytes[gbo_table_start + 8..gbo_table_start + 16].copy_from_slice(&size.to_le_bytes());
    fs.storage.put(&fs.tmp_path, &file_bytes).await.unwrap();

    let scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let error = match read_path {
        MetadataReadPath::Schema => FileReader::read_schema(&scheduler).await.map(|_| ()),
        MetadataReadPath::Full => FileReader::read_all_metadata(&scheduler).await.map(|_| ()),
        MetadataReadPath::Indexed => FileReader::read_metadata_index(&scheduler)
            .await
            .map(|_| ()),
    }
    .expect_err("invalid GBO descriptor must fail before metadata I/O");

    assert!(
        matches!(error, lance_core::Error::InvalidInput { .. }),
        "expected InvalidInput, got {error:?}"
    );
    assert!(
        error.to_string().contains(expected_message),
        "unexpected error: {error}"
    );
}

/// A global buffer that fits inside the tail region captured at open is served
/// from memory with no additional I/O.  A buffer larger than that window cannot
/// fit and falls back to a dedicated read.  Both must round-trip correctly.
#[rstest]
#[case::within_tail_window(true)]
#[case::outside_tail_window(false)]
#[tokio::test]
async fn test_read_global_buffer(#[case] within_window: bool) {
    let fs = FsFixture::default();

    let block_size = fs.storage.block_size();
    let buffer = if within_window {
        Bytes::from_static(b"hello")
    } else {
        Bytes::from(vec![7u8; 2 * block_size])
    };
    let expected_read_iops = if within_window { 0 } else { 1 };

    write_file_with_global_buffer(&fs, buffer.clone()).await;

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    // The user buffer should be retained only when it fits the tail window, and
    // the schema (buffer 0) is never retained.
    let retained = &file_reader.metadata().retained_global_buffers;
    assert!(!retained.contains_key(&0), "schema must not be retained");
    assert_eq!(retained.contains_key(&1), within_window);

    // Reset the IO counters so we only measure the read_global_buffer call.
    fs.storage.io_stats_incremental();

    let buf = file_reader.read_global_buffer(1).await.unwrap();
    assert_eq!(buf, buffer);

    let stats = fs.storage.io_stats_incremental();
    assert_eq!(stats.read_iops, expected_read_iops);
}

#[tokio::test]
async fn test_clear_retained_global_buffers_releases_tail_copy_and_falls_back() {
    use lance_core::deepsize::DeepSizeOf;
    let fs = FsFixture::default();
    let block_size = fs.storage.block_size();
    // Keep total file size > block_size so Storage does not wrap it in
    // SmallReader (which caches the full file), while setting a larger tail
    // read window so global buffer 1 is still retained at open time.
    let buffer = Bytes::from(vec![42u8; block_size + 256]);
    write_file_with_global_buffer(&fs, buffer.clone()).await;

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap()
        .with_metadata_read_size(4 * block_size)
        .unwrap();
    let mut file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    assert!(
        file_reader
            .metadata()
            .retained_global_buffers
            .contains_key(&1)
    );
    let size_before = file_reader.metadata().deep_size_of();
    fs.storage.io_stats_incremental();
    assert_eq!(file_reader.read_global_buffer(1).await.unwrap(), buffer);
    assert_eq!(fs.storage.io_stats_incremental().read_iops, 0);

    file_reader.clear_retained_global_buffers();
    assert!(file_reader.metadata().retained_global_buffers.is_empty());
    assert!(file_reader.metadata().deep_size_of() < size_before);

    assert_eq!(file_reader.read_global_buffer(1).await.unwrap(), buffer);
    assert_eq!(fs.storage.io_stats_incremental().read_iops, 1);
}

/// A file whose only global buffer is the schema (i.e. a plain data file, the
/// common case) must retain nothing — there is no user buffer to serve.
#[tokio::test]
async fn test_read_global_buffer_no_user_buffers() {
    let fs = FsFixture::default();
    create_some_file(&fs, ConcreteFileVersion::V2_1).await;

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    let metadata = file_reader.metadata();
    assert_eq!(metadata.file_buffers.len(), 1, "expected only the schema");
    assert!(
        metadata.retained_global_buffers.is_empty(),
        "a file with no user global buffers must retain nothing"
    );
}

#[rstest]
#[tokio::test]
async fn test_deep_size_of_includes_column_metadata(
    #[values(
        ConcreteFileVersion::V2_0,
        ConcreteFileVersion::V2_1,
        ConcreteFileVersion::V2_2,
        ConcreteFileVersion::V2_3
    )]
    version: ConcreteFileVersion,
) {
    // Regression test: CachedFileMetadata::deep_size_of must account for
    // column_metadatas and column_infos, otherwise the moka cache weigher
    // dramatically underestimates entry sizes and never evicts, causing
    // unbounded memory growth on random-access workloads.
    use lance_core::deepsize::DeepSizeOf;

    let fs = FsFixture::default();
    let _written = create_some_file(&fs, version).await;
    let cache = test_cache();
    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    let metadata = file_reader.metadata();
    let deep_size = metadata.deep_size_of();

    // The file has multiple columns (score, location, categories, binary,
    // maybe large_bin). The deep_size_of must be substantially more than
    // just the schema — it should include column_metadatas + column_infos.
    // A naive implementation that ignores these fields reports < 1 KB;
    // a correct one should report at least several KB for this test file.
    assert!(
        deep_size > 1024,
        "deep_size_of ({deep_size}) is suspiciously small — \
         column_metadatas and column_infos may not be accounted for"
    );

    // Verify column_metadatas is non-empty (sanity check).
    assert!(
        !metadata.column_metadatas.is_empty(),
        "Expected non-empty column_metadatas"
    );

    // Verify the size scales with the number of columns: a file with more
    // columns should have a larger deep_size_of.
    let num_columns = metadata.column_metadatas.len();
    assert!(
        deep_size > num_columns * 50,
        "deep_size_of ({deep_size}) should scale with column count ({num_columns})"
    );
}

#[tokio::test]
async fn test_read_global_buffer_out_of_range() {
    let fs = FsFixture::default();

    write_file_with_global_buffer(&fs, Bytes::from_static(b"hello")).await;

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    // The file has two global buffers (schema at 0, "hello" at 1); index 2 is
    // out of range and must surface a descriptive error rather than panicking.
    let err = file_reader.read_global_buffer(2).await.unwrap_err();
    assert!(
        matches!(err, lance_core::Error::InvalidInput { .. }),
        "expected InvalidInput, got: {err:?}"
    );
    let msg = err.to_string();
    assert!(msg.contains('2'), "error should mention the index: {msg}");
}

#[tokio::test]
async fn test_read_all_metadata_does_not_sweep_intervening_tail_global_buffer() {
    use lance_io::scheduler::IoStats;

    let fs = FsFixture::default();
    let lance_schema =
        lance_core::datatypes::Schema::try_from(&ArrowSchema::new(vec![Field::new(
            "foo",
            DataType::Int32,
            true,
        )]))
        .unwrap();
    let mut file_writer = versions::v2_1::create_writer(
        fs.storage.create(&fs.tmp_path).await.unwrap(),
        lance_schema,
        FileWriterOptions::default(),
    )
    .unwrap();
    // Place a 2 MiB tail global buffer between GBO[0] (schema) and column_meta_start.
    let payload_size = 2 * 1024 * 1024;
    let buf_index = file_writer
        .add_tail_global_buffer(Bytes::from(vec![0xAB; payload_size]))
        .unwrap();
    assert_eq!(buf_index, 1);
    file_writer.finish().await.unwrap();

    // Open with a range reader (bypassing whole-file SmallReader) and a small
    // metadata read size so `read_all_metadata_raw` must decide whether to
    // sweep `schema_range.start..file_len` or issue targeted reads.
    let raw_reader: Arc<dyn lance_io::traits::Reader> = fs
        .storage
        .open_range_reader(&fs.tmp_path, None)
        .await
        .unwrap()
        .into();
    let io = IoStats::new();
    let file_scheduler = fs
        .scheduler
        .open_reader(raw_reader)
        .with_metadata_read_size(4096)
        .unwrap()
        .with_io_stats(io.recorder());

    let metadata = FileReader::read_all_metadata(&file_scheduler)
        .await
        .unwrap();
    assert_eq!(metadata.file_buffers.len(), 2);
    assert_eq!(metadata.file_buffers[1].size, payload_size as u64);
    let bytes_read = io.snapshot().bytes_read;
    assert!(
        bytes_read < 128 * 1024,
        "read_all_metadata_raw must not sweep the 2 MiB intervening tail global buffer, read {bytes_read} bytes"
    );
}

#[tokio::test]
async fn test_decode_gbo_table_does_not_sweep_displaced_suffix() {
    use lance_io::scheduler::IoStats;

    let fs = FsFixture::default();
    write_file_with_global_buffer(&fs, Bytes::from_static(b"hello")).await;

    let orig = fs
        .storage
        .read_one_all(&fs.tmp_path)
        .await
        .unwrap()
        .to_vec();
    let footer_start = orig.len() - super::FOOTER_LEN;
    let footer_bytes = &orig[footer_start..];
    let gbo_start = u64::from_le_bytes(footer_bytes[16..24].try_into().unwrap()) as usize;
    let num_global_buffers = u32::from_le_bytes(footer_bytes[24..28].try_into().unwrap()) as usize;
    let gbo_end = gbo_start + num_global_buffers * 16;
    assert_eq!(gbo_end, footer_start);

    // Insert a 2 MiB gap between the end of the GBO table and the 40-byte footer
    // while keeping `global_buff_offsets_start` pointing at the original GBO table.
    let gap = 2 * 1024 * 1024;
    let mut displaced = Vec::with_capacity(orig.len() + gap);
    displaced.extend_from_slice(&orig[..gbo_end]);
    displaced.resize(gbo_end + gap, 0);
    displaced.extend_from_slice(footer_bytes);
    fs.storage.put(&fs.tmp_path, &displaced).await.unwrap();

    let raw_reader: Arc<dyn lance_io::traits::Reader> = fs
        .storage
        .open_range_reader(&fs.tmp_path, Some(displaced.len() as u64))
        .await
        .unwrap()
        .into();
    let io = IoStats::new();
    let file_scheduler = fs
        .scheduler
        .open_reader(raw_reader)
        .with_metadata_read_size(4096)
        .unwrap()
        .with_io_stats(io.recorder());

    let metadata = FileReader::read_all_metadata(&file_scheduler)
        .await
        .unwrap();
    assert_eq!(metadata.file_buffers.len(), num_global_buffers);
    let bytes_read = io.snapshot().bytes_read;
    assert!(
        bytes_read < 128 * 1024,
        "decode_gbo_table must read only the exact GBO range, not the 2 MiB gap to EOF; read {bytes_read} bytes"
    );
}
