// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Int8Type, Int32Type};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, FixedSizeListArray, Float32Array, Float64Array, Int8Array,
    LargeBinaryArray, LargeStringArray, ListArray, PrimitiveArray, StringArray, StructArray,
    UInt16Array, UInt32Array, UInt64Array, new_null_array,
};
use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field as ArrowField};
use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
use prost::Message;

use crate::EncodingsIo;
use crate::buffer::LanceBuffer;
use crate::compression::{
    BlockCompressor, CompressionStrategy, DefaultDecompressionStrategy, PlanarDecompressionStrategy,
};
#[cfg(feature = "bitpacking")]
use crate::compression::{
    DecompressionStrategy, field_metadata_params, try_bitpacking_block, try_pcodec_miniblock,
};
use crate::compression_config::{BssMode, CompressionFieldParams};
use crate::constants::{
    AXIS_DELTA_META_KEY, COMPRESSION_LEVEL_META_KEY, COMPRESSION_META_KEY, DICT_DIVISOR_META_KEY,
    DICT_SIZE_RATIO_META_KEY, DICT_VALUES_COMPRESSION_LEVEL_META_KEY,
    DICT_VALUES_COMPRESSION_META_KEY, PACKED_STRUCT_META_KEY, STRUCTURAL_ENCODING_META_KEY,
    STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_SPARSE,
};
use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
use crate::decoder::PageEncoding;
use crate::encoder::{
    ColumnIndexSequence, EncodedPage, EncodingOptions, FieldEncoder, MIN_PAGE_BUFFER_ALIGNMENT,
    OutOfLineBuffers,
};
use crate::encodings::logical::primitive::dict::dictionary_encode;
use crate::encodings::logical::primitive::fullzip::PerValueCompressor;
use crate::encodings::logical::primitive::miniblock::{
    MiniBlockChunk, MiniBlockCompressed, MiniBlockCompressor,
};
#[cfg(feature = "bitpacking")]
use crate::encodings::logical::primitive::miniblock_decode::{
    MiniBlockBuffers, inspect_miniblock_frames,
};
use crate::encodings::logical::primitive::{MiniBlockScheduler, StructuralPageScheduler};
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::value::ValueEncoder;
use crate::format::{metadata, metadata::compressive_encoding::Compression, pb23};
use crate::repdef::{
    DefinitionInterpretation, RepDefBuilder, SerializedRepDefs, build_control_word_iterator,
};
use crate::testing::{
    TestCases, TestEncoding, check_round_trip_encoding_of_data,
    check_round_trip_encoding_of_data_with_expected, create_test_field_encoder,
    test_compression_strategy, test_encoding_strategy,
};
use lance_core::{Result, datatypes::Field};

use super::{
    DictionaryEncodingPolicy, FixedSizeListLayouts, FixedSizeListPage, MiniblockChunkSize,
    PageFinalizer, PrimitivePageEncoding, PrimitiveStructuralEncoder,
};

#[test]
fn test_is_narrow() {
    let int8_array = Int8Array::from(vec![1, 2, 3]);
    let array_ref: ArrayRef = Arc::new(int8_array);
    let block = DataBlock::from_array(array_ref);

    assert!(PrimitiveStructuralEncoder::is_narrow(&block));

    let string_array = StringArray::from(vec![Some("hello"), Some("world")]);
    let block = DataBlock::from_array(string_array);
    assert!(PrimitiveStructuralEncoder::is_narrow(&block));

    let string_array = StringArray::from(vec![
        Some("hello world".repeat(100)),
        Some("world".to_string()),
    ]);
    let block = DataBlock::from_array(string_array);
    assert!((!PrimitiveStructuralEncoder::is_narrow(&block)));
}

fn valued_dictionary() -> ArrayRef {
    Arc::new(
        DictionaryArray::<Int32Type>::try_new(
            PrimitiveArray::<Int32Type>::from(vec![0]),
            Arc::new(StringArray::from(vec!["a"])),
        )
        .unwrap(),
    )
}

fn empty_dictionary() -> ArrayRef {
    new_null_array(
        &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        1,
    )
}

fn null_valued_dictionary() -> ArrayRef {
    Arc::new(
        DictionaryArray::<Int32Type>::try_new(
            PrimitiveArray::<Int32Type>::from(vec![0]),
            Arc::new(StringArray::from(vec![None::<&str>])),
        )
        .unwrap(),
    )
}

fn sliced_empty_dictionary_with_hidden_key_payload() -> ArrayRef {
    let keys = PrimitiveArray::<Int32Type>::new(
        ScalarBuffer::from(vec![5, 7, 9]),
        Some(NullBuffer::new(BooleanBuffer::new_unset(3))),
    );
    let values = Arc::new(StringArray::from(Vec::<&str>::new())) as ArrayRef;
    let dictionary = DictionaryArray::<Int32Type>::try_new(keys, values).unwrap();
    Arc::new(dictionary.slice(1, 1))
}

#[rstest::rstest]
#[case::empty_after_value(vec![valued_dictionary(), empty_dictionary()])]
#[case::empty_before_value(vec![empty_dictionary(), valued_dictionary()])]
#[case::null_value_after_value(vec![valued_dictionary(), null_valued_dictionary()])]
#[case::hidden_sliced_after_value(vec![
    valued_dictionary(),
    sliced_empty_dictionary_with_hidden_key_payload(),
])]
#[tokio::test]
async fn test_mixed_valued_and_all_null_dictionary_chunks(#[case] dictionaries: Vec<ArrayRef>) {
    check_round_trip_encoding_of_data(
        dictionaries,
        &TestCases::default()
            .with_structural_encodings()
            .with_page_sizes(vec![1])
            .with_range(0..1)
            .with_range(1..2)
            .with_indices(vec![0])
            .with_indices(vec![1]),
        HashMap::new(),
    )
    .await;
}

#[tokio::test]
async fn test_sliced_empty_dictionary_with_hidden_key_payload() {
    check_round_trip_encoding_of_data(
        vec![sliced_empty_dictionary_with_hidden_key_payload()],
        &TestCases::default()
            .with_structural_encodings()
            .with_page_sizes(vec![4096]),
        HashMap::new(),
    )
    .await;
}

#[test]
fn test_fullzip_fixed_rejects_non_byte_aligned_values() {
    let fixed = FixedWidthDataBlock {
        data: LanceBuffer::from(vec![0_u8]),
        bits_per_value: 1,
        num_values: 8,
        block_info: BlockInfo::new(),
    };
    let repdef = build_control_word_iterator(None, 0, None, 0, u16::MAX, 8);

    let Err(err) = PrimitiveStructuralEncoder::serialize_full_zip_fixed(fixed, repdef, 8) else {
        panic!("expected full-zip to reject 1-bit fixed-width values");
    };
    assert!(
        err.to_string().contains("byte aligned"),
        "unexpected error: {err}"
    );
}

// https://github.com/lance-format/lance/issues/8558
#[tokio::test]
async fn test_take_multichunk_string_lists() {
    let mut list_builder = ListBuilder::new(StringBuilder::new());
    for row in 0..3 {
        for item in 0..512 {
            list_builder
                .values()
                .append_value(format!("r{row:03}i{item:06}xaaaa"));
        }
        list_builder.append(true);
    }
    let list_array: ArrayRef = Arc::new(list_builder.finish());

    let mut metadata = HashMap::new();
    metadata.insert(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
    );
    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralU16)
        .with_indices(vec![0, 2]);

    check_round_trip_encoding_of_data(vec![list_array], &test_cases, metadata).await;
}

async fn test_minichunk_size_helper(
    string_data: Vec<Option<String>>,
    minichunk_size: u64,
    encodings: &[TestEncoding],
) {
    use crate::constants::MINICHUNK_SIZE_META_KEY;
    use crate::testing::{TestCases, check_round_trip_encoding_of_data};
    use arrow_array::{ArrayRef, StringArray};
    use std::sync::Arc;

    let string_array: ArrayRef = Arc::new(StringArray::from(string_data));

    let mut metadata = HashMap::new();
    metadata.insert(
        MINICHUNK_SIZE_META_KEY.to_string(),
        minichunk_size.to_string(),
    );
    metadata.insert(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
    );

    let test_cases = TestCases::default()
        .with_encodings(encodings.iter().copied())
        .with_batch_size(1000);

    check_round_trip_encoding_of_data(vec![string_array], &test_cases, metadata).await;
}

#[tokio::test]
async fn test_minichunk_size_roundtrip() {
    // Test that minichunk size can be configured and works correctly in round-trip encoding
    let mut string_data = Vec::new();
    for i in 0..100 {
        string_data.push(Some(format!("test_string_{}", i).repeat(50)));
    }
    // configure minichunk size to 64 bytes (smaller than the default 4kb) for Lance 2.1
    test_minichunk_size_helper(
        string_data,
        64,
        &[
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse,
        ],
    )
    .await;
}

#[tokio::test]
async fn test_minichunk_size_128kb_v2_2() {
    // Test that minichunk size can be configured to 128KB and works correctly with Lance 2.2
    let mut string_data = Vec::new();
    // create a 500kb string array
    for i in 0..10000 {
        string_data.push(Some(format!("test_string_{}", i).repeat(50)));
    }
    test_minichunk_size_helper(
        string_data,
        128 * 1024,
        &[TestEncoding::StructuralU32, TestEncoding::StructuralSparse],
    )
    .await;
}

#[tokio::test]
async fn test_binary_large_minichunk_size_over_max_miniblock_values() {
    let mut string_data = Vec::new();
    // 128kb/chunk / 6 bytes (t_9999) = 21845 items per chunk
    for i in 0..10000 {
        string_data.push(Some(format!("t_{}", i)));
    }
    test_minichunk_size_helper(
        string_data,
        128 * 1024,
        &[TestEncoding::StructuralU32, TestEncoding::StructuralSparse],
    )
    .await;
}

#[tokio::test]
async fn test_large_dictionary_general_compression() {
    use arrow_array::{ArrayRef, StringArray};
    use std::collections::HashMap;
    use std::sync::Arc;

    // Create large string dictionary data (>32KiB) with low cardinality
    // Use 100 unique strings, each 500 bytes long = 50KB dictionary
    let unique_values: Vec<String> = (0..100)
        .map(|i| format!("value_{:04}_{}", i, "x".repeat(500)))
        .collect();

    // Repeat these strings many times to create a large array
    let repeated_strings: Vec<_> = unique_values
        .iter()
        .cycle()
        .take(10_000)
        .map(|s| Some(s.as_str()))
        .collect();

    let string_array = Arc::new(StringArray::from(repeated_strings)) as ArrayRef;

    // Configure test to use V2_2 and verify encoding
    let test_cases = TestCases::default()
        .with_u32_structural_encodings()
        .with_verify_encoding(Arc::new(|cols: &[crate::encoder::EncodedColumn], _| {
            assert_eq!(cols.len(), 1);
            let col = &cols[0];

            // Navigate to the dictionary encoding in the page layout
            if let Some(PageEncoding::Structural(page_layout)) =
                &col.final_pages.first().map(|p| &p.description)
                && let Some(metadata::page_layout::Layout::MiniBlockLayout(mini_block)) =
                    &page_layout.layout
                && let Some(dictionary_encoding) = &mini_block.dictionary
            {
                match dictionary_encoding.compression.as_ref() {
                    Some(Compression::General(general)) => {
                        // Verify it's using LZ4 or Zstd
                        let compression = general.compression.as_ref().unwrap();
                        assert!(
                            compression.scheme() == metadata::CompressionScheme::Lz4
                                || compression.scheme() == metadata::CompressionScheme::Zstd,
                            "Expected LZ4 or Zstd compression for large dictionary"
                        );
                    }
                    _ => panic!("Expected General compression for large dictionary"),
                }
            }
        }));

    check_round_trip_encoding_of_data(vec![string_array], &test_cases, HashMap::new()).await;
}

fn dictionary_encoding_from_page(
    page: &crate::encoder::EncodedPage,
) -> &crate::format::metadata::CompressiveEncoding {
    let PageEncoding::Structural(layout) = &page.description else {
        panic!("Expected structural page encoding");
    };
    let metadata::page_layout::Layout::MiniBlockLayout(layout) = layout.layout.as_ref().unwrap()
    else {
        panic!("Expected mini-block layout");
    };
    layout
        .dictionary
        .as_ref()
        .unwrap_or_else(|| panic!("Expected dictionary encoding"))
}

async fn encode_variable_dict_page(
    metadata: HashMap<String, String>,
) -> crate::encoder::EncodedPage {
    use arrow_array::types::Int32Type;
    use arrow_array::{ArrayRef, DictionaryArray, Int32Array, StringArray};

    let values = Arc::new(StringArray::from(
        (0..128)
            .map(|i| format!("value_{i:04}_{}", "x".repeat(256)))
            .collect::<Vec<_>>(),
    )) as ArrayRef;
    let keys = Int32Array::from_iter_values((0..20_000).map(|i| i % 128));
    let dict_array =
        Arc::new(DictionaryArray::<Int32Type>::try_new(keys, values).unwrap()) as ArrayRef;

    let field = arrow_schema::Field::new(
        "dict_col",
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        false,
    )
    .with_metadata(metadata);

    encode_first_page(field, dict_array, TestEncoding::StructuralU32).await
}

async fn encode_auto_fixed_dict_page(
    metadata: HashMap<String, String>,
) -> crate::encoder::EncodedPage {
    use arrow_array::{ArrayRef, Decimal128Array};

    // 128-bit fixed-width values with low cardinality to trigger dictionary encoding.
    let values = (0..20_000)
        .map(|i| match i % 3 {
            0 => 10_i128,
            1 => 20_i128,
            _ => 30_i128,
        })
        .collect::<Vec<_>>();
    let decimal = Decimal128Array::from_iter_values(values)
        .with_precision_and_scale(38, 0)
        .unwrap();
    let decimal = Arc::new(decimal) as ArrayRef;

    let mut field_metadata = metadata;
    // Strongly encourage dictionary encoding for this synthetic test data.
    field_metadata.insert(
        "lance-encoding:dict-size-ratio".to_string(),
        "0.99".to_string(),
    );
    let field = arrow_schema::Field::new("fixed_col", DataType::Decimal128(38, 0), false)
        .with_metadata(field_metadata);

    encode_first_page(field, decimal, TestEncoding::StructuralU32).await
}

#[tokio::test]
async fn test_dict_values_general_compression_default_lz4_for_variable_dict_values() {
    let page = encode_variable_dict_page(HashMap::new()).await;
    let dictionary_encoding = dictionary_encoding_from_page(&page);
    let Some(Compression::General(general)) = dictionary_encoding.compression.as_ref() else {
        panic!("Expected General compression for dictionary values");
    };
    let compression = general.compression.as_ref().unwrap();
    assert_eq!(compression.scheme(), metadata::CompressionScheme::Lz4);
}

#[tokio::test]
async fn test_dict_values_general_compression_default_lz4_for_fixed_dict_values() {
    let page = encode_auto_fixed_dict_page(HashMap::new()).await;
    let dictionary_encoding = dictionary_encoding_from_page(&page);
    let Some(Compression::General(general)) = dictionary_encoding.compression.as_ref() else {
        panic!("Expected General compression for dictionary values");
    };
    let compression = general.compression.as_ref().unwrap();
    assert_eq!(compression.scheme(), metadata::CompressionScheme::Lz4);
}

#[tokio::test]
async fn test_dict_values_general_compression_zstd() {
    let mut metadata = HashMap::new();
    metadata.insert(
        DICT_VALUES_COMPRESSION_META_KEY.to_string(),
        "zstd".to_string(),
    );
    let page = encode_variable_dict_page(metadata).await;
    let dictionary_encoding = dictionary_encoding_from_page(&page);
    let Some(Compression::General(general)) = dictionary_encoding.compression.as_ref() else {
        panic!("Expected General compression for dictionary values");
    };
    let compression = general.compression.as_ref().unwrap();
    assert_eq!(compression.scheme(), metadata::CompressionScheme::Zstd);
}

#[tokio::test]
async fn test_dict_values_general_compression_none() {
    let mut metadata = HashMap::new();
    metadata.insert(
        DICT_VALUES_COMPRESSION_META_KEY.to_string(),
        "none".to_string(),
    );
    let page = encode_variable_dict_page(metadata).await;
    let dictionary_encoding = dictionary_encoding_from_page(&page);
    assert!(
        !matches!(
            dictionary_encoding.compression.as_ref(),
            Some(Compression::General(_))
        ),
        "Expected dictionary values to avoid General compression"
    );
}

#[test]
fn test_resolve_dict_values_compression_metadata_defaults_to_lz4() {
    let metadata = PrimitiveStructuralEncoder::resolve_dict_values_compression_metadata(
        &HashMap::new(),
        None,
        None,
    );
    assert_eq!(metadata.get(COMPRESSION_META_KEY), Some(&"lz4".to_string()),);
    assert!(!metadata.contains_key(COMPRESSION_LEVEL_META_KEY));
}

#[test]
fn test_resolve_dict_values_compression_metadata_metadata_overrides_env() {
    let field_metadata = HashMap::from([
        (
            DICT_VALUES_COMPRESSION_META_KEY.to_string(),
            "none".to_string(),
        ),
        (
            DICT_VALUES_COMPRESSION_LEVEL_META_KEY.to_string(),
            "7".to_string(),
        ),
    ]);
    let metadata = PrimitiveStructuralEncoder::resolve_dict_values_compression_metadata(
        &field_metadata,
        Some("zstd".to_string()),
        Some("3".to_string()),
    );
    assert_eq!(
        metadata.get(COMPRESSION_META_KEY),
        Some(&"none".to_string()),
    );
    assert_eq!(
        metadata.get(COMPRESSION_LEVEL_META_KEY),
        Some(&"7".to_string()),
    );
}

#[test]
fn test_resolve_dict_values_compression_metadata_env_fallback() {
    let metadata = PrimitiveStructuralEncoder::resolve_dict_values_compression_metadata(
        &HashMap::new(),
        Some("zstd".to_string()),
        Some("9".to_string()),
    );
    assert_eq!(
        metadata.get(COMPRESSION_META_KEY),
        Some(&"zstd".to_string()),
    );
    assert_eq!(
        metadata.get(COMPRESSION_LEVEL_META_KEY),
        Some(&"9".to_string()),
    );
}

#[tokio::test]
async fn test_dictionary_encode_int64() {
    use crate::constants::{DICT_SIZE_RATIO_META_KEY, STRUCTURAL_ENCODING_META_KEY};
    use crate::testing::{TestCases, check_round_trip_encoding_of_data};
    use arrow_array::{ArrayRef, Int64Array};
    use std::collections::HashMap;
    use std::sync::Arc;

    // Low cardinality with poor RLE opportunity.
    let values = (0..1000)
        .map(|i| match i % 3 {
            0 => 10i64,
            1 => 20i64,
            _ => 30i64,
        })
        .collect::<Vec<_>>();
    let array = Arc::new(Int64Array::from(values)) as ArrayRef;

    let mut metadata = HashMap::new();
    metadata.insert(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
    );
    metadata.insert(DICT_SIZE_RATIO_META_KEY.to_string(), "0.99".to_string());

    let test_cases = TestCases::default()
        .with_u32_structural_encodings()
        .with_batch_size(1000)
        .with_range(0..1000)
        .with_indices(vec![0, 1, 10, 999])
        .with_expected_encoding("dictionary");

    check_round_trip_encoding_of_data(vec![array], &test_cases, metadata).await;
}

#[tokio::test]
async fn test_dictionary_encode_float64() {
    use crate::constants::{DICT_SIZE_RATIO_META_KEY, STRUCTURAL_ENCODING_META_KEY};
    use crate::testing::{TestCases, check_round_trip_encoding_of_data};
    use arrow_array::{ArrayRef, Float64Array};
    use std::collections::HashMap;
    use std::sync::Arc;

    // Low cardinality with poor RLE opportunity.
    let values = (0..1000)
        .map(|i| match i % 3 {
            0 => 0.1f64,
            1 => 0.2f64,
            _ => 0.3f64,
        })
        .collect::<Vec<_>>();
    let array = Arc::new(Float64Array::from(values)) as ArrayRef;

    let mut metadata = HashMap::new();
    metadata.insert(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
    );
    metadata.insert(DICT_SIZE_RATIO_META_KEY.to_string(), "0.99".to_string());

    let test_cases = TestCases::default()
        .with_u32_structural_encodings()
        .with_batch_size(1000)
        .with_range(0..1000)
        .with_indices(vec![0, 1, 10, 999])
        .with_expected_encoding("dictionary");

    check_round_trip_encoding_of_data(vec![array], &test_cases, metadata).await;
}

#[rstest::rstest]
#[case::int32(DataType::Int32)]
#[case::uint32(DataType::UInt32)]
#[case::float32(DataType::Float32)]
#[case::date32(DataType::Date32)]
#[case::time32_second(DataType::Time32(arrow_schema::TimeUnit::Second))]
#[tokio::test]
async fn test_dictionary_encode_32bit_types(#[case] data_type: DataType) {
    use crate::constants::STRUCTURAL_ENCODING_META_KEY;
    use crate::testing::{TestCases, check_round_trip_encoding_of_data};
    use arrow_array::{
        ArrayRef, Date32Array, Float32Array, Int32Array, Time32SecondArray, UInt32Array,
    };
    use std::collections::HashMap;
    use std::sync::Arc;

    // Low cardinality with poor RLE opportunity (cycle of 3).
    let array: ArrayRef = match &data_type {
        DataType::Int32 => Arc::new(Int32Array::from_iter_values(
            (0..1000).map(|i| [10i32, 20, 30][i % 3]),
        )),
        DataType::UInt32 => Arc::new(UInt32Array::from_iter_values(
            (0..1000).map(|i| [10u32, 20, 30][i % 3]),
        )),
        DataType::Float32 => Arc::new(Float32Array::from_iter_values(
            (0..1000).map(|i| [0.1f32, 0.2, 0.3][i % 3]),
        )),
        DataType::Date32 => Arc::new(Date32Array::from_iter_values(
            (0..1000).map(|i| [100i32, 200, 300][i % 3]),
        )),
        DataType::Time32(arrow_schema::TimeUnit::Second) => Arc::new(
            Time32SecondArray::from_iter_values((0..1000).map(|i| [100i32, 200, 300][i % 3])),
        ),
        other => panic!("unexpected 32-bit test type: {other:?}"),
    };

    let metadata = HashMap::from([(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
    )]);

    let test_cases = TestCases::default()
        .with_u32_structural_encodings()
        .with_batch_size(1000)
        .with_range(0..1000)
        .with_indices(vec![0, 1, 10, 999])
        .with_expected_encoding("dictionary");

    check_round_trip_encoding_of_data(vec![array], &test_cases, metadata).await;
}

#[rstest::rstest]
#[case::int32(false)]
#[case::float32(true)]
#[tokio::test]
async fn test_high_cardinality_32bit_skips_dictionary(#[case] is_float: bool) {
    use crate::constants::STRUCTURAL_ENCODING_META_KEY;

    let array: ArrayRef = if is_float {
        Arc::new(Float32Array::from_iter_values(
            (0..2000).map(|i| i as f32 * 0.5),
        ))
    } else {
        Arc::new(arrow_array::Int32Array::from_iter_values(0..2000))
    };
    let metadata = HashMap::from([(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
    )]);
    let field = ArrowField::new("test", array.data_type().clone(), false).with_metadata(metadata);
    for encoding in [TestEncoding::StructuralU32, TestEncoding::StructuralSparse] {
        let page = encode_first_page(field.clone(), array.clone(), encoding).await;
        match &page.description {
            PageEncoding::Structural(_) => {
                assert!(
                    miniblock_layout(&page).dictionary.is_none(),
                    "high-cardinality 32-bit page must not dictionary encode under {encoding:?}"
                );
            }
            PageEncoding::Planar(layout) => {
                let pb23::value_plane::Codec::Chunked(chunked) =
                    layout.values.as_ref().unwrap().codec.as_ref().unwrap()
                else {
                    panic!("expected chunked planar page");
                };
                assert!(
                    chunked.dictionary.is_none(),
                    "high-cardinality 32-bit planar page must not dictionary encode"
                );
            }
            other => panic!("unexpected page encoding: {other:?}"),
        }
    }
}

#[rstest::rstest]
#[case::dense(false)]
#[case::nullable(true)]
#[tokio::test]
async fn test_planar_dictionary_encode_repeated_float64(#[case] nullable: bool) {
    let num_values = 262_144u64;
    // Spread repeated values across the sample blocks instead of repeating the same
    // short prefix at every block boundary.
    let values = (0..num_values)
        .map(|i| {
            let value = (((i * 7919) ^ (i >> 7)) % 2048) as f64 / 100.0;
            (!nullable || i % 8 != 0).then_some(value)
        })
        .collect::<Vec<_>>();
    let array = Arc::new(Float64Array::from(values)) as ArrayRef;
    let block = DataBlock::from_array(array.clone()).remove_outer_validity();
    let ratio = PrimitiveStructuralEncoder::sample_unique_ratio(&block, 4096)
        .unwrap()
        .unwrap();
    assert!(ratio < 0.98);
    assert!(
        ratio * num_values as f64 > 100_000.0,
        "the old sample projection must reject this 2,048-value dictionary"
    );
    let field = lance_core::datatypes::Field::try_from(&arrow_schema::Field::new(
        "values",
        DataType::Float64,
        nullable,
    ))
    .unwrap();
    let budget = PrimitiveStructuralEncoder::should_dictionary_encode(
        &block,
        &field,
        DictionaryEncodingPolicy::Planar,
    )
    .unwrap()
    .expect("repeated values should reach dictionary construction");
    assert_eq!(budget.max_dict_entries, 100_000);

    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralSparse)
        .with_page_sizes(vec![8 * 1024 * 1024])
        .with_ingest_batch_counts([1])
        .with_slicing_modes([false])
        .with_batch_size(65_536)
        .with_range(0..num_values)
        .with_indices(vec![0, 1, 127, 128, 65_535, 65_536, num_values - 1])
        .with_expected_encoding("dictionary");
    check_round_trip_encoding_of_data(vec![array], &test_cases, HashMap::new()).await;
}

#[rstest::rstest]
#[case::dense(false, false, false, false, "lz4")]
#[case::null_vectors(true, false, false, false, "lz4")]
#[case::null_children(false, true, false, false, "lz4")]
#[case::nested(true, true, true, false, "lz4")]
#[case::sparse(true, true, false, true, "lz4")]
#[case::uncompressed(false, true, false, false, "none")]
#[case::zstd(false, false, false, false, "zstd")]
#[tokio::test]
async fn test_planar_dictionary_encode_repeated_vectors(
    #[case] null_vectors: bool,
    #[case] null_children: bool,
    #[case] nested: bool,
    #[case] sparse: bool,
    #[case] compression: &str,
) {
    const ROWS: usize = 2048;
    const DIMENSION: usize = 512;
    let values = Float32Array::from(
        (0..ROWS * DIMENSION)
            .map(|i| {
                let row = (i / DIMENSION) % 17;
                let column = i % DIMENSION;
                (!null_children || !(row + column).is_multiple_of(7))
                    .then_some((row * DIMENSION + column) as f32 / 10.0)
            })
            .collect::<Vec<_>>(),
    );
    let mut array: ArrayRef = Arc::new(FixedSizeListArray::new(
        Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
        if nested { DIMENSION / 2 } else { DIMENSION } as i32,
        Arc::new(values),
        nested.then(|| {
            NullBuffer::from(
                (0..ROWS * 2)
                    .map(|i| !i.is_multiple_of(9))
                    .collect::<Vec<_>>(),
            )
        }),
    ));
    if nested {
        array = Arc::new(FixedSizeListArray::new(
            Arc::new(arrow_schema::Field::new(
                "item",
                array.data_type().clone(),
                true,
            )),
            2,
            array,
            None,
        ));
    }
    if null_vectors {
        let data = array
            .to_data()
            .into_builder()
            .nulls(Some(NullBuffer::from(
                (0..ROWS).map(|i| !i.is_multiple_of(8)).collect::<Vec<_>>(),
            )))
            .build()
            .unwrap();
        array = arrow_array::make_array(data);
    }
    let mut metadata = HashMap::from([(
        DICT_VALUES_COMPRESSION_META_KEY.to_string(),
        compression.to_string(),
    )]);
    if sparse {
        metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            "sparse".to_string(),
        );
    }
    let tests = TestCases::default()
        .with_encoding(TestEncoding::StructuralSparse)
        .with_page_sizes(vec![8 * 1024 * 1024])
        .with_ingest_batch_counts([1, 2])
        .with_slicing_modes([false])
        .with_batch_size(256)
        .with_range(0..ROWS as u64)
        .with_indices(vec![0, 1, 7, 8, 127, 128, 1023, 2047])
        .with_expected_encoding("dictionary");
    check_round_trip_encoding_of_data(vec![array], &tests, metadata).await;
}

#[rstest::rstest]
#[case::index_budget(32_768, 64, 100, 8192)]
#[case::item_budget(2048, 64, 100, 512)]
#[case::narrow_vectors(2048, 16, 400, 512)]
#[tokio::test]
async fn test_sparse_vector_dictionary_hidden_payload(
    #[case] rows: usize,
    #[case] dimension: usize,
    #[case] valid: usize,
    #[case] patterns: usize,
    #[values("lz4", "none")] compression: &str,
) {
    // Arrow retains arbitrary child values beneath null vectors. These repeated
    // hidden values must not make a dictionary look cheaper than sparse storage.
    let values = Float32Array::from(
        (0..rows * dimension)
            .map(|i| {
                let row = i / dimension;
                let pattern = if row < valid { 0 } else { 1 + row % patterns };
                let mut bits = (pattern * dimension + i % dimension) as u32;
                bits ^= bits >> 16;
                bits = bits.wrapping_mul(0x7feb_352d);
                bits ^= bits >> 15;
                bits = bits.wrapping_mul(0x846c_a68b);
                bits ^= bits >> 16;
                f32::from_bits(0x3f80_0000 | (bits & 0x007f_ffff))
            })
            .collect::<Vec<_>>(),
    );
    let array = Arc::new(FixedSizeListArray::new(
        Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
        dimension as i32,
        Arc::new(values),
        Some(NullBuffer::from(
            (0..rows).map(|i| i < valid).collect::<Vec<_>>(),
        )),
    )) as ArrayRef;
    let mut metadata = HashMap::from([(
        DICT_VALUES_COMPRESSION_META_KEY.to_string(),
        compression.to_string(),
    )]);
    // Narrow vectors need an explicit sparse request; wide mostly-null vectors
    // must also be protected when the writer selects sparse storage automatically.
    if dimension < 64 {
        metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            "sparse".to_string(),
        );
    }
    let field = arrow_schema::Field::new("vectors", array.data_type().clone(), true)
        .with_metadata(metadata.clone());
    let candidate = encode_first_page(field, array.clone(), TestEncoding::StructuralSparse).await;
    let mut fallback_metadata = metadata.clone();
    fallback_metadata.insert(DICT_DIVISOR_META_KEY.to_string(), "1000000".to_string());
    let field = arrow_schema::Field::new("vectors", array.data_type().clone(), true)
        .with_metadata(fallback_metadata);
    let fallback = encode_first_page(field, array.clone(), TestEncoding::StructuralSparse).await;
    let candidate_bytes: usize = candidate.data.iter().map(|buffer| buffer.len()).sum();
    let fallback_bytes: usize = fallback.data.iter().map(|buffer| buffer.len()).sum();
    assert!(
        candidate_bytes <= fallback_bytes,
        "dictionary candidate {candidate_bytes} bytes exceeds sparse fallback {fallback_bytes} bytes"
    );
    for (page, is_candidate) in [(&candidate, true), (&fallback, false)] {
        let PageEncoding::Planar(layout) = &page.description else {
            panic!("expected a planar page");
        };
        match layout
            .values
            .as_ref()
            .and_then(|values| values.codec.as_ref())
        {
            Some(crate::format::pb23::value_plane::Codec::Zipped(_)) => {}
            Some(crate::format::pb23::value_plane::Codec::Chunked(values)) => {
                assert_eq!(values.dictionary.is_some(), is_candidate && dimension < 64);
            }
            other => panic!("expected a non-dictionary fallback, got {other:?}"),
        }
    }
    let tests = TestCases::default()
        .with_encoding(TestEncoding::StructuralSparse)
        .with_page_sizes(vec![32 * 1024 * 1024])
        .with_ingest_batch_counts([1])
        .with_slicing_modes([false])
        .with_batch_size(256)
        .with_range(0..rows as u64)
        .with_indices(vec![0, valid as u64 - 1, valid as u64, rows as u64 - 1]);
    check_round_trip_encoding_of_data(vec![array], &tests, metadata).await;
}

#[rstest::rstest]
#[case::rgb("u8", false)]
#[case::depth("u16", true)]
#[case::dense_depth("u16_dense", false)]
#[case::nested_nullable("nested", true)]
#[case::null_children("null_children", false)]
#[tokio::test]
async fn test_tensor_per_value_compression(
    #[case] kind: &str,
    #[case] sparse: bool,
    #[values("zstd", "lz4", "none")] compression: &str,
) {
    const ROWS: usize = 32;
    const DIMENSION: usize = 1030;
    let child: ArrayRef = match kind {
        "u16_dense" => Arc::new(arrow_array::UInt16Array::from_iter_values(
            (0..ROWS * DIMENSION).map(|i| (i / DIMENSION + i % 5) as u16),
        )),
        "u8" => Arc::new(arrow_array::UInt8Array::from_iter_values(
            (0..ROWS * DIMENSION).map(|i| (i / DIMENSION + i % 5) as u8),
        )),
        "null_children" => Arc::new(arrow_array::UInt16Array::new_null(ROWS * DIMENSION)),
        _ => Arc::new(arrow_array::UInt16Array::from_iter(
            (0..ROWS * DIMENSION).map(|i| (i % 7 != 0).then_some((i / DIMENSION + i % 5) as u16)),
        )),
    };
    let dimension = if kind == "nested" {
        DIMENSION / 2
    } else {
        DIMENSION
    };
    let mut array: ArrayRef = Arc::new(FixedSizeListArray::new(
        Arc::new(arrow_schema::Field::new(
            "item",
            child.data_type().clone(),
            true,
        )),
        dimension as i32,
        child,
        None,
    ));
    if kind == "nested" {
        array = Arc::new(FixedSizeListArray::new(
            Arc::new(arrow_schema::Field::new(
                "item",
                array.data_type().clone(),
                true,
            )),
            2,
            array,
            None,
        ));
    }
    if sparse {
        array = arrow_array::make_array(
            array
                .to_data()
                .into_builder()
                .nulls(Some(NullBuffer::from(
                    (0..ROWS).map(|i| i % 4 == 0).collect::<Vec<_>>(),
                )))
                .build()
                .unwrap(),
        );
    }
    let metadata = HashMap::from([
        (COMPRESSION_META_KEY.to_string(), compression.to_string()),
        (COMPRESSION_LEVEL_META_KEY.to_string(), "3".to_string()),
        // Exercise the configured codec independently of automatic selection.
        (AXIS_DELTA_META_KEY.to_string(), "off".to_string()),
    ]);
    let field = arrow_schema::Field::new("tensor", array.data_type().clone(), true)
        .with_metadata(metadata.clone());
    let page = encode_first_page(field, array.clone(), TestEncoding::StructuralSparse).await;
    let PageEncoding::Planar(layout) = page.description else {
        panic!("expected Planar page")
    };
    let Some(crate::format::pb23::value_plane::Codec::Zipped(values)) =
        layout.values.and_then(|v| v.codec)
    else {
        panic!("expected independently addressed tensors");
    };
    assert_eq!(
        matches!(
            values.addressing,
            Some(crate::format::pb23::zipped_values::Addressing::BitsPerOffset(_))
        ),
        compression != "none"
    );
    assert_eq!(
        matches!(
            values.compression.as_ref().unwrap().compression,
            Some(Compression::General(_))
        ),
        compression != "none"
    );
    let tests = TestCases::default()
        .with_encoding(TestEncoding::StructuralSparse)
        .with_page_sizes(vec![8 * 1024])
        .with_ingest_batch_counts([4])
        .with_slicing_modes([true])
        .with_batch_size(7)
        .with_range(3..29)
        .with_indices(vec![0, 3, 4, 7, 8, 17, 28, 31]);
    check_round_trip_encoding_of_data(vec![array], &tests, metadata).await;
}

#[rstest::rstest]
#[case::unique(2048, 2048, 2)]
#[case::entry_budget(128, 64, 8)]
fn test_planar_vector_dictionary_rejects_unhelpful_candidates(
    #[case] rows: usize,
    #[case] distinct: usize,
    #[case] divisor: u64,
) {
    let values = Float64Array::from(
        (0..rows)
            .flat_map(|i| [(i % distinct) as f64, 1.0])
            .collect::<Vec<_>>(),
    );
    let array = Arc::new(FixedSizeListArray::new(
        Arc::new(arrow_schema::Field::new("item", DataType::Float64, false)),
        2,
        Arc::new(values),
        None,
    )) as ArrayRef;
    let field =
        arrow_schema::Field::new("vectors", array.data_type().clone(), false).with_metadata(
            HashMap::from([(DICT_DIVISOR_META_KEY.to_string(), divisor.to_string())]),
        );
    let field = lance_core::datatypes::Field::try_from(&field).unwrap();
    assert!(
        PrimitiveStructuralEncoder::try_dictionary_encode(
            &DataBlock::from_array(array),
            &field,
            DictionaryEncodingPolicy::Planar,
            rows as u64,
            &mut None,
        )
        .unwrap()
        .is_none()
    );
}

// Dictionary encoding decision tests
fn create_test_fixed_data_block(
    num_values: u64,
    cardinality: u64,
    bits_per_value: u64,
) -> DataBlock {
    assert!(cardinality > 0);
    assert!(cardinality <= num_values);
    let block_info = BlockInfo::default();

    assert_eq!(bits_per_value % 8, 0);
    let data = match bits_per_value {
        16 => {
            let values = (0..num_values)
                .map(|i| (i % cardinality) as u16)
                .collect::<Vec<_>>();
            crate::buffer::LanceBuffer::reinterpret_vec(values)
        }
        32 => {
            let values = (0..num_values)
                .map(|i| (i % cardinality) as u32)
                .collect::<Vec<_>>();
            crate::buffer::LanceBuffer::reinterpret_vec(values)
        }
        64 => {
            let values = (0..num_values).map(|i| i % cardinality).collect::<Vec<_>>();
            crate::buffer::LanceBuffer::reinterpret_vec(values)
        }
        128 => {
            let values = (0..num_values)
                .map(|i| (i % cardinality) as u128)
                .collect::<Vec<_>>();
            crate::buffer::LanceBuffer::reinterpret_vec(values)
        }
        _ => unreachable!(),
    };
    DataBlock::FixedWidth(FixedWidthDataBlock {
        bits_per_value,
        data,
        num_values,
        block_info,
    })
}

/// Helper to create VariableWidth (string) test data block with exact cardinality
fn create_test_variable_width_block(num_values: u64, cardinality: u64) -> DataBlock {
    use arrow_array::StringArray;

    assert!(cardinality <= num_values && cardinality > 0);

    let mut values = Vec::with_capacity(num_values as usize);
    for i in 0..num_values {
        values.push(format!("value_{:016}", i % cardinality));
    }

    let array = StringArray::from(values);
    DataBlock::from_array(Arc::new(array) as ArrayRef)
}

fn create_sorted_string_array(num_values: u64, cardinality: u64) -> ArrayRef {
    use arrow_array::StringArray;

    assert!(cardinality <= num_values && cardinality > 0);

    let mut values = Vec::with_capacity(num_values as usize);
    for i in 0..num_values {
        let value_idx = i * cardinality / num_values;
        values.push(format!("value_{:016}", value_idx));
    }

    Arc::new(StringArray::from(values)) as ArrayRef
}

fn create_sorted_variable_width_block(num_values: u64, cardinality: u64) -> DataBlock {
    DataBlock::from_array(create_sorted_string_array(num_values, cardinality))
}

#[test]
fn test_should_dictionary_encode() {
    use crate::constants::DICT_SIZE_RATIO_META_KEY;
    use lance_core::datatypes::Field as LanceField;

    // Create data where dict encoding saves space
    let block = create_test_variable_width_block(1000, 10);

    let mut metadata = HashMap::new();
    metadata.insert(DICT_SIZE_RATIO_META_KEY.to_string(), "0.8".to_string());
    let arrow_field =
        arrow_schema::Field::new("test", DataType::Utf8, false).with_metadata(metadata);
    let field = LanceField::try_from(&arrow_field).unwrap();

    let result = PrimitiveStructuralEncoder::should_dictionary_encode(
        &block,
        &field,
        DictionaryEncodingPolicy::LegacyU16,
    )
    .unwrap();

    assert!(
        result.is_some(),
        "Should use dictionary encode based on size"
    );
}

#[tokio::test]
async fn test_encode_skips_dictionary_above_max_dict_size() {
    use crate::constants::DICT_MAX_SIZE_META_KEY;

    // 2000 values of 64 bytes with 500 distinct: the dictionary alone is 32 KiB,
    // well within the size ratio, so only the byte cap can veto it.
    let array = Arc::new(StringArray::from_iter_values(
        (0..2000).map(|i| format!("{:064}", i % 500)),
    )) as ArrayRef;

    let field = arrow_schema::Field::new("test", DataType::Utf8, false);
    let page = encode_first_page(field, array.clone(), TestEncoding::StructuralU32).await;
    assert!(
        miniblock_layout(&page).dictionary.is_some(),
        "a 32 KiB dictionary must be used under the default cap"
    );

    let metadata = HashMap::from([(DICT_MAX_SIZE_META_KEY.to_string(), "4096".to_string())]);
    let field = arrow_schema::Field::new("test", DataType::Utf8, false).with_metadata(metadata);
    let page = encode_first_page(field, array, TestEncoding::StructuralU32).await;
    assert!(
        miniblock_layout(&page).dictionary.is_none(),
        "a dictionary over lance-encoding:dict-max-size must not be written"
    );
}

#[rstest::rstest]
#[case::max_size_unit("lance-encoding:dict-max-size", "8MiB")]
#[case::max_size_negative("lance-encoding:dict-max-size", "-1")]
#[case::ratio_zero("lance-encoding:dict-size-ratio", "0.0")]
#[case::ratio_negative("lance-encoding:dict-size-ratio", "-0.5")]
#[case::ratio_above_one("lance-encoding:dict-size-ratio", "1.5")]
fn test_invalid_dictionary_metadata_returns_error(#[case] key: &str, #[case] value: &str) {
    let metadata = HashMap::from([(key.to_string(), value.to_string())]);

    let block = create_test_variable_width_block(2000, 500);
    let arrow_field =
        ArrowField::new("page", DataType::Utf8, false).with_metadata(metadata.clone());
    let field = Field::try_from(&arrow_field).unwrap();
    let page_error = PrimitiveStructuralEncoder::try_dictionary_encode(
        &block,
        &field,
        DictionaryEncodingPolicy::LegacyU32,
        2000,
        &mut None,
    )
    .unwrap_err();

    let strategy = test_compression_strategy(TestEncoding::StructuralU32, Default::default());
    let arrow_field =
        ArrowField::new("stream", DataType::LargeBinary, false).with_metadata(metadata.clone());
    let options = EncodingOptions {
        cache_bytes_per_column: 1 << 20,
        max_page_bytes: 16 << 20,
        keep_original_array: false,
        buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
    };
    let mut encoder = PrimitiveStructuralEncoder::try_new(
        &options,
        Arc::from([PrimitivePageEncoding::dense_u32(strategy)]),
        0,
        Field::try_from(&arrow_field).unwrap(),
        Arc::new(metadata),
    )
    .unwrap();
    let blob = pseudo_random_bytes(81, 128 * 1024);
    let chunk: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values(
        (0..16).map(|_| blob.as_slice()),
    ));
    let mut external_buffers = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
    let Err(stream_error) = encoder.maybe_encode(
        chunk,
        &mut external_buffers,
        RepDefBuilder::default(),
        0,
        16,
    ) else {
        panic!("streaming accumulation must reject {key}={value}");
    };

    for (error, name) in [(page_error, "page"), (stream_error, "stream")] {
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "{error}"
        );
        let message = error.to_string();
        assert!(
            message.contains(&format!("Field '{name}'"))
                && message.contains(key)
                && message.contains(value.trim_end_matches(".0")),
            "{message}"
        );
    }
}

#[test]
fn test_block_sampling_detects_low_cardinality_in_short_sorted_runs() {
    let sample_count: usize = 4096;
    let num_values: u64 = 200_000;
    let cardinality: u64 = 8_000;
    let run_length = num_values / cardinality;
    let stride = num_values as usize / sample_count;
    assert!(
        stride > run_length as usize,
        "test must construct the stride > run_length case"
    );

    let block = create_sorted_variable_width_block(num_values, cardinality);
    let sample_unique_ratio =
        PrimitiveStructuralEncoder::sample_unique_ratio(&block, sample_count).unwrap();

    assert!(
        sample_unique_ratio.is_some_and(|ratio| ratio < 0.98),
        "sorted low-cardinality data must not be classified as near-unique"
    );
}

#[test]
fn test_should_dictionary_encode_sorted_low_cardinality() {
    use crate::constants::DICT_SIZE_RATIO_META_KEY;
    use lance_core::datatypes::Field as LanceField;

    let block = create_sorted_variable_width_block(200_000, 8_000);

    let mut metadata = HashMap::new();
    metadata.insert(DICT_SIZE_RATIO_META_KEY.to_string(), "0.8".to_string());
    let arrow_field =
        arrow_schema::Field::new("test", DataType::Utf8, false).with_metadata(metadata);
    let field = LanceField::try_from(&arrow_field).unwrap();

    let result = PrimitiveStructuralEncoder::should_dictionary_encode(
        &block,
        &field,
        DictionaryEncodingPolicy::LegacyU32,
    )
    .unwrap();

    assert!(
        result.is_some(),
        "sorted low-cardinality data should reach dictionary encoding"
    );
}

#[test]
fn test_should_not_dictionary_encode_sorted_high_cardinality_short_runs() {
    use crate::constants::DICT_SIZE_RATIO_META_KEY;
    use lance_core::datatypes::Field as LanceField;

    let num_values = 200_002;
    let cardinality = 100_001;
    let block = create_sorted_variable_width_block(num_values, cardinality);

    let mut metadata = HashMap::new();
    metadata.insert(DICT_SIZE_RATIO_META_KEY.to_string(), "0.8".to_string());
    let arrow_field =
        arrow_schema::Field::new("test", DataType::Utf8, false).with_metadata(metadata);
    let field = LanceField::try_from(&arrow_field).unwrap();

    let result = PrimitiveStructuralEncoder::should_dictionary_encode(
        &block,
        &field,
        DictionaryEncodingPolicy::LegacyU32,
    )
    .unwrap();

    assert!(
        result.is_none(),
        "sorted high-cardinality short runs should not trigger a full dictionary probe"
    );
}

#[tokio::test]
async fn test_encode_sorted_low_cardinality_uses_dictionary_layout() {
    use crate::constants::DICT_SIZE_RATIO_META_KEY;

    let mut metadata = HashMap::new();
    metadata.insert(DICT_SIZE_RATIO_META_KEY.to_string(), "0.8".to_string());
    let field = arrow_schema::Field::new("test", DataType::Utf8, false).with_metadata(metadata);
    let array = create_sorted_string_array(200_000, 8_000);

    let page = encode_first_page(field, array, TestEncoding::StructuralU32).await;
    let _ = dictionary_encoding_from_page(&page);
}

#[test]
fn test_should_not_dictionary_encode_unsupported_bits() {
    use crate::constants::DICT_SIZE_RATIO_META_KEY;
    use lance_core::datatypes::Field as LanceField;

    let block = create_test_fixed_data_block(1000, 1000, 32);

    let mut metadata = HashMap::new();
    metadata.insert(DICT_SIZE_RATIO_META_KEY.to_string(), "0.8".to_string());
    let arrow_field =
        arrow_schema::Field::new("test", DataType::Int32, false).with_metadata(metadata);
    let field = LanceField::try_from(&arrow_field).unwrap();

    let result = PrimitiveStructuralEncoder::should_dictionary_encode(
        &block,
        &field,
        DictionaryEncodingPolicy::LegacyU16,
    )
    .unwrap();

    assert!(
        result.is_none(),
        "Should not use dictionary encode for 32-bit values under LegacyU16"
    );

    let low_card_32 = create_test_fixed_data_block(1000, 10, 32);
    for policy in [
        DictionaryEncodingPolicy::LegacyU32,
        DictionaryEncodingPolicy::BoundedU32,
        DictionaryEncodingPolicy::Planar,
    ] {
        assert!(
            PrimitiveStructuralEncoder::should_dictionary_encode(&low_card_32, &field, policy)
                .unwrap()
                .is_some(),
            "Should allow 32-bit dictionary encoding under {policy:?}"
        );
    }

    let block_16 = create_test_fixed_data_block(1000, 10, 16);
    let field_16 =
        LanceField::try_from(&arrow_schema::Field::new("test", DataType::Int16, false)).unwrap();
    for policy in [
        DictionaryEncodingPolicy::LegacyU16,
        DictionaryEncodingPolicy::LegacyU32,
        DictionaryEncodingPolicy::BoundedU32,
        DictionaryEncodingPolicy::Planar,
    ] {
        assert!(
            PrimitiveStructuralEncoder::should_dictionary_encode(&block_16, &field_16, policy)
                .unwrap()
                .is_none(),
            "Should not use dictionary encode for 16-bit values under {policy:?}"
        );
    }
}

#[rstest::rstest]
#[case::legacy_u16(DictionaryEncodingPolicy::LegacyU16)]
#[case::legacy_u32(DictionaryEncodingPolicy::LegacyU32)]
#[case::bounded_u32(DictionaryEncodingPolicy::BoundedU32)]
#[case::planar(DictionaryEncodingPolicy::Planar)]
fn test_should_not_dictionary_encode_near_unique_sample(#[case] policy: DictionaryEncodingPolicy) {
    use crate::constants::DICT_SIZE_RATIO_META_KEY;
    use lance_core::datatypes::Field as LanceField;

    let num_values = 5000;
    let block = create_test_variable_width_block(num_values, num_values);

    let mut metadata = HashMap::new();
    metadata.insert(DICT_SIZE_RATIO_META_KEY.to_string(), "1.0".to_string());
    let arrow_field =
        arrow_schema::Field::new("test", DataType::Utf8, false).with_metadata(metadata);
    let field = LanceField::try_from(&arrow_field).unwrap();

    let result =
        PrimitiveStructuralEncoder::should_dictionary_encode(&block, &field, policy).unwrap();

    assert!(
        result.is_none(),
        "Should not probe dictionary encoding for near-unique data"
    );
}

#[rstest::rstest]
#[case::cardinality(8, 1.0)]
#[case::encoded_size(2, 0.25)]
fn test_planar_dictionary_probe_preserves_budgets(#[case] divisor: u64, #[case] size_ratio: f64) {
    let block = create_test_fixed_data_block(4096, 2048, 64);
    let field =
        arrow_schema::Field::new("values", DataType::UInt64, false).with_metadata(HashMap::from([
            (DICT_DIVISOR_META_KEY.to_string(), divisor.to_string()),
            (DICT_SIZE_RATIO_META_KEY.to_string(), size_ratio.to_string()),
        ]));
    let field = lance_core::datatypes::Field::try_from(&field).unwrap();
    let budget = PrimitiveStructuralEncoder::should_dictionary_encode(
        &block,
        &field,
        DictionaryEncodingPolicy::Planar,
    )
    .unwrap()
    .expect("a repeated sample should reach bounded dictionary construction");
    assert_eq!(budget.max_dict_entries, (4096 / divisor) as u32);
    assert_eq!(
        budget.max_encoded_size,
        (block.data_size() as f64 * size_ratio) as usize
    );
    assert!(
        dictionary_encode(
            &block,
            budget.max_dict_entries,
            budget.max_encoded_size,
            budget.max_dict_bytes,
        )
        .is_none(),
        "actual construction must abort at the unchanged budget"
    );
    assert!(dictionary_encode(&block, 4096, block.data_size() as usize, usize::MAX).is_some());
}

#[test]
fn bounded_dictionary_rechecks_interleaved_values_with_original_limits() {
    use crate::constants::DICT_MAX_SIZE_META_KEY;

    let rows = 65_536;
    let distinct = 997;
    let data = create_test_fixed_data_block(rows, distinct, 64);
    let metadata = HashMap::from([(DICT_DIVISOR_META_KEY.to_string(), "32".to_string())]);
    let arrow = ArrowField::new("edge", DataType::Float64, false).with_metadata(metadata.clone());
    let field = lance_core::datatypes::Field::try_from(&arrow).unwrap();
    assert!(
        PrimitiveStructuralEncoder::should_dictionary_encode(
            &data,
            &field,
            DictionaryEncodingPolicy::LegacyU32
        )
        .unwrap()
        .is_none()
    );
    let mut permit = None;
    let (indices, items) = PrimitiveStructuralEncoder::try_dictionary_encode(
        &data,
        &field,
        DictionaryEncodingPolicy::BoundedU32,
        rows,
        &mut permit,
    )
    .unwrap()
    .unwrap();
    assert!(permit.is_some());
    assert_eq!(items.num_values(), distinct);
    let (DataBlock::FixedWidth(indices), DataBlock::FixedWidth(items)) = (indices, items) else {
        panic!("expected 2.2 scalar dictionary buffers")
    };
    let indices = indices.data.borrow_to_typed_slice::<i32>();
    let items = items.data.borrow_to_typed_slice::<u64>();
    assert_eq!(indices.len(), rows as usize);
    for (row, &index) in indices.iter().enumerate() {
        assert_eq!(items[index as usize], row as u64 % distinct);
    }
    drop(permit);

    let mut metadata = metadata;
    metadata.insert(
        DICT_MAX_SIZE_META_KEY.to_string(),
        ((distinct - 1) * 8).to_string(),
    );
    let arrow = arrow.with_metadata(metadata);
    let field = lance_core::datatypes::Field::try_from(&arrow).unwrap();
    let mut permit = None;
    assert!(
        PrimitiveStructuralEncoder::try_dictionary_encode(
            &data,
            &field,
            DictionaryEncodingPolicy::BoundedU32,
            rows,
            &mut permit
        )
        .unwrap()
        .is_none()
    );
    assert!(
        permit.is_none(),
        "unsuccessful construction must release its slot"
    );
}

#[test]
fn bounded_dictionary_aborts_on_deceptive_short_string_runs() {
    let data = create_sorted_variable_width_block(200_002, 100_001);
    let arrow = ArrowField::new("strings", DataType::Utf8, false);
    let field = lance_core::datatypes::Field::try_from(&arrow).unwrap();
    let budget = PrimitiveStructuralEncoder::should_dictionary_encode(
        &data,
        &field,
        DictionaryEncodingPolicy::BoundedU32,
    )
    .unwrap()
    .expect("short repeated runs should reach the bounded probe");
    assert!(budget.probe_permit.is_some());
    assert_eq!(budget.max_dict_entries, 16_384);
    assert_eq!(budget.max_dict_bytes, 512 * 1024);
    assert!(
        dictionary_encode(
            &data,
            budget.max_dict_entries,
            budget.max_encoded_size,
            budget.max_dict_bytes
        )
        .is_none()
    );
}

#[test]
fn bounded_dictionary_limits_simultaneous_builders_and_recovers_slots() {
    use super::{DictProbePermit, MAX_ACTIVE_DICT_PROBES};
    use std::sync::atomic::AtomicUsize;
    static ACTIVE: AtomicUsize = AtomicUsize::new(0);
    let mut held: Vec<_> = (0..MAX_ACTIVE_DICT_PROBES)
        .map(|_| DictProbePermit::acquire(&ACTIVE).unwrap())
        .collect();
    assert!(DictProbePermit::acquire(&ACTIVE).is_none());
    held.pop();
    assert!(DictProbePermit::acquire(&ACTIVE).is_some());
}

#[test]
fn test_v2_1_miniblock_serializes_log_num_values_15() {
    let miniblocks = MiniBlockCompressed {
        data: vec![LanceBuffer::from(vec![1_u8; 16])],
        chunks: vec![
            MiniBlockChunk {
                buffer_sizes: vec![8],
                log_num_values: 15,
            },
            MiniBlockChunk {
                buffer_sizes: vec![8],
                log_num_values: 0,
            },
        ],
        num_values: 32_769,
    };

    let serialized = PrimitiveStructuralEncoder::serialize_miniblocks(
        miniblocks,
        None,
        None,
        MiniblockChunkSize::U16,
    )
    .unwrap();

    let chunk_metadata = serialized.metadata.borrow_to_typed_slice::<u16>();
    assert_eq!(chunk_metadata.len(), 2);
    assert_eq!(
        chunk_metadata[0] & 0x0F,
        15,
        "V2.1 metadata should use all 4 bits for log_num_values"
    );
}

#[cfg(feature = "bitpacking")]
#[rstest::rstest]
#[case::level_count(true, 49_150, None)]
#[case::level_buffer_bytes(false, 16_384, None)]
#[cfg_attr(feature = "pcodec", case::pcodec(false, 16_384, Some("pcodec")))]
fn test_explicit_minichunk_size_reduces_to_fit_dense_levels(
    #[case] compressed_levels: bool,
    #[case] first_chunk_levels: u16,
    #[case] compression: Option<&str>,
) {
    // The raw case overflows only the level buffer length. The bitpacked case
    // has small buffers but more levels than the count field can hold.
    #[derive(Debug)]
    struct Strategy(bool);
    impl CompressionStrategy for Strategy {
        fn minichunk_size(&self, _field: &Field) -> Result<Option<u64>> {
            Ok(Some(256 * 1024))
        }

        fn create_block_compressor(
            &self,
            _field: &Field,
            data: &DataBlock,
        ) -> Result<Box<dyn BlockCompressor>> {
            Ok(if self.0 {
                try_bitpacking_block(data).unwrap()
            } else {
                Box::new(ValueEncoder::default())
            })
        }

        fn create_per_value(
            &self,
            _field: &Field,
            _data: &DataBlock,
        ) -> Result<Box<dyn PerValueCompressor>> {
            Ok(Box::new(ValueEncoder::default()))
        }

        fn create_miniblock_compressor(
            &self,
            field: &Field,
            data: &DataBlock,
        ) -> Result<Box<dyn MiniBlockCompressor>> {
            Ok(
                try_pcodec_miniblock(field, data, &field_metadata_params(field))?
                    .unwrap_or_else(|| Box::new(ValueEncoder::default())),
            )
        }
    }

    let num_values = 32_769;
    let data = DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::reinterpret_vec((0..num_values).collect::<Vec<u64>>()),
        bits_per_value: 64,
        num_values,
        block_info: BlockInfo::new(),
    });
    let (rep, def, layers) = if compressed_levels {
        // One visible list item followed by two empty lists. A count of
        // 32,768 values needs 98,302 levels in the first chunk.
        (
            Some(vec![1; 3 * num_values as usize]),
            [0, 1, 1].repeat(num_values as usize),
            vec![
                DefinitionInterpretation::AllValidItem,
                DefinitionInterpretation::EmptyableList,
            ],
        )
    } else {
        (
            None,
            (0..num_values).map(|i| (i % 2) as u16).collect::<Vec<_>>(),
            vec![DefinitionInterpretation::NullableItem],
        )
    };
    let num_rows = def.len() as u64;
    let repdef = SerializedRepDefs::new(rep, Some(def), layers);
    let mut field = Field::new_arrow("value", DataType::UInt64, true).unwrap();
    if let Some(codec) = compression {
        field
            .metadata
            .insert(COMPRESSION_META_KEY.into(), codec.into());
    }
    let encoded = PrimitiveStructuralEncoder::encode_miniblock(
        0,
        &field,
        &Strategy(compressed_levels),
        data,
        repdef,
        0,
        None,
        num_rows,
        MiniblockChunkSize::U32,
    )
    .unwrap();
    let words = encoded.data[0].borrow_to_typed_slice::<u32>();
    assert_eq!(
        words.iter().map(|word| word & 15).collect::<Vec<_>>(),
        [14, 14, 0]
    );
    assert_eq!(
        u16::from_le_bytes(encoded.data[1][..2].try_into().unwrap()),
        first_chunk_levels
    );

    if compression == Some("pcodec") {
        // The first attempt needs 65,536 bytes for raw definition levels.
        // Verify that the retry kept Pcodec and rewrote all three frames.
        let layout = miniblock_layout(&encoded);
        let encoding = layout.value_compression.as_ref().unwrap();
        assert!(matches!(encoding.compression, Some(Compression::Pcodec(_))));
        let strategy = DefaultDecompressionStrategy::default();
        let decoder = strategy
            .create_miniblock_decompressor(encoding, &strategy)
            .unwrap();
        let metadata_size = encoded.data[0].len() as u64;
        let offsets = [
            (0, metadata_size),
            (metadata_size, encoded.data[1].len() as u64),
        ];
        let bytes = Bytes::from([encoded.data[0].as_ref(), encoded.data[1].as_ref()].concat());
        let mut start = 0;
        inspect_miniblock_frames(
            &layout,
            MiniBlockBuffers::try_new(&offsets, &layout).unwrap(),
            std::slice::from_ref(&(0..num_values)),
            &|range| Ok(bytes.slice(range.start as usize..range.end as usize)),
            |frame| {
                let rows = (num_values - start).min(16_384);
                let block = decoder
                    .decompress(vec![LanceBuffer::from(frame.to_vec())], rows)?
                    .as_fixed_width()
                    .unwrap();
                assert!(
                    block
                        .data
                        .borrow_to_typed_slice::<u64>()
                        .iter()
                        .copied()
                        .eq(start..start + rows)
                );
                start += rows;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(start, num_values);
    }
}

async fn encode_first_page(
    field: arrow_schema::Field,
    array: ArrayRef,
    version: TestEncoding,
) -> EncodedPage {
    encode_all_pages(field, vec![array], version, 32 * 1024 * 1024)
        .await
        .into_iter()
        .next()
        .unwrap()
}

#[cfg_attr(coverage, coverage(off))]
async fn encode_all_pages(
    field: ArrowField,
    arrays: Vec<ArrayRef>,
    version: TestEncoding,
    max_page_bytes: u64,
) -> Vec<EncodedPage> {
    let lance_field = lance_core::datatypes::Field::try_from(&field).unwrap();
    let encoding_strategy = test_encoding_strategy(version);
    let mut column_index_seq = ColumnIndexSequence::default();
    let encoding_options = EncodingOptions {
        cache_bytes_per_column: u64::MAX,
        max_page_bytes,
        keep_original_array: true,
        buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
    };

    let mut encoder = create_test_field_encoder(
        encoding_strategy.as_ref(),
        &lance_field,
        &mut column_index_seq,
        &encoding_options,
    )
    .unwrap();

    let mut external_buffers = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
    let mut pages = Vec::new();
    let mut row_number = 0;
    for array in arrays {
        let num_rows = array.len() as u64;
        assert!(
            encoder
                .maybe_encode(
                    array,
                    &mut external_buffers,
                    RepDefBuilder::default(),
                    row_number,
                    num_rows,
                )
                .unwrap()
                .is_empty()
        );
        row_number += num_rows;
    }
    for task in encoder.flush(&mut external_buffers).unwrap() {
        pages.push(task.await.unwrap());
    }
    pages
}

const WIDE_TEST_PAGE_BYTES: u64 = 200 * 1024;

fn wide_unique(num_rows: usize) -> impl Iterator<Item = String> {
    let suffix = "x".repeat(40 * 1024 - 8);
    (0..num_rows).map(move |row_number| format!("{row_number:08}{suffix}"))
}

fn wide_large_strings(num_rows: usize) -> ArrayRef {
    Arc::new(LargeStringArray::from_iter_values(wide_unique(num_rows)))
}

fn nullable_wide_strings() -> impl Iterator<Item = Option<String>> {
    wide_unique(20)
        .enumerate()
        .map(|(index, string)| (![2, 10, 18].contains(&index)).then_some(string))
}

fn wide_binary_list() -> ArrayRef {
    let values = Arc::new(LargeBinaryArray::from_iter_values(wide_unique(20)));
    Arc::new(ListArray::new(
        Arc::new(ArrowField::new_list_field(DataType::LargeBinary, false)),
        OffsetBuffer::new(ScalarBuffer::from(vec![0, 7, 13, 20])),
        values,
        None,
    ))
}

#[rstest::rstest]
#[case::single_array(&[20])]
#[case::multiple_arrays(&[7, 6, 7])]
#[tokio::test]
async fn test_wide_value_page_boundaries(
    #[case] chunk_lengths: &[usize],
    #[values(
        TestEncoding::StructuralU16,
        TestEncoding::StructuralU32,
        TestEncoding::StructuralSparse
    )]
    version: TestEncoding,
) {
    let array = wide_large_strings(20);
    let field = ArrowField::new("wide", DataType::LargeUtf8, false);
    let mut start = 0;
    let arrays = chunk_lengths
        .iter()
        .map(|&len| {
            let chunk = array.slice(start, len);
            start += len;
            chunk
        })
        .collect();
    let pages = encode_all_pages(field, arrays, version, WIDE_TEST_PAGE_BYTES).await;
    let boundaries: Vec<_> = pages
        .iter()
        .map(|page| (page.row_number, page.num_rows))
        .collect();
    assert_eq!(boundaries, [(0, 5), (5, 5), (10, 5), (15, 5)]);
}

#[rstest::rstest]
#[tokio::test]
async fn test_wide_value_pages_with_nulls(
    #[values(
        TestEncoding::StructuralU16,
        TestEncoding::StructuralU32,
        TestEncoding::StructuralSparse
    )]
    version: TestEncoding,
) {
    let array = Arc::new(nullable_wide_strings().collect::<LargeStringArray>());
    let field = ArrowField::new("wide", DataType::LargeUtf8, true);
    let pages = encode_all_pages(field, vec![array], version, WIDE_TEST_PAGE_BYTES).await;
    assert!(pages.len() > 1);
    assert_eq!(pages.iter().map(|page| page.num_rows).sum::<u64>(), 20);
}

#[rstest::rstest]
#[tokio::test]
async fn test_wide_value_one_oversized_per_page(
    #[values(
        TestEncoding::StructuralU16,
        TestEncoding::StructuralU32,
        TestEncoding::StructuralSparse
    )]
    version: TestEncoding,
) {
    let suffix = "x".repeat(300 * 1024 - 8);
    let array = LargeStringArray::from_iter_values((0..3).map(|row| format!("{row:08}{suffix}")));
    let field = ArrowField::new("wide", DataType::LargeUtf8, false);
    let pages = encode_all_pages(field, vec![Arc::new(array)], version, WIDE_TEST_PAGE_BYTES).await;
    assert_eq!(pages.len(), 3);
    assert!(pages.iter().all(|page| page.num_rows == 1));
}

fn repeated_wide_strings() -> ArrayRef {
    let strings: Vec<_> = wide_unique(4).collect();
    Arc::new(LargeStringArray::from_iter_values(
        (0..20).map(|index| strings[index / 5].as_str()),
    ))
}

#[rstest::rstest]
#[case::repeated(repeated_wide_strings(), WIDE_TEST_PAGE_BYTES, None)]
#[case::mixed_widths(
    Arc::new(LargeStringArray::from_iter_values(wide_unique(19).chain(std::iter::once("x".repeat(1024))))),
    WIDE_TEST_PAGE_BYTES, None,
)]
#[case::under_limit(wide_large_strings(4), WIDE_TEST_PAGE_BYTES, None)]
#[case::zero_limit(wide_large_strings(20), 0, None)]
#[case::fixed_width(Arc::new(UInt64Array::from_iter_values(0..100_000)), 1, None)]
#[case::list(wide_binary_list(), WIDE_TEST_PAGE_BYTES, None)]
#[case::miniblock(
    wide_large_strings(20),
    WIDE_TEST_PAGE_BYTES,
    Some(STRUCTURAL_ENCODING_MINIBLOCK)
)]
#[tokio::test]
async fn test_wide_value_split_keeps_single_page(
    #[case] array: ArrayRef,
    #[case] max_page_bytes: u64,
    #[case] layout: Option<&str>,
    #[values(
        TestEncoding::StructuralU16,
        TestEncoding::StructuralU32,
        TestEncoding::StructuralSparse
    )]
    version: TestEncoding,
) {
    let metadata: std::collections::HashMap<String, String> = layout
        .map(|layout| (STRUCTURAL_ENCODING_META_KEY.to_string(), layout.to_string()))
        .into_iter()
        .collect();
    let field = ArrowField::new("wide", array.data_type().clone(), false).with_metadata(metadata);
    let pages = encode_all_pages(field, vec![array], version, max_page_bytes).await;
    assert_eq!(pages.len(), 1);
}

#[rstest::rstest]
#[tokio::test]
async fn test_wide_value_split_encoded_size(
    #[values(
        TestEncoding::StructuralU16,
        TestEncoding::StructuralU32,
        TestEncoding::StructuralSparse
    )]
    version: TestEncoding,
) {
    let array = wide_large_strings(20);
    let field = ArrowField::new("wide", DataType::LargeUtf8, false);
    let split_pages = encode_all_pages(
        field.clone(),
        vec![array.clone()],
        version,
        WIDE_TEST_PAGE_BYTES,
    )
    .await;
    let unsplit_pages = encode_all_pages(field, vec![array], version, u64::MAX).await;
    let encoded_bytes = |pages: &[EncodedPage]| {
        pages
            .iter()
            .flat_map(|page| &page.data)
            .map(|buf| buf.len())
            .sum::<usize>()
    };
    let split = encoded_bytes(&split_pages);
    let unsplit = encoded_bytes(&unsplit_pages);
    assert_eq!(split_pages.len(), 4);
    assert_eq!(unsplit_pages.len(), 1);
    assert!(
        split <= unsplit + unsplit / 50,
        "{split} > 1.02 × {unsplit}"
    );
}

#[rstest::rstest]
#[case::empty_null_slots(
    crate::encodings::logical::primitive::wide_value_split::tests::repeated_wide_binary(
        255, 1_020
    )
)]
#[case::null_payloads(
    crate::encodings::logical::primitive::wide_value_split::tests::wide_binary_with_null_payloads(
    )
)]
#[case::nullable_wide_constant(
    crate::encodings::logical::primitive::wide_value_split::tests::nullable_wide_constant()
)]
#[tokio::test]
async fn test_dictionary_eligible_wide_values_encoded_size(
    #[case] array: LargeBinaryArray,
    #[values(
        TestEncoding::StructuralU16,
        TestEncoding::StructuralU32,
        TestEncoding::StructuralSparse
    )]
    version: TestEncoding,
) {
    let array: ArrayRef = Arc::new(array);
    let field = ArrowField::new("wide", DataType::LargeBinary, true);
    let limited = encode_all_pages(
        field.clone(),
        vec![array.clone()],
        version,
        16 * 1024 * 1024,
    )
    .await;
    let unlimited = encode_all_pages(field, vec![array], version, u64::MAX).await;
    let encoded_bytes = |pages: &[EncodedPage]| {
        pages
            .iter()
            .flat_map(|page| &page.data)
            .map(|buf| buf.len())
            .sum::<usize>()
    };
    assert_eq!(encoded_bytes(&limited), encoded_bytes(&unlimited));
    assert_eq!(limited.len(), 1);
    assert_eq!(unlimited.len(), 1);
}

fn wide_string_struct() -> ArrayRef {
    let strings = nullable_wide_strings().collect::<LargeStringArray>();
    let validity = NullBuffer::from((0..20).map(|index| index != 6).collect::<Vec<_>>());
    Arc::new(StructArray::new(
        vec![Arc::new(ArrowField::new("wide", DataType::LargeUtf8, true))].into(),
        vec![Arc::new(strings)],
        Some(validity),
    ))
}

#[tokio::test]
async fn test_wide_contiguous_repeats_split_and_round_trip() {
    let suffix = "x".repeat(65_538 - 8);
    let values: Vec<_> = (0..130)
        .map(|index| format!("{index:08}{suffix}"))
        .collect();
    let array: ArrayRef = Arc::new(LargeStringArray::from_iter_values(
        values.iter().flat_map(|value| [value.as_str(); 2]),
    ));
    let version = TestEncoding::StructuralU32;
    let page_limit = 2 * 1024 * 1024;
    let field = ArrowField::new("wide", DataType::LargeUtf8, false);
    let pages = encode_all_pages(field, vec![array.clone()], version, page_limit).await;
    assert!(pages.len() > 1);
    assert_eq!(pages.iter().map(|page| page.num_rows).sum::<u64>(), 260);
    let test_cases = TestCases::default()
        .with_encoding(version)
        .with_page_sizes(vec![32 * 1024 * 1024])
        .with_max_page_size(page_limit);
    check_round_trip_encoding_of_data(vec![array], &test_cases, HashMap::new()).await;
}

#[rstest::rstest]
#[case::nullable_large_binary(
    Arc::new(nullable_wide_strings().collect::<LargeBinaryArray>()),
)]
#[case::utf8(Arc::new(StringArray::from_iter_values(wide_unique(20))))]
#[case::valid_empty(Arc::new(LargeStringArray::from_iter_values(
    wide_unique(20).chain(std::iter::once(String::new()))
)))]
#[case::nullable_struct(wide_string_struct())]
#[tokio::test]
async fn test_wide_value_split_round_trip(
    #[case] array: ArrayRef,
    #[values(
        TestEncoding::StructuralU16,
        TestEncoding::StructuralU32,
        TestEncoding::StructuralSparse
    )]
    version: TestEncoding,
) {
    let field = ArrowField::new("wide", array.data_type().clone(), true);
    let pages = encode_all_pages(field, vec![array.clone()], version, WIDE_TEST_PAGE_BYTES).await;
    assert!(pages.len() > 1);

    let test_cases = TestCases::default()
        .with_encoding(version)
        .with_page_sizes(vec![1024 * 1024])
        .with_max_page_size(WIDE_TEST_PAGE_BYTES);
    check_round_trip_encoding_of_data(vec![array], &test_cases, HashMap::new()).await;
}

fn variable_offset_test_field() -> arrow_schema::Field {
    arrow_schema::Field::new("c", DataType::Utf8, false).with_metadata(HashMap::from([
        (
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
        ),
        (COMPRESSION_META_KEY.to_string(), "none".to_string()),
        (DICT_DIVISOR_META_KEY.to_string(), "100000".to_string()),
    ]))
}

fn variable_offset_test_array(lengths: &[usize], num_rows: usize) -> ArrayRef {
    Arc::new(StringArray::from_iter_values((0..num_rows).map(|index| {
        let length = lengths[index % lengths.len()];
        format!("{index:04x}{}", "x".repeat(length - 4))
    })))
}

fn miniblock_layout(page: &crate::encoder::EncodedPage) -> metadata::MiniBlockLayout {
    let layout = match &page.description {
        PageEncoding::Structural(layout) => layout.as_ref().clone(),
        PageEncoding::Planar(layout) => layout.dense_execution_layout().unwrap(),
        _ => panic!("expected structural page encoding"),
    };
    let Some(metadata::page_layout::Layout::MiniBlockLayout(layout)) = layout.layout.as_ref()
    else {
        panic!("expected mini-block page layout");
    };
    layout.clone()
}

fn variable_offset_compression(
    page: &crate::encoder::EncodedPage,
) -> metadata::compressive_encoding::Compression {
    let layout = miniblock_layout(page);
    let value_encoding = layout.value_compression.as_ref().unwrap();
    let Compression::Variable(variable) = value_encoding.compression.as_ref().unwrap() else {
        panic!("expected Variable value compression");
    };
    variable
        .offsets
        .as_deref()
        .and_then(|offsets| offsets.compression.as_ref())
        .unwrap()
        .clone()
}

fn variable_value_wire_bytes(page: &crate::encoder::EncodedPage) -> usize {
    miniblock_layout(page)
        .value_compression
        .as_ref()
        .unwrap()
        .encoded_len()
        + page.data.iter().map(LanceBuffer::len).sum::<usize>()
}

#[derive(Debug)]
struct OffsetIoRecorder {
    data: Bytes,
    requests: Mutex<Vec<Vec<Range<u64>>>>,
}

impl OffsetIoRecorder {
    fn take_requests(&self) -> Vec<Vec<Range<u64>>> {
        std::mem::take(&mut *self.requests.lock().unwrap())
    }
}

impl EncodingsIo for OffsetIoRecorder {
    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        _priority: u64,
    ) -> BoxFuture<'static, lance_core::Result<Vec<Bytes>>> {
        self.requests.lock().unwrap().push(ranges.clone());
        let data = ranges
            .into_iter()
            .map(|range| self.data.slice(range.start as usize..range.end as usize))
            .collect();
        std::future::ready(Ok(data)).boxed()
    }
}

async fn miniblock_take_request_shape(page: &crate::encoder::EncodedPage) -> [usize; 6] {
    let mut position = 0_u64;
    let buffer_offsets_and_sizes = page
        .data
        .iter()
        .map(|buffer| {
            let size = buffer.len() as u64;
            let descriptor = (position, size);
            position += size;
            descriptor
        })
        .collect::<Vec<_>>();
    let mut bytes = Vec::with_capacity(position as usize);
    for buffer in &page.data {
        bytes.extend_from_slice(buffer);
    }

    let recorder = Arc::new(OffsetIoRecorder {
        data: Bytes::from(bytes),
        requests: Mutex::new(Vec::new()),
    });
    let io: Arc<dyn EncodingsIo> = recorder.clone();
    let decompression = DefaultDecompressionStrategy::default();
    let planar_page_rows =
        matches!(&page.description, PageEncoding::Planar(_)).then_some(page.num_rows);
    let mut cold = MiniBlockScheduler::try_new(
        &buffer_offsets_and_sizes,
        0,
        planar_page_rows,
        &miniblock_layout(page),
        &decompression,
    )
    .unwrap();
    let initialization = cold.init_layout().unwrap();
    let ranges = initialization.required_ranges().cloned().collect();
    let buffers = io.submit_request(ranges, 0).await.unwrap();
    let buffers = initialization.with_buffers(buffers).unwrap();
    let cached = cold.init_from_buffers(buffers, &io).await.unwrap();
    cold.try_load(&cached).unwrap();
    let initialize_requests = recorder.take_requests();

    let cold_tasks = cold.schedule_ranges(&[123..124], &io).unwrap();
    let cold_requests = recorder.take_requests();
    for task in cold_tasks {
        task.decoder_fut.await.unwrap();
    }

    let mut warm = MiniBlockScheduler::try_new(
        &buffer_offsets_and_sizes,
        0,
        planar_page_rows,
        &miniblock_layout(page),
        &decompression,
    )
    .unwrap();
    warm.try_load(&cached).unwrap();
    let warm_tasks = warm.schedule_ranges(&[123..124], &io).unwrap();
    let warm_requests = recorder.take_requests();
    for task in warm_tasks {
        task.decoder_fut.await.unwrap();
    }

    [
        initialize_requests.len(),
        initialize_requests.iter().map(Vec::len).sum(),
        cold_requests.len(),
        cold_requests.iter().map(Vec::len).sum(),
        warm_requests.len(),
        warm_requests.iter().map(Vec::len).sum(),
    ]
}

#[tokio::test]
async fn test_v2_3_generic_offsets_preserve_legacy_and_take_io() {
    let array = variable_offset_test_array(&[4, 10, 5, 8], 10_000);
    let v2_1 = encode_first_page(
        variable_offset_test_field(),
        array.clone(),
        TestEncoding::StructuralU16,
    )
    .await;
    let v2_2 = encode_first_page(
        variable_offset_test_field(),
        array.clone(),
        TestEncoding::StructuralU32,
    )
    .await;
    let v2_3 = encode_first_page(
        variable_offset_test_field(),
        array,
        TestEncoding::StructuralSparse,
    )
    .await;

    assert!(matches!(
        variable_offset_compression(&v2_1),
        Compression::Flat(_)
    ));
    assert!(matches!(
        variable_offset_compression(&v2_2),
        Compression::Flat(_)
    ));
    assert!(matches!(
        variable_offset_compression(&v2_3),
        Compression::MonotonicDelta(_)
    ));
    assert!(variable_value_wire_bytes(&v2_3) < variable_value_wire_bytes(&v2_2));
    assert_eq!(miniblock_layout(&v2_2).num_buffers, 1);
    assert_eq!(miniblock_layout(&v2_3).num_buffers, 2);

    let legacy_requests = miniblock_take_request_shape(&v2_2).await;
    let generic_requests = miniblock_take_request_shape(&v2_3).await;
    assert_eq!(legacy_requests, [1, 1, 1, 1, 1, 1]);
    assert_eq!(generic_requests, legacy_requests);
}

#[tokio::test]
async fn test_constant_layout_out_of_line_fixed_size_binary_v2_2() {
    use crate::format::metadata::page_layout::Layout;

    let val = vec![0xABu8; 33];
    let arr: ArrayRef = Arc::new(
        arrow_array::FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            std::iter::repeat_n(Some(val.as_slice()), 256),
            33,
        )
        .unwrap(),
    );
    let field = arrow_schema::Field::new("c", DataType::FixedSizeBinary(33), true);
    let page = encode_first_page(field, arr.clone(), TestEncoding::StructuralU32).await;

    let PageEncoding::Structural(layout) = &page.description else {
        panic!("Expected structural encoding");
    };
    let Layout::ConstantLayout(layout) = layout.layout.as_ref().unwrap() else {
        panic!("Expected constant layout in slot 2");
    };
    assert!(layout.inline_value.is_none());
    assert_eq!(page.data.len(), 1);

    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralU32)
        .with_page_sizes(vec![4096]);
    check_round_trip_encoding_of_data(vec![arr], &test_cases, HashMap::new()).await;
}

#[tokio::test]
async fn test_constant_layout_out_of_line_utf8_v2_2() {
    use crate::format::metadata::page_layout::Layout;

    let arr: ArrayRef = Arc::new(arrow_array::StringArray::from_iter_values(
        std::iter::repeat_n("hello", 512),
    ));
    let field = arrow_schema::Field::new("c", DataType::Utf8, true);
    let page = encode_first_page(field, arr.clone(), TestEncoding::StructuralU32).await;

    let PageEncoding::Structural(layout) = &page.description else {
        panic!("Expected structural encoding");
    };
    let Layout::ConstantLayout(layout) = layout.layout.as_ref().unwrap() else {
        panic!("Expected constant layout in slot 2");
    };
    assert!(layout.inline_value.is_none());
    assert_eq!(page.data.len(), 1);

    // No definition levels here, so the row count of a mid-page read comes from `drain`
    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralU32)
        .with_page_sizes(vec![4096])
        .with_range(100..300)
        .with_indices(vec![1, 150, 400]);
    check_round_trip_encoding_of_data(vec![arr], &test_cases, HashMap::new()).await;
}

#[tokio::test]
async fn test_constant_layout_null_padded_large_value_v2_2() {
    use crate::format::metadata::page_layout::Layout;

    // One large non-null value plus many nulls still qualifies for constant
    // encoding.  Materializing the scalar for every slot (including nulls)
    // would require 32 MiB * 1000 = 32 GiB, overflowing i32 utf8 offsets
    // even within a single decode task.
    let big = "x".repeat(32 * 1024 * 1024);
    let mut values: Vec<Option<&str>> = vec![None; 1000];
    values[17] = Some(big.as_str());
    let arr: ArrayRef = Arc::new(arrow_array::StringArray::from(values));
    let field = arrow_schema::Field::new("c", DataType::Utf8, true);
    let page = encode_first_page(field, arr.clone(), TestEncoding::StructuralU32).await;

    let PageEncoding::Structural(layout) = &page.description else {
        panic!("Expected structural encoding");
    };
    let Layout::ConstantLayout(layout) = layout.layout.as_ref().unwrap() else {
        panic!("Expected constant layout in slot 2");
    };
    assert!(layout.inline_value.is_none());

    let test_cases = TestCases::default().with_encoding(TestEncoding::StructuralU32);
    check_round_trip_encoding_of_data(vec![arr], &test_cases, HashMap::new()).await;
}

#[tokio::test]
async fn test_constant_layout_null_padded_binary_v2_2() {
    use crate::format::metadata::page_layout::Layout;

    let big = vec![0xCDu8; 32 * 1024 * 1024];
    let mut values: Vec<Option<&[u8]>> = vec![None; 1200];
    values[0] = Some(big.as_slice());
    values[599] = Some(big.as_slice());
    let arr: ArrayRef = Arc::new(arrow_array::BinaryArray::from(values));
    let field = arrow_schema::Field::new("c", DataType::Binary, true);
    let page = encode_first_page(field, arr.clone(), TestEncoding::StructuralU32).await;

    let PageEncoding::Structural(layout) = &page.description else {
        panic!("Expected structural encoding");
    };
    let Layout::ConstantLayout(layout) = layout.layout.as_ref().unwrap() else {
        panic!("Expected constant layout in slot 2");
    };
    assert!(layout.inline_value.is_none());

    let test_cases = TestCases::default().with_encoding(TestEncoding::StructuralU32);
    check_round_trip_encoding_of_data(vec![arr], &test_cases, HashMap::new()).await;
}

#[tokio::test]
async fn test_constant_layout_nullable_item_v2_2() {
    use crate::format::metadata::page_layout::Layout;

    let arr: ArrayRef = Arc::new(arrow_array::Int32Array::from(vec![
        Some(7),
        None,
        Some(7),
        None,
        Some(7),
    ]));
    let field = arrow_schema::Field::new("c", DataType::Int32, true);
    let page = encode_first_page(field, arr.clone(), TestEncoding::StructuralU32).await;

    let PageEncoding::Structural(layout) = &page.description else {
        panic!("Expected structural encoding");
    };
    let Layout::ConstantLayout(layout) = layout.layout.as_ref().unwrap() else {
        panic!("Expected constant layout in slot 2");
    };
    assert!(layout.inline_value.is_some());
    assert_eq!(page.data.len(), 2);

    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralU32)
        .with_page_sizes(vec![4096])
        .with_range(1..4)
        .with_indices(vec![1, 4]);
    check_round_trip_encoding_of_data(vec![arr], &test_cases, HashMap::new()).await;
}

#[tokio::test]
async fn test_constant_layout_list_repdef_v2_2() {
    use crate::format::metadata::page_layout::Layout;
    use arrow_array::builder::{Int32Builder, ListBuilder};

    let mut builder = ListBuilder::new(Int32Builder::new());
    builder.values().append_value(7);
    builder.values().append_null();
    builder.values().append_value(7);
    builder.append(true);

    builder.append(true);

    builder.values().append_value(7);
    builder.append(true);

    builder.append_null();

    let arr: ArrayRef = Arc::new(builder.finish());
    let field = arrow_schema::Field::new(
        "c",
        DataType::List(Arc::new(arrow_schema::Field::new(
            "item",
            DataType::Int32,
            true,
        ))),
        true,
    );
    let page = encode_first_page(field, arr.clone(), TestEncoding::StructuralU32).await;

    let PageEncoding::Structural(layout) = &page.description else {
        panic!("Expected structural encoding");
    };
    let Layout::ConstantLayout(layout) = layout.layout.as_ref().unwrap() else {
        panic!("Expected constant layout in slot 2");
    };
    assert!(layout.inline_value.is_some());
    assert_eq!(page.data.len(), 2);

    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralU32)
        .with_page_sizes(vec![4096])
        .with_range(1..3)
        .with_indices(vec![1, 3]);
    check_round_trip_encoding_of_data(vec![arr], &test_cases, HashMap::new()).await;
}

#[tokio::test]
async fn test_constant_layout_fixed_size_list_not_used_v2_2() {
    use crate::format::metadata::page_layout::Layout;
    use arrow_array::builder::{FixedSizeListBuilder, Int32Builder};

    let mut builder = FixedSizeListBuilder::new(Int32Builder::new(), 3);
    for _ in 0..64 {
        builder.values().append_value(1);
        builder.values().append_null();
        builder.values().append_value(3);
        builder.append(true);
    }
    let arr: ArrayRef = Arc::new(builder.finish());
    let field = arrow_schema::Field::new(
        "c",
        DataType::FixedSizeList(
            Arc::new(arrow_schema::Field::new("item", DataType::Int32, true)),
            3,
        ),
        true,
    );
    let page = encode_first_page(field, arr.clone(), TestEncoding::StructuralU32).await;

    if let PageEncoding::Structural(layout) = &page.description {
        assert!(
            !matches!(layout.layout.as_ref().unwrap(), Layout::ConstantLayout(_)),
            "FixedSizeList should not use constant layout yet"
        );
    }

    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralU32)
        .with_page_sizes(vec![4096]);
    check_round_trip_encoding_of_data(vec![arr], &test_cases, HashMap::new()).await;
}

#[tokio::test]
async fn test_constant_layout_not_written_before_v2_2() {
    use crate::format::metadata::page_layout::Layout;

    let arr: ArrayRef = Arc::new(arrow_array::Int32Array::from(vec![7; 1024]));
    let field = arrow_schema::Field::new("c", DataType::Int32, true);
    let page = encode_first_page(field, arr.clone(), TestEncoding::StructuralU16).await;

    let PageEncoding::Structural(layout) = &page.description else {
        return;
    };
    assert!(
        !matches!(layout.layout.as_ref().unwrap(), Layout::ConstantLayout(_)),
        "Should not emit constant layout before v2.2"
    );

    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralU16)
        .with_page_sizes(vec![4096]);
    check_round_trip_encoding_of_data(vec![arr], &test_cases, HashMap::new()).await;
}

#[tokio::test]
async fn test_all_null_constant_layout_still_works_v2_2() {
    use crate::format::metadata::page_layout::Layout;

    let arr: ArrayRef = Arc::new(arrow_array::Int32Array::from(vec![None, None, None]));
    let field = arrow_schema::Field::new("c", DataType::Int32, true);
    let page = encode_first_page(field, arr.clone(), TestEncoding::StructuralU32).await;

    let PageEncoding::Structural(layout) = &page.description else {
        panic!("Expected structural encoding");
    };
    let Layout::ConstantLayout(layout) = layout.layout.as_ref().unwrap() else {
        panic!("Expected layout in slot 2");
    };
    assert!(layout.inline_value.is_none());
    assert_eq!(page.data.len(), 0);

    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralU32)
        .with_page_sizes(vec![4096]);
    check_round_trip_encoding_of_data(vec![arr], &test_cases, HashMap::new()).await;
}

fn hand_built_dictionary_with_out_of_range_null_keys() -> ArrayRef {
    use arrow_array::{DictionaryArray, Int32Array, types::Int32Type};
    use arrow_buffer::NullBuffer;

    let keys = Int32Array::new(
        vec![0, 7, 7].into(),
        Some(NullBuffer::from(vec![true, false, false])),
    );
    let values = Arc::new(StringArray::from(vec!["a"]));
    Arc::new(DictionaryArray::<Int32Type>::try_new(keys, values).unwrap()) as ArrayRef
}

fn concatenated_dictionary_with_out_of_range_null_keys() -> ArrayRef {
    use arrow_array::{builder::StringDictionaryBuilder, new_null_array, types::Int32Type};

    let mut builder = StringDictionaryBuilder::<Int32Type>::new();
    builder.append_value("a");
    for _ in 0..7 {
        builder.append_null();
    }
    let valued = Arc::new(builder.finish()) as ArrayRef;
    let all_null = new_null_array(valued.data_type(), 8);
    arrow_select::concat::concat(&[valued.as_ref(), all_null.as_ref()]).unwrap()
}

#[rstest::rstest]
#[case::hand_built(hand_built_dictionary_with_out_of_range_null_keys(), 1)]
#[case::concatenated(concatenated_dictionary_with_out_of_range_null_keys(), 8)]
#[tokio::test]
async fn test_dictionary_out_of_range_null_keys_round_trip(
    #[case] dictionary: ArrayRef,
    #[case] split_at: usize,
) {
    let num_rows = dictionary.len();
    let dictionaries = vec![
        dictionary.slice(0, split_at),
        dictionary.slice(split_at, num_rows - split_at),
    ];
    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralU32)
        .with_page_sizes(vec![1])
        .with_range(split_at as u64..num_rows as u64)
        .with_indices(vec![split_at as u64]);

    check_round_trip_encoding_of_data(dictionaries, &test_cases, HashMap::new()).await;
}

#[test]
fn test_encode_decode_complex_all_null_vals_roundtrip() {
    use crate::compression::{DecompressionStrategy, DefaultDecompressionStrategy};

    let values: Arc<[u16]> = Arc::from((0..2048).map(|i| (i % 5) as u16).collect::<Vec<u16>>());

    let compression_strategy = crate::testing::test_compression_strategy(
        TestEncoding::StructuralU16,
        crate::compression_config::CompressionParams::default(),
    );
    let decompression_strategy = DefaultDecompressionStrategy::default();

    let (compressed_buf, encoding) = PrimitiveStructuralEncoder::encode_complex_all_null_vals(
        &values,
        compression_strategy.as_ref(),
    )
    .unwrap();

    let decompressor = decompression_strategy
        .create_block_decompressor(&encoding)
        .unwrap();
    let decompressed = decompressor
        .decompress(Some(compressed_buf), values.len() as u64)
        .unwrap();
    let decompressed_fixed_width = decompressed.as_fixed_width().unwrap();
    assert_eq!(decompressed_fixed_width.num_values, values.len() as u64);
    assert_eq!(decompressed_fixed_width.bits_per_value, 16);
    let rep_result = decompressed_fixed_width.data.borrow_to_typed_slice::<u16>();
    assert_eq!(rep_result.as_ref(), values.as_ref());
}

#[tokio::test]
async fn test_complex_all_null_compression_gated_by_version() {
    use crate::format::metadata::page_layout::Layout;
    use arrow_array::ListArray;

    let list_array = ListArray::from_iter_primitive::<arrow_array::types::Int32Type, _, _>(
        (0..1000).map(|i| if i % 2 == 0 { None } else { Some(vec![]) }),
    );
    let arr: ArrayRef = Arc::new(list_array);
    let field = arrow_schema::Field::new(
        "c",
        DataType::List(Arc::new(arrow_schema::Field::new(
            "item",
            DataType::Int32,
            true,
        ))),
        true,
    );

    let page_v21 = encode_first_page(field.clone(), arr.clone(), TestEncoding::StructuralU16).await;
    let PageEncoding::Structural(layout_v21) = &page_v21.description else {
        panic!("Expected structural encoding");
    };
    let Layout::ConstantLayout(layout_v21) = layout_v21.layout.as_ref().unwrap() else {
        panic!("Expected constant layout");
    };
    assert!(layout_v21.rep_compression.is_none());
    assert!(layout_v21.def_compression.is_none());
    assert_eq!(layout_v21.num_rep_values, 0);
    assert_eq!(layout_v21.num_def_values, 0);

    let page_v22 = encode_first_page(field, arr, TestEncoding::StructuralU32).await;
    let PageEncoding::Structural(layout_v22) = &page_v22.description else {
        panic!("Expected structural encoding");
    };
    let Layout::ConstantLayout(layout_v22) = layout_v22.layout.as_ref().unwrap() else {
        panic!("Expected constant layout");
    };
    assert!(layout_v22.def_compression.is_some());
    assert!(layout_v22.num_def_values > 0);
}

#[tokio::test]
async fn test_complex_all_null_round_trip() {
    use arrow_array::ListArray;

    let list_array = ListArray::from_iter_primitive::<arrow_array::types::Int32Type, _, _>(
        (0..1000).map(|i| if i % 2 == 0 { None } else { Some(vec![]) }),
    );

    let test_cases = TestCases::default().with_u32_structural_encodings();
    check_round_trip_encoding_of_data(vec![Arc::new(list_array)], &test_cases, HashMap::new())
        .await;
}

#[tokio::test]
async fn test_complex_all_null_constant_def_round_trip() {
    use arrow_array::ListArray;

    // Every row is a null list => constant def levels => a single RLE run,
    // exercising the lazy run-form decode end to end.
    let list_array = ListArray::from_iter_primitive::<arrow_array::types::Int32Type, _, _>(
        (0..5000).map(|_| None::<Vec<Option<i32>>>),
    );

    let test_cases = TestCases::default().with_u32_structural_encodings();
    check_round_trip_encoding_of_data(vec![Arc::new(list_array)], &test_cases, HashMap::new())
        .await;
}

/// Builds low-cardinality rows over keys that stress the dictionary maps:
/// empty, a prefix chain, long shared prefixes and multi-byte UTF-8, with a
/// null every 17th row.
fn tricky_dictionary_rows(num_rows: usize) -> Vec<Option<String>> {
    let shared = "p".repeat(300);
    let mut keys: Vec<String> = vec![String::new(), "a".into(), "aa".into(), "aaa".into()];
    keys.extend(["héllo", "日本語", "🦀"].map(String::from));
    keys.extend((0..8).map(|i| format!("{shared}{i}")));
    (0..num_rows)
        .map(|i| (i % 17 != 0).then(|| keys[(i * 7 + i / 5) % keys.len()].clone()))
        .collect()
}

fn dictionary_miniblock_metadata() -> HashMap<String, String> {
    use crate::constants::{DICT_SIZE_RATIO_META_KEY, STRUCTURAL_ENCODING_META_KEY};
    let mut metadata = HashMap::new();
    metadata.insert(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
    );
    metadata.insert(DICT_SIZE_RATIO_META_KEY.to_string(), "0.99".to_string());
    metadata
}

/// Strings (32- and 64-bit offsets) and binary values with nulls round-trip
/// through the dictionary encoder, and the pages really are dictionary pages.
#[tokio::test]
async fn test_dictionary_round_trip_variable_width_with_nulls_and_tricky_keys() {
    use arrow_array::{BinaryArray, LargeStringArray};

    let rows = tricky_dictionary_rows(10_000);
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(rows.clone())),
        Arc::new(LargeStringArray::from(rows.clone())),
        Arc::new(BinaryArray::from_iter(
            rows.iter().map(|r| r.as_ref().map(|s| s.as_bytes())),
        )),
    ];
    for array in arrays {
        let test_cases = TestCases::default()
            .with_encodings([TestEncoding::StructuralU16, TestEncoding::StructuralU32])
            .with_batch_size(1000)
            .with_range(0..1000)
            .with_indices(vec![0, 1, 16, 17, 34, 5_000, 9_999])
            .with_expected_encoding("dictionary");
        check_round_trip_encoding_of_data(
            vec![array],
            &test_cases,
            dictionary_miniblock_metadata(),
        )
        .await;
    }
}

/// 32-bit values with nulls, including the extremes, round-trip through the
/// fixed-width dictionary encoder.
#[tokio::test]
async fn test_dictionary_round_trip_u32_with_nulls() {
    use arrow_array::UInt32Array;

    let keys = [0u32, 1, u32::MAX, 1 << 31, 0xdead_beef];
    let values: Vec<Option<u32>> = (0..10_000)
        .map(|i| (i % 13 != 0).then(|| keys[(i * 3 + i / 7) % keys.len()]))
        .collect();
    let test_cases = TestCases::default()
        .with_u32_structural_encodings()
        .with_batch_size(1000)
        .with_range(0..1000)
        .with_indices(vec![0, 1, 13, 26, 5_000, 9_999])
        .with_expected_encoding("dictionary");
    check_round_trip_encoding_of_data(
        vec![Arc::new(UInt32Array::from(values)) as ArrayRef],
        &test_cases,
        HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
        )]),
    )
    .await;
}

/// 64-bit values with nulls, including the extremes, round-trip through the
/// fixed-width dictionary encoder.
#[tokio::test]
async fn test_dictionary_round_trip_u64_with_nulls() {
    use arrow_array::UInt64Array;

    let keys = [0u64, 1, u64::MAX, 1 << 63, 0xdead_beef];
    let values: Vec<Option<u64>> = (0..10_000)
        .map(|i| (i % 13 != 0).then(|| keys[(i * 3 + i / 7) % keys.len()]))
        .collect();
    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralU32)
        .with_batch_size(1000)
        .with_range(0..1000)
        .with_indices(vec![0, 1, 13, 26, 5_000, 9_999])
        .with_expected_encoding("dictionary");
    check_round_trip_encoding_of_data(
        vec![Arc::new(UInt64Array::from(values)) as ArrayRef],
        &test_cases,
        dictionary_miniblock_metadata(),
    )
    .await;
}

/// Enough distinct values that a page may exceed the dictionary budget part way
/// through building its map; whichever encoding wins, values round-trip.
#[tokio::test]
async fn test_dictionary_round_trip_high_cardinality_strings() {
    let values: Vec<Option<String>> = (0..20_000)
        .map(|i| (i % 29 != 0).then(|| format!("value-{:06}", (i * 7919) % 6_000)))
        .collect();
    let test_cases = TestCases::default()
        .with_encodings([TestEncoding::StructuralU16, TestEncoding::StructuralU32])
        .with_batch_size(1000)
        .with_range(0..2000)
        .with_indices(vec![0, 29, 10_000, 19_999]);
    check_round_trip_encoding_of_data(
        vec![Arc::new(StringArray::from(values)) as ArrayRef],
        &test_cases,
        dictionary_miniblock_metadata(),
    )
    .await;
}

/// Three single-value dictionary chunks merged into one page leave the merged
/// dictionary values as a run of identical entries, so the writer RLE-compresses
/// the dictionary values block.  The mini-block reader must accept the encodings
/// the writer emits (regression: it rejected `Compression::Rle`, so no scan
/// could read a file the writer had just produced).
#[tokio::test]
async fn test_dictionary_round_trip_rle_encoded_dictionary_values() {
    use arrow_array::{UInt32Array, UInt64Array, types::UInt32Type};

    let single_value = |rows: usize| -> ArrayRef {
        let values = Arc::new(UInt64Array::from(vec![5_881_210_131_331_364_753u64]));
        let keys = UInt32Array::from(vec![0u32; rows]);
        Arc::new(DictionaryArray::<UInt32Type>::try_new(keys, values).unwrap())
    };
    let chunks: Vec<ArrayRef> = (0..3).map(|_| single_value(2)).collect();

    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralU32)
        .with_page_sizes(vec![4096]);

    check_round_trip_encoding_of_data(chunks, &test_cases, HashMap::new()).await;
}

/// Values above the 32 KiB per-value threshold take the per-value zstd path.
/// Mixed with nulls, empty and small values, at several levels (and the
/// default when no level is set), every page is zstd and every value survives.
#[tokio::test]
async fn test_per_value_zstd_round_trip_large_values_with_nulls() {
    use crate::constants::{COMPRESSION_LEVEL_META_KEY, COMPRESSION_META_KEY};

    let values: Vec<Option<String>> = (0..120)
        .map(|i| match i % 6 {
            0 => None,
            1 => Some(String::new()),
            2 => Some(format!("small-{i}")),
            _ => Some(format!("{i:05}-").repeat(8_000 + i * 97)),
        })
        .collect();
    for level in [None, Some("1"), Some("3"), Some("19")] {
        let mut metadata = HashMap::new();
        metadata.insert(COMPRESSION_META_KEY.to_string(), "zstd".to_string());
        if let Some(level) = level {
            metadata.insert(COMPRESSION_LEVEL_META_KEY.to_string(), level.to_string());
        }
        let test_cases = TestCases::default()
            .with_encodings([TestEncoding::StructuralU16, TestEncoding::StructuralU32])
            .with_page_sizes(vec![64 * 1024 * 1024])
            .with_batch_size(10)
            .with_range(0..30)
            .with_indices(vec![0, 1, 2, 3, 59, 119])
            .with_expected_encoding("zstd");
        check_round_trip_encoding_of_data(
            vec![Arc::new(StringArray::from(values.clone())) as ArrayRef],
            &test_cases,
            metadata,
        )
        .await;
    }
}

/// A batch that selects only empty lists decodes no vectors from a compressed page.
#[rstest::rstest]
#[tokio::test]
async fn test_compressed_vector_list_reads_only_empty_lists(
    #[values("zstd", "lz4")] compression: &str,
    #[values(None, Some("fullzip"))] structure: Option<&str>,
) {
    const DIM: i32 = 128;
    // Rows 1 to 3 are empty lists and rows 0 and 4 hold two vectors each.
    let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0, 2, 2, 2, 2, 4]));
    let vectors = Arc::new(FixedSizeListArray::new(
        Arc::new(ArrowField::new("item", DataType::Int32, true)),
        DIM,
        Arc::new(arrow_array::Int32Array::from_iter_values(
            (0..4 * DIM).map(|i| i % 50),
        )),
        None,
    ));
    let item =
        ArrowField::new("item", vectors.data_type().clone(), true).with_metadata(HashMap::from([
            (COMPRESSION_META_KEY.to_string(), compression.to_string()),
        ]));
    let array = Arc::new(ListArray::new(Arc::new(item), offsets, vectors, None)) as ArrayRef;

    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralSparse)
        .with_batch_size(1)
        .with_range(1..4)
        .with_indices(vec![2])
        .with_indices(vec![0, 4])
        .with_expected_encoding(compression);
    let metadata = structure
        .map(|structure| {
            (
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                structure.to_string(),
            )
        })
        .into_iter()
        .collect();
    check_round_trip_encoding_of_data(vec![array], &test_cases, metadata).await;
}

/// A full-zip page above the fan-out threshold exercises the async chunk path
/// through the real page encoder and preserves the page-level frame layout.
#[tokio::test]
async fn test_per_value_zstd_parallel_page_round_trip() {
    use crate::constants::{
        COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
    };

    let values: Vec<String> = (0..40)
        .map(|i| format!("{i:04}-{}", "0123456789abcdef".repeat(18_000)))
        .collect();
    let metadata = HashMap::from([
        (COMPRESSION_META_KEY.to_string(), "zstd".to_string()),
        (
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_FULLZIP.to_string(),
        ),
    ]);
    let test_cases = TestCases::default()
        .with_encodings([TestEncoding::StructuralU16, TestEncoding::StructuralU32])
        .with_page_sizes(vec![64 * 1024 * 1024])
        .with_batch_size(10)
        .with_range(0..40)
        .with_indices(vec![0, 1, 2, 30, 39])
        .with_expected_encoding("zstd");
    check_round_trip_encoding_of_data(
        vec![Arc::new(StringArray::from(values)) as ArrayRef],
        &test_cases,
        metadata,
    )
    .await;
}

/// Readers return null children for a null struct, so the writer has to accept them.
#[rstest::rstest]
#[case::nullable_fixed(
    Arc::new(UInt64Array::from(vec![Some(1), None, Some(3), None])),
    true,
    TestEncoding::StructuralU16
)]
#[case::required_fixed(
    Arc::new(UInt64Array::from(vec![Some(1), None, Some(3), None])),
    false,
    TestEncoding::StructuralU16
)]
#[case::required_string(
    Arc::new(StringArray::from(vec![Some("a"), None, Some("ccc"), None])),
    false,
    TestEncoding::StructuralU32
)]
#[case::required_vector(
    Arc::new(FixedSizeListArray::new(
        Arc::new(ArrowField::new("item", DataType::UInt16, true)),
        2,
        Arc::new(UInt16Array::from(vec![
            Some(1), Some(2), None, None, Some(5), Some(6), None, None,
        ])),
        Some(NullBuffer::from(vec![true, false, true, false])),
    )),
    false,
    TestEncoding::StructuralU32
)]
#[case::nested_struct(
    Arc::new(StructArray::new(
        vec![ArrowField::new("leaf", DataType::UInt64, false)].into(),
        vec![Arc::new(UInt64Array::from(vec![Some(1), None, Some(3), None]))],
        Some(NullBuffer::from(vec![true, false, true, false])),
    )),
    false,
    TestEncoding::StructuralSparse
)]
#[tokio::test]
async fn test_packed_struct_accepts_masked_child_nulls(
    #[case] child: ArrayRef,
    #[case] nullable: bool,
    #[case] min_encoding: TestEncoding,
) {
    let fields = vec![
        ArrowField::new("child", child.data_type().clone(), nullable),
        ArrowField::new("id", DataType::UInt32, false),
    ];
    let ids = Arc::new(UInt32Array::from(vec![Some(1), None, Some(3), None]));
    let array = Arc::new(StructArray::new(
        fields.into(),
        vec![child, ids],
        Some(NullBuffer::from(vec![true, false, true, false])),
    )) as ArrayRef;

    let encodings = [
        TestEncoding::StructuralU16,
        TestEncoding::StructuralU32,
        TestEncoding::StructuralSparse,
    ];
    let first = encodings
        .iter()
        .position(|encoding| *encoding == min_encoding)
        .unwrap();
    let test_cases = TestCases::default()
        .with_encodings(encodings[first..].iter().copied())
        .with_range(0..3)
        .with_range(1..2)
        .with_indices(vec![0, 1, 3]);
    let metadata = HashMap::from([(PACKED_STRUCT_META_KEY.to_string(), "true".to_string())]);
    check_round_trip_encoding_of_data(vec![array], &test_cases, metadata).await;
}

/// A null in a valid struct has to survive so that the value encoders can reject it.
#[test]
fn test_drop_masked_child_nulls_keeps_visible_nulls() {
    let validity = NullBuffer::from(vec![true, false, true]);
    let masked = Arc::new(UInt64Array::from(vec![Some(1), None, Some(3)])) as ArrayRef;
    let visible = Arc::new(UInt64Array::from(vec![Some(1), None, None])) as ArrayRef;
    let array = Arc::new(StructArray::new(
        vec![
            ArrowField::new("masked", DataType::UInt64, true),
            ArrowField::new("visible", DataType::UInt64, true),
        ]
        .into(),
        vec![masked, visible.clone()],
        Some(validity.clone()),
    )) as ArrayRef;

    let result = PrimitiveStructuralEncoder::drop_masked_child_nulls(&array, &validity).unwrap();
    let result = result.as_struct();
    assert_eq!(result.nulls(), Some(&validity));
    assert_eq!(result.column(0).null_count(), 0);
    assert_eq!(result.column(1), &visible);
}

#[rstest::rstest]
#[tokio::test]
async fn test_axis_delta_per_value_compression(
    #[values("off", "on:1", "auto:1", "auto", "default")] mode: &str,
    #[values("zstd", "lz4", "none")] compression: &str,
    #[values(false, true)] nullable: bool,
    #[values("fullzip", "sparse")] structure: &str,
) {
    const ROWS: usize = 16;
    const DIM: usize = 3 * 17 * 23;
    let child: ArrayRef = Arc::new(arrow_array::Int32Array::from(
        (0..ROWS * DIM)
            .map(|i| (i as i32 * 107) - 1_000_000)
            .collect::<Vec<_>>(),
    ));
    let array: ArrayRef = Arc::new(FixedSizeListArray::new(
        Arc::new(arrow_schema::Field::new(
            "item",
            child.data_type().clone(),
            true,
        )),
        DIM as i32,
        child,
        nullable.then(|| NullBuffer::from((0..ROWS).map(|i| i % 3 != 0).collect::<Vec<_>>())),
    ));
    let mut metadata = HashMap::from([
        (
            "lance-encoding:structural-encoding".to_string(),
            structure.to_string(),
        ),
        (AXIS_DELTA_META_KEY.to_string(), mode.to_string()),
        (COMPRESSION_META_KEY.to_string(), compression.to_string()),
    ]);
    if mode == "default" {
        metadata.remove(AXIS_DELTA_META_KEY);
    }
    metadata.insert(
        "ARROW:extension:name".into(),
        "arrow.fixed_shape_tensor".into(),
    );
    metadata.insert(
        "ARROW:extension:metadata".into(),
        r#"{"shape":[23,17,3]}"#.into(),
    );
    let field = arrow_schema::Field::new("pixels", array.data_type().clone(), true)
        .with_metadata(metadata.clone());
    let page = encode_first_page(field, array.clone(), TestEncoding::StructuralSparse).await;
    let PageEncoding::Planar(layout) = page.description else {
        panic!("expected Planar")
    };
    let Some(crate::format::pb23::value_plane::Codec::Zipped(values)) =
        layout.values.and_then(|v| v.codec)
    else {
        panic!("expected Zipped")
    };
    let mut codec = values.compression.as_ref().unwrap();
    if let Some(Compression::General(general)) = &codec.compression {
        codec = general.values.as_ref().unwrap();
    }
    assert_eq!(
        matches!(codec.compression, Some(Compression::AxisDelta(_))),
        mode != "off"
            && !((mode.starts_with("auto") || mode == "default") && compression == "none")
    );
    let tests = TestCases::default()
        .with_encoding(TestEncoding::StructuralSparse)
        .with_page_sizes(vec![8 * 1024])
        .with_ingest_batch_counts([4])
        .with_slicing_modes([true])
        .with_batch_size(3)
        .with_range(3..15)
        .with_indices(vec![0, 1, 3, 8, 14, 15]);
    check_round_trip_encoding_of_data(vec![array], &tests, metadata).await;
}

#[rstest::rstest]
#[case::scalar("scalar")]
#[case::strings("strings")]
#[case::float_vector("float")]
#[case::noise("noise")]
#[case::repeated_vector("repeated")]
#[case::inner_nulls("inner_nulls")]
#[case::small_tensor("small")]
#[case::invalid_extension("invalid_extension")]
#[tokio::test]
async fn test_default_axis_delta_preserves_other_encodings(
    #[case] kind: &str,
    #[values("lz4", "zstd", "none", "unset")] compression: &str,
    #[values(
        TestEncoding::StructuralSparse,
        TestEncoding::StructuralU32,
        TestEncoding::StructuralU16
    )]
    version: TestEncoding,
) {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let mut rng = StdRng::seed_from_u64(601);
    const ROWS: usize = 128;
    let dimension = if kind == "small" { 2 } else { 1024 };
    let array: ArrayRef = match kind {
        "scalar" => Arc::new(arrow_array::Int32Array::from(
            (0..ROWS as i32).collect::<Vec<_>>(),
        )),
        "strings" => Arc::new(StringArray::from(
            (0..ROWS)
                .map(|i| format!("value {i} {}", "abc".repeat(i % 7)))
                .collect::<Vec<_>>(),
        )),
        _ => {
            let values: ArrayRef = if kind == "float" {
                Arc::new(Float32Array::from(
                    (0..ROWS * dimension)
                        .map(|_| rng.random::<f32>())
                        .collect::<Vec<_>>(),
                ))
            } else {
                Arc::new(arrow_array::UInt32Array::from(
                    (0..ROWS * dimension)
                        .map(|i| {
                            if kind == "inner_nulls" && i % 7 == 0 {
                                None
                            } else {
                                Some(if kind == "repeated" {
                                    (i % dimension) as u32
                                } else {
                                    rng.random()
                                })
                            }
                        })
                        .collect::<Vec<_>>(),
                ))
            };
            Arc::new(FixedSizeListArray::new(
                Arc::new(arrow_schema::Field::new(
                    "item",
                    values.data_type().clone(),
                    true,
                )),
                dimension as i32,
                values,
                None,
            ))
        }
    };
    let mut metadata = HashMap::new();
    if compression != "unset" {
        metadata.insert(COMPRESSION_META_KEY.into(), compression.into());
    }
    if kind == "invalid_extension" {
        metadata.insert(
            "ARROW:extension:name".into(),
            "arrow.fixed_shape_tensor".into(),
        );
        metadata.insert("ARROW:extension:metadata".into(), "invalid-json".into());
    }
    let field = arrow_schema::Field::new("value", array.data_type().clone(), false)
        .with_metadata(metadata.clone());
    let automatic = encode_first_page(field, array.clone(), version).await;
    if matches!(
        kind,
        "float" | "noise" | "inner_nulls" | "small" | "invalid_extension"
    ) {
        // Auto must preserve raw storage when compression has no sampled benefit
        // or the tensor is unsupported. Stable writers already use raw storage.
        metadata.remove(COMPRESSION_META_KEY);
    }
    metadata.insert(AXIS_DELTA_META_KEY.into(), "off".into());
    let field =
        arrow_schema::Field::new("value", array.data_type().clone(), false).with_metadata(metadata);
    let disabled = encode_first_page(field, array, version).await;
    assert_eq!(
        format!("{:?}", automatic.description),
        format!("{:?}", disabled.description)
    );
    assert_eq!(automatic.data.len(), disabled.data.len());
    for (automatic, disabled) in automatic.data.iter().zip(&disabled.data) {
        assert_eq!(automatic.as_ref(), disabled.as_ref());
    }
}

fn int8_dictionary_with_all_values() -> ArrayRef {
    let values: Vec<u16> = (0..127u16).collect();
    let keys: Vec<i8> = (0..127)
        .map(|i| ((i as u64).wrapping_mul(2_654_435_761) % 127) as i8)
        .collect();
    Arc::new(
        DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(keys),
            Arc::new(UInt16Array::from(values)),
        )
        .unwrap(),
    )
}

#[rstest::rstest]
// Both chunks land in one page, which the writer merges.
#[case::one_page(4096, vec![TestEncoding::StructuralU32])]
// Each chunk is its own page, so the reader merges the two decoded dictionaries
// for a batch that spans both pages.
#[case::page_per_chunk(
    64,
    vec![TestEncoding::Array, TestEncoding::StructuralU16, TestEncoding::StructuralU32]
)]
#[tokio::test]
async fn test_dictionary_merge_keeps_declared_key_type_round_trip(
    #[case] page_size: u64,
    #[case] encodings: Vec<TestEncoding>,
) {
    // Two Dictionary(Int8, UInt16) chunks, each holding all 127 values an Int8
    // key can address.  Arrow's lossy concat merge over-counts the union (hash
    // collisions in its interner) and overflows Int8, although the exact union
    // fits.  The column must round-trip with its declared key type.
    let a = int8_dictionary_with_all_values();
    let b = int8_dictionary_with_all_values();
    // Build the expected array directly: `concat` hits the same Arrow
    // interner overflow, so the test harness cannot derive it.
    let values: Vec<u16> = (0..127u16).collect();
    let permutation: Vec<i8> = (0..127)
        .map(|i| ((i as u64).wrapping_mul(2_654_435_761) % 127) as i8)
        .collect();
    let mut keys = permutation.clone();
    keys.extend_from_slice(&permutation);
    let expected: ArrayRef = Arc::new(
        DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(keys),
            Arc::new(UInt16Array::from(values)),
        )
        .unwrap(),
    );
    let test_cases = TestCases::default()
        .with_encodings(encodings)
        .with_page_sizes(vec![page_size])
        .with_batch_size(1000);
    check_round_trip_encoding_of_data_with_expected(
        vec![a, b],
        Some(expected),
        &test_cases,
        HashMap::new(),
    )
    .await;
}

fn disjoint_int8_dictionary(offset: u16) -> ArrayRef {
    let values: Vec<u16> = (0..100u16).map(|value| value + offset).collect();
    let keys: Vec<i8> = (0..100).map(|i| i as i8).collect();
    Arc::new(
        DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(keys),
            Arc::new(UInt16Array::from(values)),
        )
        .unwrap(),
    )
}

#[tokio::test]
async fn test_dictionary_merge_overflow_is_rejected_at_write() {
    // Two chunks with disjoint dictionaries whose exact union (200 values)
    // cannot be addressed by Int8 indices.  The writer must reject the
    // mismatch instead of persisting indices wider than the declared key.
    use crate::encoder::{
        ColumnIndexSequence, EncodingOptions, MIN_PAGE_BUFFER_ALIGNMENT, OutOfLineBuffers,
    };
    use crate::repdef::RepDefBuilder;
    use crate::testing::{create_test_field_encoder, test_encoding_strategy};

    let a = disjoint_int8_dictionary(0);
    let b = disjoint_int8_dictionary(1000);
    let field = ArrowField::new("d", a.data_type().clone(), false);
    let lance_field = lance_core::datatypes::Field::try_from(&field).unwrap();
    let encoding_strategy = test_encoding_strategy(TestEncoding::StructuralU32);
    let mut column_index_seq = ColumnIndexSequence::default();
    let encoding_options = EncodingOptions {
        cache_bytes_per_column: 1024 * 1024,
        max_page_bytes: 32 * 1024 * 1024,
        keep_original_array: true,
        buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
    };
    let mut encoder = create_test_field_encoder(
        encoding_strategy.as_ref(),
        &lance_field,
        &mut column_index_seq,
        &encoding_options,
    )
    .unwrap();

    let mut external_buffers = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
    let mut error = None;
    for (index, array) in [a, b].into_iter().enumerate() {
        let row_number = (index * 100) as u64;
        match encoder.maybe_encode(
            array,
            &mut external_buffers,
            RepDefBuilder::default(),
            row_number,
            100,
        ) {
            Ok(tasks) => {
                for task in tasks {
                    if let Err(err) = task.await {
                        error = Some(err);
                        break;
                    }
                }
            }
            Err(err) => error = Some(err),
        }
        if error.is_some() {
            break;
        }
    }
    if error.is_none() {
        for task in encoder.flush(&mut external_buffers).unwrap() {
            if let Err(err) = task.await {
                error = Some(err);
                break;
            }
        }
    }

    let error = error.expect("oversized dictionary merge must be rejected");
    assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
    assert!(
        error.to_string().contains("widen the dictionary key type"),
        "unexpected error: {error}"
    );
}

#[rstest::rstest]
#[case::fineweb_zstd_nulls("fineweb", "zstd", true)]
#[case::fineweb_lz4("fineweb", "lz4", false)]
#[case::miniblock_general_zstd("miniblock_general", "zstd", false)]
#[case::miniblock_general_lz4("miniblock_general", "lz4", false)]
#[test_log::test(tokio::test)]
async fn test_planar_parallel_single_column_round_trip(
    #[case] shape: &str,
    #[case] compression: &str,
    #[case] with_nulls: bool,
) {
    let mut metadata = HashMap::from([(COMPRESSION_META_KEY.to_string(), compression.to_string())]);
    let array: ArrayRef = match shape {
        "fineweb" => {
            // 1152 * 2048 * 4 = 9 MiB (> PARALLEL_MIN_BYTES)
            let rows = 1152usize;
            let dim = 2048usize;
            let values = (0..rows * dim)
                .map(|i| ((i % 251) * 7 + (i / dim) * 13) as u32)
                .collect::<Vec<_>>();
            let nulls =
                with_nulls.then(|| NullBuffer::from_iter((0..rows).map(|row| row % 7 != 0)));
            Arc::new(FixedSizeListArray::new(
                Arc::new(ArrowField::new("item", DataType::UInt32, true)),
                dim as i32,
                Arc::new(UInt32Array::from(values)),
                nulls,
            ))
        }
        "miniblock_general" => {
            metadata.insert(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
            );
            // 2,359,296 distinct f32 = 9 MiB (> PARALLEL_MIN_BYTES), skipping dictionary.
            let values: Vec<f32> = (0..2304 * 1024)
                .map(|i| {
                    let v = i as u32;
                    f32::from_bits(0x3f80_0000 | (v & 0x3f_ffff))
                })
                .collect();
            Arc::new(Float32Array::from(values))
        }
        _ => unreachable!(),
    };

    let shape_owned = shape.to_string();
    let test_cases = TestCases::default()
        .with_encoding(TestEncoding::StructuralSparse)
        .with_page_sizes(vec![16 << 20])
        .with_ingest_batch_counts([1])
        .with_range(0..64)
        .with_indices(vec![0, 1, 7, 17, 100, (array.len() - 1) as u64])
        .with_batch_size(256)
        .with_verify_column_pages(Arc::new(move |columns| {
            assert_eq!(columns.len(), 1);
            assert_eq!(columns[0].page_infos.len(), 1);
            let PageEncoding::Planar(layout) = &columns[0].page_infos[0].encoding else {
                panic!("expected planar 2.3 page");
            };
            let codec = layout.values.as_ref().unwrap().codec.as_ref().unwrap();
            match shape_owned.as_str() {
                "fineweb" => {
                    let pb23::value_plane::Codec::Zipped(zipped) = codec else {
                        panic!("expected zipped planar page for fineweb, got {codec:?}");
                    };
                    assert!(matches!(
                        zipped
                            .compression
                            .as_ref()
                            .and_then(|c| c.compression.as_ref()),
                        Some(Compression::General(_))
                    ));
                }
                "miniblock_general" => {
                    let pb23::value_plane::Codec::Chunked(chunked) = codec else {
                        panic!("expected chunked planar page for miniblock_general");
                    };
                    assert!(matches!(
                        chunked
                            .compression
                            .as_ref()
                            .and_then(|c| c.compression.as_ref()),
                        Some(Compression::General(_))
                    ));
                }
                _ => {}
            }
        }));

    check_round_trip_encoding_of_data(vec![array], &test_cases, metadata).await;
}

#[rstest::rstest]
#[case::cohere_zstd("zstd", true)]
#[case::cohere_lz4("lz4", true)]
#[case::cohere_default_split("", true)]
#[case::cohere_default_probe_pass_page_fallback("", false)]
#[case::cohere_incompressible_fallback("zstd", false)]
#[test_log::test(tokio::test)]
async fn test_planar_fsl_bss_general_async_matches_sync(
    #[case] compression: &str,
    #[case] compressible: bool,
) {
    #[derive(Debug)]
    struct FslLeafTestStrategy {
        inner: Arc<dyn CompressionStrategy>,
        compression: String,
        bss: Option<BssMode>,
    }

    impl CompressionStrategy for FslLeafTestStrategy {
        fn create_miniblock_compressor(
            &self,
            field: &Field,
            data: &DataBlock,
        ) -> Result<Box<dyn MiniBlockCompressor>> {
            self.inner.create_miniblock_compressor(field, data)
        }

        fn create_per_value(
            &self,
            field: &Field,
            data: &DataBlock,
        ) -> Result<Box<dyn PerValueCompressor>> {
            self.inner.create_per_value(field, data)
        }

        fn create_block_compressor(
            &self,
            field: &Field,
            data: &DataBlock,
        ) -> Result<Box<dyn BlockCompressor>> {
            self.inner.create_block_compressor(field, data)
        }

        fn fixed_size_list_miniblock_params(
            &self,
            field: &Field,
        ) -> Option<CompressionFieldParams> {
            matches!(field.data_type(), DataType::FixedSizeList(_, _)).then(|| {
                CompressionFieldParams {
                    // An empty name stands for the default codec selection.
                    compression: (!self.compression.is_empty()).then(|| self.compression.clone()),
                    bss: self.bss,
                    ..Default::default()
                }
            })
        }
    }

    // 2304 * 1024 * 4 = 9 MiB (> PARALLEL_MIN_BYTES)
    let rows = 2304usize;
    let dim = 1024usize;
    let values: Vec<f32> = if compression.is_empty() && compressible {
        // Cohere-like embeddings: f16 values widened to f32. The byte entropy
        // admits ALP, but only the default split compresses them.
        let mut state = 0x5eed_1234_u64;
        (0..rows * dim)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = (state >> 40) as f32 / (1 << 24) as f32 - 0.5;
                <arrow_array::types::Float16Type as arrow_array::ArrowPrimitiveType>::Native::from_f32(
                    unit * 0.2,
                )
                .to_f32()
            })
            .collect()
    } else if compression.is_empty() {
        // Probe-passing windows (zeroed chunks at the four probe points) in an
        // otherwise incompressible random page: enters the deferred async BSS
        // path, then falls back to Flat when full-page compression fails the
        // 85% threshold.
        let rows_per_chunk = 8usize;
        let num_chunks = rows / rows_per_chunk;
        let mut probe_chunks = [0usize; 4];
        for (i, slot) in probe_chunks.iter_mut().enumerate() {
            *slot = i * (num_chunks - 1) / 3;
        }
        let mut state = 0xdead_beef_cafe_1234_u64;
        (0..rows * dim)
            .map(|idx| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let chunk = (idx / dim) / rows_per_chunk;
                if probe_chunks.contains(&chunk) {
                    0.0
                } else {
                    f32::from_bits(state as u32)
                }
            })
            .collect()
    } else if compressible {
        (0..rows * dim)
            .map(|i| {
                let row = (i / dim) as u32;
                let col = (i % dim) as u32;
                f32::from_bits(0x3f80_0000 | (((row.wrapping_mul(31) ^ col) & 0x3fff) << 8))
            })
            .collect()
    } else {
        let mut state = 0xdead_beef_cafe_1234_u64;
        (0..rows * dim)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                f32::from_bits(state as u32)
            })
            .collect()
    };
    let array: ArrayRef = Arc::new(FixedSizeListArray::new(
        Arc::new(ArrowField::new("item", DataType::Float32, true)),
        dim as i32,
        Arc::new(Float32Array::from(values)),
        None,
    ));
    let metadata = if compression.is_empty() {
        HashMap::new()
    } else {
        HashMap::from([(COMPRESSION_META_KEY.to_string(), compression.to_string())])
    };
    let arrow_field =
        ArrowField::new("emb", array.data_type().clone(), false).with_metadata(metadata.clone());
    let field = Field::try_from(&arrow_field).unwrap();
    let strategy: Arc<dyn CompressionStrategy> = Arc::new(FslLeafTestStrategy {
        inner: test_compression_strategy(TestEncoding::StructuralSparse, Default::default()),
        compression: compression.to_string(),
        bss: (!compression.is_empty() && !compressible).then_some(BssMode::On),
    });
    let data_block_probe =
        DataBlock::from_arrays_with_deferred_bit_width(std::slice::from_ref(&array), rows as u64);
    let repdef_probe = SerializedRepDefs::empty(vec![DefinitionInterpretation::AllValidItem]);
    let expect_deferred = !compression.is_empty() || cfg!(feature = "lz4");
    assert_eq!(
        (FixedSizeListPage {
            column_idx: 0,
            field: &field,
            strategy: strategy.as_ref(),
            repdef: &repdef_probe,
            row_number: 0,
            num_rows: rows as u64,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
            layouts: FixedSizeListLayouts::Auto {
                flat_is_chunked: false,
            },
            is_sparse: false,
        })
        .deferred_bss_config(&data_block_probe, false, None)
        .unwrap()
        .is_some(),
        expect_deferred,
        "deferred_bss_config mismatch for compression={compression:?}, compressible={compressible}"
    );
    let options = EncodingOptions {
        cache_bytes_per_column: 16 << 20,
        max_page_bytes: 16 << 20,
        keep_original_array: true,
        buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
    };
    let mut encoder = PrimitiveStructuralEncoder::try_new(
        &options,
        Arc::from([PrimitivePageEncoding::planar(strategy.clone())]),
        0,
        field.clone(),
        Arc::new(metadata),
    )
    .unwrap();
    let mut external_buffers = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
    let repdef = RepDefBuilder::default();
    let mut tasks = encoder
        .maybe_encode(array.clone(), &mut external_buffers, repdef, 0, rows as u64)
        .unwrap();
    tasks.extend(encoder.flush(&mut external_buffers).unwrap());
    assert_eq!(tasks.len(), 1);
    let async_page = tasks.pop().unwrap().await.unwrap();

    let PageEncoding::Planar(layout) = &async_page.description else {
        panic!("expected planar 2.3 page");
    };
    let codec = layout.values.as_ref().unwrap().codec.as_ref().unwrap();
    if !compressible || !expect_deferred {
        assert!(
            matches!(codec, pb23::value_plane::Codec::Zipped(_)),
            "incompressible or lz4-disabled FSL should fall back to Zipped, got {codec:?}"
        );
        let default_dec = DefaultDecompressionStrategy::default();
        let planar_dec = PlanarDecompressionStrategy::with_field(&default_dec, &field);
        let Some(metadata::page_layout::Layout::FullZipLayout(fz_layout)) =
            layout.dense_execution_layout().unwrap().layout
        else {
            panic!("expected FullZip execution layout for Zipped fallback");
        };
        let mut joined = Vec::new();
        let mut offsets_and_sizes = Vec::new();
        for buf in &async_page.data {
            let start = joined.len() as u64;
            joined.extend_from_slice(buf.as_ref());
            offsets_and_sizes.push((start, buf.len() as u64));
        }
        let io: Arc<dyn EncodingsIo> = Arc::new(OffsetIoRecorder {
            data: Bytes::from(joined),
            requests: Mutex::new(Vec::new()),
        });
        let scheduler =
            crate::encodings::logical::primitive::fullzip_decode::FullZipScheduler::try_new(
                &offsets_and_sizes,
                0,
                rows as u64,
                &fz_layout,
                &planar_dec,
            )
            .unwrap();
        let tasks = scheduler.schedule_ranges(&[0..rows as u64], &io).unwrap();
        let mut decoded_arrays = Vec::new();
        for task in tasks {
            let mut decoder = task.decoder_fut.await.unwrap();
            let block = decoder.drain(task.num_rows).unwrap().decode().unwrap().data;
            decoded_arrays.push(arrow_array::make_array(
                block.into_arrow(array.data_type().clone(), true).unwrap(),
            ));
        }
        let refs: Vec<&dyn Array> = decoded_arrays.iter().map(|a| a.as_ref()).collect();
        let combined = arrow_select::concat::concat(&refs).unwrap();
        assert_eq!(combined.to_data(), array.to_data());
        return;
    }

    // Verify chunked FSL -> General -> ByteStreamSplit layout and bit-for-bit equality with sync.
    let pb23::value_plane::Codec::Chunked(chunked) = codec else {
        panic!("expected chunked planar page for cohere, got {codec:?}");
    };
    let Some(Compression::FixedSizeList(fsl)) = chunked
        .compression
        .as_ref()
        .and_then(|c| c.compression.as_ref())
    else {
        panic!("expected FSL compression");
    };
    let Some(Compression::General(general)) =
        fsl.values.as_deref().and_then(|v| v.compression.as_ref())
    else {
        panic!("expected General leaf compression, got {fsl:?}");
    };
    assert!(matches!(
        general
            .values
            .as_deref()
            .and_then(|v| v.compression.as_ref()),
        Some(Compression::ByteStreamSplit(_))
    ));
    let expected_scheme = if compression == "zstd" {
        metadata::CompressionScheme::Zstd
    } else {
        metadata::CompressionScheme::Lz4
    };
    assert_eq!(
        general.compression.as_ref().unwrap().scheme,
        expected_scheme as i32
    );

    let data_block =
        DataBlock::from_arrays_with_deferred_bit_width(std::slice::from_ref(&array), rows as u64);
    let repdef = SerializedRepDefs::empty(vec![DefinitionInterpretation::AllValidItem]);
    let sync_page = (FixedSizeListPage {
        column_idx: 0,
        field: &field,
        strategy: strategy.as_ref(),
        repdef: &repdef,
        row_number: 0,
        num_rows: rows as u64,
        buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        layouts: FixedSizeListLayouts::Auto {
            flat_is_chunked: false,
        },
        is_sparse: false,
    })
    .try_encode(Some(&data_block), None, None)
    .unwrap()
    .expect("sync FixedSizeListPage should encode compressible cohere page");
    let sync_page = PageFinalizer::DensePlanar.finalize(sync_page).unwrap();

    let PageEncoding::Planar(sync_layout) = &sync_page.description else {
        panic!("expected planar sync page");
    };
    assert_eq!(sync_layout, layout);
    assert_eq!(sync_page.data.len(), async_page.data.len());
    for (a, b) in sync_page.data.iter().zip(&async_page.data) {
        assert_eq!(a.as_ref(), b.as_ref());
    }

    // Round-trip decode the encoded page through MiniBlockScheduler.
    let default_dec = DefaultDecompressionStrategy::default();
    let planar_dec = PlanarDecompressionStrategy::with_field(&default_dec, &field);
    let mb_layout = chunked
        .miniblock_layout(
            vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
            rows as u64,
        )
        .unwrap();
    let mut joined = Vec::new();
    let mut offsets_and_sizes = Vec::new();
    for buf in &async_page.data {
        let start = joined.len() as u64;
        joined.extend_from_slice(buf.as_ref());
        offsets_and_sizes.push((start, buf.len() as u64));
    }
    let io: Arc<dyn EncodingsIo> = Arc::new(OffsetIoRecorder {
        data: Bytes::from(joined),
        requests: Mutex::new(Vec::new()),
    });
    let mut scheduler =
        MiniBlockScheduler::try_new(&offsets_and_sizes, 0, None, &mb_layout, &planar_dec).unwrap();
    let initialization = scheduler.init_layout().unwrap();
    let ranges = initialization.required_ranges().cloned().collect();
    let buffers = io.submit_request(ranges, 0).await.unwrap();
    let buffers = initialization.with_buffers(buffers).unwrap();
    let cached = scheduler.init_from_buffers(buffers, &io).await.unwrap();
    scheduler.try_load(&cached).unwrap();
    let tasks = scheduler.schedule_ranges(&[0..rows as u64], &io).unwrap();
    assert_eq!(tasks.len(), 1);
    let mut page_decoder = tasks.into_iter().next().unwrap().decoder_fut.await.unwrap();
    let decoded_block = page_decoder
        .drain(rows as u64)
        .unwrap()
        .decode()
        .unwrap()
        .data;
    assert_eq!(
        decoded_block
            .into_arrow(array.data_type().clone(), true)
            .unwrap(),
        array.to_data()
    );
}

#[test_log::test(tokio::test)]
async fn test_sparse_narrow_fsl_bss_general_async_matches_sync() {
    #[derive(Debug)]
    struct SparseBssStrategy {
        inner: Arc<dyn CompressionStrategy>,
    }

    impl CompressionStrategy for SparseBssStrategy {
        fn create_miniblock_compressor(
            &self,
            field: &Field,
            data: &DataBlock,
        ) -> Result<Box<dyn MiniBlockCompressor>> {
            self.inner.create_miniblock_compressor(field, data)
        }

        fn create_per_value(
            &self,
            field: &Field,
            data: &DataBlock,
        ) -> Result<Box<dyn PerValueCompressor>> {
            self.inner.create_per_value(field, data)
        }

        fn create_block_compressor(
            &self,
            field: &Field,
            data: &DataBlock,
        ) -> Result<Box<dyn BlockCompressor>> {
            self.inner.create_block_compressor(field, data)
        }

        fn fixed_size_list_miniblock_params(
            &self,
            field: &Field,
        ) -> Option<CompressionFieldParams> {
            matches!(field.data_type(), DataType::FixedSizeList(_, _)).then(|| {
                CompressionFieldParams {
                    compression: Some("zstd".to_string()),
                    bss: Some(BssMode::On),
                    ..Default::default()
                }
            })
        }
    }

    // Even after omitting nulls, 262,500 vectors occupy more than 8 MiB.
    let rows = 280_000usize;
    let dim = 8usize;
    let values: Vec<f32> = (0..rows * dim)
        .map(|i| {
            let row = (i / dim) as u32;
            let col = (i % dim) as u32;
            f32::from_bits(0x3f80_0000 | (((row.wrapping_mul(17) ^ col) & 0x3fff) << 8))
        })
        .collect();
    let nulls = NullBuffer::from_iter((0..rows).map(|row| row % 16 != 0));
    let array: ArrayRef = Arc::new(FixedSizeListArray::new(
        Arc::new(ArrowField::new("item", DataType::Float32, true)),
        dim as i32,
        Arc::new(Float32Array::from(values)),
        Some(nulls),
    ));
    let metadata = HashMap::from([
        (COMPRESSION_META_KEY.to_string(), "zstd".to_string()),
        (
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_SPARSE.to_string(),
        ),
    ]);
    let arrow_field =
        ArrowField::new("vec8", array.data_type().clone(), true).with_metadata(metadata.clone());
    let field = Field::try_from(&arrow_field).unwrap();
    let strategy: Arc<dyn CompressionStrategy> = Arc::new(SparseBssStrategy {
        inner: test_compression_strategy(TestEncoding::StructuralSparse, Default::default()),
    });
    let options = EncodingOptions {
        cache_bytes_per_column: 16 << 20,
        max_page_bytes: 16 << 20,
        keep_original_array: true,
        buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
    };
    let mut encoder = PrimitiveStructuralEncoder::try_new(
        &options,
        Arc::from([PrimitivePageEncoding::planar(strategy.clone())]),
        0,
        field.clone(),
        Arc::new(metadata),
    )
    .unwrap();
    let mut external_buffers = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
    let mut repdef = RepDefBuilder::default();
    repdef.add_validity_bitmap(array.nulls().unwrap().clone());
    let mut tasks = encoder
        .maybe_encode(array.clone(), &mut external_buffers, repdef, 0, rows as u64)
        .unwrap();
    tasks.extend(encoder.flush(&mut external_buffers).unwrap());
    assert_eq!(tasks.len(), 1);
    let async_page = tasks.pop().unwrap().await.unwrap();

    let PageEncoding::Planar(layout) = &async_page.description else {
        panic!("expected planar 2.3 page");
    };
    assert!(matches!(
        layout.structure.as_ref().and_then(|s| s.codec.as_ref()),
        Some(pb23::structural_plane::Codec::Sparse(_))
    ));
    let pb23::value_plane::Codec::Chunked(chunked) =
        layout.values.as_ref().unwrap().codec.as_ref().unwrap()
    else {
        panic!("expected chunked sparse FSL page");
    };
    let Some(Compression::FixedSizeList(fsl)) = chunked
        .compression
        .as_ref()
        .and_then(|c| c.compression.as_ref())
    else {
        panic!("expected FSL compression on sparse page");
    };
    assert!(matches!(
        fsl.values.as_deref().and_then(|v| v.compression.as_ref()),
        Some(Compression::General(_))
    ));

    // Compare with synchronous encoding of just the materialized rows.
    let valid = arrow_array::BooleanArray::new(array.nulls().unwrap().inner().clone(), None);
    let compact = arrow_select::filter::filter(array.as_ref(), &valid).unwrap();
    assert_eq!(chunked.num_items, compact.len() as u64);
    let data_block = DataBlock::from_arrays_with_deferred_bit_width(&[compact], chunked.num_items)
        .remove_outer_validity();
    let repdef = SerializedRepDefs::empty(vec![DefinitionInterpretation::AllValidItem]);
    let list_page = FixedSizeListPage {
        column_idx: 0,
        field: &field,
        strategy: strategy.as_ref(),
        repdef: &repdef,
        row_number: 0,
        num_rows: rows as u64,
        buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        layouts: FixedSizeListLayouts::Auto {
            flat_is_chunked: true,
        },
        is_sparse: true,
    };
    assert!(
        list_page
            .deferred_bss_config(&data_block, true, None)
            .unwrap()
            .is_some()
    );
    let sync_page = list_page
        .try_encode(Some(&data_block), None, None)
        .unwrap()
        .expect("sync sparse FixedSizeListPage should encode");
    // Periodic null positions (row % 16 == 0) encode inline as Arithmetic Range with 0 extra buffers.
    assert_eq!(sync_page.data.len(), async_page.data.len());
    for (a, b) in sync_page.data.iter().zip(&async_page.data) {
        assert_eq!(a.as_ref(), b.as_ref());
    }
}

fn pseudo_random_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    for chunk in out.chunks_mut(8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let bytes = state.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    out
}

#[rstest::rstest]
#[case::v2_1(TestEncoding::StructuralU16)]
#[case::v2_2(TestEncoding::StructuralU32)]
#[case::v2_3(TestEncoding::StructuralSparse)]
#[tokio::test]
async fn test_streaming_dict_null_index_and_i32_overflow_roundtrip(#[case] encoding: TestEncoding) {
    // 8,192 rows of Binary and LargeBinary: 32 alternating 256 KiB values + 8,160 nulls
    // under a 6 MiB cache. If null slots pointed to index 0 (256 KiB), reader expansion
    // would exceed 2 GiB (and overflow Binary i32 offsets).
    let b0 = pseudo_random_bytes(1, 256 * 1024);
    let b1 = pseudo_random_bytes(2, 256 * 1024);

    for is_large in [false, true] {
        let mut chunks: Vec<ArrayRef> = Vec::new();
        for batch_idx in 0..32usize {
            let values = (0..256usize).map(|row_in_batch| {
                if row_in_batch == 0 {
                    Some(if batch_idx % 2 == 0 {
                        b0.as_slice()
                    } else {
                        b1.as_slice()
                    })
                } else {
                    None
                }
            });
            let arr: ArrayRef = if is_large {
                Arc::new(LargeBinaryArray::from_iter(values))
            } else {
                Arc::new(arrow_array::BinaryArray::from_iter(values))
            };
            chunks.push(arr);
        }

        let test_cases = TestCases::default()
            .with_encodings(vec![encoding])
            .with_page_sizes(vec![6 << 20])
            .with_batch_size(512)
            .with_range(0..1024)
            .with_range(7168..8192)
            .with_indices(vec![0, 1, 256, 257, 8191]);
        check_round_trip_encoding_of_data(chunks, &test_cases, HashMap::new()).await;
    }
}

#[tokio::test]
async fn test_streaming_dict_v2_2_constant_and_empty_string_roundtrip() {
    let blob = pseudo_random_bytes(7, 256 * 1024);

    // Case 1: [null, <blob>, ""] repeated across wide chunks -> must NOT pick ConstantLayout
    // and must round-trip exact nulls, <blob>, and "".
    let mixed_chunks: Vec<ArrayRef> = (0..6)
        .map(|_| {
            Arc::new(LargeBinaryArray::from(vec![
                None,
                Some(blob.as_slice()),
                Some(b"".as_slice()),
                None,
                Some(blob.as_slice()),
                Some(b"".as_slice()),
                Some(blob.as_slice()),
                Some(b"".as_slice()),
            ])) as ArrayRef
        })
        .collect();
    check_round_trip_encoding_of_data(
        mixed_chunks,
        &TestCases::default()
            .with_encodings(vec![TestEncoding::StructuralU32])
            .with_page_sizes(vec![4 << 20])
            .with_range(0..24)
            .with_indices(vec![0, 1, 2, 3, 47]),
        HashMap::new(),
    )
    .await;

    // Case 2: [null, <blob>, <blob>] -> all valid rows identical -> ConstantLayout on V2.2.
    let const_chunks: Vec<ArrayRef> = (0..6)
        .map(|_| {
            Arc::new(LargeBinaryArray::from(vec![
                None,
                Some(blob.as_slice()),
                Some(blob.as_slice()),
                None,
                Some(blob.as_slice()),
                Some(blob.as_slice()),
            ])) as ArrayRef
        })
        .collect();
    let strategy = test_compression_strategy(TestEncoding::StructuralU32, Default::default());
    let arrow_field = ArrowField::new("payload", DataType::LargeBinary, true);
    let field = Field::try_from(&arrow_field).unwrap();
    let options = EncodingOptions {
        cache_bytes_per_column: 2 << 20,
        max_page_bytes: 16 << 20,
        keep_original_array: false,
        buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
    };
    let mut encoder = PrimitiveStructuralEncoder::try_new(
        &options,
        Arc::from([
            PrimitivePageEncoding::constant(),
            PrimitivePageEncoding::dense_u32(strategy),
        ]),
        0,
        field,
        Arc::new(HashMap::new()),
    )
    .unwrap();
    let mut ext = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
    let mut tasks = Vec::new();
    let mut row_num = 0u64;
    for chunk in &const_chunks {
        let mut rd = RepDefBuilder::default();
        rd.add_validity_bitmap(chunk.nulls().unwrap().clone());
        tasks.extend(
            encoder
                .maybe_encode(chunk.clone(), &mut ext, rd, row_num, chunk.len() as u64)
                .unwrap(),
        );
        row_num += chunk.len() as u64;
    }
    tasks.extend(encoder.flush(&mut ext).unwrap());
    assert_eq!(
        tasks.len(),
        1,
        "should coalesce all constant wide chunks into 1 page"
    );
    let page = tasks.pop().unwrap().await.unwrap();
    let PageEncoding::Structural(layout) = &page.description else {
        panic!("expected structural page");
    };
    assert!(
        matches!(
            layout.layout,
            Some(metadata::page_layout::Layout::ConstantLayout(_))
        ),
        "expected ConstantLayout for [null, blob, blob], got {:?}",
        layout.layout
    );
    check_round_trip_encoding_of_data(
        const_chunks,
        &TestCases::default()
            .with_encodings(vec![TestEncoding::StructuralU32])
            .with_page_sizes(vec![2 << 20])
            .with_indices(vec![0, 1, 3, 35]),
        HashMap::new(),
    )
    .await;
}

#[tokio::test]
async fn test_streaming_dict_v2_3_sparse_indexed_chunked_and_all_null() {
    // Exercise BOTH V2.3 auto-sparse streaming dictionary branches (no explicit
    // `STRUCTURAL_ENCODING_META_KEY`, so streaming dict activates AND `planar.rs`
    // routes `> 50%` nulls + wide values into `PrimitivePageStructure::Sparse`):
    // 1) dict >= 64 KiB -> `pb23::value_plane::Codec::Indexed`
    // 2) dict < 64 KiB  -> `pb23::value_plane::Codec::Chunked` (key-gathering branch at sparse/planar.rs)
    // 3) explicit case-insensitive `STRUCTURAL_ENCODING_META_KEY = "SPARSE"` disables streaming dict
    // 4) all-null -> `pb23::value_plane::Codec::None` (`NoValues`)
    let big_a = pseudo_random_bytes(21, 96 * 1024);
    let big_b = pseudo_random_bytes(22, 96 * 1024);
    let small_a = pseudo_random_bytes(23, 8 * 1024);
    let small_b = pseudo_random_bytes(24, 8 * 1024);

    let strategy = test_compression_strategy(TestEncoding::StructuralSparse, Default::default());
    let arrow_field = ArrowField::new("payload", DataType::LargeBinary, true);
    let field = Field::try_from(&arrow_field).unwrap();

    for (val_a, val_b, cache_bytes, expect_indexed) in [
        (&big_a, &big_b, 2 << 20, true),
        (&small_a, &small_b, 256 << 10, false),
    ] {
        // 75% nulls (> 50% auto-sparse trigger) across 8 chunks so raw bytes exceed cache.
        let chunks: Vec<ArrayRef> = (0..8usize)
            .map(|c| {
                Arc::new(LargeBinaryArray::from_iter((0..64usize).map(|i| {
                    if i.is_multiple_of(4) {
                        Some(if (c + i).is_multiple_of(2) {
                            val_a.as_slice()
                        } else {
                            val_b.as_slice()
                        })
                    } else {
                        None
                    }
                }))) as ArrayRef
            })
            .collect();

        // Directly inspect the encoded Planar page to prove streaming dict coalesced all
        // 8 chunks into 1 Sparse page and reached the exact Indexed / Chunked branch.
        let options = EncodingOptions {
            cache_bytes_per_column: cache_bytes,
            max_page_bytes: 16 << 20,
            keep_original_array: false,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        };
        let mut encoder = PrimitiveStructuralEncoder::try_new(
            &options,
            Arc::from([PrimitivePageEncoding::planar(strategy.clone())]),
            0,
            field.clone(),
            Arc::new(HashMap::new()),
        )
        .unwrap();
        let mut ext = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
        let mut tasks = Vec::new();
        let mut row_num = 0u64;
        for chunk in &chunks {
            let mut rd = RepDefBuilder::default();
            rd.add_validity_bitmap(chunk.nulls().unwrap().clone());
            tasks.extend(
                encoder
                    .maybe_encode(chunk.clone(), &mut ext, rd, row_num, chunk.len() as u64)
                    .unwrap(),
            );
            row_num += chunk.len() as u64;
        }
        tasks.extend(encoder.flush(&mut ext).unwrap());
        assert_eq!(
            tasks.len(),
            1,
            "auto-sparse streaming dict must coalesce all 8 chunks into 1 page (expect_indexed={expect_indexed})"
        );
        let encoded = tasks.pop().unwrap().await.unwrap();
        let PageEncoding::Planar(layout) = &encoded.description else {
            panic!("expected V2.3 Planar page");
        };
        assert!(
            matches!(
                layout.structure.as_ref().and_then(|s| s.codec.as_ref()),
                Some(pb23::structural_plane::Codec::Sparse(_))
            ),
            "expected auto-sparse structure codec"
        );
        let value_codec = layout.values.as_ref().unwrap().codec.as_ref().unwrap();
        if expect_indexed {
            assert!(
                matches!(value_codec, pb23::value_plane::Codec::Indexed(_)),
                "expected Indexed value plane for >= 64 KiB dict, got {value_codec:?}"
            );
        } else {
            assert!(
                matches!(value_codec, pb23::value_plane::Codec::Chunked(_)),
                "expected Chunked value plane for < 64 KiB dict, got {value_codec:?}"
            );
        }

        // Full round-trip decode parity (no explicit metadata).
        check_round_trip_encoding_of_data(
            chunks,
            &TestCases::default()
                .with_encodings(vec![TestEncoding::StructuralSparse])
                .with_page_sizes(vec![cache_bytes])
                .with_range(0..256)
                .with_indices(vec![0, 1, 4, 508, 511]),
            HashMap::new(),
        )
        .await;
    }

    // Explicit case-insensitive `STRUCTURAL_ENCODING_META_KEY = "SPARSE"` must NOT
    // activate streaming dict (emits > 1 page under small cache) and still round-trips.
    let explicit_chunks: Vec<ArrayRef> = (0..8usize)
        .map(|c| {
            Arc::new(LargeBinaryArray::from_iter((0..64usize).map(|i| {
                if i.is_multiple_of(4) {
                    Some(if (c + i).is_multiple_of(2) {
                        big_a.as_slice()
                    } else {
                        big_b.as_slice()
                    })
                } else {
                    None
                }
            }))) as ArrayRef
        })
        .collect();
    let explicit_meta = HashMap::from([(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        "SPARSE".to_string(),
    )]);
    let explicit_field = Field::try_from(
        &ArrowField::new("payload", DataType::LargeBinary, true)
            .with_metadata(explicit_meta.clone()),
    )
    .unwrap();
    let mut explicit_enc = PrimitiveStructuralEncoder::try_new(
        &EncodingOptions {
            cache_bytes_per_column: 2 << 20,
            max_page_bytes: 16 << 20,
            keep_original_array: false,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        },
        Arc::from([PrimitivePageEncoding::planar(strategy)]),
        0,
        explicit_field,
        Arc::new(explicit_meta.clone()),
    )
    .unwrap();
    let mut ext = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
    let mut explicit_tasks = Vec::new();
    let mut row_num = 0u64;
    for chunk in &explicit_chunks {
        let mut rd = RepDefBuilder::default();
        rd.add_validity_bitmap(chunk.nulls().unwrap().clone());
        explicit_tasks.extend(
            explicit_enc
                .maybe_encode(chunk.clone(), &mut ext, rd, row_num, chunk.len() as u64)
                .unwrap(),
        );
        row_num += chunk.len() as u64;
    }
    explicit_tasks.extend(explicit_enc.flush(&mut ext).unwrap());
    assert!(
        explicit_tasks.len() > 1,
        "explicit case-insensitive SPARSE metadata must bypass streaming dict"
    );
    check_round_trip_encoding_of_data(
        explicit_chunks,
        &TestCases::default()
            .with_encodings(vec![TestEncoding::StructuralSparse])
            .with_page_sizes(vec![2 << 20])
            .with_indices(vec![0, 1, 4, 508, 511]),
        explicit_meta,
    )
    .await;

    // All-null wide chunks -> NoValues on V2.3 sparse.
    let all_null_chunks: Vec<ArrayRef> = (0..4)
        .map(|_| new_null_array(&DataType::LargeBinary, 64))
        .collect();
    check_round_trip_encoding_of_data(
        all_null_chunks,
        &TestCases::default()
            .with_encodings(vec![TestEncoding::StructuralSparse])
            .with_page_sizes(vec![128 << 10])
            .with_indices(vec![0, 127, 255]),
        HashMap::new(),
    )
    .await;
}

#[tokio::test]
async fn test_streaming_dict_prepare_for_flush_accepted_and_rejected() {
    let b0 = pseudo_random_bytes(31, 128 * 1024);
    let b1 = pseudo_random_bytes(32, 128 * 1024);
    let make_low_chunk = || -> ArrayRef {
        Arc::new(LargeBinaryArray::from_iter_values((0..16).map(|i| {
            if i % 2 == 0 {
                b0.as_slice()
            } else {
                b1.as_slice()
            }
        })))
    };

    let strategy = test_compression_strategy(TestEncoding::StructuralU32, Default::default());
    let arrow_field = ArrowField::new("payload", DataType::LargeBinary, false);
    let field = Field::try_from(&arrow_field).unwrap();
    let options = EncodingOptions {
        cache_bytes_per_column: 1 << 20,
        max_page_bytes: 16 << 20,
        keep_original_array: false,
        buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
    };

    // Case A: terminal append accepted -> emits exactly 1 coalesced page.
    let mut enc_a = PrimitiveStructuralEncoder::try_new(
        &options,
        Arc::from([PrimitivePageEncoding::dense_u32(strategy.clone())]),
        0,
        field.clone(),
        Arc::new(HashMap::new()),
    )
    .unwrap();
    let mut ext_a = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
    let c0 = make_low_chunk(); // 2 MiB raw > 1 MiB cache -> activates streaming dict
    assert!(
        enc_a
            .maybe_encode(c0, &mut ext_a, RepDefBuilder::default(), 0, 16)
            .unwrap()
            .is_empty()
    );
    enc_a.prepare_for_flush();
    let c1 = make_low_chunk();
    let tasks_a = enc_a
        .maybe_encode(c1, &mut ext_a, RepDefBuilder::default(), 16, 16)
        .unwrap();
    assert_eq!(
        tasks_a.len(),
        1,
        "accepted terminal append must emit 1 page"
    );
    let page_a = tasks_a.into_iter().next().unwrap().await.unwrap();
    assert_eq!(page_a.num_rows, 32);
    assert!(enc_a.flush(&mut ext_a).unwrap().is_empty());

    // Case B: terminal append rejected (cardinality shift) -> emits 2 pages cleanly.
    let mut enc_b = PrimitiveStructuralEncoder::try_new(
        &options,
        Arc::from([PrimitivePageEncoding::dense_u32(strategy)]),
        0,
        field,
        Arc::new(HashMap::new()),
    )
    .unwrap();
    let mut ext_b = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
    let b_c0 = make_low_chunk();
    assert!(
        enc_b
            .maybe_encode(b_c0, &mut ext_b, RepDefBuilder::default(), 0, 16)
            .unwrap()
            .is_empty()
    );
    let unique: Vec<Vec<u8>> = (0..16)
        .map(|i| pseudo_random_bytes(500 + i as u64, 128 * 1024))
        .collect();
    let high_chunk: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values(
        unique.iter().map(Vec::as_slice),
    ));
    enc_b.prepare_for_flush();
    let tasks_b = enc_b
        .maybe_encode(high_chunk, &mut ext_b, RepDefBuilder::default(), 16, 16)
        .unwrap();
    assert_eq!(
        tasks_b.len(),
        2,
        "rejected terminal append must emit 2 pages"
    );
    let mut total_rows = 0u64;
    for t in tasks_b {
        total_rows += t.await.unwrap().num_rows;
    }
    assert_eq!(total_rows, 32);
    assert!(enc_b.flush(&mut ext_b).unwrap().is_empty());
}

#[tokio::test]
async fn test_streaming_dict_sliced_and_nullable_struct_roundtrip() {
    let b0 = pseudo_random_bytes(61, 64 * 1024);
    let b1 = pseudo_random_bytes(62, 64 * 1024);

    // Sliced Arrow inputs (`offsets[0] > 0`) round-trip cleanly.
    let base: ArrayRef = Arc::new(LargeBinaryArray::from_iter((0..40usize).map(|i| {
        if i % 7 == 0 {
            None
        } else if i % 2 == 0 {
            Some(b0.as_slice())
        } else {
            Some(b1.as_slice())
        }
    })));
    let sliced_chunks: Vec<ArrayRef> =
        vec![base.slice(5, 16), base.slice(12, 16), base.slice(20, 16)];
    check_round_trip_encoding_of_data(
        sliced_chunks,
        &TestCases::default()
            .with_encodings(vec![
                TestEncoding::StructuralU32,
                TestEncoding::StructuralSparse,
            ])
            .with_page_sizes(vec![1 << 20])
            .with_indices(vec![0, 5, 15, 31, 47]),
        HashMap::new(),
    )
    .await;

    // Nullable struct with independently varying parent and child null masks.
    let child_field = Arc::new(ArrowField::new("payload", DataType::LargeBinary, true));
    let struct_chunks: Vec<ArrayRef> = (0..4usize)
        .map(|chunk_idx| {
            let child: ArrayRef = Arc::new(LargeBinaryArray::from_iter((0..32usize).map(|i| {
                if (i + chunk_idx) % 5 == 0 {
                    None
                } else if i % 2 == 0 {
                    Some(b0.as_slice())
                } else {
                    Some(b1.as_slice())
                }
            })));
            let parent_nulls =
                NullBuffer::from_iter((0..32usize).map(|i| (i + chunk_idx) % 3 != 0));
            Arc::new(StructArray::new(
                vec![child_field.clone()].into(),
                vec![child],
                Some(parent_nulls),
            )) as ArrayRef
        })
        .collect();
    check_round_trip_encoding_of_data(
        struct_chunks,
        &TestCases::default()
            .with_encodings(vec![
                TestEncoding::StructuralU32,
                TestEncoding::StructuralSparse,
            ])
            .with_page_sizes(vec![1 << 20])
            .with_range(0..128)
            .with_indices(vec![0, 1, 2, 3, 4, 5, 63, 127]),
        HashMap::new(),
    )
    .await;
}

#[test]
fn test_should_encode_inline_counts_pre_encoded_dictionary() {
    use super::super::streaming_dict::{PreEncodedDictionary, PreEncodedPage};
    use super::{PrimitivePageData, PrimitivePageStructure};
    use crate::data::VariableWidthBlock;

    let dict_bytes = vec![0xABu8; 32 * 1024]; // 32 KiB > 16 KiB inline threshold
    let offsets = vec![0u64, dict_bytes.len() as u64];
    let dict_block = DataBlock::VariableWidth(VariableWidthBlock {
        data: LanceBuffer::from(dict_bytes),
        offsets: LanceBuffer::reinterpret_vec(offsets),
        bits_per_offset: 64,
        num_values: 1,
        block_info: BlockInfo::default(),
    });
    let idx_block = DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::reinterpret_vec(vec![0i32; 16]),
        bits_per_value: 32,
        num_values: 16,
        block_info: BlockInfo::default(),
    });
    let page = PrimitivePageData {
        arrays: Vec::new(),
        pre_encoded: Some(PreEncodedPage::Dictionary(Box::new(PreEncodedDictionary {
            indices: idx_block,
            dictionary: dict_block,
            num_values: 16,
            valid_count: 16,
            max_value_len: 32 * 1024,
            retained_bytes: 32 * 1024 + 16 + 16 * 4,
            is_constant: false,
        }))),
        structure: PrimitivePageStructure::Dense {
            repdef: SerializedRepDefs::empty(Vec::new()),
            single_row_miniblock_repdef_levels: None,
        },
        row_number: 0,
        num_rows: 16,
    };
    assert!(
        !PrimitiveStructuralEncoder::should_encode_inline(&page),
        "PreEncodedDictionary >= 16 KiB must NOT encode inline"
    );
}

#[tokio::test]
async fn test_streaming_dict_activates_at_half_cache_and_after_high_card_flush() {
    let b0 = pseudo_random_bytes(91, 256 * 1024);
    let b1 = pseudo_random_bytes(92, 256 * 1024);
    let make_low_chunk = |rows: usize| -> ArrayRef {
        Arc::new(LargeBinaryArray::from_iter_values((0..rows).map(|i| {
            if i % 2 == 0 {
                b0.as_slice()
            } else {
                b1.as_slice()
            }
        })))
    };

    let strategy = test_compression_strategy(TestEncoding::StructuralU32, Default::default());
    let arrow_field = ArrowField::new("payload", DataType::LargeBinary, false);
    let field = Field::try_from(&arrow_field).unwrap();

    // Case A: Mirrors 1536 MiB ConstrainedCompactionPolicy (`cache = 16 MiB`,
    // `63 x 256 KiB = 15.75 MiB` batches). Early half-cache activation engages
    // on batch 0 with zero buffered bytes instead of trapping 15.75 MiB in the queue.
    {
        let options = EncodingOptions {
            cache_bytes_per_column: 16 << 20,
            max_page_bytes: 32 << 20,
            keep_original_array: false,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        };
        let mut enc = PrimitiveStructuralEncoder::try_new(
            &options,
            Arc::from([PrimitivePageEncoding::dense_u32(strategy.clone())]),
            0,
            field.clone(),
            Arc::new(HashMap::new()),
        )
        .unwrap();
        let mut ext = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
        let mut tasks = Vec::new();
        let mut row_num = 0u64;
        for _ in 0..4 {
            let chunk = make_low_chunk(63);
            tasks.extend(
                enc.maybe_encode(chunk, &mut ext, RepDefBuilder::default(), row_num, 63)
                    .unwrap(),
            );
            row_num += 63;
        }
        tasks.extend(enc.flush(&mut ext).unwrap());
        assert_eq!(
            tasks.len(),
            1,
            "15.75 MiB batches under 16 MiB cache must coalesce into 1 dictionary page"
        );
        let page = tasks.pop().unwrap().await.unwrap();
        assert_eq!(page.num_rows, 252);
        let total_encoded_bytes: usize = page.data.iter().map(|b| b.len()).sum();
        assert!(
            total_encoded_bytes < 2 << 20,
            "expected compact ~512 KiB dictionary page, got {total_encoded_bytes} bytes"
        );
    }

    // Case B: Many small 512 KiB batches under a 4 MiB cache activate once
    // buffered + incoming crosses 2 MiB (leaving >= 2 MiB headroom).
    {
        let options = EncodingOptions {
            cache_bytes_per_column: 4 << 20,
            max_page_bytes: 16 << 20,
            keep_original_array: false,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        };
        let mut enc = PrimitiveStructuralEncoder::try_new(
            &options,
            Arc::from([PrimitivePageEncoding::dense_u32(strategy.clone())]),
            0,
            field.clone(),
            Arc::new(HashMap::new()),
        )
        .unwrap();
        let mut ext = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
        let mut tasks = Vec::new();
        let mut row_num = 0u64;
        for _ in 0..16 {
            let chunk = make_low_chunk(2);
            tasks.extend(
                enc.maybe_encode(chunk, &mut ext, RepDefBuilder::default(), row_num, 2)
                    .unwrap(),
            );
            row_num += 2;
        }
        tasks.extend(enc.flush(&mut ext).unwrap());
        assert_eq!(
            tasks.len(),
            1,
            "small batches crossing half-cache must coalesce into 1 dictionary page"
        );
        let page = tasks.pop().unwrap().await.unwrap();
        assert_eq!(page.num_rows, 32);
    }

    // Case C: High-cardinality buffered page (> half-cache, 1.5 MiB) followed by
    // repeated low-cardinality batches (2 x 256 KiB = 512 KiB dict) under a 3 MiB
    // cache (1.5 MiB unpolled flush + 512 KiB dict <= 3 MiB) flushes the high-card
    // page and activates streaming dict immediately (2 pages total, not 5).
    {
        let options = EncodingOptions {
            cache_bytes_per_column: 3 << 20,
            max_page_bytes: 16 << 20,
            keep_original_array: false,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        };
        let mut enc = PrimitiveStructuralEncoder::try_new(
            &options,
            Arc::from([PrimitivePageEncoding::dense_u32(strategy.clone())]),
            0,
            field.clone(),
            Arc::new(HashMap::new()),
        )
        .unwrap();
        let mut ext = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
        let mut tasks = Vec::new();
        let unique: Vec<Vec<u8>> = (0..6)
            .map(|i| pseudo_random_bytes(800 + i as u64, 256 * 1024))
            .collect();
        let high_card: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values(
            unique.iter().map(Vec::as_slice),
        ));
        tasks.extend(
            enc.maybe_encode(high_card, &mut ext, RepDefBuilder::default(), 0, 6)
                .unwrap(),
        );
        let mut row_num = 6u64;
        for _ in 0..4 {
            let chunk = make_low_chunk(7);
            tasks.extend(
                enc.maybe_encode(chunk, &mut ext, RepDefBuilder::default(), row_num, 7)
                    .unwrap(),
            );
            row_num += 7;
        }
        tasks.extend(enc.flush(&mut ext).unwrap());
        assert_eq!(
            tasks.len(),
            2,
            "expected 1 raw high-card page + 1 coalesced low-card dictionary page"
        );
        let mut row_counts = Vec::new();
        let mut page_sizes = Vec::new();
        for task in tasks {
            let page = task.await.unwrap();
            row_counts.push(page.num_rows);
            page_sizes.push(page.data.iter().map(|b| b.len()).sum::<usize>());
        }
        assert_eq!(row_counts, vec![6, 28]);
        assert!(
            page_sizes[1] < 1 << 20,
            "expected compact ~512 KiB dictionary page for 28 low-card rows, got {} bytes",
            page_sizes[1]
        );
    }

    // Case D: Strict memory-bound negative control on split retry.
    // Under a 2 MiB cache, 6 unique 256 KiB buffered values (~1.5 MiB retained in
    // the lazy flush task) followed by 7 rows alternating across 3 new 256 KiB
    // values (768 KiB dict) would total ~2.25 MiB > 2 MiB, so standalone retry
    // must NOT activate streaming dict while the flushed page is still unpolled.
    {
        let options = EncodingOptions {
            cache_bytes_per_column: 2 << 20,
            max_page_bytes: 16 << 20,
            keep_original_array: false,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        };
        let mut enc = PrimitiveStructuralEncoder::try_new(
            &options,
            Arc::from([PrimitivePageEncoding::dense_u32(strategy.clone())]),
            0,
            field.clone(),
            Arc::new(HashMap::new()),
        )
        .unwrap();
        let mut ext = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
        let unique: Vec<Vec<u8>> = (0..6)
            .map(|i| pseudo_random_bytes(850 + i as u64, 256 * 1024))
            .collect();
        let high_card: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values(
            unique.iter().map(Vec::as_slice),
        ));
        assert!(
            enc.maybe_encode(high_card, &mut ext, RepDefBuilder::default(), 0, 6)
                .unwrap()
                .is_empty()
        );
        let b2 = pseudo_random_bytes(93, 256 * 1024);
        let three_val_chunk: ArrayRef =
            Arc::new(LargeBinaryArray::from_iter_values((0..7).map(|i| {
                match i % 3 {
                    0 => b0.as_slice(),
                    1 => b1.as_slice(),
                    _ => b2.as_slice(),
                }
            })));
        let tasks = enc
            .maybe_encode(three_val_chunk, &mut ext, RepDefBuilder::default(), 6, 7)
            .unwrap();
        assert_eq!(tasks.len(), 1, "high-card page should flush");
        assert!(
            enc.streaming_dict.is_none(),
            "split retry must not activate streaming dict when unpolled flush + dict > 2 MiB"
        );
        for task in tasks {
            let _ = task.await.unwrap();
        }
        for task in enc.flush(&mut ext).unwrap() {
            let _ = task.await.unwrap();
        }
    }

    // Case E: Dictionary rollover memory bound.
    // Under a 2 MiB cache, two 10-row batches with disjoint sets of 5 repeated
    // 256 KiB values (1.25 MiB dict each) would hold 2.5 MiB simultaneously if
    // batch 1 immediately reactivated while batch 0's flushed dictionary task is
    // still unpolled. Rollover must charge batch 0's retained dictionary bytes
    // and decline same-call reactivation.
    {
        let options = EncodingOptions {
            cache_bytes_per_column: 2 << 20,
            max_page_bytes: 16 << 20,
            keep_original_array: false,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        };
        let mut enc = PrimitiveStructuralEncoder::try_new(
            &options,
            Arc::from([PrimitivePageEncoding::dense_u32(strategy.clone())]),
            0,
            field,
            Arc::new(HashMap::new()),
        )
        .unwrap();
        let mut ext = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
        let set_a: Vec<Vec<u8>> = (0..5)
            .map(|i| pseudo_random_bytes(900 + i as u64, 256 * 1024))
            .collect();
        let set_b: Vec<Vec<u8>> = (0..5)
            .map(|i| pseudo_random_bytes(950 + i as u64, 256 * 1024))
            .collect();
        let batch_a: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values(
            (0..10).map(|i| set_a[i % 5].as_slice()),
        ));
        let batch_b: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values(
            (0..10).map(|i| set_b[i % 5].as_slice()),
        ));
        assert!(
            enc.maybe_encode(batch_a, &mut ext, RepDefBuilder::default(), 0, 10)
                .unwrap()
                .is_empty()
        );
        assert!(
            enc.streaming_dict.is_some(),
            "batch A (1.25 MiB dict) should activate streaming dict under 2 MiB cache"
        );
        let tasks = enc
            .maybe_encode(batch_b, &mut ext, RepDefBuilder::default(), 10, 10)
            .unwrap();
        assert_eq!(
            tasks.len(),
            2,
            "batch A dict flushes and batch B (2.5 MiB raw > 2 MiB) flushes raw without coexisting 2.5 MiB dicts"
        );
        assert!(
            enc.streaming_dict.is_none(),
            "rollover must not reactivate a second 1.25 MiB dict while first 1.25 MiB dict task is unpolled"
        );
        for task in tasks {
            let _ = task.await.unwrap();
        }
    }

    // Case F: Split-retry serialized validity accounting.
    // Under a 2 MiB cache, 131,072 alternating null / 2-byte LargeBinary rows
    // (~1,152 KiB arrays + 256 KiB materialized u16 def levels = ~1,408 KiB)
    // followed by 7 rows alternating across 3 x 256 KiB values (768 KiB dict)
    // totals ~2,176 KiB > 2 MiB and must NOT reactivate during split retry.
    {
        let nullable_field =
            Field::try_from(&ArrowField::new("payload", DataType::LargeBinary, true)).unwrap();
        let options = EncodingOptions {
            cache_bytes_per_column: 2 << 20,
            max_page_bytes: 16 << 20,
            keep_original_array: false,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        };
        let mut enc = PrimitiveStructuralEncoder::try_new(
            &options,
            Arc::from([PrimitivePageEncoding::dense_u32(strategy)]),
            0,
            nullable_field,
            Arc::new(HashMap::new()),
        )
        .unwrap();
        let mut ext = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
        let tiny_nullable: ArrayRef =
            Arc::new(LargeBinaryArray::from_iter((0..131_072usize).map(|i| {
                if i % 2 == 0 {
                    None
                } else {
                    Some(b"ab".as_slice())
                }
            })));
        assert!(
            enc.maybe_encode(
                tiny_nullable,
                &mut ext,
                RepDefBuilder::default(),
                0,
                131_072,
            )
            .unwrap()
            .is_empty()
        );
        let b2 = pseudo_random_bytes(94, 256 * 1024);
        let three_val_chunk: ArrayRef =
            Arc::new(LargeBinaryArray::from_iter_values((0..7).map(|i| {
                match i % 3 {
                    0 => b0.as_slice(),
                    1 => b1.as_slice(),
                    _ => b2.as_slice(),
                }
            })));
        let tasks = enc
            .maybe_encode(
                three_val_chunk,
                &mut ext,
                RepDefBuilder::default(),
                131_072,
                7,
            )
            .unwrap();
        assert_eq!(tasks.len(), 1, "buffered nullable page should flush");
        assert!(
            enc.streaming_dict.is_none(),
            "split retry must charge materialized u16 def levels (~256 KiB) and reject 768 KiB dict"
        );
        for task in tasks {
            let _ = task.await.unwrap();
        }
        for task in enc.flush(&mut ext).unwrap() {
            let _ = task.await.unwrap();
        }
    }
}
