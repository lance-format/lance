// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;
use std::vec;

use arrow_array::builder::{ArrayBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::UInt8Type;
use arrow_array::{
    Array, ArrayRef, DictionaryArray, StringArray, UInt8Array, make_array, new_null_array,
};
use arrow_schema::DataType;
use futures::{FutureExt, future::BoxFuture};
use lance_arrow::DataTypeExt;
use lance_core::{Error, Result};
use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hash, Hasher};
use xxhash_rust::xxh3::xxh3_64_with_seed;

use crate::array_encoding::logical::primitive::PrimitiveFieldDecoder;
use crate::buffer::LanceBuffer;
use crate::data::{
    BlockInfo, DataBlock, DictionaryDataBlock, FixedWidthDataBlock, NullableDataBlock,
    VariableWidthBlock,
};
use crate::decoder::LogicalPageDecoder;
use crate::format::ProtobufUtils;
use crate::{
    EncodingsIo,
    decoder::{PageScheduler, PrimitivePageDecoder},
    encoder::{ArrayEncoder, EncodedArray},
};

#[derive(Debug)]
pub struct DictionaryPageScheduler {
    indices_scheduler: Arc<dyn PageScheduler>,
    items_scheduler: Arc<dyn PageScheduler>,
    // The number of items in the dictionary
    num_dictionary_items: u32,
    // If true, decode the dictionary items.  If false, leave them dictionary encoded (e.g. the
    // output type is probably a dictionary type)
    should_decode_dict: bool,
}

impl DictionaryPageScheduler {
    pub fn new(
        indices_scheduler: Arc<dyn PageScheduler>,
        items_scheduler: Arc<dyn PageScheduler>,
        num_dictionary_items: u32,
        should_decode_dict: bool,
    ) -> Self {
        Self {
            indices_scheduler,
            items_scheduler,
            num_dictionary_items,
            should_decode_dict,
        }
    }
}

impl PageScheduler for DictionaryPageScheduler {
    fn schedule_ranges(
        &self,
        ranges: &[std::ops::Range<u64>],
        scheduler: &Arc<dyn EncodingsIo>,
        top_level_row: u64,
    ) -> BoxFuture<'static, Result<Box<dyn PrimitivePageDecoder>>> {
        // We want to decode indices and items
        // e.g. indices [0, 1, 2, 0, 1, 0]
        // items (dictionary) ["abcd", "hello", "apple"]
        // This will map to ["abcd", "hello", "apple", "abcd", "hello", "abcd"]
        // We decode all the items during scheduling itself
        // These are used to rebuild the string later

        // Schedule indices for decoding
        let indices_page_decoder =
            self.indices_scheduler
                .schedule_ranges(ranges, scheduler, top_level_row);

        // Schedule items for decoding
        let items_range = 0..(self.num_dictionary_items as u64);
        let items_page_decoder = self.items_scheduler.schedule_ranges(
            std::slice::from_ref(&items_range),
            scheduler,
            top_level_row,
        );

        let copy_size = self.num_dictionary_items as u64;

        if self.should_decode_dict {
            lance_core::utils::tokio::spawn(async move {
                let items_decoder: Arc<dyn PrimitivePageDecoder> =
                    Arc::from(items_page_decoder.await?);

                let mut primitive_wrapper = PrimitiveFieldDecoder::new_from_data(
                    items_decoder.clone(),
                    DataType::Utf8,
                    copy_size,
                    false,
                );

                // Decode all items
                let drained_task = primitive_wrapper.drain(copy_size)?;
                let items_decode_task = drained_task.task;
                let (decoded_dict, _) = items_decode_task.decode()?;

                let indices_decoder: Box<dyn PrimitivePageDecoder> = indices_page_decoder.await?;

                Ok(Box::new(DictionaryPageDecoder {
                    decoded_dict,
                    indices_decoder,
                }) as Box<dyn PrimitivePageDecoder>)
            })
            .map(|join_handle| join_handle.unwrap())
            .boxed()
        } else {
            let num_dictionary_items = self.num_dictionary_items;
            lance_core::utils::tokio::spawn(async move {
                let items_decoder: Arc<dyn PrimitivePageDecoder> =
                    Arc::from(items_page_decoder.await?);

                let decoded_dict = items_decoder
                    .decode(0, num_dictionary_items as u64)?
                    .clone();

                let indices_decoder = indices_page_decoder.await?;

                Ok(Box::new(DirectDictionaryPageDecoder {
                    decoded_dict,
                    indices_decoder,
                }) as Box<dyn PrimitivePageDecoder>)
            })
            .map(|join_handle| join_handle.unwrap())
            .boxed()
        }
    }
}

struct DirectDictionaryPageDecoder {
    decoded_dict: DataBlock,
    indices_decoder: Box<dyn PrimitivePageDecoder>,
}

impl PrimitivePageDecoder for DirectDictionaryPageDecoder {
    fn dictionary_len(&self) -> Option<u64> {
        Some(self.decoded_dict.num_values())
    }

    fn variable_width_bytes(&self, _rows_to_skip: u64, _num_rows: u64) -> Result<Option<u64>> {
        // The decoded batch shares this page's dictionary values; Arrow
        // concatenation may merge each page's values into one array, so charge
        // the whole dictionary once per page.
        Ok(Some(self.decoded_dict.data_size()))
    }

    fn decode(&self, rows_to_skip: u64, num_rows: u64) -> Result<DataBlock> {
        let indices = self
            .indices_decoder
            .decode(rows_to_skip, num_rows)?
            .as_fixed_width()
            .unwrap();
        let dict = self.decoded_dict.clone();
        Ok(DataBlock::Dictionary(DictionaryDataBlock {
            indices,
            dictionary: Box::new(dict),
        }))
    }
}

struct DictionaryPageDecoder {
    decoded_dict: Arc<dyn Array>,
    indices_decoder: Box<dyn PrimitivePageDecoder>,
}

impl PrimitivePageDecoder for DictionaryPageDecoder {
    fn variable_width_bytes(&self, rows_to_skip: u64, num_rows: u64) -> Result<Option<u64>> {
        // Decoding materializes each row's dictionary value into a plain string
        // array.  The u8 indices are cheap to decode, so compute the exact value
        // bytes by summing each requested row's dictionary entry length (index 0
        // is the in-band null and contributes nothing).
        let Some(strings) = self.decoded_dict.as_any().downcast_ref::<StringArray>() else {
            return Ok(None);
        };
        let indices = self.indices_decoder.decode(rows_to_skip, num_rows)?;
        let indices = match &indices {
            DataBlock::FixedWidth(fixed) => fixed,
            DataBlock::Nullable(nullable) => {
                let Some(fixed) = nullable.data.as_fixed_width_ref() else {
                    return Ok(None);
                };
                fixed
            }
            _ => return Ok(None),
        };
        if indices.bits_per_value != 8 {
            return Ok(None);
        }
        let mut bytes = 0u64;
        for &code in indices.data.as_ref() {
            if code != 0 {
                bytes += strings.value_length((code - 1) as usize) as u64;
            }
        }
        Ok(Some(bytes))
    }

    fn decode(&self, rows_to_skip: u64, num_rows: u64) -> Result<DataBlock> {
        // Decode the indices
        let indices_data = self.indices_decoder.decode(rows_to_skip, num_rows)?;

        let indices_array = make_array(indices_data.into_arrow(DataType::UInt8, false)?);
        let indices_array = indices_array.as_primitive::<UInt8Type>();

        let dictionary = self.decoded_dict.clone();

        let adjusted_indices: UInt8Array = indices_array
            .iter()
            .map(|x| match x {
                Some(0) => None,
                Some(x) => Some(x - 1),
                None => None,
            })
            .collect();

        // Build dictionary array using indices and items
        let dict_array =
            DictionaryArray::<UInt8Type>::try_new(adjusted_indices, dictionary).unwrap();
        let string_array = arrow_cast::cast(&dict_array, &DataType::Utf8).unwrap();
        let string_array = string_array.as_any().downcast_ref::<StringArray>().unwrap();

        let null_buffer = string_array.nulls().map(|n| n.buffer().clone());
        let offsets_buffer = string_array.offsets().inner().inner().clone();
        let bytes_buffer = string_array.values().clone();

        let string_data = DataBlock::VariableWidth(VariableWidthBlock {
            bits_per_offset: 32,
            data: LanceBuffer::from(bytes_buffer),
            offsets: LanceBuffer::from(offsets_buffer),
            num_values: num_rows,
            block_info: BlockInfo::new(),
        });
        if let Some(nulls) = null_buffer {
            Ok(DataBlock::Nullable(NullableDataBlock {
                data: Box::new(string_data),
                nulls: LanceBuffer::from(nulls),
                block_info: BlockInfo::new(),
            }))
        } else {
            Ok(string_data)
        }
    }
}

/// An encoder for data that is already dictionary encoded.  Stores the
/// data as a dictionary encoding.
#[derive(Debug)]
pub struct AlreadyDictionaryEncoder {
    indices_encoder: Box<dyn ArrayEncoder>,
    items_encoder: Box<dyn ArrayEncoder>,
}

impl AlreadyDictionaryEncoder {
    pub fn new(
        indices_encoder: Box<dyn ArrayEncoder>,
        items_encoder: Box<dyn ArrayEncoder>,
    ) -> Self {
        Self {
            indices_encoder,
            items_encoder,
        }
    }
}

impl ArrayEncoder for AlreadyDictionaryEncoder {
    fn encode(
        &self,
        data: DataBlock,
        data_type: &DataType,
        buffer_index: &mut u32,
    ) -> Result<EncodedArray> {
        let DataType::Dictionary(key_type, value_type) = data_type else {
            panic!("Expected dictionary type");
        };

        let dict_data = match data {
            DataBlock::Dictionary(dict_data) => dict_data,
            DataBlock::AllNull(all_null) => {
                // In 2.1 this won't happen, kind of annoying to materialize a bunch of nulls
                let indices = UInt8Array::from(vec![0; all_null.num_values as usize]);
                let indices = arrow_cast::cast(&indices, key_type.as_ref()).unwrap();
                let indices = indices.into_data();
                let values = new_null_array(value_type, 1);
                DictionaryDataBlock {
                    indices: FixedWidthDataBlock {
                        bits_per_value: key_type.byte_width() as u64 * 8,
                        data: LanceBuffer::from(indices.buffers()[0].clone()),
                        num_values: all_null.num_values,
                        block_info: BlockInfo::new(),
                    },
                    dictionary: Box::new(DataBlock::from_array(values)),
                }
            }
            _ => panic!("Expected dictionary data"),
        };
        let declared_key_bits = key_type.byte_width() as u64 * 8;
        if dict_data.indices.bits_per_value != declared_key_bits {
            return Err(Error::invalid_input(format!(
                "dictionary indices use {} bits but the declared {} key type uses {} bits; the normalized dictionary has {} values",
                dict_data.indices.bits_per_value,
                key_type,
                declared_key_bits,
                dict_data.dictionary.num_values()
            )));
        }
        let num_dictionary_items = dict_data.dictionary.num_values() as u32;

        let encoded_indices = self.indices_encoder.encode(
            DataBlock::FixedWidth(dict_data.indices),
            key_type,
            buffer_index,
        )?;
        let encoded_items =
            self.items_encoder
                .encode(*dict_data.dictionary, value_type, buffer_index)?;

        let encoded = DataBlock::Dictionary(DictionaryDataBlock {
            dictionary: Box::new(encoded_items.data),
            indices: encoded_indices.data.as_fixed_width().unwrap(),
        });

        let encoding = ProtobufUtils::dict_encoding(
            encoded_indices.encoding,
            encoded_items.encoding,
            num_dictionary_items,
        );

        Ok(EncodedArray {
            data: encoded,
            encoding,
        })
    }
}

#[derive(Debug)]
pub struct DictionaryEncoder {
    indices_encoder: Box<dyn ArrayEncoder>,
    items_encoder: Box<dyn ArrayEncoder>,
}

impl DictionaryEncoder {
    pub fn new(
        indices_encoder: Box<dyn ArrayEncoder>,
        items_encoder: Box<dyn ArrayEncoder>,
    ) -> Self {
        Self {
            indices_encoder,
            items_encoder,
        }
    }
}

#[derive(Clone, Copy)]
struct IdentityBuildHasher;

impl BuildHasher for IdentityBuildHasher {
    type Hasher = IdentityHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        IdentityHasher(0)
    }
}

struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, _bytes: &[u8]) {
        unreachable!("IdentityHasher is only used with prehashed HashedStr keys")
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

#[derive(Clone, Copy)]
struct HashedStr<'a> {
    bytes: &'a [u8],
    hash: u64,
}

impl PartialEq for HashedStr<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.bytes == other.bytes
    }
}

impl Eq for HashedStr<'_> {}

impl Hash for HashedStr<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

#[inline]
fn intern_dict_item<'a>(
    st: &'a str,
    seed: u64,
    arr_hashmap: &mut HashMap<HashedStr<'a>, u8, IdentityBuildHasher>,
    dict_builder: &mut StringBuilder,
) -> u8 {
    let bytes = st.as_bytes();
    let key = HashedStr {
        bytes,
        hash: xxh3_64_with_seed(bytes, seed),
    };
    *arr_hashmap.entry(key).or_insert_with(|| {
        // Reserve 0 for nulls; dictionary items use indices 1..=255.
        let assigned = u8::try_from(dict_builder.len() + 1)
            .expect("DictionaryEncoder supports at most 255 distinct values");
        dict_builder.append_value(st);
        assigned
    })
}

fn encode_dict_indices_and_items(string_array: &StringArray) -> (ArrayRef, ArrayRef) {
    let len = string_array.len();
    let null_count = string_array.null_count();
    let non_null = len - null_count;

    // If there is an empty dictionary (empty array or all nulls), create the
    // dictionary with a single null element because decoding [] is not
    // currently supported by the binary decoder. Avoid allocating the map.
    if non_null == 0 {
        let array_dict_indices = Arc::new(UInt8Array::from(vec![0u8; len])) as ArrayRef;
        let array_dict_elements =
            Arc::new(StringArray::from(vec![Option::<&str>::None])) as ArrayRef;
        return (array_dict_indices, array_dict_elements);
    }

    // Dictionary indices are u8 with 0 reserved for nulls, so at most 255 distinct items.
    let init_dict_cap = non_null.min(u8::MAX as usize);
    let seed = RandomState::new().hash_one(0u64);
    let mut arr_hashmap: HashMap<HashedStr<'_>, u8, IdentityBuildHasher> =
        HashMap::with_capacity_and_hasher(init_dict_cap, IdentityBuildHasher);

    let mut dict_indices = Vec::with_capacity(len);
    let mut dict_builder = StringBuilder::with_capacity(init_dict_cap, 0);

    if null_count == 0 {
        for i in 0..len {
            let idx = intern_dict_item(
                string_array.value(i),
                seed,
                &mut arr_hashmap,
                &mut dict_builder,
            );
            dict_indices.push(idx);
        }
    } else {
        for value in string_array.iter() {
            match value {
                None => dict_indices.push(0),
                Some(st) => {
                    let idx = intern_dict_item(st, seed, &mut arr_hashmap, &mut dict_builder);
                    dict_indices.push(idx);
                }
            }
        }
    }

    let array_dict_indices = Arc::new(UInt8Array::from(dict_indices)) as ArrayRef;
    let array_dict_elements = Arc::new(dict_builder.finish()) as ArrayRef;

    (array_dict_indices, array_dict_elements)
}

impl ArrayEncoder for DictionaryEncoder {
    fn encode(
        &self,
        data: DataBlock,
        data_type: &DataType,
        buffer_index: &mut u32,
    ) -> Result<EncodedArray> {
        if !matches!(data_type, DataType::Utf8) {
            return Err(Error::invalid_input_source(
                format!(
                    "DictionaryEncoder only supports string arrays but got {}",
                    data_type
                )
                .into(),
            ));
        }
        // We only support string arrays for now
        let str_data = make_array(data.into_arrow(DataType::Utf8, false)?);

        let (index_array, items_array) = encode_dict_indices_and_items(str_data.as_string());
        let dict_size = items_array.len() as u32;
        let index_data = DataBlock::from(index_array);
        let items_data = DataBlock::from(items_array);

        let encoded_indices =
            self.indices_encoder
                .encode(index_data, &DataType::UInt8, buffer_index)?;

        let encoded_items = self
            .items_encoder
            .encode(items_data, &DataType::Utf8, buffer_index)?;

        let encoded_data = DataBlock::Dictionary(DictionaryDataBlock {
            indices: encoded_indices.data.as_fixed_width().unwrap(),
            dictionary: Box::new(encoded_items.data),
        });

        let encoding = ProtobufUtils::dict_encoding(
            encoded_indices.encoding,
            encoded_items.encoding,
            dict_size,
        );

        Ok(EncodedArray {
            data: encoded_data,
            encoding,
        })
    }
}

#[cfg(test)]
mod tests {

    use arrow_array::{Array, ArrayRef, DictionaryArray, StringArray, UInt8Array};
    use arrow_schema::{DataType, Field};
    use std::{collections::HashMap, sync::Arc, vec};

    use crate::testing::{
        TestCases, TestEncoding, check_basic_random_case, check_round_trip_encoding_of_data,
    };
    use rstest::rstest;

    use super::encode_dict_indices_and_items;

    // These tests cover the case where we opportunistically convert some (or all) pages of
    // a string column into dictionaries (and decode on read)

    #[test]
    fn test_encode_dict_nulls() {
        // Null entries in string arrays should be adjusted
        let string_array = Arc::new(StringArray::from(vec![
            None,
            Some("foo"),
            Some("bar"),
            Some("bar"),
            None,
            Some("foo"),
            None,
            None,
        ]));
        let (dict_indices, dict_items) = encode_dict_indices_and_items(&string_array);

        let expected_indices = Arc::new(UInt8Array::from(vec![0, 1, 2, 2, 0, 1, 0, 0])) as ArrayRef;
        let expected_items = Arc::new(StringArray::from(vec!["foo", "bar"])) as ArrayRef;
        assert_eq!(&dict_indices, &expected_indices);
        assert_eq!(&dict_items, &expected_items);
    }

    // These tests cover the case where the input is already dictionary encoded

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_random_dictionary_input(
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let dict_field = Field::new(
            "",
            DataType::Dictionary(Box::new(DataType::UInt16), Box::new(DataType::Utf8)),
            false,
        );
        check_basic_random_case(dict_field, encoding, page_size, use_slicing).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_simple_already_dictionary() {
        let values = StringArray::from_iter_values(["a", "bb", "ccc"]);
        let indices = UInt8Array::from(vec![0, 1, 2, 0, 1, 2, 0, 1, 2]);
        let dict_array = DictionaryArray::new(indices, Arc::new(values));

        let test_cases = TestCases::default()
            .with_range(0..2)
            .with_range(1..3)
            .with_range(2..4)
            .with_indices(vec![1])
            .with_indices(vec![2]);
        check_round_trip_encoding_of_data(vec![Arc::new(dict_array)], &test_cases, HashMap::new())
            .await;
    }

    #[test]
    fn test_encode_dict_empty() {
        let string_array = StringArray::from(Vec::<Option<&str>>::new());
        let (dict_indices, dict_items) = encode_dict_indices_and_items(&string_array);

        let expected_indices = Arc::new(UInt8Array::from(Vec::<u8>::new())) as ArrayRef;
        let expected_items = Arc::new(StringArray::from(vec![Option::<&str>::None])) as ArrayRef;
        assert_eq!(&dict_indices, &expected_indices);
        assert_eq!(&dict_items, &expected_items);
        assert_eq!(dict_items.data_type(), &DataType::Utf8);
    }

    #[test]
    fn test_encode_dict_all_nulls() {
        let string_array = StringArray::from(vec![Option::<&str>::None; 5]);
        let (dict_indices, dict_items) = encode_dict_indices_and_items(&string_array);

        let expected_indices = Arc::new(UInt8Array::from(vec![0, 0, 0, 0, 0])) as ArrayRef;
        let expected_items = Arc::new(StringArray::from(vec![Option::<&str>::None])) as ArrayRef;
        assert_eq!(&dict_indices, &expected_indices);
        assert_eq!(&dict_items, &expected_items);
        assert_eq!(dict_items.data_type(), &DataType::Utf8);
    }

    #[test]
    fn test_encode_dict_no_nulls() {
        let string_array = StringArray::from(vec!["beta", "alpha", "beta", "gamma", "alpha", ""]);
        let (dict_indices, dict_items) = encode_dict_indices_and_items(&string_array);

        let expected_indices = Arc::new(UInt8Array::from(vec![1, 2, 1, 3, 2, 4])) as ArrayRef;
        let expected_items =
            Arc::new(StringArray::from(vec!["beta", "alpha", "gamma", ""])) as ArrayRef;
        assert_eq!(&dict_indices, &expected_indices);
        assert_eq!(&dict_items, &expected_items);
        assert_eq!(dict_items.data_type(), &DataType::Utf8);
    }

    #[test]
    fn test_encode_dict_sliced() {
        let full_no_nulls = StringArray::from(vec!["skip", "b", "a", "b", "c", "skip2"]);
        let sliced_no_nulls = full_no_nulls.slice(1, 4);
        let (indices, items) = encode_dict_indices_and_items(&sliced_no_nulls);
        assert_eq!(
            &indices,
            &(Arc::new(UInt8Array::from(vec![1, 2, 1, 3])) as ArrayRef)
        );
        assert_eq!(
            &items,
            &(Arc::new(StringArray::from(vec!["b", "a", "c"])) as ArrayRef)
        );

        let full_with_nulls = StringArray::from(vec![
            Some("skip"),
            None,
            Some("x"),
            Some("y"),
            None,
            Some("x"),
            Some("skip2"),
        ]);
        let sliced_with_nulls = full_with_nulls.slice(1, 5);
        let (indices, items) = encode_dict_indices_and_items(&sliced_with_nulls);
        assert_eq!(
            &indices,
            &(Arc::new(UInt8Array::from(vec![0, 1, 2, 0, 1])) as ArrayRef)
        );
        assert_eq!(
            &items,
            &(Arc::new(StringArray::from(vec!["x", "y"])) as ArrayRef)
        );
    }

    #[test]
    fn test_encode_dict_mixed_unicode_and_long_strings() {
        let string_array = StringArray::from(vec![
            None,
            Some("alpha"),
            Some(""),
            Some("café"),
            Some("alpha"),
            None,
            Some("longer_string_over_16_bytes"),
            Some("short"),
            Some("café"),
            Some("longer_string_over_16_bytes"),
            Some(""),
        ]);
        let (dict_indices, dict_items) = encode_dict_indices_and_items(&string_array);

        let expected_indices =
            Arc::new(UInt8Array::from(vec![0, 1, 2, 3, 1, 0, 4, 5, 3, 4, 2])) as ArrayRef;
        let expected_items = Arc::new(StringArray::from(vec![
            "alpha",
            "",
            "café",
            "longer_string_over_16_bytes",
            "short",
        ])) as ArrayRef;
        assert_eq!(&dict_indices, &expected_indices);
        assert_eq!(&dict_items, &expected_items);
        assert_eq!(dict_items.data_type(), &DataType::Utf8);
    }

    #[test]
    fn test_encode_dict_255_distinct_items() {
        let values: Vec<String> = (0..255).map(|i| i.to_string()).collect();
        let mut refs: Vec<&str> = values.iter().map(String::as_str).collect();
        refs.push("254");
        let string_array = StringArray::from(refs);

        let (dict_indices, dict_items) = encode_dict_indices_and_items(&string_array);

        let mut expected: Vec<u8> = (1..=255).collect();
        expected.push(255);
        assert_eq!(
            &dict_indices,
            &(Arc::new(UInt8Array::from(expected)) as ArrayRef)
        );
        assert_eq!(
            &dict_items,
            &(Arc::new(StringArray::from(values)) as ArrayRef)
        );
        assert_eq!(dict_items.data_type(), &DataType::Utf8);
    }
}
