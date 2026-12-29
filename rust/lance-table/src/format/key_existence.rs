// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Key existence tracking for merge insert conflict detection.
//!
//! A merge insert records the join keys it inserted into a bloom filter, which
//! is carried in the transaction so a concurrent commit can detect whether it
//! inserted any of the same keys. The filter is serialized into the transaction
//! protobuf, so it lives at the table layer next to [`crate::format::pb`].

use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::format::pb_actions;
use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, DictionaryArray,
    FixedSizeBinaryArray, LargeBinaryArray, LargeListArray, LargeStringArray, ListArray,
    PrimitiveArray, RecordBatch, StringArray, StringViewArray, StructArray, types as arrow_types,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, TimeUnit};
use lance_core::Result;
use lance_core::datatypes::FieldId;
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::bloomfilter::sbbf::{Sbbf, SbbfBuilder};

// Default bloom filter config: 8192 items @ 0.00057 fpp -> 16KiB filter
pub const BLOOM_FILTER_DEFAULT_NUMBER_OF_ITEMS: u64 = 8192;
pub const BLOOM_FILTER_DEFAULT_PROBABILITY: f64 = 0.00057;

/// Key value for conflict detection.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum KeyValue {
    String(String),
    Int64(i64),
    UInt64(u64),
    Binary(Vec<u8>),
    List(Vec<Self>),
    Struct(Vec<Self>),
    Composite(Vec<Self>),
}

impl KeyValue {
    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::String(s) => s.as_bytes().to_vec(),
            Self::Int64(i) => i.to_le_bytes().to_vec(),
            Self::UInt64(u) => u.to_le_bytes().to_vec(),
            Self::Binary(b) => b.clone(),
            Self::List(values) | Self::Struct(values) | Self::Composite(values) => {
                let mut result = Vec::new();
                for value in values {
                    result.extend_from_slice(&value.to_bytes());
                    result.push(0);
                }
                result
            }
        }
    }

    pub fn hash_value(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.to_bytes().hash(&mut hasher);
        hasher.finish()
    }
}

/// Builder for KeyExistenceFilter using Split Block Bloom Filter.
#[derive(Debug, Clone)]
pub struct KeyExistenceFilterBuilder {
    sbbf: Sbbf,
    field_ids: Vec<FieldId>,
    item_count: usize,
}

impl KeyExistenceFilterBuilder {
    pub fn new(field_ids: Vec<FieldId>) -> Self {
        let sbbf = SbbfBuilder::new()
            .expected_items(BLOOM_FILTER_DEFAULT_NUMBER_OF_ITEMS)
            .false_positive_probability(BLOOM_FILTER_DEFAULT_PROBABILITY)
            .build()
            .expect("Failed to build SBBF");
        Self {
            sbbf,
            field_ids,
            item_count: 0,
        }
    }

    pub fn insert(&mut self, key: KeyValue) -> Result<()> {
        self.sbbf.insert(&key.to_bytes()[..]);
        self.item_count += 1;
        Ok(())
    }

    pub fn contains(&self, key: &KeyValue) -> bool {
        self.sbbf.check(&key.to_bytes()[..])
    }

    pub fn might_intersect(&self, other: &Self) -> Result<bool> {
        self.sbbf
            .might_intersect(&other.sbbf)
            .map_err(|e| lance_core::Error::invalid_input(e.to_string()))
    }

    pub fn field_ids(&self) -> &[FieldId] {
        &self.field_ids
    }

    pub fn estimated_size_bytes(&self) -> usize {
        self.sbbf.size_bytes()
    }

    pub fn len(&self) -> usize {
        self.item_count
    }

    pub fn is_empty(&self) -> bool {
        self.item_count == 0
    }

    pub fn build(&self) -> KeyExistenceFilter {
        KeyExistenceFilter {
            field_ids: self.field_ids.clone(),
            filter: FilterType::Bloom {
                bitmap: self.sbbf.to_bytes(),
                num_bits: (self.sbbf.size_bytes() as u32) * 8,
                number_of_items: BLOOM_FILTER_DEFAULT_NUMBER_OF_ITEMS,
                probability: BLOOM_FILTER_DEFAULT_PROBABILITY,
            },
        }
    }
}

impl From<&KeyExistenceFilterBuilder> for pb_actions::KeyExistenceFilter {
    fn from(builder: &KeyExistenceFilterBuilder) -> Self {
        Self {
            field_ids: builder.field_ids.iter().map(|id| id.get()).collect(),
            data: Some(pb_actions::key_existence_filter::Data::Bloom(
                pb_actions::BloomFilter {
                    bitmap: builder.sbbf.to_bytes(),
                    num_bits: (builder.sbbf.size_bytes() as u32) * 8,
                    number_of_items: BLOOM_FILTER_DEFAULT_NUMBER_OF_ITEMS,
                    probability: BLOOM_FILTER_DEFAULT_PROBABILITY,
                },
            )),
        }
    }
}

/// Filter type for key existence data.
#[derive(Debug, Clone, DeepSizeOf, PartialEq)]
pub enum FilterType {
    ExactSet(HashSet<u64>),
    Bloom {
        bitmap: Vec<u8>,
        num_bits: u32,
        number_of_items: u64,
        probability: f64,
    },
}

/// Tracks keys of inserted rows for conflict detection.
/// Only created when ON columns match the schema's unenforced primary key.
#[derive(Debug, Clone, DeepSizeOf, PartialEq)]
pub struct KeyExistenceFilter {
    pub field_ids: Vec<FieldId>,
    pub filter: FilterType,
}

enum ParsedKeyExistenceFilter<'a> {
    ExactSet(&'a HashSet<u64>),
    Bloom(Sbbf),
}

impl ParsedKeyExistenceFilter<'_> {
    fn might_contain(&self, key: &KeyValue) -> bool {
        self.might_contain_bytes(&key.to_bytes())
    }

    #[inline]
    fn might_contain_bytes(&self, bytes: &[u8]) -> bool {
        match self {
            Self::ExactSet(hashes) => {
                let mut hasher = DefaultHasher::new();
                bytes.hash(&mut hasher);
                hashes.contains(&hasher.finish())
            }
            Self::Bloom(sbbf) => sbbf.check(bytes),
        }
    }
}

enum DictionaryKeys<'a> {
    Int8(&'a DictionaryArray<arrow_types::Int8Type>),
    Int16(&'a DictionaryArray<arrow_types::Int16Type>),
    Int32(&'a DictionaryArray<arrow_types::Int32Type>),
    Int64(&'a DictionaryArray<arrow_types::Int64Type>),
    UInt8(&'a DictionaryArray<arrow_types::UInt8Type>),
    UInt16(&'a DictionaryArray<arrow_types::UInt16Type>),
    UInt32(&'a DictionaryArray<arrow_types::UInt32Type>),
    UInt64(&'a DictionaryArray<arrow_types::UInt64Type>),
}

impl DictionaryKeys<'_> {
    #[inline]
    fn key(&self, row_idx: usize) -> Option<usize> {
        match self {
            Self::Int8(dict) => dict.key(row_idx),
            Self::Int16(dict) => dict.key(row_idx),
            Self::Int32(dict) => dict.key(row_idx),
            Self::Int64(dict) => dict.key(row_idx),
            Self::UInt8(dict) => dict.key(row_idx),
            Self::UInt16(dict) => dict.key(row_idx),
            Self::UInt32(dict) => dict.key(row_idx),
            Self::UInt64(dict) => dict.key(row_idx),
        }
    }
}

/// Pre-resolved per-column encoder that hoists `DataType` dispatch and array
/// downcasts out of the row loop in [`KeyExistenceFilter::might_contain_columns`].
///
/// The emitted bytes must stay bit-for-bit identical to [`KeyValue::to_bytes`].
enum ColumnKeyEncoder<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
    Binary(&'a BinaryArray),
    LargeBinary(&'a LargeBinaryArray),
    BinaryView(&'a BinaryViewArray),
    FixedSizeBinary(&'a FixedSizeBinaryArray),
    Int8(&'a PrimitiveArray<arrow_types::Int8Type>),
    Int16(&'a PrimitiveArray<arrow_types::Int16Type>),
    Int32(&'a PrimitiveArray<arrow_types::Int32Type>),
    Int64(&'a PrimitiveArray<arrow_types::Int64Type>),
    UInt8(&'a PrimitiveArray<arrow_types::UInt8Type>),
    UInt16(&'a PrimitiveArray<arrow_types::UInt16Type>),
    UInt32(&'a PrimitiveArray<arrow_types::UInt32Type>),
    UInt64(&'a PrimitiveArray<arrow_types::UInt64Type>),
    Float16(&'a PrimitiveArray<arrow_types::Float16Type>),
    Float32(&'a PrimitiveArray<arrow_types::Float32Type>),
    Float64(&'a PrimitiveArray<arrow_types::Float64Type>),
    Boolean(&'a BooleanArray),
    Date32(&'a PrimitiveArray<arrow_types::Date32Type>),
    Date64(&'a PrimitiveArray<arrow_types::Date64Type>),
    Time32Second(&'a PrimitiveArray<arrow_types::Time32SecondType>),
    Time32Millisecond(&'a PrimitiveArray<arrow_types::Time32MillisecondType>),
    Time64Microsecond(&'a PrimitiveArray<arrow_types::Time64MicrosecondType>),
    Time64Nanosecond(&'a PrimitiveArray<arrow_types::Time64NanosecondType>),
    TimestampSecond(&'a PrimitiveArray<arrow_types::TimestampSecondType>),
    TimestampMillisecond(&'a PrimitiveArray<arrow_types::TimestampMillisecondType>),
    TimestampMicrosecond(&'a PrimitiveArray<arrow_types::TimestampMicrosecondType>),
    TimestampNanosecond(&'a PrimitiveArray<arrow_types::TimestampNanosecondType>),
    DurationSecond(&'a PrimitiveArray<arrow_types::DurationSecondType>),
    DurationMillisecond(&'a PrimitiveArray<arrow_types::DurationMillisecondType>),
    DurationMicrosecond(&'a PrimitiveArray<arrow_types::DurationMicrosecondType>),
    DurationNanosecond(&'a PrimitiveArray<arrow_types::DurationNanosecondType>),
    Decimal32(&'a PrimitiveArray<arrow_types::Decimal32Type>),
    Decimal64(&'a PrimitiveArray<arrow_types::Decimal64Type>),
    Decimal128(&'a PrimitiveArray<arrow_types::Decimal128Type>),
    Decimal256(&'a PrimitiveArray<arrow_types::Decimal256Type>),
    Dictionary {
        keys: DictionaryKeys<'a>,
        values: &'a dyn Array,
    },
    List(&'a ListArray),
    LargeList(&'a LargeListArray),
    Struct(&'a StructArray),
    Unsupported,
}

impl<'a> ColumnKeyEncoder<'a> {
    fn new(array: &'a dyn Array) -> Self {
        match array.data_type() {
            DataType::Utf8 => array
                .as_any()
                .downcast_ref::<StringArray>()
                .map_or(Self::Unsupported, Self::Utf8),
            DataType::LargeUtf8 => array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .map_or(Self::Unsupported, Self::LargeUtf8),
            DataType::Utf8View => array
                .as_any()
                .downcast_ref::<StringViewArray>()
                .map_or(Self::Unsupported, Self::Utf8View),
            DataType::Binary => array
                .as_any()
                .downcast_ref::<BinaryArray>()
                .map_or(Self::Unsupported, Self::Binary),
            DataType::LargeBinary => array
                .as_any()
                .downcast_ref::<LargeBinaryArray>()
                .map_or(Self::Unsupported, Self::LargeBinary),
            DataType::BinaryView => array
                .as_any()
                .downcast_ref::<BinaryViewArray>()
                .map_or(Self::Unsupported, Self::BinaryView),
            DataType::FixedSizeBinary(_) => Self::FixedSizeBinary(array.as_fixed_size_binary()),
            DataType::Int8 => Self::Int8(array.as_primitive()),
            DataType::Int16 => Self::Int16(array.as_primitive()),
            DataType::Int32 => Self::Int32(array.as_primitive()),
            DataType::Int64 => Self::Int64(array.as_primitive()),
            DataType::UInt8 => Self::UInt8(array.as_primitive()),
            DataType::UInt16 => Self::UInt16(array.as_primitive()),
            DataType::UInt32 => Self::UInt32(array.as_primitive()),
            DataType::UInt64 => Self::UInt64(array.as_primitive()),
            DataType::Float16 => Self::Float16(array.as_primitive()),
            DataType::Float32 => Self::Float32(array.as_primitive()),
            DataType::Float64 => Self::Float64(array.as_primitive()),
            DataType::Boolean => array
                .as_any()
                .downcast_ref::<BooleanArray>()
                .map_or(Self::Unsupported, Self::Boolean),
            DataType::Date32 => Self::Date32(array.as_primitive()),
            DataType::Date64 => Self::Date64(array.as_primitive()),
            DataType::Time32(TimeUnit::Second) => Self::Time32Second(array.as_primitive()),
            DataType::Time32(TimeUnit::Millisecond) => {
                Self::Time32Millisecond(array.as_primitive())
            }
            DataType::Time64(TimeUnit::Microsecond) => {
                Self::Time64Microsecond(array.as_primitive())
            }
            DataType::Time64(TimeUnit::Nanosecond) => Self::Time64Nanosecond(array.as_primitive()),
            DataType::Timestamp(TimeUnit::Second, _) => Self::TimestampSecond(array.as_primitive()),
            DataType::Timestamp(TimeUnit::Millisecond, _) => {
                Self::TimestampMillisecond(array.as_primitive())
            }
            DataType::Timestamp(TimeUnit::Microsecond, _) => {
                Self::TimestampMicrosecond(array.as_primitive())
            }
            DataType::Timestamp(TimeUnit::Nanosecond, _) => {
                Self::TimestampNanosecond(array.as_primitive())
            }
            DataType::Duration(TimeUnit::Second) => Self::DurationSecond(array.as_primitive()),
            DataType::Duration(TimeUnit::Millisecond) => {
                Self::DurationMillisecond(array.as_primitive())
            }
            DataType::Duration(TimeUnit::Microsecond) => {
                Self::DurationMicrosecond(array.as_primitive())
            }
            DataType::Duration(TimeUnit::Nanosecond) => {
                Self::DurationNanosecond(array.as_primitive())
            }
            DataType::Decimal32(_, _) => Self::Decimal32(array.as_primitive()),
            DataType::Decimal64(_, _) => Self::Decimal64(array.as_primitive()),
            DataType::Decimal128(_, _) => Self::Decimal128(array.as_primitive()),
            DataType::Decimal256(_, _) => Self::Decimal256(array.as_primitive()),
            DataType::Dictionary(key_type, _) => {
                macro_rules! build_dict {
                    ($key_type:ty, $variant:ident) => {{
                        let Some(dict) =
                            array.as_any().downcast_ref::<DictionaryArray<$key_type>>()
                        else {
                            return Self::Unsupported;
                        };
                        let values = dict.values().as_ref();
                        Self::Dictionary {
                            keys: DictionaryKeys::$variant(dict),
                            values,
                        }
                    }};
                }
                match key_type.as_ref() {
                    DataType::Int8 => build_dict!(arrow_types::Int8Type, Int8),
                    DataType::Int16 => build_dict!(arrow_types::Int16Type, Int16),
                    DataType::Int32 => build_dict!(arrow_types::Int32Type, Int32),
                    DataType::Int64 => build_dict!(arrow_types::Int64Type, Int64),
                    DataType::UInt8 => build_dict!(arrow_types::UInt8Type, UInt8),
                    DataType::UInt16 => build_dict!(arrow_types::UInt16Type, UInt16),
                    DataType::UInt32 => build_dict!(arrow_types::UInt32Type, UInt32),
                    DataType::UInt64 => build_dict!(arrow_types::UInt64Type, UInt64),
                    _ => Self::Unsupported,
                }
            }
            DataType::List(_) => array
                .as_any()
                .downcast_ref::<ListArray>()
                .map_or(Self::Unsupported, Self::List),
            DataType::LargeList(_) => array
                .as_any()
                .downcast_ref::<LargeListArray>()
                .map_or(Self::Unsupported, Self::LargeList),
            DataType::Struct(_) => array
                .as_any()
                .downcast_ref::<StructArray>()
                .map_or(Self::Unsupported, Self::Struct),
            _ => Self::Unsupported,
        }
    }

    #[inline]
    fn encode_into(&self, row_idx: usize, out: &mut Vec<u8>) -> bool {
        match self {
            Self::Utf8(arr) => out.extend_from_slice(arr.value(row_idx).as_bytes()),
            Self::LargeUtf8(arr) => out.extend_from_slice(arr.value(row_idx).as_bytes()),
            Self::Utf8View(arr) => out.extend_from_slice(arr.value(row_idx).as_bytes()),
            Self::Binary(arr) => out.extend_from_slice(arr.value(row_idx)),
            Self::LargeBinary(arr) => out.extend_from_slice(arr.value(row_idx)),
            Self::BinaryView(arr) => out.extend_from_slice(arr.value(row_idx)),
            Self::FixedSizeBinary(arr) => out.extend_from_slice(arr.value(row_idx)),
            Self::Int8(arr) => out.extend_from_slice(&(arr.value(row_idx) as i64).to_le_bytes()),
            Self::Int16(arr) => out.extend_from_slice(&(arr.value(row_idx) as i64).to_le_bytes()),
            Self::Int32(arr) => out.extend_from_slice(&(arr.value(row_idx) as i64).to_le_bytes()),
            Self::Int64(arr) => out.extend_from_slice(&arr.value(row_idx).to_le_bytes()),
            Self::UInt8(arr) => out.extend_from_slice(&(arr.value(row_idx) as u64).to_le_bytes()),
            Self::UInt16(arr) => out.extend_from_slice(&(arr.value(row_idx) as u64).to_le_bytes()),
            Self::UInt32(arr) => out.extend_from_slice(&(arr.value(row_idx) as u64).to_le_bytes()),
            Self::UInt64(arr) => out.extend_from_slice(&arr.value(row_idx).to_le_bytes()),
            Self::Float16(arr) => {
                let value = arr.value(row_idx);
                let bits = if value.to_f32() == 0.0 {
                    0u64
                } else {
                    value.to_bits() as u64
                };
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Self::Float32(arr) => {
                let value = arr.value(row_idx);
                let bits = if value == 0.0 {
                    0u64
                } else {
                    value.to_bits() as u64
                };
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Self::Float64(arr) => {
                let value = arr.value(row_idx);
                let bits = if value == 0.0 { 0u64 } else { value.to_bits() };
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Self::Boolean(arr) => out.extend_from_slice(&(arr.value(row_idx) as i64).to_le_bytes()),
            Self::Date32(arr) => out.extend_from_slice(&(arr.value(row_idx) as i64).to_le_bytes()),
            Self::Date64(arr) => out.extend_from_slice(&arr.value(row_idx).to_le_bytes()),
            Self::Time32Second(arr) => {
                out.extend_from_slice(&(arr.value(row_idx) as i64).to_le_bytes())
            }
            Self::Time32Millisecond(arr) => {
                out.extend_from_slice(&(arr.value(row_idx) as i64).to_le_bytes())
            }
            Self::Time64Microsecond(arr) => {
                out.extend_from_slice(&arr.value(row_idx).to_le_bytes())
            }
            Self::Time64Nanosecond(arr) => out.extend_from_slice(&arr.value(row_idx).to_le_bytes()),
            Self::TimestampSecond(arr) => out.extend_from_slice(&arr.value(row_idx).to_le_bytes()),
            Self::TimestampMillisecond(arr) => {
                out.extend_from_slice(&arr.value(row_idx).to_le_bytes())
            }
            Self::TimestampMicrosecond(arr) => {
                out.extend_from_slice(&arr.value(row_idx).to_le_bytes())
            }
            Self::TimestampNanosecond(arr) => {
                out.extend_from_slice(&arr.value(row_idx).to_le_bytes())
            }
            Self::DurationSecond(arr) => out.extend_from_slice(&arr.value(row_idx).to_le_bytes()),
            Self::DurationMillisecond(arr) => {
                out.extend_from_slice(&arr.value(row_idx).to_le_bytes())
            }
            Self::DurationMicrosecond(arr) => {
                out.extend_from_slice(&arr.value(row_idx).to_le_bytes())
            }
            Self::DurationNanosecond(arr) => {
                out.extend_from_slice(&arr.value(row_idx).to_le_bytes())
            }
            Self::Decimal32(arr) => out.extend_from_slice(&arr.value(row_idx).to_le_bytes()),
            Self::Decimal64(arr) => out.extend_from_slice(&arr.value(row_idx).to_le_bytes()),
            Self::Decimal128(arr) => out.extend_from_slice(&arr.value(row_idx).to_le_bytes()),
            Self::Decimal256(arr) => out.extend_from_slice(&arr.value(row_idx).to_le_bytes()),
            Self::Dictionary { keys, values } => {
                let Some(value_idx) = keys.key(row_idx) else {
                    return false;
                };
                if values.is_null(value_idx) {
                    return false;
                }
                return Self::new(*values).encode_into(value_idx, out);
            }
            Self::List(list_array) => {
                let offsets = list_array.value_offsets();
                let start = offsets[row_idx] as usize;
                let end = offsets[row_idx + 1] as usize;
                if start == end {
                    return true;
                }
                let values = list_array.values().as_ref();
                let encoder = Self::new(values);
                for idx in start..end {
                    if values.is_null(idx) || !encoder.encode_into(idx, out) {
                        return false;
                    }
                    out.push(0);
                }
            }
            Self::LargeList(list_array) => {
                let offsets = list_array.value_offsets();
                let start = offsets[row_idx] as usize;
                let end = offsets[row_idx + 1] as usize;
                if start == end {
                    return true;
                }
                let values = list_array.values().as_ref();
                let encoder = Self::new(values);
                for idx in start..end {
                    if values.is_null(idx) || !encoder.encode_into(idx, out) {
                        return false;
                    }
                    out.push(0);
                }
            }
            Self::Struct(struct_array) => {
                for i in 0..struct_array.num_columns() {
                    let child = struct_array.column(i).as_ref();
                    if child.is_null(row_idx) || !Self::new(child).encode_into(row_idx, out) {
                        return false;
                    }
                    out.push(0);
                }
            }
            Self::Unsupported => return false,
        }
        true
    }

    #[inline]
    fn check_single_row(
        &self,
        row_idx: usize,
        parsed: &ParsedKeyExistenceFilter<'_>,
        scratch: &mut Vec<u8>,
    ) -> Option<bool> {
        let hit = match self {
            Self::Utf8(arr) => parsed.might_contain_bytes(arr.value(row_idx).as_bytes()),
            Self::LargeUtf8(arr) => parsed.might_contain_bytes(arr.value(row_idx).as_bytes()),
            Self::Utf8View(arr) => parsed.might_contain_bytes(arr.value(row_idx).as_bytes()),
            Self::Binary(arr) => parsed.might_contain_bytes(arr.value(row_idx)),
            Self::LargeBinary(arr) => parsed.might_contain_bytes(arr.value(row_idx)),
            Self::BinaryView(arr) => parsed.might_contain_bytes(arr.value(row_idx)),
            Self::FixedSizeBinary(arr) => parsed.might_contain_bytes(arr.value(row_idx)),
            Self::Int8(arr) => {
                parsed.might_contain_bytes(&(arr.value(row_idx) as i64).to_le_bytes())
            }
            Self::Int16(arr) => {
                parsed.might_contain_bytes(&(arr.value(row_idx) as i64).to_le_bytes())
            }
            Self::Int32(arr) => {
                parsed.might_contain_bytes(&(arr.value(row_idx) as i64).to_le_bytes())
            }
            Self::Int64(arr) => parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes()),
            Self::UInt8(arr) => {
                parsed.might_contain_bytes(&(arr.value(row_idx) as u64).to_le_bytes())
            }
            Self::UInt16(arr) => {
                parsed.might_contain_bytes(&(arr.value(row_idx) as u64).to_le_bytes())
            }
            Self::UInt32(arr) => {
                parsed.might_contain_bytes(&(arr.value(row_idx) as u64).to_le_bytes())
            }
            Self::UInt64(arr) => parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes()),
            Self::Float16(arr) => {
                let value = arr.value(row_idx);
                let bits = if value.to_f32() == 0.0 {
                    0u64
                } else {
                    value.to_bits() as u64
                };
                parsed.might_contain_bytes(&bits.to_le_bytes())
            }
            Self::Float32(arr) => {
                let value = arr.value(row_idx);
                let bits = if value == 0.0 {
                    0u64
                } else {
                    value.to_bits() as u64
                };
                parsed.might_contain_bytes(&bits.to_le_bytes())
            }
            Self::Float64(arr) => {
                let value = arr.value(row_idx);
                let bits = if value == 0.0 { 0u64 } else { value.to_bits() };
                parsed.might_contain_bytes(&bits.to_le_bytes())
            }
            Self::Boolean(arr) => {
                parsed.might_contain_bytes(&(arr.value(row_idx) as i64).to_le_bytes())
            }
            Self::Date32(arr) => {
                parsed.might_contain_bytes(&(arr.value(row_idx) as i64).to_le_bytes())
            }
            Self::Date64(arr) => parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes()),
            Self::Time32Second(arr) => {
                parsed.might_contain_bytes(&(arr.value(row_idx) as i64).to_le_bytes())
            }
            Self::Time32Millisecond(arr) => {
                parsed.might_contain_bytes(&(arr.value(row_idx) as i64).to_le_bytes())
            }
            Self::Time64Microsecond(arr) => {
                parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes())
            }
            Self::Time64Nanosecond(arr) => {
                parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes())
            }
            Self::TimestampSecond(arr) => {
                parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes())
            }
            Self::TimestampMillisecond(arr) => {
                parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes())
            }
            Self::TimestampMicrosecond(arr) => {
                parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes())
            }
            Self::TimestampNanosecond(arr) => {
                parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes())
            }
            Self::DurationSecond(arr) => {
                parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes())
            }
            Self::DurationMillisecond(arr) => {
                parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes())
            }
            Self::DurationMicrosecond(arr) => {
                parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes())
            }
            Self::DurationNanosecond(arr) => {
                parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes())
            }
            Self::Decimal32(arr) => parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes()),
            Self::Decimal64(arr) => parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes()),
            Self::Decimal128(arr) => parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes()),
            Self::Decimal256(arr) => parsed.might_contain_bytes(&arr.value(row_idx).to_le_bytes()),
            Self::Dictionary { keys, values } => {
                let value_idx = keys.key(row_idx)?;
                if values.is_null(value_idx) {
                    return None;
                }
                return Self::new(*values).check_single_row(value_idx, parsed, scratch);
            }
            Self::List { .. } | Self::LargeList { .. } | Self::Struct { .. } => {
                scratch.clear();
                if !self.encode_into(row_idx, scratch) {
                    return None;
                }
                parsed.might_contain_bytes(scratch)
            }
            Self::Unsupported => return None,
        };
        Some(hit)
    }

    fn check_single_column(
        &self,
        num_rows: usize,
        nulls: Option<&NullBuffer>,
        parsed: &ParsedKeyExistenceFilter<'_>,
        data_type: &DataType,
    ) -> Result<Vec<bool>> {
        let mut present = Vec::with_capacity(num_rows);

        macro_rules! run_bytes {
            ($get_bytes:expr) => {{
                match (parsed, nulls) {
                    (ParsedKeyExistenceFilter::Bloom(sbbf), None) => {
                        for row_idx in 0..num_rows {
                            let bytes = $get_bytes(row_idx);
                            let slice: &[u8] = bytes.as_ref();
                            present.push(sbbf.check(slice));
                        }
                    }
                    (ParsedKeyExistenceFilter::Bloom(sbbf), Some(nulls)) => {
                        for row_idx in 0..num_rows {
                            if nulls.is_null(row_idx) {
                                present.push(false);
                                continue;
                            }
                            let bytes = $get_bytes(row_idx);
                            let slice: &[u8] = bytes.as_ref();
                            present.push(sbbf.check(slice));
                        }
                    }
                    (ParsedKeyExistenceFilter::ExactSet(hashes), None) => {
                        for row_idx in 0..num_rows {
                            let bytes = $get_bytes(row_idx);
                            let slice: &[u8] = bytes.as_ref();
                            let mut hasher = DefaultHasher::new();
                            slice.hash(&mut hasher);
                            present.push(hashes.contains(&hasher.finish()));
                        }
                    }
                    (ParsedKeyExistenceFilter::ExactSet(hashes), Some(nulls)) => {
                        for row_idx in 0..num_rows {
                            if nulls.is_null(row_idx) {
                                present.push(false);
                                continue;
                            }
                            let bytes = $get_bytes(row_idx);
                            let slice: &[u8] = bytes.as_ref();
                            let mut hasher = DefaultHasher::new();
                            slice.hash(&mut hasher);
                            present.push(hashes.contains(&hasher.finish()));
                        }
                    }
                }
            }};
        }

        match self {
            Self::Utf8(arr) => run_bytes!(|row_idx| arr.value(row_idx).as_bytes()),
            Self::LargeUtf8(arr) => run_bytes!(|row_idx| arr.value(row_idx).as_bytes()),
            Self::Utf8View(arr) => run_bytes!(|row_idx| arr.value(row_idx).as_bytes()),
            Self::Binary(arr) => run_bytes!(|row_idx| arr.value(row_idx)),
            Self::LargeBinary(arr) => run_bytes!(|row_idx| arr.value(row_idx)),
            Self::BinaryView(arr) => run_bytes!(|row_idx| arr.value(row_idx)),
            Self::FixedSizeBinary(arr) => run_bytes!(|row_idx| arr.value(row_idx)),
            Self::Int8(arr) => run_bytes!(|row_idx| (arr.value(row_idx) as i64).to_le_bytes()),
            Self::Int16(arr) => run_bytes!(|row_idx| (arr.value(row_idx) as i64).to_le_bytes()),
            Self::Int32(arr) => run_bytes!(|row_idx| (arr.value(row_idx) as i64).to_le_bytes()),
            Self::Int64(arr) => run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes()),
            Self::UInt8(arr) => run_bytes!(|row_idx| (arr.value(row_idx) as u64).to_le_bytes()),
            Self::UInt16(arr) => run_bytes!(|row_idx| (arr.value(row_idx) as u64).to_le_bytes()),
            Self::UInt32(arr) => run_bytes!(|row_idx| (arr.value(row_idx) as u64).to_le_bytes()),
            Self::UInt64(arr) => run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes()),
            Self::Float16(arr) => run_bytes!(|row_idx| {
                let value = arr.value(row_idx);
                let bits = if value.to_f32() == 0.0 {
                    0u64
                } else {
                    value.to_bits() as u64
                };
                bits.to_le_bytes()
            }),
            Self::Float32(arr) => run_bytes!(|row_idx| {
                let value = arr.value(row_idx);
                let bits = if value == 0.0 {
                    0u64
                } else {
                    value.to_bits() as u64
                };
                bits.to_le_bytes()
            }),
            Self::Float64(arr) => run_bytes!(|row_idx| {
                let value = arr.value(row_idx);
                let bits = if value == 0.0 { 0u64 } else { value.to_bits() };
                bits.to_le_bytes()
            }),
            Self::Boolean(arr) => run_bytes!(|row_idx| (arr.value(row_idx) as i64).to_le_bytes()),
            Self::Date32(arr) => run_bytes!(|row_idx| (arr.value(row_idx) as i64).to_le_bytes()),
            Self::Date64(arr) => run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes()),
            Self::Time32Second(arr) => {
                run_bytes!(|row_idx| (arr.value(row_idx) as i64).to_le_bytes())
            }
            Self::Time32Millisecond(arr) => {
                run_bytes!(|row_idx| (arr.value(row_idx) as i64).to_le_bytes())
            }
            Self::Time64Microsecond(arr) => run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes()),
            Self::Time64Nanosecond(arr) => run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes()),
            Self::TimestampSecond(arr) => run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes()),
            Self::TimestampMillisecond(arr) => {
                run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes())
            }
            Self::TimestampMicrosecond(arr) => {
                run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes())
            }
            Self::TimestampNanosecond(arr) => {
                run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes())
            }
            Self::DurationSecond(arr) => run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes()),
            Self::DurationMillisecond(arr) => {
                run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes())
            }
            Self::DurationMicrosecond(arr) => {
                run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes())
            }
            Self::DurationNanosecond(arr) => {
                run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes())
            }
            Self::Decimal32(arr) => run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes()),
            Self::Decimal64(arr) => run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes()),
            Self::Decimal128(arr) => run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes()),
            Self::Decimal256(arr) => run_bytes!(|row_idx| arr.value(row_idx).to_le_bytes()),
            Self::Dictionary { .. }
            | Self::List { .. }
            | Self::LargeList { .. }
            | Self::Struct { .. }
            | Self::Unsupported => {
                let mut scratch = Vec::new();
                for row_idx in 0..num_rows {
                    if nulls.is_some_and(|nulls| nulls.is_null(row_idx)) {
                        present.push(false);
                        continue;
                    }
                    let Some(hit) = self.check_single_row(row_idx, parsed, &mut scratch) else {
                        return Err(unsupported_key_error(data_type, row_idx));
                    };
                    present.push(hit);
                }
            }
        }
        Ok(present)
    }
}

fn unsupported_key_error(data_type: &DataType, row_idx: usize) -> lance_core::Error {
    lance_core::Error::invalid_input(format!(
        "might_contain: unsupported key type {data_type} at row {row_idx}"
    ))
}

impl KeyExistenceFilter {
    pub fn from_bloom_filter(bloom: &KeyExistenceFilterBuilder) -> Self {
        bloom.build()
    }

    /// Validate the filter data before exposing it through the Python bridge.
    pub fn validate(&self) -> Result<()> {
        self.parse().map(|_| ())
    }

    fn parse(&self) -> Result<ParsedKeyExistenceFilter<'_>> {
        match &self.filter {
            FilterType::ExactSet(hashes) => Ok(ParsedKeyExistenceFilter::ExactSet(hashes)),
            FilterType::Bloom { bitmap, .. } => {
                // `Sbbf::new` also rejects empty bitsets, but check here first to
                // report a message specific to the inserted_rows_filter payload.
                if bitmap.is_empty() {
                    return Err(lance_core::Error::invalid_input(
                        "inserted_rows_filter bloom bitmap must not be empty",
                    ));
                }
                let sbbf = Sbbf::new(bitmap).map_err(|err| {
                    lance_core::Error::invalid_input(format!(
                        "inserted_rows_filter bloom bitmap is invalid: {err}"
                    ))
                })?;
                Ok(ParsedKeyExistenceFilter::Bloom(sbbf))
            }
        }
    }

    /// Check if two filters intersect. Returns (has_intersection, might_be_false_positive).
    /// Errors if bloom filter configs don't match.
    pub fn intersects(&self, other: &Self) -> Result<(bool, bool)> {
        match (&self.filter, &other.filter) {
            (FilterType::ExactSet(a), FilterType::ExactSet(b)) => {
                Ok((a.iter().any(|h| b.contains(h)), false))
            }
            (FilterType::ExactSet(_), FilterType::Bloom { .. })
            | (FilterType::Bloom { .. }, FilterType::ExactSet(_)) => {
                // Can't compare different hash schemes, assume intersection
                Ok((true, true))
            }
            (
                FilterType::Bloom {
                    bitmap: a_bits,
                    number_of_items: a_num_items,
                    probability: a_prob,
                    ..
                },
                FilterType::Bloom {
                    bitmap: b_bits,
                    number_of_items: b_num_items,
                    probability: b_prob,
                    ..
                },
            ) => {
                if a_num_items != b_num_items || (a_prob - b_prob).abs() > f64::EPSILON {
                    return Err(lance_core::Error::invalid_input(format!(
                        "Bloom filter config mismatch: ({}, {}) vs ({}, {})",
                        a_num_items, a_prob, b_num_items, b_prob
                    )));
                }
                let has = Sbbf::bytes_might_intersect(a_bits, b_bits)
                    .map_err(|e| lance_core::Error::invalid_input(e.to_string()))?;
                Ok((has, has))
            }
        }
    }

    /// Whether `key` might have been recorded in this filter.
    ///
    /// Exact sets compare hashed keys, so a different key with the same hash
    /// also matches. Bloom filters never return a false negative, but they can
    /// return a false positive.
    pub fn might_contain(&self, key: &KeyValue) -> Result<bool> {
        Ok(self.parse()?.might_contain(key))
    }

    /// Check one key per row. `columns` are in `field_ids` order.
    ///
    /// A null in any key column is reported as absent. Pass each column with
    /// its key field's type: integers of any width match, but a float of
    /// another width, a time of another unit or a decimal of another scale
    /// encodes another key.
    pub fn might_contain_columns(&self, columns: &[ArrayRef]) -> Result<Vec<bool>> {
        if columns.is_empty() {
            return Err(lance_core::Error::invalid_input(
                "might_contain requires at least one key column".to_string(),
            ));
        }
        if columns.len() != self.field_ids.len() {
            return Err(lance_core::Error::invalid_input(format!(
                "might_contain expected {} key column(s) for field ids {:?}, got {}",
                self.field_ids.len(),
                self.field_ids,
                columns.len()
            )));
        }
        let num_rows = columns[0].len();
        if columns.iter().any(|column| column.len() != num_rows) {
            return Err(lance_core::Error::invalid_input(
                "might_contain columns must have the same number of rows".to_string(),
            ));
        }

        // Parse the bloom filter once for the whole batch instead of rebuilding
        // it for every row.
        let parsed = self.parse()?;
        if num_rows == 0 {
            return Ok(Vec::new());
        }

        if columns.len() == 1 {
            let column = &columns[0];
            // Logical nulls also cover a dictionary key that points at a null value.
            let nulls = column.logical_nulls();
            let encoder = ColumnKeyEncoder::new(column.as_ref());
            return encoder.check_single_column(
                num_rows,
                nulls.as_ref(),
                &parsed,
                column.data_type(),
            );
        }

        // Logical nulls also cover a dictionary key that points at a null value.
        let nulls: Vec<_> = columns
            .iter()
            .map(|column| column.logical_nulls())
            .collect();
        let any_nulls = nulls.iter().any(Option::is_some);
        let encoders: Vec<_> = columns
            .iter()
            .map(|column| ColumnKeyEncoder::new(column.as_ref()))
            .collect();

        let mut scratch = Vec::new();
        let mut present = Vec::with_capacity(num_rows);
        for row_idx in 0..num_rows {
            if any_nulls
                && nulls
                    .iter()
                    .any(|nulls| nulls.as_ref().is_some_and(|nulls| nulls.is_null(row_idx)))
            {
                present.push(false);
                continue;
            }
            scratch.clear();
            for (col_idx, encoder) in encoders.iter().enumerate() {
                if !encoder.encode_into(row_idx, &mut scratch) {
                    return Err(unsupported_key_error(columns[col_idx].data_type(), row_idx));
                }
                scratch.push(0);
            }
            present.push(parsed.might_contain_bytes(&scratch));
        }
        Ok(present)
    }
}

impl From<&KeyExistenceFilter> for pb_actions::KeyExistenceFilter {
    fn from(filter: &KeyExistenceFilter) -> Self {
        match &filter.filter {
            FilterType::ExactSet(hashes) => Self {
                field_ids: filter.field_ids.iter().map(|id| id.get()).collect(),
                data: Some(pb_actions::key_existence_filter::Data::Exact(
                    pb_actions::ExactKeySetFilter {
                        key_hashes: hashes.iter().copied().collect(),
                    },
                )),
            },
            FilterType::Bloom {
                bitmap,
                num_bits,
                number_of_items,
                probability,
            } => Self {
                field_ids: filter.field_ids.iter().map(|id| id.get()).collect(),
                data: Some(pb_actions::key_existence_filter::Data::Bloom(
                    pb_actions::BloomFilter {
                        bitmap: bitmap.clone(),
                        num_bits: *num_bits,
                        number_of_items: *number_of_items,
                        probability: *probability,
                    },
                )),
            },
        }
    }
}

impl TryFrom<&pb_actions::KeyExistenceFilter> for KeyExistenceFilter {
    type Error = lance_core::Error;

    fn try_from(message: &pb_actions::KeyExistenceFilter) -> Result<Self> {
        let filter = match message.data.as_ref() {
            Some(pb_actions::key_existence_filter::Data::Exact(exact)) => {
                FilterType::ExactSet(exact.key_hashes.iter().copied().collect())
            }
            Some(pb_actions::key_existence_filter::Data::Bloom(b)) => {
                // Use defaults for backwards compatibility
                let number_of_items = if b.number_of_items == 0 {
                    BLOOM_FILTER_DEFAULT_NUMBER_OF_ITEMS
                } else {
                    b.number_of_items
                };
                let probability = if b.probability == 0.0 {
                    BLOOM_FILTER_DEFAULT_PROBABILITY
                } else {
                    b.probability
                };
                FilterType::Bloom {
                    bitmap: b.bitmap.clone(),
                    num_bits: b.num_bits,
                    number_of_items,
                    probability,
                }
            }
            None => FilterType::ExactSet(HashSet::new()),
        };
        Ok(Self {
            field_ids: message
                .field_ids
                .iter()
                .map(|id| FieldId::from(*id))
                .collect(),
            filter,
        })
    }
}

/// Extract key value from a batch row. Returns None if null or unsupported type.
pub fn extract_key_value_from_batch(
    batch: &RecordBatch,
    row_idx: usize,
    on_columns: &[String],
) -> Option<KeyValue> {
    let mut parts: Vec<KeyValue> = Vec::with_capacity(on_columns.len());

    for col_name in on_columns {
        let (col_idx, _) = batch.schema().column_with_name(col_name)?;
        let column = batch.column(col_idx);

        if column.is_null(row_idx) {
            return None;
        }

        let key_part = extract_key_value(column, row_idx)?;
        parts.push(key_part);
    }

    if parts.is_empty() {
        None
    } else if parts.len() == 1 {
        Some(parts.into_iter().next().unwrap())
    } else {
        Some(KeyValue::Composite(parts))
    }
}

fn extract_key_value(array: &dyn Array, row_idx: usize) -> Option<KeyValue> {
    let v = match array.data_type() {
        DataType::Utf8 => {
            let arr = array.as_any().downcast_ref::<StringArray>()?;
            KeyValue::String(arr.value(row_idx).to_string())
        }
        DataType::LargeUtf8 => {
            let arr = array.as_any().downcast_ref::<LargeStringArray>()?;
            KeyValue::String(arr.value(row_idx).to_string())
        }
        DataType::Utf8View => {
            let arr = array.as_any().downcast_ref::<StringViewArray>()?;
            KeyValue::String(arr.value(row_idx).to_string())
        }
        DataType::UInt64 => {
            let arr = array.as_primitive::<arrow_array::types::UInt64Type>();
            KeyValue::UInt64(arr.value(row_idx))
        }
        DataType::Int64 => {
            let arr = array.as_primitive::<arrow_array::types::Int64Type>();
            KeyValue::Int64(arr.value(row_idx))
        }
        DataType::UInt32 => {
            let arr = array.as_primitive::<arrow_array::types::UInt32Type>();
            KeyValue::UInt64(arr.value(row_idx) as u64)
        }
        DataType::Int32 => {
            let arr = array.as_primitive::<arrow_array::types::Int32Type>();
            KeyValue::Int64(arr.value(row_idx) as i64)
        }
        // The other primary key types map onto the existing variants: widened
        // integers, IEEE bit patterns, or raw bytes. A column's width, unit and
        // scale are fixed, so keys the merge join tells apart get different
        // bytes, and a view type shares the variant of its plain type. A type
        // that falls through to `None`, such as FixedSizeList, leaves the
        // inserted-rows filter empty, and then concurrent inserts of the same
        // key do not conflict.
        DataType::Int8 => {
            let arr = array.as_primitive::<arrow_array::types::Int8Type>();
            KeyValue::Int64(arr.value(row_idx) as i64)
        }
        DataType::Int16 => {
            let arr = array.as_primitive::<arrow_array::types::Int16Type>();
            KeyValue::Int64(arr.value(row_idx) as i64)
        }
        DataType::UInt8 => {
            let arr = array.as_primitive::<arrow_array::types::UInt8Type>();
            KeyValue::UInt64(arr.value(row_idx) as u64)
        }
        DataType::UInt16 => {
            let arr = array.as_primitive::<arrow_array::types::UInt16Type>();
            KeyValue::UInt64(arr.value(row_idx) as u64)
        }
        // The merge join treats -0.0 and 0.0 as the same key, so both zeros
        // share one encoding.
        DataType::Float16 => {
            let value = array
                .as_primitive::<arrow_array::types::Float16Type>()
                .value(row_idx);
            KeyValue::UInt64(if value.to_f32() == 0.0 {
                0
            } else {
                value.to_bits() as u64
            })
        }
        DataType::Float32 => {
            let value = array
                .as_primitive::<arrow_array::types::Float32Type>()
                .value(row_idx);
            KeyValue::UInt64(if value == 0.0 {
                0
            } else {
                value.to_bits() as u64
            })
        }
        DataType::Float64 => {
            let value = array
                .as_primitive::<arrow_array::types::Float64Type>()
                .value(row_idx);
            KeyValue::UInt64(if value == 0.0 { 0 } else { value.to_bits() })
        }
        DataType::Boolean => {
            let arr = array.as_any().downcast_ref::<BooleanArray>()?;
            KeyValue::Int64(arr.value(row_idx) as i64)
        }
        DataType::Date32 => {
            let arr = array.as_primitive::<arrow_array::types::Date32Type>();
            KeyValue::Int64(arr.value(row_idx) as i64)
        }
        DataType::Date64 => {
            let arr = array.as_primitive::<arrow_array::types::Date64Type>();
            KeyValue::Int64(arr.value(row_idx))
        }
        DataType::Time32(TimeUnit::Second) => {
            let arr = array.as_primitive::<arrow_array::types::Time32SecondType>();
            KeyValue::Int64(arr.value(row_idx) as i64)
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            let arr = array.as_primitive::<arrow_array::types::Time32MillisecondType>();
            KeyValue::Int64(arr.value(row_idx) as i64)
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            let arr = array.as_primitive::<arrow_array::types::Time64MicrosecondType>();
            KeyValue::Int64(arr.value(row_idx))
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            let arr = array.as_primitive::<arrow_array::types::Time64NanosecondType>();
            KeyValue::Int64(arr.value(row_idx))
        }
        DataType::Timestamp(unit, _) => {
            // A column's unit is fixed, so the raw instant value
            // distinguishes keys.
            let value = match unit {
                TimeUnit::Second => array
                    .as_primitive::<arrow_array::types::TimestampSecondType>()
                    .value(row_idx),
                TimeUnit::Millisecond => array
                    .as_primitive::<arrow_array::types::TimestampMillisecondType>()
                    .value(row_idx),
                TimeUnit::Microsecond => array
                    .as_primitive::<arrow_array::types::TimestampMicrosecondType>()
                    .value(row_idx),
                TimeUnit::Nanosecond => array
                    .as_primitive::<arrow_array::types::TimestampNanosecondType>()
                    .value(row_idx),
            };
            KeyValue::Int64(value)
        }
        DataType::Duration(unit) => {
            let value = match unit {
                TimeUnit::Second => array
                    .as_primitive::<arrow_array::types::DurationSecondType>()
                    .value(row_idx),
                TimeUnit::Millisecond => array
                    .as_primitive::<arrow_array::types::DurationMillisecondType>()
                    .value(row_idx),
                TimeUnit::Microsecond => array
                    .as_primitive::<arrow_array::types::DurationMicrosecondType>()
                    .value(row_idx),
                TimeUnit::Nanosecond => array
                    .as_primitive::<arrow_array::types::DurationNanosecondType>()
                    .value(row_idx),
            };
            KeyValue::Int64(value)
        }
        DataType::Binary => {
            let arr = array.as_any().downcast_ref::<BinaryArray>()?;
            KeyValue::Binary(arr.value(row_idx).to_vec())
        }
        DataType::LargeBinary => {
            let arr = array.as_any().downcast_ref::<LargeBinaryArray>()?;
            KeyValue::Binary(arr.value(row_idx).to_vec())
        }
        DataType::BinaryView => {
            let arr = array.as_any().downcast_ref::<BinaryViewArray>()?;
            KeyValue::Binary(arr.value(row_idx).to_vec())
        }
        DataType::FixedSizeBinary(_) => {
            let arr = array.as_fixed_size_binary();
            KeyValue::Binary(arr.value(row_idx).to_vec())
        }
        DataType::Decimal32(_, _) => {
            let arr = array.as_primitive::<arrow_array::types::Decimal32Type>();
            KeyValue::Binary(arr.value(row_idx).to_le_bytes().to_vec())
        }
        DataType::Decimal64(_, _) => {
            let arr = array.as_primitive::<arrow_array::types::Decimal64Type>();
            KeyValue::Binary(arr.value(row_idx).to_le_bytes().to_vec())
        }
        DataType::Decimal128(_, _) => {
            let arr = array.as_primitive::<arrow_array::types::Decimal128Type>();
            KeyValue::Binary(arr.value(row_idx).to_le_bytes().to_vec())
        }
        DataType::Decimal256(_, _) => {
            let arr = array.as_primitive::<arrow_array::types::Decimal256Type>();
            KeyValue::Binary(arr.value(row_idx).to_le_bytes().to_vec())
        }
        DataType::Dictionary(key_type, _) => {
            macro_rules! dictionary_value {
                ($key_type:ty) => {{
                    let dict = array
                        .as_any()
                        .downcast_ref::<DictionaryArray<$key_type>>()?;
                    let value_idx = dict.key(row_idx)?;
                    let values = dict.values();
                    // A non-null dictionary key can still reference a null
                    // value; without this check every such entry would hash
                    // as its type's default value.
                    if values.is_null(value_idx) {
                        return None;
                    }
                    extract_key_value(values.as_ref(), value_idx)?
                }};
            }
            match key_type.as_ref() {
                DataType::Int8 => dictionary_value!(arrow_array::types::Int8Type),
                DataType::Int16 => dictionary_value!(arrow_array::types::Int16Type),
                DataType::Int32 => dictionary_value!(arrow_array::types::Int32Type),
                DataType::Int64 => dictionary_value!(arrow_array::types::Int64Type),
                DataType::UInt8 => dictionary_value!(arrow_array::types::UInt8Type),
                DataType::UInt16 => dictionary_value!(arrow_array::types::UInt16Type),
                DataType::UInt32 => dictionary_value!(arrow_array::types::UInt32Type),
                DataType::UInt64 => dictionary_value!(arrow_array::types::UInt64Type),
                _ => return None,
            }
        }
        DataType::List(_) => {
            let list_array = array.as_any().downcast_ref::<ListArray>().unwrap();
            let values = list_array.value(row_idx);

            let mut elements = Vec::with_capacity(values.len());
            for i in 0..values.len() {
                if values.is_null(i) {
                    return None;
                }
                let element = extract_key_value(&values, i)?;
                elements.push(element);
            }
            KeyValue::List(elements)
        }
        DataType::LargeList(_) => {
            let list_array = array.as_any().downcast_ref::<LargeListArray>().unwrap();
            let values = list_array.value(row_idx);

            let mut elements = Vec::with_capacity(values.len());
            for i in 0..values.len() {
                if values.is_null(i) {
                    return None;
                }
                let element = extract_key_value(&values, i)?;
                elements.push(element);
            }
            KeyValue::List(elements)
        }
        DataType::Struct(_) => {
            let struct_array = array.as_any().downcast_ref::<StructArray>()?;
            let mut elements = Vec::with_capacity(struct_array.num_columns());
            for i in 0..struct_array.num_columns() {
                let child = struct_array.column(i);
                if child.is_null(row_idx) {
                    return None;
                }
                let field_value = extract_key_value(child.as_ref(), row_idx)?;
                elements.push(field_value);
            }
            KeyValue::Struct(elements)
        }
        _ => return None,
    };
    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow_array::builder::{Int32Builder, ListBuilder, StringBuilder};
    use arrow_array::types::ArrowPrimitiveType;
    use arrow_array::{
        BinaryArray, BinaryViewArray, BooleanArray, Date32Array, Date64Array, Decimal32Array,
        Decimal64Array, Decimal128Array, Decimal256Array, DictionaryArray,
        DurationMicrosecondArray, FixedSizeBinaryArray, Float16Array, Float32Array, Float64Array,
        Int8Array, Int16Array, Int32Array, RecordBatch, StringArray, StringViewArray, StructArray,
        Time32SecondArray, Time64MicrosecondArray, TimestampNanosecondArray, UInt8Array,
        UInt16Array,
    };
    use arrow_buffer::i256;
    use arrow_schema::{Field, Schema};

    // `half` is not a direct dependency, so name the native f16 type through Arrow.
    type HalfFloat = <arrow_array::types::Float16Type as ArrowPrimitiveType>::Native;

    #[rstest::rstest]
    #[case::one_byte(1)]
    #[case::uuid(16)]
    #[case::content_hash(32)]
    fn test_extract_fixed_size_binary_key(#[case] size: i32) {
        let values = [
            Some(vec![0; size as usize]),
            Some(vec![1; size as usize]),
            None,
            Some(vec![2; size as usize]),
        ];
        let array =
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(values.into_iter(), size).unwrap();
        let batch = RecordBatch::try_from_iter([("id", Arc::new(array) as ArrayRef)])
            .unwrap()
            .slice(1, 3);
        let on_columns = vec!["id".to_string()];
        let key = KeyValue::Binary(vec![1; size as usize]);
        assert_eq!(
            extract_key_value_from_batch(&batch, 0, &on_columns),
            Some(key.clone())
        );
        assert_eq!(extract_key_value_from_batch(&batch, 1, &on_columns), None);
        assert_eq!(
            extract_key_value_from_batch(&batch, 2, &on_columns),
            Some(KeyValue::Binary(vec![2; size as usize]))
        );

        let mut builder = KeyExistenceFilterBuilder::new(vec![FieldId::from(0)]);
        builder.insert(key).unwrap();
        assert_eq!(
            builder
                .build()
                .might_contain_columns(batch.columns())
                .unwrap(),
            vec![true, false, false]
        );
    }

    #[test]
    fn test_extract_key_value_from_batch_list_int() {
        let values_builder = Int32Builder::new();
        let mut list_builder = ListBuilder::new(values_builder);

        list_builder.append_value([Some(1), Some(2)]);
        list_builder.append_value([Some(3), Some(4), Some(5)]);

        let list_array = list_builder.finish();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "id",
            list_array.data_type().clone(),
            false,
        )]));

        let batch = RecordBatch::try_new(schema, vec![Arc::new(list_array)])
            .expect("batch should be valid");

        let key0 = extract_key_value_from_batch(&batch, 0, &[String::from("id")])
            .expect("first row should produce a key");
        let key1 = extract_key_value_from_batch(&batch, 1, &[String::from("id")])
            .expect("second row should produce a key");

        match &key0 {
            KeyValue::List(values) => {
                assert_eq!(values.len(), 2);
                assert_eq!(values[0], KeyValue::Int64(1));
                assert_eq!(values[1], KeyValue::Int64(2));
            }
            other => panic!("expected list key, got {:?}", other),
        }

        match &key1 {
            KeyValue::List(values) => {
                assert_eq!(values.len(), 3);
                assert_eq!(values[0], KeyValue::Int64(3));
                assert_eq!(values[1], KeyValue::Int64(4));
                assert_eq!(values[2], KeyValue::Int64(5));
            }
            other => panic!("expected list key, got {:?}", other),
        }

        assert_ne!(
            key0.hash_value(),
            key1.hash_value(),
            "different list values should hash differently",
        );
    }

    #[test]
    fn test_extract_key_value_from_batch_empty_list() {
        let values_builder = Int32Builder::new();
        let mut list_builder = ListBuilder::new(values_builder);

        list_builder.append_value(std::iter::empty::<Option<i32>>());

        let list_array = list_builder.finish();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "id",
            list_array.data_type().clone(),
            false,
        )]));

        let batch = RecordBatch::try_new(schema, vec![Arc::new(list_array)])
            .expect("batch should be valid");

        let key = extract_key_value_from_batch(&batch, 0, &[String::from("id")])
            .expect("empty list should still produce a key");

        match key {
            KeyValue::List(values) => {
                assert!(values.is_empty(), "expected empty list");
            }
            other => panic!("expected list key, got {:?}", other),
        }
    }

    #[test]
    fn test_extract_key_value_from_batch_list_utf8() {
        let values_builder = StringBuilder::new();
        let mut list_builder = ListBuilder::new(values_builder);

        list_builder.append_value([Some("a"), Some("bc")]);
        list_builder.append_value([Some("de")]);

        let list_array = list_builder.finish();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "id",
            list_array.data_type().clone(),
            false,
        )]));

        let batch = RecordBatch::try_new(schema, vec![Arc::new(list_array)])
            .expect("batch should be valid");

        let key0 = extract_key_value_from_batch(&batch, 0, &[String::from("id")])
            .expect("first row should produce a key");
        let key1 = extract_key_value_from_batch(&batch, 1, &[String::from("id")])
            .expect("second row should produce a key");

        match &key0 {
            KeyValue::List(values) => {
                assert_eq!(values.len(), 2);
                assert_eq!(values[0], KeyValue::String("a".to_string()));
                assert_eq!(values[1], KeyValue::String("bc".to_string()));
            }
            other => panic!("expected list key, got {:?}", other),
        }

        match &key1 {
            KeyValue::List(values) => {
                assert_eq!(values.len(), 1);
                assert_eq!(values[0], KeyValue::String("de".to_string()));
            }
            other => panic!("expected list key, got {:?}", other),
        }

        assert_ne!(
            key0.hash_value(),
            key1.hash_value(),
            "different list values should hash differently",
        );
    }

    #[test]
    fn test_extract_key_value_from_batch_list_with_null_child() {
        let values_builder = Int32Builder::new();
        let mut list_builder = ListBuilder::new(values_builder);

        list_builder.append_value([Some(1), Some(2)]);
        list_builder.append_value([Some(3), None]);

        let list_array = list_builder.finish();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "id",
            list_array.data_type().clone(),
            false,
        )]));

        let batch = RecordBatch::try_new(schema, vec![Arc::new(list_array)])
            .expect("batch should be valid");

        let key0 = extract_key_value_from_batch(&batch, 0, &[String::from("id")])
            .expect("first row should produce a key");
        let key1 = extract_key_value_from_batch(&batch, 1, &[String::from("id")]);

        match &key0 {
            KeyValue::List(values) => {
                assert_eq!(values.len(), 2);
                assert_eq!(values[0], KeyValue::Int64(1));
                assert_eq!(values[1], KeyValue::Int64(2));
            }
            other => panic!("expected list key, got {:?}", other),
        }

        assert!(
            key1.is_none(),
            "list row with a null child should not produce a key",
        );
    }

    #[test]
    fn test_extract_key_value_from_batch_struct_int() {
        let a_values = Int32Array::from(vec![1, 3]);
        let b_values = Int32Array::from(vec![2, 4]);

        let struct_array = StructArray::from(vec![
            (
                Arc::new(Field::new("a", arrow_schema::DataType::Int32, false)),
                Arc::new(a_values) as Arc<dyn arrow_array::Array>,
            ),
            (
                Arc::new(Field::new("b", arrow_schema::DataType::Int32, false)),
                Arc::new(b_values) as Arc<dyn arrow_array::Array>,
            ),
        ]);

        let schema = Arc::new(Schema::new(vec![Field::new(
            "id",
            struct_array.data_type().clone(),
            false,
        )]));

        let batch = RecordBatch::try_new(schema, vec![Arc::new(struct_array)])
            .expect("batch should be valid");

        let key0 = extract_key_value_from_batch(&batch, 0, &[String::from("id")])
            .expect("first row should produce a key");
        let key1 = extract_key_value_from_batch(&batch, 1, &[String::from("id")])
            .expect("second row should produce a key");

        match &key0 {
            KeyValue::Struct(values) => {
                assert_eq!(values.len(), 2);
                assert_eq!(values[0], KeyValue::Int64(1));
                assert_eq!(values[1], KeyValue::Int64(2));
            }
            other => panic!("expected struct key, got {:?}", other),
        }

        match &key1 {
            KeyValue::Struct(values) => {
                assert_eq!(values.len(), 2);
                assert_eq!(values[0], KeyValue::Int64(3));
                assert_eq!(values[1], KeyValue::Int64(4));
            }
            other => panic!("expected struct key, got {:?}", other),
        }

        assert_ne!(
            key0.hash_value(),
            key1.hash_value(),
            "different struct values should hash differently",
        );
    }

    #[test]
    fn test_extract_key_value_from_batch_struct_utf8() {
        let first_names = StringArray::from(vec!["alice", "bob"]);
        let last_names = StringArray::from(vec!["smith", "jones"]);

        let struct_array = StructArray::from(vec![
            (
                Arc::new(Field::new("first", arrow_schema::DataType::Utf8, false)),
                Arc::new(first_names) as Arc<dyn arrow_array::Array>,
            ),
            (
                Arc::new(Field::new("last", arrow_schema::DataType::Utf8, false)),
                Arc::new(last_names) as Arc<dyn arrow_array::Array>,
            ),
        ]);

        let schema = Arc::new(Schema::new(vec![Field::new(
            "id",
            struct_array.data_type().clone(),
            false,
        )]));

        let batch = RecordBatch::try_new(schema, vec![Arc::new(struct_array)])
            .expect("batch should be valid");

        let key0 = extract_key_value_from_batch(&batch, 0, &[String::from("id")])
            .expect("first row should produce a key");
        let key1 = extract_key_value_from_batch(&batch, 1, &[String::from("id")])
            .expect("second row should produce a key");

        match &key0 {
            KeyValue::Struct(values) => {
                assert_eq!(values.len(), 2);
                assert_eq!(values[0], KeyValue::String("alice".to_string()));
                assert_eq!(values[1], KeyValue::String("smith".to_string()));
            }
            other => panic!("expected struct key, got {:?}", other),
        }

        match &key1 {
            KeyValue::Struct(values) => {
                assert_eq!(values.len(), 2);
                assert_eq!(values[0], KeyValue::String("bob".to_string()));
                assert_eq!(values[1], KeyValue::String("jones".to_string()));
            }
            other => panic!("expected struct key, got {:?}", other),
        }

        assert_ne!(
            key0.hash_value(),
            key1.hash_value(),
            "different struct values should hash differently",
        );
    }

    #[test]
    fn test_extract_key_value_from_batch_struct_with_null_child() {
        let a_values = Int32Array::from(vec![Some(1), None]);
        let b_values = Int32Array::from(vec![Some(2), Some(3)]);

        let struct_array = StructArray::from(vec![
            (
                Arc::new(Field::new("a", arrow_schema::DataType::Int32, true)),
                Arc::new(a_values) as Arc<dyn arrow_array::Array>,
            ),
            (
                Arc::new(Field::new("b", arrow_schema::DataType::Int32, true)),
                Arc::new(b_values) as Arc<dyn arrow_array::Array>,
            ),
        ]);

        let schema = Arc::new(Schema::new(vec![Field::new(
            "id",
            struct_array.data_type().clone(),
            false,
        )]));

        let batch = RecordBatch::try_new(schema, vec![Arc::new(struct_array)])
            .expect("batch should be valid");

        let key0 = extract_key_value_from_batch(&batch, 0, &[String::from("id")])
            .expect("first row should produce a key");
        let key1 = extract_key_value_from_batch(&batch, 1, &[String::from("id")]);

        match &key0 {
            KeyValue::Struct(values) => {
                assert_eq!(values.len(), 2);
                assert_eq!(values[0], KeyValue::Int64(1));
                assert_eq!(values[1], KeyValue::Int64(2));
            }
            other => panic!("expected struct key, got {:?}", other),
        }

        assert!(
            key1.is_none(),
            "struct row with a null child should not produce a key",
        );
    }

    #[test]
    fn test_might_contain_exact_set_and_bloom_batches() {
        let present = KeyValue::Int64(4);
        let absent = KeyValue::Int64(99);
        let exact = KeyExistenceFilter {
            field_ids: vec![FieldId::from(0)],
            filter: FilterType::ExactSet(HashSet::from([present.hash_value()])),
        };
        assert!(exact.might_contain(&present).unwrap());
        assert!(!exact.might_contain(&absent).unwrap());

        let column: ArrayRef = Arc::new(Int32Array::from(vec![Some(4), None, Some(99)]));
        assert_eq!(
            exact.might_contain_columns(&[column]).unwrap(),
            vec![true, false, false]
        );

        let mut builder = KeyExistenceFilterBuilder::new(vec![FieldId::from(0)]);
        builder.insert(present.clone()).unwrap();
        builder.insert(KeyValue::Int64(8)).unwrap();
        let bloom = KeyExistenceFilter::from_bloom_filter(&builder);
        assert!(bloom.might_contain(&present).unwrap());
        let column: ArrayRef = Arc::new(Int32Array::from(vec![Some(4), Some(8), None]));
        assert_eq!(
            bloom.might_contain_columns(&[column]).unwrap(),
            vec![true, true, false]
        );
    }

    #[test]
    fn test_might_contain_rejects_invalid_bloom_payloads() {
        let column: ArrayRef = Arc::new(Int32Array::from(vec![Some(4)]));
        for (bitmap, expected) in [
            (Vec::new(), "must not be empty"),
            (vec![0; 33], "multiple of 32"),
        ] {
            let filter = KeyExistenceFilter {
                field_ids: vec![FieldId::from(0)],
                filter: FilterType::Bloom {
                    num_bits: (bitmap.len() as u32) * 8,
                    bitmap,
                    number_of_items: BLOOM_FILTER_DEFAULT_NUMBER_OF_ITEMS,
                    probability: BLOOM_FILTER_DEFAULT_PROBABILITY,
                },
            };
            let err = filter.might_contain(&KeyValue::Int64(4)).unwrap_err();
            assert!(
                err.to_string().contains(expected),
                "unexpected error for invalid bloom payload: {err}"
            );
            let err = filter
                .might_contain_columns(std::slice::from_ref(&column))
                .unwrap_err();
            assert!(
                err.to_string().contains(expected),
                "unexpected batch error for invalid bloom payload: {err}"
            );
            assert!(filter.validate().is_err());
        }
    }

    /// Every type a primary key may have must produce a key. A type that does
    /// not leaves the inserted-rows filter of a merge empty.
    #[rstest::rstest]
    #[case::boolean(Arc::new(BooleanArray::from(vec![false, true])), KeyValue::Int64(1))]
    #[case::int8(Arc::new(Int8Array::from(vec![i8::MIN, 7])), KeyValue::Int64(7))]
    #[case::int16(Arc::new(Int16Array::from(vec![i16::MIN, 300])), KeyValue::Int64(300))]
    #[case::uint8(Arc::new(UInt8Array::from(vec![0, 200])), KeyValue::UInt64(200))]
    #[case::uint16(Arc::new(UInt16Array::from(vec![0, 60_000])), KeyValue::UInt64(60_000))]
    #[case::float16(
        Arc::new(Float16Array::from(vec![HalfFloat::from_f32(1.5), HalfFloat::from_f32(2.5)])),
        KeyValue::UInt64(HalfFloat::from_f32(2.5).to_bits() as u64)
    )]
    #[case::float32(
        Arc::new(Float32Array::from(vec![1.5, 2.5])),
        KeyValue::UInt64(2.5f32.to_bits() as u64)
    )]
    #[case::float64(
        Arc::new(Float64Array::from(vec![1.5, 2.5])),
        KeyValue::UInt64(2.5f64.to_bits())
    )]
    #[case::date32(Arc::new(Date32Array::from(vec![100, 200])), KeyValue::Int64(200))]
    #[case::date64(Arc::new(Date64Array::from(vec![100, 200])), KeyValue::Int64(200))]
    #[case::time32(Arc::new(Time32SecondArray::from(vec![100, 200])), KeyValue::Int64(200))]
    #[case::time64(Arc::new(Time64MicrosecondArray::from(vec![100, 200])), KeyValue::Int64(200))]
    #[case::timestamp(
        Arc::new(TimestampNanosecondArray::from(vec![100, 200]).with_timezone("UTC")),
        KeyValue::Int64(200)
    )]
    #[case::duration(
        Arc::new(DurationMicrosecondArray::from(vec![100, 200])),
        KeyValue::Int64(200)
    )]
    #[case::decimal32(
        Arc::new(Decimal32Array::from(vec![1, 2])),
        KeyValue::Binary(2i32.to_le_bytes().to_vec())
    )]
    #[case::decimal64(
        Arc::new(Decimal64Array::from(vec![1, 2])),
        KeyValue::Binary(2i64.to_le_bytes().to_vec())
    )]
    #[case::decimal128(
        Arc::new(Decimal128Array::from(vec![1, 2])),
        KeyValue::Binary(2i128.to_le_bytes().to_vec())
    )]
    #[case::decimal256(
        Arc::new(Decimal256Array::from(vec![i256::from_i128(1), i256::from_i128(2)])),
        KeyValue::Binary(i256::from_i128(2).to_le_bytes().to_vec())
    )]
    #[case::utf8_view(
        Arc::new(StringViewArray::from(vec!["aa", "zz"])),
        KeyValue::String("zz".to_string())
    )]
    #[case::binary_view(
        Arc::new(BinaryViewArray::from(vec![&b"aa"[..], &b"zz"[..]])),
        KeyValue::Binary(b"zz".to_vec())
    )]
    #[case::dictionary(
        Arc::new(DictionaryArray::<arrow_array::types::Int32Type>::new(
            Int32Array::from(vec![0, 1]),
            Arc::new(StringArray::from(vec!["aa", "zz"])),
        )),
        KeyValue::String("zz".to_string())
    )]
    fn test_extract_primary_key_types(#[case] array: ArrayRef, #[case] expected: KeyValue) {
        let batch = RecordBatch::try_from_iter([("id", array)]).unwrap();
        let on_columns = vec!["id".to_string()];
        let key = extract_key_value_from_batch(&batch, 1, &on_columns).unwrap();
        assert_eq!(key, expected);
        let other = extract_key_value_from_batch(&batch, 0, &on_columns).unwrap();
        assert_ne!(key.hash_value(), other.hash_value());

        let mut builder = KeyExistenceFilterBuilder::new(vec![FieldId::from(0)]);
        builder.insert(key).unwrap();
        assert_eq!(
            builder
                .build()
                .might_contain_columns(batch.columns())
                .unwrap(),
            vec![false, true]
        );
    }

    #[test]
    fn test_extract_dictionary_key_with_null_value() {
        // A valid dictionary key can point at a null value.
        let array = DictionaryArray::<arrow_array::types::Int32Type>::new(
            Int32Array::from(vec![0, 1]),
            Arc::new(StringArray::from(vec![Some("aa"), None])),
        );
        let batch = RecordBatch::try_from_iter([("id", Arc::new(array) as ArrayRef)]).unwrap();
        let on_columns = vec!["id".to_string()];
        let key = extract_key_value_from_batch(&batch, 0, &on_columns).unwrap();
        assert_eq!(extract_key_value_from_batch(&batch, 1, &on_columns), None);

        let mut builder = KeyExistenceFilterBuilder::new(vec![FieldId::from(0)]);
        builder.insert(key).unwrap();
        assert_eq!(
            builder
                .build()
                .might_contain_columns(batch.columns())
                .unwrap(),
            vec![true, false]
        );
    }

    /// Lance stores a view type and its plain type as one logical type, so two
    /// writers can send the same key as either; both must produce one key.
    #[test]
    fn test_extract_view_and_plain_keys_match() {
        let key = |array: ArrayRef| {
            let batch = RecordBatch::try_from_iter([("id", array)]).unwrap();
            extract_key_value_from_batch(&batch, 0, &["id".to_string()]).unwrap()
        };
        assert_eq!(
            key(Arc::new(StringArray::from(vec!["k"]))),
            key(Arc::new(StringViewArray::from(vec!["k"])))
        );
        assert_eq!(
            key(Arc::new(BinaryArray::from(vec![&b"k"[..]]))),
            key(Arc::new(BinaryViewArray::from(vec![&b"k"[..]])))
        );
    }

    #[rstest::rstest]
    #[case::float16(Arc::new(Float16Array::from(vec![HalfFloat::from_f32(0.0), HalfFloat::from_f32(-0.0)])))]
    #[case::float32(Arc::new(Float32Array::from(vec![0.0, -0.0])))]
    #[case::float64(Arc::new(Float64Array::from(vec![0.0, -0.0])))]
    fn test_extract_signed_zero_keys_match(#[case] array: ArrayRef) {
        // The merge join matches -0.0 with 0.0, so they must be the same key.
        let batch = RecordBatch::try_from_iter([("id", array)]).unwrap();
        let on_columns = vec!["id".to_string()];
        assert_eq!(
            extract_key_value_from_batch(&batch, 0, &on_columns).unwrap(),
            extract_key_value_from_batch(&batch, 1, &on_columns).unwrap()
        );
    }

    /// The conflict check concurrent merge-inserts run: disjoint inserted keys
    /// are not a conflict, and one shared key always is.
    #[test]
    fn test_intersects_only_on_a_shared_key() {
        fn filter(keys: impl IntoIterator<Item = i64>) -> KeyExistenceFilter {
            let mut builder = KeyExistenceFilterBuilder::new(vec![FieldId::from(0)]);
            for key in keys {
                builder.insert(KeyValue::Int64(key)).unwrap();
            }
            builder.build()
        }
        let a = filter(0..500);
        let b = filter(1_000_000..1_000_500);
        assert_eq!(a.intersects(&b).unwrap(), (false, false));
        let shared = filter((1_000_000..1_000_500).chain([17]));
        assert!(shared.intersects(&a).unwrap().0);
    }

    /// Reference implementation mirroring the original per-row `KeyValue` path
    /// for differential parity testing and release microbenchmarking.
    fn might_contain_columns_ref(
        filter: &KeyExistenceFilter,
        columns: &[ArrayRef],
    ) -> Result<Vec<bool>> {
        if columns.is_empty() {
            return Err(lance_core::Error::invalid_input(
                "might_contain requires at least one key column".to_string(),
            ));
        }
        if columns.len() != filter.field_ids.len() {
            return Err(lance_core::Error::invalid_input(format!(
                "might_contain expected {} key column(s) for field ids {:?}, got {}",
                filter.field_ids.len(),
                filter.field_ids,
                columns.len()
            )));
        }
        let num_rows = columns[0].len();
        if columns.iter().any(|column| column.len() != num_rows) {
            return Err(lance_core::Error::invalid_input(
                "might_contain columns must have the same number of rows".to_string(),
            ));
        }
        let parsed = filter.parse()?;
        let nulls: Vec<_> = columns
            .iter()
            .map(|column| column.logical_nulls())
            .collect();
        let mut present = Vec::with_capacity(num_rows);
        for row_idx in 0..num_rows {
            if nulls
                .iter()
                .any(|nulls| nulls.as_ref().is_some_and(|nulls| nulls.is_null(row_idx)))
            {
                present.push(false);
                continue;
            }
            let mut parts = Vec::with_capacity(columns.len());
            for column in columns {
                let Some(part) = extract_key_value(column.as_ref(), row_idx) else {
                    return Err(lance_core::Error::invalid_input(format!(
                        "might_contain: unsupported key type {} at row {row_idx}",
                        column.data_type()
                    )));
                };
                parts.push(part);
            }
            let key = if parts.len() == 1 {
                parts.swap_remove(0)
            } else {
                KeyValue::Composite(parts)
            };
            let hit = match &parsed {
                ParsedKeyExistenceFilter::ExactSet(hashes) => hashes.contains(&key.hash_value()),
                ParsedKeyExistenceFilter::Bloom(sbbf) => sbbf.check(&key.to_bytes()[..]),
            };
            present.push(hit);
        }
        Ok(present)
    }

    fn build_both_filters(
        columns: &[ArrayRef],
        every_n: usize,
    ) -> (KeyExistenceFilter, KeyExistenceFilter) {
        let field_ids: Vec<_> = (0..columns.len() as i32).map(FieldId::from).collect();
        let mut bloom = KeyExistenceFilterBuilder::new(field_ids.clone());
        let mut exact_hashes = HashSet::new();
        let num_rows = columns[0].len();
        let nulls: Vec<_> = columns.iter().map(|c| c.logical_nulls()).collect();
        for row_idx in (0..num_rows).step_by(every_n) {
            if nulls
                .iter()
                .any(|n| n.as_ref().is_some_and(|n| n.is_null(row_idx)))
            {
                continue;
            }
            let mut parts = Vec::with_capacity(columns.len());
            let mut ok = true;
            for column in columns {
                match extract_key_value(column.as_ref(), row_idx) {
                    Some(part) => parts.push(part),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let key = if parts.len() == 1 {
                parts.swap_remove(0)
            } else {
                KeyValue::Composite(parts)
            };
            exact_hashes.insert(key.hash_value());
            bloom.insert(key).unwrap();
        }
        let exact = KeyExistenceFilter {
            field_ids,
            filter: FilterType::ExactSet(exact_hashes),
        };
        (bloom.build(), exact)
    }

    fn assert_differential_parity(columns: &[ArrayRef]) {
        let (bloom, exact) = build_both_filters(columns, 2);
        for filter in [&bloom, &exact] {
            let expected = might_contain_columns_ref(filter, columns);
            let actual = filter.might_contain_columns(columns);
            match (expected, actual) {
                (Ok(exp), Ok(act)) => assert_eq!(exp, act),
                (Err(exp), Err(act)) => {
                    let exp_msg = exp.to_string();
                    let act_msg = act.to_string();
                    assert_eq!(
                        exp_msg
                            .rsplit_once(", ")
                            .map(|(m, _)| m)
                            .unwrap_or(&exp_msg),
                        act_msg
                            .rsplit_once(", ")
                            .map(|(m, _)| m)
                            .unwrap_or(&act_msg),
                    );
                }
                (exp, act) => panic!("mismatch: expected {exp:?}, got {act:?}"),
            }
        }
    }

    #[test]
    fn test_might_contain_columns_differential_all_types() {
        use arrow_array::builder::{FixedSizeListBuilder, LargeListBuilder};
        use arrow_array::{
            DurationMillisecondArray, DurationNanosecondArray, DurationSecondArray, Int64Array,
            LargeBinaryArray, LargeStringArray, Time32MillisecondArray, Time64NanosecondArray,
            TimestampMicrosecondArray, TimestampMillisecondArray, TimestampSecondArray,
            UInt32Array, UInt64Array,
        };

        let columns_to_test: Vec<ArrayRef> = vec![
            Arc::new(BooleanArray::from(vec![
                Some(false),
                Some(true),
                None,
                Some(false),
            ])),
            Arc::new(Int8Array::from(vec![
                Some(i8::MIN),
                Some(0),
                None,
                Some(i8::MAX),
            ])),
            Arc::new(Int16Array::from(vec![
                Some(i16::MIN),
                Some(1),
                None,
                Some(i16::MAX),
            ])),
            Arc::new(Int32Array::from(vec![
                Some(i32::MIN),
                Some(2),
                None,
                Some(i32::MAX),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(i64::MIN),
                Some(3),
                None,
                Some(i64::MAX),
            ])),
            Arc::new(UInt8Array::from(vec![
                Some(0),
                Some(1),
                None,
                Some(u8::MAX),
            ])),
            Arc::new(UInt16Array::from(vec![
                Some(0),
                Some(2),
                None,
                Some(u16::MAX),
            ])),
            Arc::new(UInt32Array::from(vec![
                Some(0),
                Some(3),
                None,
                Some(u32::MAX),
            ])),
            Arc::new(UInt64Array::from(vec![
                Some(0),
                Some(4),
                None,
                Some(u64::MAX),
            ])),
            Arc::new(Float16Array::from(vec![
                Some(HalfFloat::from_f32(0.0)),
                Some(HalfFloat::from_f32(-0.0)),
                None,
                Some(HalfFloat::from_f32(3.5)),
            ])),
            Arc::new(Float32Array::from(vec![
                Some(0.0),
                Some(-0.0),
                None,
                Some(3.5),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(0.0),
                Some(-0.0),
                None,
                Some(3.5),
            ])),
            Arc::new(StringArray::from(vec![
                Some("alpha"),
                Some(""),
                None,
                Some("omega"),
            ])),
            Arc::new(LargeStringArray::from(vec![
                Some("alpha"),
                Some(""),
                None,
                Some("omega"),
            ])),
            Arc::new(StringViewArray::from(vec![
                Some("short"),
                Some("a_much_longer_string_for_view_buffer"),
                None,
                Some("short"),
            ])),
            Arc::new(BinaryArray::from(vec![
                Some(&b"ab"[..]),
                Some(&b""[..]),
                None,
                Some(&b"cd"[..]),
            ])),
            Arc::new(LargeBinaryArray::from(vec![
                Some(&b"ab"[..]),
                Some(&b""[..]),
                None,
                Some(&b"cd"[..]),
            ])),
            Arc::new(BinaryViewArray::from(vec![
                Some(&b"xy"[..]),
                Some(&b"a_much_longer_binary_value_for_view"[..]),
                None,
                Some(&b"xy"[..]),
            ])),
            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    [
                        Some(vec![1u8; 16]),
                        Some(vec![2u8; 16]),
                        None,
                        Some(vec![3u8; 16]),
                    ]
                    .into_iter(),
                    16,
                )
                .unwrap(),
            ),
            Arc::new(Date32Array::from(vec![Some(10), Some(20), None, Some(30)])),
            Arc::new(Date64Array::from(vec![
                Some(100),
                Some(200),
                None,
                Some(300),
            ])),
            Arc::new(Time32SecondArray::from(vec![
                Some(1),
                Some(2),
                None,
                Some(3),
            ])),
            Arc::new(Time32MillisecondArray::from(vec![
                Some(10),
                Some(20),
                None,
                Some(30),
            ])),
            Arc::new(Time64MicrosecondArray::from(vec![
                Some(100),
                Some(200),
                None,
                Some(300),
            ])),
            Arc::new(Time64NanosecondArray::from(vec![
                Some(1000),
                Some(2000),
                None,
                Some(3000),
            ])),
            Arc::new(TimestampSecondArray::from(vec![
                Some(1),
                Some(2),
                None,
                Some(3),
            ])),
            Arc::new(TimestampMillisecondArray::from(vec![
                Some(10),
                Some(20),
                None,
                Some(30),
            ])),
            Arc::new(TimestampMicrosecondArray::from(vec![
                Some(100),
                Some(200),
                None,
                Some(300),
            ])),
            Arc::new(
                TimestampNanosecondArray::from(vec![Some(1000), Some(2000), None, Some(3000)])
                    .with_timezone("UTC"),
            ),
            Arc::new(DurationSecondArray::from(vec![
                Some(1),
                Some(2),
                None,
                Some(3),
            ])),
            Arc::new(DurationMillisecondArray::from(vec![
                Some(10),
                Some(20),
                None,
                Some(30),
            ])),
            Arc::new(DurationMicrosecondArray::from(vec![
                Some(100),
                Some(200),
                None,
                Some(300),
            ])),
            Arc::new(DurationNanosecondArray::from(vec![
                Some(1000),
                Some(2000),
                None,
                Some(3000),
            ])),
            Arc::new(Decimal32Array::from(vec![Some(1), Some(-2), None, Some(3)])),
            Arc::new(Decimal64Array::from(vec![Some(1), Some(-2), None, Some(3)])),
            Arc::new(Decimal128Array::from(vec![
                Some(1),
                Some(-2),
                None,
                Some(3),
            ])),
            Arc::new(Decimal256Array::from(vec![
                Some(i256::from_i128(1)),
                Some(i256::from_i128(-2)),
                None,
                Some(i256::from_i128(3)),
            ])),
            // Dictionary with null values referenced by non-null keys
            Arc::new(DictionaryArray::<arrow_types::Int8Type>::new(
                Int8Array::from(vec![Some(0), Some(1), None, Some(2)]),
                Arc::new(StringArray::from(vec![Some("k0"), None, Some("k2")])),
            )),
            Arc::new(DictionaryArray::<arrow_types::UInt16Type>::new(
                UInt16Array::from(vec![Some(0), Some(1), None, Some(0)]),
                Arc::new(Int64Array::from(vec![Some(42), None])),
            )),
            // List & LargeList (including empty list and null outer row)
            {
                let mut lb = ListBuilder::new(Int32Builder::new());
                lb.append_value([Some(1), Some(2)]);
                lb.append_value(std::iter::empty::<Option<i32>>());
                lb.append_null();
                lb.append_value([Some(3)]);
                Arc::new(lb.finish())
            },
            {
                let mut lb = LargeListBuilder::new(StringBuilder::new());
                lb.append_value([Some("a"), Some("b")]);
                lb.append_value(std::iter::empty::<Option<&str>>());
                lb.append_null();
                lb.append_value([Some("c")]);
                Arc::new(lb.finish())
            },
            // Struct
            Arc::new(StructArray::from(vec![
                (
                    Arc::new(Field::new("a", DataType::Int32, false)),
                    Arc::new(Int32Array::from(vec![1, 2, 3, 4])) as ArrayRef,
                ),
                (
                    Arc::new(Field::new("b", DataType::Utf8, false)),
                    Arc::new(StringArray::from(vec!["x", "y", "z", "w"])) as ArrayRef,
                ),
            ])),
        ];

        for col in &columns_to_test {
            // Full column
            assert_differential_parity(std::slice::from_ref(col));
            // Sliced with non-zero offset
            let sliced = col.slice(1, 2);
            assert_differential_parity(std::slice::from_ref(&sliced));
        }

        // Empty batch
        let empty = columns_to_test[0].slice(0, 0);
        assert_differential_parity(std::slice::from_ref(&empty));

        // Composite multi-column key (with nulls and without nulls, full and sliced)
        let c1: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(1),
            Some(2),
            None,
            Some(4),
            Some(5),
        ]));
        let c2: ArrayRef = Arc::new(StringArray::from(vec![
            Some("a"),
            Some("b"),
            Some("c"),
            None,
            Some("e"),
        ]));
        assert_differential_parity(&[c1.clone(), c2.clone()]);
        assert_differential_parity(&[c1.slice(1, 3), c2.slice(1, 3)]);

        // Non-null single columns (exercises null-free fast-path loops)
        let nc1: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3, 4]));
        let nc2: ArrayRef = Arc::new(StringArray::from(vec!["a", "b", "c", "d"]));
        assert_differential_parity(std::slice::from_ref(&nc1));
        assert_differential_parity(std::slice::from_ref(&nc2));
        // Composite non-null columns
        assert_differential_parity(&[nc1.clone(), nc2.clone()]);
        assert_differential_parity(&[nc1.slice(1, 2), nc2.slice(1, 2)]);

        // Unsupported type with leading null row: row 0 -> false, row 1 -> exact error
        let mut fsl = FixedSizeListBuilder::new(Int32Builder::new(), 2);
        fsl.values().append_null();
        fsl.values().append_null();
        fsl.append(false);
        fsl.values().append_value(1);
        fsl.values().append_value(2);
        fsl.append(true);
        let fsl_col: ArrayRef = Arc::new(fsl.finish());
        assert_differential_parity(std::slice::from_ref(&fsl_col));

        // List with null child on non-null outer row: exact row index & error message
        let mut list_null_child = ListBuilder::new(Int32Builder::new());
        list_null_child.append_value([Some(1), Some(2)]);
        list_null_child.append_null();
        list_null_child.append_value([Some(3), None]);
        let list_nc_col: ArrayRef = Arc::new(list_null_child.finish());
        assert_differential_parity(std::slice::from_ref(&list_nc_col));

        // Struct with null child on non-null outer row: exact row index & error message
        let struct_nc_col: ArrayRef = Arc::new(StructArray::from(vec![
            (
                Arc::new(Field::new("a", DataType::Int32, true)),
                Arc::new(Int32Array::from(vec![Some(1), None])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("b", DataType::Int32, true)),
                Arc::new(Int32Array::from(vec![Some(2), Some(3)])) as ArrayRef,
            ),
        ]));
        assert_differential_parity(std::slice::from_ref(&struct_nc_col));

        // Composite with unsupported type after leading null row
        let comp_unsup_c1: ArrayRef = Arc::new(Int64Array::from(vec![None, Some(10)]));
        assert_differential_parity(&[comp_unsup_c1, fsl_col]);

        // List<FixedSizeList>: empty list row succeeds, non-empty row errors at exact row index
        let inner_fsl = FixedSizeListBuilder::new(Int32Builder::new(), 2);
        let mut list_of_fsl = ListBuilder::new(inner_fsl);
        list_of_fsl.append(true); // empty list at row 0
        list_of_fsl.values().values().append_value(1);
        list_of_fsl.values().values().append_value(2);
        list_of_fsl.values().append(true);
        list_of_fsl.append(true); // non-empty list at row 1 -> errors at row 1
        let list_of_fsl_col: ArrayRef = Arc::new(list_of_fsl.finish());
        assert_differential_parity(std::slice::from_ref(&list_of_fsl_col));
    }

    #[test]
    fn test_might_contain_columns_null_deep_struct_dag_is_lazy() {
        use arrow_array::Int64Array;
        use arrow_buffer::NullBuffer;
        use arrow_schema::Fields;

        // 25-level StructArray where each level has two fields sharing the same
        // child ArrayRef (2^25 - 1 paths if traversed eagerly). Because the
        // outer row is null, neither the original nor the batched path should
        // descend into the children.
        let mut current: ArrayRef = Arc::new(Int64Array::from(vec![1]));
        for level in 0..25 {
            let fields = Fields::from(vec![
                Field::new("a", current.data_type().clone(), true),
                Field::new("b", current.data_type().clone(), true),
            ]);
            let nulls = (level == 24).then(|| NullBuffer::from(vec![false]));
            current = Arc::new(StructArray::new(
                fields,
                vec![current.clone(), current],
                nulls,
            ));
        }

        let bloom = KeyExistenceFilterBuilder::new(vec![FieldId::from(0)]).build();
        assert_eq!(
            bloom.might_contain_columns(&[current]).unwrap(),
            vec![false]
        );
    }
}
