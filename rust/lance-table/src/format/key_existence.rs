// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Key existence tracking for merge insert conflict detection.
//!
//! A merge insert records the join keys it inserted, as an exact set of key
//! hashes or, past [`EXACT_KEY_SET_MAX_KEYS`], a bloom filter. The filter is
//! carried in the transaction so a concurrent commit can detect whether it
//! inserted any of the same keys. The filter is serialized into the transaction
//! protobuf, so it lives at the table layer next to [`crate::format::pb`].

use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::format::pb_actions;
use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, DictionaryArray, LargeBinaryArray,
    LargeListArray, LargeStringArray, ListArray, RecordBatch, StringArray, StringViewArray,
    StructArray,
};
use arrow_schema::{DataType, TimeUnit};
use lance_core::Result;
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::bloomfilter::sbbf::{Sbbf, SbbfBuilder, hash_bytes};

// Default bloom filter config: 8192 items @ 0.00057 fpp -> 16KiB filter
pub const BLOOM_FILTER_DEFAULT_NUMBER_OF_ITEMS: u64 = 8192;
pub const BLOOM_FILTER_DEFAULT_PROBABILITY: f64 = 0.00057;
/// Default of the most distinct key hashes a builder records exactly, about
/// 32 MiB of hashes. Two Bloom filters can only be compared block by block,
/// and once each holds a few thousand keys almost every block pair overlaps,
/// so disjoint writers would conflict. It matches the default key bound of a
/// MemWAL compaction batch, so a compaction commit stays exact.
pub const EXACT_KEY_SET_MAX_KEYS: usize = 1 << 22;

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

    /// The hash of [`FilterType::ExactSet`], from the standard library's
    /// `DefaultHasher`, whose algorithm may change between Rust releases.
    pub fn hash_value(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.to_bytes().hash(&mut hasher);
        hasher.finish()
    }

    /// The hash of [`FilterType::Xxh64Set`]: XXH64 with seed 0 over
    /// [`Self::to_bytes`], the hash a Bloom filter over the same key uses.
    pub fn xxh64(&self) -> u64 {
        hash_bytes(&self.to_bytes())
    }
}

/// Builder for KeyExistenceFilter: exact key hashes up to
/// [`EXACT_KEY_SET_MAX_KEYS`], with a Split Block Bloom Filter kept alongside.
#[derive(Debug, Clone)]
pub struct KeyExistenceFilterBuilder {
    sbbf: Sbbf,
    hashes: Option<HashSet<u64>>,
    exact_limit: usize,
    field_ids: Vec<i32>,
    item_count: usize,
}

impl KeyExistenceFilterBuilder {
    pub fn new(field_ids: Vec<i32>) -> Self {
        let sbbf = SbbfBuilder::new()
            .expected_items(BLOOM_FILTER_DEFAULT_NUMBER_OF_ITEMS)
            .false_positive_probability(BLOOM_FILTER_DEFAULT_PROBABILITY)
            .build()
            .expect("Failed to build SBBF");
        Self {
            sbbf,
            hashes: Some(HashSet::new()),
            exact_limit: EXACT_KEY_SET_MAX_KEYS,
            field_ids,
            item_count: 0,
        }
    }

    /// Record at most `exact_limit` distinct keys exactly before falling back
    /// to the Bloom filter. Default [`EXACT_KEY_SET_MAX_KEYS`].
    pub fn with_exact_limit(mut self, exact_limit: usize) -> Self {
        self.exact_limit = exact_limit;
        if self.hashes.as_ref().is_some_and(|h| h.len() > exact_limit) {
            self.hashes = None;
        }
        self
    }

    pub fn insert(&mut self, key: KeyValue) -> Result<()> {
        self.sbbf.insert(&key.to_bytes()[..]);
        if let Some(hashes) = &mut self.hashes {
            hashes.insert(key.xxh64());
            if hashes.len() > self.exact_limit {
                self.hashes = None;
            }
        }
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

    pub fn field_ids(&self) -> &[i32] {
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

    /// An exact set of key hashes while the distinct keys fit in
    /// [`EXACT_KEY_SET_MAX_KEYS`], otherwise the Bloom filter. A builder with no
    /// keys yields an empty Bloom filter: readers do not trust an empty exact
    /// set to prove that nothing was inserted, since older protobufs decode a
    /// missing payload as one.
    pub fn build(&self) -> KeyExistenceFilter {
        match &self.hashes {
            Some(hashes) if !hashes.is_empty() => KeyExistenceFilter {
                field_ids: self.field_ids.clone(),
                filter: FilterType::Xxh64Set(hashes.clone()),
            },
            _ => self.build_bloom(),
        }
    }

    pub fn build_bloom(&self) -> KeyExistenceFilter {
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
        Self::from(&builder.build())
    }
}

/// Filter type for key existence data.
#[derive(Debug, Clone, DeepSizeOf, PartialEq)]
pub enum FilterType {
    /// Key hashes from [`KeyValue::hash_value`], whose algorithm is not
    /// specified, so two writers may disagree on a key's hash. Every
    /// comparison with another filter therefore reports an intersection.
    ExactSet(HashSet<u64>),
    /// Key hashes from [`KeyValue::xxh64`], comparable across writers and
    /// with a Bloom filter, which hashes keys the same way.
    Xxh64Set(HashSet<u64>),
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
    pub field_ids: Vec<i32>,
    pub filter: FilterType,
}

enum ParsedKeyExistenceFilter<'a> {
    ExactSet(&'a HashSet<u64>),
    Xxh64Set(&'a HashSet<u64>),
    Bloom(Sbbf),
}

impl ParsedKeyExistenceFilter<'_> {
    fn might_contain(&self, key: &KeyValue) -> bool {
        match self {
            Self::ExactSet(hashes) => hashes.contains(&key.hash_value()),
            Self::Xxh64Set(hashes) => hashes.contains(&key.xxh64()),
            Self::Bloom(sbbf) => sbbf.check(&key.to_bytes()[..]),
        }
    }
}

impl KeyExistenceFilter {
    pub fn from_bloom_filter(bloom: &KeyExistenceFilterBuilder) -> Self {
        bloom.build_bloom()
    }

    /// Validate the filter data before exposing it through the Python bridge.
    pub fn validate(&self) -> Result<()> {
        self.parse().map(|_| ())
    }

    fn parse(&self) -> Result<ParsedKeyExistenceFilter<'_>> {
        match &self.filter {
            FilterType::ExactSet(hashes) => Ok(ParsedKeyExistenceFilter::ExactSet(hashes)),
            FilterType::Xxh64Set(hashes) => Ok(ParsedKeyExistenceFilter::Xxh64Set(hashes)),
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
    /// Errors if bloom filter configs don't match, or a bloom bitmap is invalid.
    ///
    /// Never reports two filters disjoint when they share a key: a filter whose
    /// hashes cannot be compared with the other's reports an intersection.
    pub fn intersects(&self, other: &Self) -> Result<(bool, bool)> {
        match (&self.filter, &other.filter) {
            (FilterType::ExactSet(_), _) | (_, FilterType::ExactSet(_)) => Ok((true, true)),
            (FilterType::Xxh64Set(a), FilterType::Xxh64Set(b)) => {
                let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
                Ok((small.iter().any(|h| large.contains(h)), false))
            }
            (FilterType::Xxh64Set(hashes), FilterType::Bloom { bitmap, .. })
            | (FilterType::Bloom { bitmap, .. }, FilterType::Xxh64Set(hashes)) => {
                let sbbf = Sbbf::new(bitmap)
                    .map_err(|e| lance_core::Error::invalid_input(e.to_string()))?;
                let has = hashes.iter().any(|hash| sbbf.check_hash(*hash));
                Ok((has, has))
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
        // Logical nulls also cover a dictionary key that points at a null value.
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
            present.push(parsed.might_contain(&key));
        }
        Ok(present)
    }
}

impl From<&KeyExistenceFilter> for pb_actions::KeyExistenceFilter {
    fn from(filter: &KeyExistenceFilter) -> Self {
        match &filter.filter {
            FilterType::ExactSet(hashes) => Self {
                field_ids: filter.field_ids.clone(),
                data: Some(pb_actions::key_existence_filter::Data::Exact(
                    pb_actions::ExactKeySetFilter {
                        key_hashes: hashes.iter().copied().collect(),
                        hash_algorithm: pb_actions::KeyHashAlgorithm::Unspecified as i32,
                    },
                )),
            },
            FilterType::Xxh64Set(hashes) => Self {
                field_ids: filter.field_ids.clone(),
                data: Some(pb_actions::key_existence_filter::Data::Exact(
                    pb_actions::ExactKeySetFilter {
                        key_hashes: hashes.iter().copied().collect(),
                        hash_algorithm: pb_actions::KeyHashAlgorithm::Xxh64 as i32,
                    },
                )),
            },
            FilterType::Bloom {
                bitmap,
                num_bits,
                number_of_items,
                probability,
            } => Self {
                field_ids: filter.field_ids.clone(),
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
                let hashes = exact.key_hashes.iter().copied().collect();
                // An unrecorded or unknown algorithm leaves the set comparable
                // with nothing.
                if exact.hash_algorithm == pb_actions::KeyHashAlgorithm::Xxh64 as i32 {
                    FilterType::Xxh64Set(hashes)
                } else {
                    FilterType::ExactSet(hashes)
                }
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
            field_ids: message.field_ids.clone(),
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

        let mut builder = KeyExistenceFilterBuilder::new(vec![0]);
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
            field_ids: vec![0],
            filter: FilterType::ExactSet(HashSet::from([present.hash_value()])),
        };
        assert!(exact.might_contain(&present).unwrap());
        assert!(!exact.might_contain(&absent).unwrap());

        let column: ArrayRef = Arc::new(Int32Array::from(vec![Some(4), None, Some(99)]));
        assert_eq!(
            exact.might_contain_columns(&[column]).unwrap(),
            vec![true, false, false]
        );

        let mut builder = KeyExistenceFilterBuilder::new(vec![0]);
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
                field_ids: vec![0],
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

        let mut builder = KeyExistenceFilterBuilder::new(vec![0]);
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

        let mut builder = KeyExistenceFilterBuilder::new(vec![0]);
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
            let mut builder = KeyExistenceFilterBuilder::new(vec![0]);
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

    fn built(keys: impl IntoIterator<Item = i64>) -> KeyExistenceFilterBuilder {
        let mut builder = KeyExistenceFilterBuilder::new(vec![0]);
        for key in keys {
            builder.insert(KeyValue::Int64(key)).unwrap();
        }
        builder
    }

    /// A compaction-sized merge inserts far more keys than the 8,192 the Bloom
    /// filter is sized for; its block test then overlaps for any two writers.
    #[test]
    fn test_large_disjoint_inserts_do_not_intersect() {
        let a = built(0..100_000);
        let b = built(1_000_000..1_100_000);
        assert!(matches!(a.build().filter, FilterType::Xxh64Set(_)));
        assert_eq!(a.build().intersects(&b.build()).unwrap(), (false, false));
        assert!(a.build_bloom().intersects(&b.build_bloom()).unwrap().0);

        let shared = built((1_000_000..1_100_000).chain([99_999]));
        assert_eq!(
            shared.build().intersects(&a.build()).unwrap(),
            (true, false)
        );
    }

    #[test]
    fn test_builder_falls_back_to_bloom_past_the_exact_limit() {
        let limited = |keys: std::ops::Range<i64>| {
            let mut builder = KeyExistenceFilterBuilder::new(vec![0]).with_exact_limit(4);
            for key in keys {
                builder.insert(KeyValue::Int64(key)).unwrap();
            }
            builder
        };
        assert!(matches!(
            limited(0..4).build().filter,
            FilterType::Xxh64Set(ref hashes) if hashes.len() == 4
        ));
        let over = limited(0..5).build();
        assert!(matches!(over.filter, FilterType::Bloom { .. }));
        assert!(over.might_contain(&KeyValue::Int64(4)).unwrap());
        // Lowering the limit below what the builder holds falls back too.
        assert!(matches!(
            built(0..5).with_exact_limit(4).build().filter,
            FilterType::Bloom { .. }
        ));
        assert_eq!(
            KeyExistenceFilterBuilder::new(vec![0]).exact_limit,
            EXACT_KEY_SET_MAX_KEYS
        );
    }

    #[test]
    fn test_empty_builder_yields_an_empty_bloom_filter() {
        let FilterType::Bloom { bitmap, .. } = built([]).build().filter else {
            panic!("expected a bloom filter");
        };
        assert!(bitmap.iter().all(|&byte| byte == 0));
    }

    /// An exact set is probed against a Bloom filter key by key, which finds
    /// every shared key and only rarely reports a key the filter never held.
    #[test]
    fn test_exact_set_against_a_bloom_filter() {
        let exact = built(0..1_000).build();
        let disjoint = built(10_000..11_000).build_bloom();
        assert_eq!(exact.intersects(&disjoint).unwrap(), (false, false));
        assert_eq!(disjoint.intersects(&exact).unwrap(), (false, false));
        let shared = built([500]).build_bloom();
        assert_eq!(exact.intersects(&shared).unwrap(), (true, true));
    }

    /// Hashes of an unrecorded algorithm may disagree with any other writer's,
    /// and filters of different sizes cannot be compared block by block, so
    /// either always reports an intersection.
    #[test]
    fn test_mismatched_filters_never_report_disjoint() {
        let unspecified = KeyExistenceFilter {
            field_ids: vec![0],
            filter: FilterType::ExactSet([KeyValue::Int64(1).hash_value()].into_iter().collect()),
        };
        for other in [
            built([2]).build(),
            built([2]).build_bloom(),
            unspecified.clone(),
        ] {
            assert_eq!(unspecified.intersects(&other).unwrap(), (true, true));
            assert_eq!(other.intersects(&unspecified).unwrap(), (true, true));
        }
        let bloom = built([2]).build_bloom();

        let FilterType::Bloom { bitmap, .. } = &bloom.filter else {
            unreachable!()
        };
        let resized = KeyExistenceFilter {
            field_ids: vec![0],
            filter: FilterType::Bloom {
                bitmap: [bitmap.as_slice(), bitmap.as_slice()].concat(),
                num_bits: (bitmap.len() * 16) as u32,
                number_of_items: BLOOM_FILTER_DEFAULT_NUMBER_OF_ITEMS * 2,
                probability: BLOOM_FILTER_DEFAULT_PROBABILITY,
            },
        };
        assert!(bloom.intersects(&resized).is_err());
    }

    /// The key hash is XXH64 with seed 0, fixed by the format rather than by
    /// the Rust release that wrote it.
    #[test]
    fn test_exact_set_hash_is_xxh64() {
        assert_eq!(KeyValue::Int64(1).xxh64(), 0x9f29_cb17_a2a4_9995);
        assert_eq!(
            KeyValue::String("a".to_string()).xxh64(),
            0xd24e_c4f1_a98c_6e5b
        );
    }

    /// A set whose protobuf records no hash algorithm, or one this reader does
    /// not know, is read as comparable with nothing.
    #[test]
    fn test_exact_set_without_a_known_algorithm_decodes_as_unspecified() {
        for hash_algorithm in [0, 7] {
            let message = pb_actions::KeyExistenceFilter {
                field_ids: vec![0],
                data: Some(pb_actions::key_existence_filter::Data::Exact(
                    pb_actions::ExactKeySetFilter {
                        key_hashes: vec![1, 2],
                        hash_algorithm,
                    },
                )),
            };
            let decoded = KeyExistenceFilter::try_from(&message).unwrap();
            assert!(matches!(decoded.filter, FilterType::ExactSet(_)));
            assert_eq!(
                decoded.intersects(&built([9]).build()).unwrap(),
                (true, true)
            );
        }
    }

    #[test]
    fn test_exact_filter_round_trips_through_protobuf() {
        let filter = built([3, 5, 8]).build();
        let message = pb_actions::KeyExistenceFilter::from(&built([3, 5, 8]));
        let Some(pb_actions::key_existence_filter::Data::Exact(exact)) = &message.data else {
            panic!("expected an exact set");
        };
        assert_eq!(
            exact.hash_algorithm,
            pb_actions::KeyHashAlgorithm::Xxh64 as i32
        );
        let decoded = KeyExistenceFilter::try_from(&message).unwrap();
        assert_eq!(decoded.filter, filter.filter);
        assert_eq!(decoded.field_ids, filter.field_ids);
        assert!(decoded.might_contain(&KeyValue::Int64(5)).unwrap());
        assert!(!decoded.might_contain(&KeyValue::Int64(4)).unwrap());
    }
}
