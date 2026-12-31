// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded streaming dictionary accumulation for wide variable-width columns.
//!
//! When an `AccumulationQueue` would flush prematurely because raw unencoded
//! variable-width bytes exceed `cache_bytes_per_column` (e.g. under constrained
//! `< 2 GiB` compaction where `batch_size_bytes` is `4..16 MiB` and wide
//! payloads are `64..256+ KiB`), flushing raw arrays produces `< 100`-row pages
//! that miss `dictionary_min_values()` or duplicate large dictionaries across
//! many small pages.
//!
//! `StreamingDictAccumulator` interns wide low-cardinality variable-width
//! values on the fly, releases raw `ArrayRef`s immediately, and enforces a
//! strict worst-case peak-memory budget (`<= cache_bytes_per_column`) covering
//! committed capacities, `RepDefBuilder` buffers, normalization peak, lazy
//! probe workspace, and reallocation transients.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, BinaryArray, LargeBinaryArray, LargeStringArray, StringArray};
use arrow_buffer::{OffsetBuffer, ScalarBuffer};
use arrow_schema::DataType;
use lance_core::{Error, Result};
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::buffer::LanceBuffer;
use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock, VariableWidthBlock};
use crate::encodings::logical::primitive::dict::{
    CompactInterner, DICT_INDICES_BITS_PER_VALUE, EMPTY_INTERNER_SLOT,
};
use crate::repdef::RepDefBuilder;
use crate::statistics::ComputeStat;

/// Minimum `cache_bytes_per_column` required before streaming dictionary
/// accumulation activates, preserving tiny-page-size unit tests (`1`, `4096`).
pub(super) const MIN_STREAMING_DICT_CACHE_BYTES: u64 = 64 * 1024;

/// Average payload width above which raw-byte flushing risks premature page
/// splits (`>= MINIBLOCK_MAX_BYTE_LENGTH_PER_VALUE`).
const MIN_WIDE_AVG_VALUE_BYTES: u64 = 256;

/// Maximum logical values accumulated in one streaming dictionary page.
const MAX_STREAMING_DICT_VALUES: u64 = 1_000_000;

/// Maximum distinct fingerprints tracked by the zero-false-negative pre-filter
/// (`4096 * 2 * 8 B = 64 KiB` max slots; capped at 2048 entries -> `<= 32 KiB`).
const MAX_FP_ENTRIES: usize = 2048;

/// Immutable configuration resolved from field metadata, env vars, and
/// `EncodingOptions` for one `PrimitiveStructuralEncoder`.
#[derive(Debug, Clone)]
pub(super) struct StreamingDictConfig {
    pub(super) data_type: DataType,
    pub(super) bits_per_offset: u8,
    pub(super) divisor: u64,
    pub(super) max_cardinality: u64,
    pub(super) threshold_ratio: f64,
    pub(super) max_dict_bytes: usize,
    pub(super) cache_bytes_per_column: u64,
    /// Explicit `LANCE_ENCODING_DICT_TOO_SMALL` override, if present in env.
    pub(super) explicit_min_values: Option<u64>,
    /// Effective `dictionary_min_values()` (override or default `100`).
    pub(super) min_values: u64,
}

impl StreamingDictConfig {
    #[inline]
    fn offset_byte_width(&self) -> usize {
        usize::from(self.bits_per_offset / 8)
    }

    #[inline]
    fn max_signed_offset(&self) -> u64 {
        if self.bits_per_offset == 32 {
            i32::MAX as u64
        } else {
            i64::MAX as u64
        }
    }

    #[inline]
    fn entry_limit(&self, num_values: u64) -> u32 {
        let limit = num_values
            .checked_div(self.divisor.max(1))
            .unwrap_or(0)
            .min(self.max_cardinality)
            .min(i32::MAX as u64);
        limit as u32
    }
}

/// Output of flushing a `StreamingDictAccumulator`.
pub(super) enum PreEncodedPage {
    AllNull { num_values: u64 },
    Dictionary(Box<PreEncodedDictionary>),
}

/// Pre-built dictionary page ready for V2.1 / V2.2 / V2.3 page encoding.
pub(super) struct PreEncodedDictionary {
    pub(super) indices: DataBlock,
    pub(super) dictionary: DataBlock,
    pub(super) num_values: u64,
    pub(super) valid_count: u64,
    pub(super) max_value_len: u64,
    /// Exact backing buffer capacity bytes retained by `indices` and `dictionary`
    /// (`dict_data.capacity() + dict_offsets.capacity_bytes() + indices.capacity() * 4`).
    pub(super) retained_bytes: u64,
    /// True when `valid_count > 0` and every valid slot resolved to the exact
    /// same dictionary entry (so `dictionary` holds only that single payload
    /// and V2.2 `ConstantPrimitiveEncoding` can extract it zero-copy).
    pub(super) is_constant: bool,
}

impl PreEncodedDictionary {
    /// Consumes a constant pre-encoded dictionary (dropping `indices` first)
    /// and constructs a 1-element typed Arrow scalar without copying payload bytes.
    pub(super) fn into_constant_scalar(self, data_type: &DataType) -> Result<ArrayRef> {
        let Self {
            indices,
            dictionary,
            is_constant,
            ..
        } = self;
        drop(indices);
        if !is_constant {
            return Err(Error::internal(
                "into_constant_scalar called on non-constant PreEncodedDictionary",
            ));
        }
        let DataBlock::VariableWidth(var_block) = dictionary else {
            return Err(Error::internal(
                "PreEncodedDictionary dictionary must be VariableWidth",
            ));
        };
        let buf = var_block.data.into_buffer();
        let len = buf.len();
        match data_type {
            DataType::Binary => {
                let end = i32::try_from(len).map_err(|_| {
                    Error::invalid_input_source("Constant Binary value exceeds i32::MAX".into())
                })?;
                let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0i32, end]));
                Ok(Arc::new(BinaryArray::try_new(offsets, buf, None)?) as ArrayRef)
            }
            DataType::LargeBinary => {
                let end = i64::try_from(len).map_err(|_| {
                    Error::invalid_input_source(
                        "Constant LargeBinary value exceeds i64::MAX".into(),
                    )
                })?;
                let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0i64, end]));
                Ok(Arc::new(LargeBinaryArray::try_new(offsets, buf, None)?) as ArrayRef)
            }
            DataType::Utf8 => {
                let end = i32::try_from(len).map_err(|_| {
                    Error::invalid_input_source("Constant Utf8 value exceeds i32::MAX".into())
                })?;
                let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0i32, end]));
                Ok(Arc::new(StringArray::try_new(offsets, buf, None)?) as ArrayRef)
            }
            DataType::LargeUtf8 => {
                let end = i64::try_from(len).map_err(|_| {
                    Error::invalid_input_source("Constant LargeUtf8 value exceeds i64::MAX".into())
                })?;
                let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0i64, end]));
                Ok(Arc::new(LargeStringArray::try_new(offsets, buf, None)?) as ArrayRef)
            }
            other => Err(Error::internal(format!(
                "Unsupported data type for streaming dictionary scalar: {other}"
            ))),
        }
    }
}

/// Tracks whether all valid rows in the page resolved to a single dictionary entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValidIdxState {
    None,
    Single(i32),
    Multiple,
}

impl ValidIdxState {
    #[inline]
    fn record(&mut self, idx: i32) {
        match *self {
            Self::None => *self = Self::Single(idx),
            Self::Single(prev) if prev == idx => {}
            _ => *self = Self::Multiple,
        }
    }
}

/// Validated zero-copy view over a variable-width Arrow byte array.
enum ByteArrayView<'a> {
    I32 { offsets: &'a [i32], data: &'a [u8] },
    I64 { offsets: &'a [i64], data: &'a [u8] },
}

impl<'a> ByteArrayView<'a> {
    fn from_array(array: &'a ArrayRef, expected_type: &DataType) -> Result<Self> {
        if array.data_type() != expected_type {
            return Err(Error::invalid_input_source(
                format!(
                    "Streaming dictionary expected array of type {expected_type}, got {}",
                    array.data_type()
                )
                .into(),
            ));
        }
        match expected_type {
            DataType::Utf8 => {
                let arr = array.as_string::<i32>();
                Self::validate_i32(arr.value_offsets(), arr.value_data(), arr.len())
            }
            DataType::Binary => {
                let arr = array.as_binary::<i32>();
                Self::validate_i32(arr.value_offsets(), arr.value_data(), arr.len())
            }
            DataType::LargeUtf8 => {
                let arr = array.as_string::<i64>();
                Self::validate_i64(arr.value_offsets(), arr.value_data(), arr.len())
            }
            DataType::LargeBinary => {
                let arr = array.as_binary::<i64>();
                Self::validate_i64(arr.value_offsets(), arr.value_data(), arr.len())
            }
            other => Err(Error::invalid_input_source(
                format!("Unsupported data type for streaming dictionary: {other}").into(),
            )),
        }
    }

    fn validate_i32(offsets: &'a [i32], data: &'a [u8], len: usize) -> Result<Self> {
        if offsets.len() != len + 1 {
            return Err(Error::invalid_input_source(
                format!(
                    "Invalid variable-width offsets length {} for array of length {len}",
                    offsets.len()
                )
                .into(),
            ));
        }
        let mut prev = usize::try_from(offsets[0]).map_err(|_| {
            Error::invalid_input_source("Negative starting offset in variable-width array".into())
        })?;
        if prev > data.len() {
            return Err(Error::invalid_input_source(
                format!("Starting offset {prev} exceeds data length {}", data.len()).into(),
            ));
        }
        for &raw in &offsets[1..] {
            let cur = usize::try_from(raw).map_err(|_| {
                Error::invalid_input_source("Negative offset in variable-width array".into())
            })?;
            if cur < prev || cur > data.len() {
                return Err(Error::invalid_input_source(
                    format!(
                        "Out-of-bounds or non-monotonic offset ({prev}..{cur}) for data length {}",
                        data.len()
                    )
                    .into(),
                ));
            }
            prev = cur;
        }
        Ok(Self::I32 { offsets, data })
    }

    fn validate_i64(offsets: &'a [i64], data: &'a [u8], len: usize) -> Result<Self> {
        if offsets.len() != len + 1 {
            return Err(Error::invalid_input_source(
                format!(
                    "Invalid variable-width offsets length {} for array of length {len}",
                    offsets.len()
                )
                .into(),
            ));
        }
        let mut prev = usize::try_from(offsets[0]).map_err(|_| {
            Error::invalid_input_source("Negative starting offset in variable-width array".into())
        })?;
        if prev > data.len() {
            return Err(Error::invalid_input_source(
                format!("Starting offset {prev} exceeds data length {}", data.len()).into(),
            ));
        }
        for &raw in &offsets[1..] {
            let cur = usize::try_from(raw).map_err(|_| {
                Error::invalid_input_source("Negative offset in variable-width array".into())
            })?;
            if cur < prev || cur > data.len() {
                return Err(Error::invalid_input_source(
                    format!(
                        "Out-of-bounds or non-monotonic offset ({prev}..{cur}) for data length {}",
                        data.len()
                    )
                    .into(),
                ));
            }
            prev = cur;
        }
        Ok(Self::I64 { offsets, data })
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::I32 { offsets, .. } => offsets.len() - 1,
            Self::I64 { offsets, .. } => offsets.len() - 1,
        }
    }

    #[inline]
    fn payload_bytes(&self) -> u64 {
        match self {
            Self::I32 { offsets, .. } => (offsets[offsets.len() - 1] - offsets[0]) as u64,
            Self::I64 { offsets, .. } => (offsets[offsets.len() - 1] - offsets[0]) as u64,
        }
    }

    /// Physical data size matching `VariableWidthBlock::data_size()`.
    #[inline]
    fn raw_block_bytes(&self) -> u64 {
        match self {
            Self::I32 { offsets, .. } => self
                .payload_bytes()
                .saturating_add((offsets.len() * std::mem::size_of::<u32>()) as u64),
            Self::I64 { offsets, .. } => self
                .payload_bytes()
                .saturating_add((offsets.len() * std::mem::size_of::<u64>()) as u64),
        }
    }

    #[inline]
    fn value(&self, index: usize) -> &'a [u8] {
        match self {
            Self::I32 { offsets, data } => {
                let start = offsets[index] as usize;
                let end = offsets[index + 1] as usize;
                &data[start..end]
            }
            Self::I64 { offsets, data } => {
                let start = offsets[index] as usize;
                let end = offsets[index + 1] as usize;
                &data[start..end]
            }
        }
    }
}

enum DictOffsets {
    U32(Vec<u32>),
    U64(Vec<u64>),
}

impl DictOffsets {
    fn new(bits_per_offset: u8, init_cap: usize) -> Self {
        if bits_per_offset == 32 {
            let mut v = Vec::with_capacity(init_cap.max(2));
            v.push(0);
            Self::U32(v)
        } else {
            let mut v = Vec::with_capacity(init_cap.max(2));
            v.push(0);
            Self::U64(v)
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::U32(v) => v.len(),
            Self::U64(v) => v.len(),
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        match self {
            Self::U32(v) => v.capacity(),
            Self::U64(v) => v.capacity(),
        }
    }

    #[inline]
    fn capacity_bytes(&self) -> u64 {
        match self {
            Self::U32(v) => (v.capacity() * std::mem::size_of::<u32>()) as u64,
            Self::U64(v) => (v.capacity() * std::mem::size_of::<u64>()) as u64,
        }
    }

    #[inline]
    fn range(&self, idx: usize) -> (usize, usize) {
        match self {
            Self::U32(v) => (v[idx] as usize, v[idx + 1] as usize),
            Self::U64(v) => (v[idx] as usize, v[idx + 1] as usize),
        }
    }

    fn reserve_to(&mut self, target_cap: usize) {
        match self {
            Self::U32(v) => {
                if target_cap > v.capacity() {
                    v.reserve_exact(target_cap - v.len());
                }
            }
            Self::U64(v) => {
                if target_cap > v.capacity() {
                    v.reserve_exact(target_cap - v.len());
                }
            }
        }
    }

    #[inline]
    fn push_end(&mut self, end: usize) -> Option<()> {
        match self {
            Self::U32(v) => {
                v.push(u32::try_from(end).ok()?);
                Some(())
            }
            Self::U64(v) => {
                v.push(u64::try_from(end).ok()?);
                Some(())
            }
        }
    }

    fn into_lance_buffer(self) -> LanceBuffer {
        match self {
            Self::U32(v) => LanceBuffer::reinterpret_vec(v),
            Self::U64(v) => LanceBuffer::reinterpret_vec(v),
        }
    }
}

/// Computes a fast, allocation-free `(len, head_64, tail_64)` fingerprint hash.
///
/// Equal slices always produce identical fingerprints, so the number of distinct
/// fingerprints is a strict mathematical lower bound on distinct values.
#[inline]
fn fast_fingerprint(value: &[u8]) -> u64 {
    let mut hasher = Xxh3::new();
    hasher.update(&(value.len() as u64).to_le_bytes());
    if value.len() <= 128 {
        hasher.update(value);
    } else {
        hasher.update(&value[..64]);
        hasher.update(&value[value.len() - 64..]);
    }
    // Remap 0 -> 1 so 0 can act as the empty-slot sentinel in our compact set.
    let h = hasher.digest();
    if h == 0 { 1 } else { h }
}

/// Computes a bounded power-of-two slot count for the fingerprint prefilter
/// whose backing allocation (`table_len * 8 B`) fits strictly inside `headroom`,
/// or `None` if fewer than 32 slots fit.
#[inline]
fn prefilter_table_len(budget_entries: usize, headroom: u64) -> Option<usize> {
    if budget_entries == 0 {
        return None;
    }
    let desired_table_len = (budget_entries.clamp(16, MAX_FP_ENTRIES) * 2).next_power_of_two();
    let desired_table_bytes = (desired_table_len * std::mem::size_of::<u64>()) as u64;
    if desired_table_bytes <= headroom {
        Some(desired_table_len)
    } else {
        let max_slots = (headroom / std::mem::size_of::<u64>() as u64) as usize;
        if max_slots < 32 {
            return None;
        }
        // Largest power of two <= max_slots.
        Some(1usize << (usize::BITS - 1 - max_slots.leading_zeros()))
    }
}

/// Zero-false-negative bounded fingerprint pre-filter.
///
/// Returns `true` ONLY when a proven lower bound on distinct count or distinct
/// bytes already violates `max_dict_entries`, `max_dict_bytes`,
/// `max_encoded_size`, or `cache_bytes_per_column`.
fn fingerprint_prefilter_rejects(
    views: &[ByteArrayView<'_>],
    repdefs: &[&RepDefBuilder],
    total_values: u64,
    max_dict_entries: u32,
    max_encoded_size: usize,
    external_live_bytes: u64,
    config: &StreamingDictConfig,
) -> bool {
    let off_sz = config.offset_byte_width();
    let total_indices_bytes = (total_values as usize).saturating_mul(std::mem::size_of::<i32>());
    let budget_entries = (max_dict_entries as usize).min(MAX_FP_ENTRIES);
    if budget_entries == 0 {
        return true;
    }
    let headroom = config
        .cache_bytes_per_column
        .saturating_sub(external_live_bytes);
    // Never let the pre-filter's temporary hash table push peak memory past
    // `cache_bytes_per_column`; if headroom is tight, shrink or skip the
    // optional pre-filter and let the exact peak-checked probe decide.
    let Some(table_len) = prefilter_table_len(budget_entries, headroom) else {
        return false;
    };
    let max_fp_entries = (table_len / 2).min(MAX_FP_ENTRIES);
    let mask = table_len - 1;
    let mut slots = vec![0u64; table_len];
    let mut distinct_fp_count = 0usize;
    let mut distinct_fp_bytes = 0usize;
    let mut saw_null = false;

    enum FpAction {
        Continue,
        Reject,
        CapReached,
    }

    let mut insert_fp = |fp: u64, len: usize| -> FpAction {
        let mut slot = (fp as usize) & mask;
        loop {
            let existing = slots[slot];
            if existing == 0 {
                if distinct_fp_count >= max_fp_entries {
                    // Hit the pre-filter's own table cap without proving impossibility;
                    // hand off to the exact full-value probe.
                    return FpAction::CapReached;
                }
                slots[slot] = fp;
                distinct_fp_count += 1;
                distinct_fp_bytes = distinct_fp_bytes.saturating_add(len);
                let offsets_bytes = (distinct_fp_count + 1).saturating_mul(off_sz);
                let encoded_lb = distinct_fp_bytes
                    .saturating_add(total_indices_bytes)
                    .saturating_add(offsets_bytes);
                let mem_lb = external_live_bytes
                    .saturating_add(distinct_fp_bytes as u64)
                    .saturating_add(total_indices_bytes as u64);
                if distinct_fp_count > max_dict_entries as usize
                    || distinct_fp_bytes > config.max_dict_bytes
                    || encoded_lb > max_encoded_size
                    || mem_lb > config.cache_bytes_per_column
                {
                    return FpAction::Reject;
                }
                return if distinct_fp_count >= max_fp_entries {
                    FpAction::CapReached
                } else {
                    FpAction::Continue
                };
            }
            if existing == fp {
                return FpAction::Continue;
            }
            slot = (slot + 1) & mask;
        }
    };

    for (view, repdef) in views.iter().zip(repdefs.iter()) {
        let has_nulls = repdef.has_any_nulls();
        for i in 0..view.len() {
            if has_nulls && !repdef.validity_slot_is_valid(i) {
                if !saw_null {
                    saw_null = true;
                    // Insert the real `b""` fingerprint (0 bytes) so valid `""`
                    // rows share the same lower-bound bucket without overcounting.
                    match insert_fp(fast_fingerprint(b""), 0) {
                        FpAction::Reject => return true,
                        FpAction::CapReached => return false,
                        FpAction::Continue => {}
                    }
                }
                continue;
            }
            let val = view.value(i);
            let fp = fast_fingerprint(val);
            match insert_fp(fp, val.len()) {
                FpAction::Reject => return true,
                FpAction::CapReached => return false,
                FpAction::Continue => {}
            }
        }
    }
    false
}

/// Computes the next bounded capacity for a growing vector and the transient
/// reallocation bytes (`0` if `needed <= current_cap`, else `next_cap * elem_size`).
#[inline]
fn bounded_next_cap(
    current_cap: usize,
    needed: usize,
    elem_size: usize,
    max_total_bytes: u64,
) -> Option<(usize, u64)> {
    if needed <= current_cap {
        return Some((current_cap, 0));
    }
    let doubled = current_cap.saturating_mul(2).max(needed);
    let max_cap =
        usize::try_from(max_total_bytes / (elem_size.max(1) as u64)).unwrap_or(usize::MAX);
    if needed > max_cap {
        return None;
    }
    let target = doubled.min(max_cap).max(needed);
    let realloc_transient = (target as u64).checked_mul(elem_size as u64)?;
    Some((target, realloc_transient))
}

#[inline]
fn required_interner_slots(current_slots: usize, next_distinct: usize) -> Option<(usize, u64)> {
    let mut slots = current_slots.max(32);
    while next_distinct.saturating_mul(2) > slots {
        slots = slots.checked_mul(2)?;
    }
    if slots == current_slots {
        Some((slots, 0))
    } else {
        let transient = (slots as u64).checked_mul(std::mem::size_of::<u32>() as u64)?;
        Some((slots, transient))
    }
}

/// Planned capacities for an atomic commit that has already passed the strict
/// `projected_peak_bytes <= cache_bytes_per_column` check.
struct CommitPlan {
    interner_slots: usize,
    dict_data_cap: usize,
    offsets_cap: usize,
    hashes_cap: usize,
    indices_cap: usize,
    repdefs_cap: usize,
}

/// Bounded streaming dictionary accumulator for wide variable-width columns.
pub(super) struct StreamingDictAccumulator {
    config: StreamingDictConfig,
    interner: CompactInterner,
    dict_data: Vec<u8>,
    dict_offsets: DictOffsets,
    hashes: Vec<u64>,
    indices: Vec<i32>,
    repdefs: Vec<RepDefBuilder>,
    /// Conservative sum of `rd.retained_heap_bytes()` across `self.repdefs`.
    repdef_retained_bytes: u64,
    layer_count: usize,
    has_any_nulls: bool,
    row_number: u64,
    num_rows: u64,
    num_values: u64,
    valid_count: u64,
    raw_bytes: u64,
    decoded_payload_bytes: u64,
    max_value_len: u64,
    null_placeholder_idx: Option<i32>,
    valid_idx_state: ValidIdxState,
}

impl StreamingDictAccumulator {
    #[inline]
    pub(super) fn distinct_count(&self) -> usize {
        self.hashes.len()
    }

    /// Current committed + normalization-overhead memory footprint in bytes.
    #[cfg(test)]
    pub(super) fn accounted_memory_bytes(&self) -> u64 {
        let committed = (self.dict_data.capacity() as u64)
            .saturating_add(self.dict_offsets.capacity_bytes())
            .saturating_add((self.hashes.capacity() * std::mem::size_of::<u64>()) as u64)
            .saturating_add((self.interner.slots.capacity() * std::mem::size_of::<u32>()) as u64)
            .saturating_add((self.indices.capacity() * std::mem::size_of::<i32>()) as u64)
            .saturating_add((self.repdefs.capacity() * std::mem::size_of::<RepDefBuilder>()) as u64)
            .saturating_add(self.repdef_retained_bytes);
        committed.saturating_add(Self::normalize_peak_bytes(
            self.repdefs.len(),
            self.layer_count,
            self.num_values,
            self.has_any_nulls,
        ))
    }

    #[inline]
    fn normalize_peak_bytes(
        chunk_count: usize,
        layer_count: usize,
        num_values: u64,
        has_any_nulls: bool,
    ) -> u64 {
        let layers = layer_count.max(1) as u64;
        // `RepDefBuilder::normalize` calls `concat_layers` which allocates
        // `collected: Vec<&RawRepDef>` per layer even when all rows are valid,
        // plus the output `layers: Vec<RawRepDef>`.
        let concat_layers_peak = (chunk_count as u64)
            .saturating_mul(layers)
            .saturating_mul(std::mem::size_of::<usize>() as u64)
            .saturating_add(layers.saturating_mul(RepDefBuilder::raw_layer_size() as u64));
        if !has_any_nulls {
            return concat_layers_peak;
        }
        // When nulls exist, `concat_layers` concatenates validity bitmaps and
        // pure-validity serialization writes `u16` definition levels (`2 B/row`
        // fast path at `repdef.rs:632`).
        let validity_concat_bytes = num_values.div_ceil(8).saturating_mul(layers);
        let def_levels_bytes = num_values.saturating_mul(std::mem::size_of::<u16>() as u64);
        concat_layers_peak
            .saturating_add(validity_concat_bytes)
            .saturating_add(def_levels_bytes)
    }

    /// Computes exact worst-case peak memory bytes if we commit `add_*` into
    /// `self` while `probe_workspace_bytes` is simultaneously live, returning
    /// `Some((peak_bytes, CommitPlan))` only if `peak_bytes <= cache_bytes_per_column`.
    #[allow(clippy::too_many_arguments)]
    fn plan_peak_and_caps(
        &self,
        new_dict_bytes: usize,
        new_entries: usize,
        add_values: usize,
        add_chunks: usize,
        add_repdef_retained_bytes: u64,
        next_has_any_nulls: bool,
        probe_workspace_bytes: u64,
    ) -> Option<(u64, CommitPlan)> {
        let budget = self.config.cache_bytes_per_column;
        let off_sz = self.config.offset_byte_width();
        let next_dict_len = self.dict_data.len().checked_add(new_dict_bytes)?;
        let next_distinct = self.hashes.len().checked_add(new_entries)?;
        let next_offsets_len = self.dict_offsets.len().checked_add(new_entries)?;
        let next_indices_len = self.indices.len().checked_add(add_values)?;
        let next_repdefs_len = self.repdefs.len().checked_add(add_chunks)?;
        let next_num_values = self.num_values.checked_add(add_values as u64)?;

        let committed_base = (self.dict_data.capacity() as u64)
            .saturating_add(self.dict_offsets.capacity_bytes())
            .saturating_add((self.hashes.capacity() * std::mem::size_of::<u64>()) as u64)
            .saturating_add((self.interner.slots.capacity() * std::mem::size_of::<u32>()) as u64)
            .saturating_add((self.indices.capacity() * std::mem::size_of::<i32>()) as u64)
            .saturating_add((self.repdefs.capacity() * std::mem::size_of::<RepDefBuilder>()) as u64)
            .saturating_add(self.repdef_retained_bytes)
            .saturating_add(add_repdef_retained_bytes);

        let normalize_peak = Self::normalize_peak_bytes(
            next_repdefs_len,
            self.layer_count,
            next_num_values,
            next_has_any_nulls,
        );

        let fixed_floor = committed_base
            .saturating_add(probe_workspace_bytes)
            .saturating_add(normalize_peak);
        if fixed_floor > budget {
            return None;
        }

        // Allocate remaining headroom across any vectors that must reallocate,
        // charging BOTH old capacity (already in `committed_base`) AND new
        // capacity (in `realloc_transient`) while old + new coexist.
        let mut running = fixed_floor;

        let (interner_next_slots, interner_transient) =
            required_interner_slots(self.interner.slots.len(), next_distinct)?;
        let interner_post_delta = (interner_next_slots
            .saturating_sub(self.interner.slots.capacity())
            * std::mem::size_of::<u32>()) as u64;
        if running.saturating_add(interner_transient) > budget {
            return None;
        }
        // Track peak across sequential reallocations (each realloc briefly holds
        // old + new for that single vec while previously grown vecs are at their
        // new capacity).
        let mut peak = running.saturating_add(interner_transient);
        running = running.saturating_add(interner_post_delta);

        let mut grow_vec = |cur_cap: usize, needed: usize, elem_size: usize| -> Option<usize> {
            let headroom = budget.checked_sub(running)?;
            let (next_cap, transient) = bounded_next_cap(cur_cap, needed, elem_size, headroom)?;
            peak = peak.max(running.saturating_add(transient));
            let post_delta =
                (next_cap.saturating_sub(cur_cap) as u64).saturating_mul(elem_size as u64);
            running = running.saturating_add(post_delta);
            if peak > budget || running > budget {
                return None;
            }
            Some(next_cap)
        };

        let dict_data_cap = grow_vec(self.dict_data.capacity(), next_dict_len, 1)?;
        let offsets_cap = grow_vec(self.dict_offsets.capacity(), next_offsets_len, off_sz)?;
        let hashes_cap = grow_vec(
            self.hashes.capacity(),
            next_distinct,
            std::mem::size_of::<u64>(),
        )?;
        let indices_cap = grow_vec(
            self.indices.capacity(),
            next_indices_len,
            std::mem::size_of::<i32>(),
        )?;
        let repdefs_cap = grow_vec(
            self.repdefs.capacity(),
            next_repdefs_len,
            std::mem::size_of::<RepDefBuilder>(),
        )?;

        if peak > budget {
            return None;
        }

        Some((
            peak,
            CommitPlan {
                interner_slots: interner_next_slots,
                dict_data_cap,
                offsets_cap,
                hashes_cap,
                indices_cap,
                repdefs_cap,
            },
        ))
    }

    #[inline]
    fn lookup_existing(&self, key: &[u8], hash: u64) -> Option<i32> {
        let mut slot = (hash as usize) & self.interner.mask;
        loop {
            let entry = self.interner.slots[slot];
            if entry == EMPTY_INTERNER_SLOT {
                return None;
            }
            let idx = entry as usize;
            if self.hashes[idx] == hash {
                let (start, end) = self.dict_offsets.range(idx);
                if &self.dict_data[start..end] == key {
                    return Some(entry as i32);
                }
            }
            slot = (slot + 1) & self.interner.mask;
        }
    }

    /// Attempts to initialize a `StreamingDictAccumulator` from the currently
    /// buffered chunks plus the incoming chunk.
    ///
    /// Returns `Ok(None)` if the candidate fails wide-value eligibility,
    /// explicit `LANCE_ENCODING_DICT_TOO_SMALL`, the zero-false-negative
    /// fingerprint pre-filter, or any dictionary/memory budget.
    #[cfg(test)]
    pub(super) fn try_from_chunks(
        config: StreamingDictConfig,
        buffered_arrays: &[ArrayRef],
        buffered_repdefs: &[RepDefBuilder],
        incoming_array: &ArrayRef,
        incoming_repdef: &RepDefBuilder,
        row_number: u64,
        total_num_rows: u64,
    ) -> Result<Option<Self>> {
        Self::try_from_chunks_with_queue_capacity(
            config,
            buffered_arrays,
            buffered_arrays.len(),
            buffered_repdefs,
            buffered_repdefs.len(),
            0,
            incoming_array,
            incoming_repdef,
            row_number,
            total_num_rows,
        )
    }

    /// Attempts to initialize a `StreamingDictAccumulator` from the currently
    /// buffered chunks plus the incoming chunk, charging exact backing
    /// capacities (`buffered_arrays_capacity`, `buffered_repdefs_capacity`) of
    /// the caller's queue vectors and any additional live bytes (`extra_live_bytes`,
    /// e.g. an unpolled `EncodeTask` emitted in the same `maybe_encode` call)
    /// while they coexist with activation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_from_chunks_with_queue_capacity(
        config: StreamingDictConfig,
        buffered_arrays: &[ArrayRef],
        buffered_arrays_capacity: usize,
        buffered_repdefs: &[RepDefBuilder],
        buffered_repdefs_capacity: usize,
        extra_live_bytes: u64,
        incoming_array: &ArrayRef,
        incoming_repdef: &RepDefBuilder,
        row_number: u64,
        total_num_rows: u64,
    ) -> Result<Option<Self>> {
        if config.cache_bytes_per_column < MIN_STREAMING_DICT_CACHE_BYTES {
            return Ok(None);
        }

        // `AccumulationQueue` retains `buffered_arrays` (plus its full `Vec<ArrayRef>`
        // backing capacity) and `buffered_repdefs` (full `Vec<RepDefBuilder>` backing
        // capacity, retained validity backing buffers, and spare `RawRepDef` capacity)
        // until activation returns `Ok(Some(_))`. `incoming_repdef` may also already
        // hold deep-copied validity bytes (from `extract_validity`), and the caller
        // may hold `extra_live_bytes` (e.g. an unpolled flush future from the same
        // `maybe_encode` call). Charge all of them before sizing the prefilter, shell,
        // or commit plan.
        let chunk_count = buffered_arrays.len().saturating_add(1);
        let temp_views_bytes = (chunk_count.saturating_mul(
            std::mem::size_of::<ByteArrayView<'_>>() + std::mem::size_of::<&RepDefBuilder>(),
        )) as u64;
        let buffered_arrays_bytes: u64 = buffered_arrays
            .iter()
            .map(|a| a.get_array_memory_size() as u64)
            .fold(0u64, u64::saturating_add)
            .saturating_add(
                (buffered_arrays_capacity
                    .max(buffered_arrays.len())
                    .saturating_mul(std::mem::size_of::<ArrayRef>())) as u64,
            );
        let buffered_repdefs_struct_bytes = (buffered_repdefs_capacity
            .max(buffered_repdefs.len())
            .saturating_mul(std::mem::size_of::<RepDefBuilder>()))
            as u64;
        let buffered_repdefs_retained_bytes: u64 = buffered_repdefs
            .iter()
            .map(RepDefBuilder::retained_heap_bytes)
            .fold(0u64, u64::saturating_add);
        let incoming_repdef_retained_bytes = incoming_repdef.retained_heap_bytes();
        // `take_repdefs` clones each buffered and incoming `RepDefBuilder` (sharing
        // Arc-backed validity bitmaps, while allocating a new `Vec<RawRepDef>` per
        // builder and a temporary `Vec<RepDefBuilder>`).
        let cloned_layer_vec_bytes: u64 = buffered_repdefs
            .iter()
            .chain(std::iter::once(incoming_repdef))
            .map(|rd| {
                (rd.layer_count()
                    .saturating_mul(RepDefBuilder::raw_layer_size())) as u64
            })
            .fold(0u64, u64::saturating_add);
        let temp_owned_repdefs_bytes =
            (chunk_count.saturating_mul(std::mem::size_of::<RepDefBuilder>())) as u64;

        let pre_probe_live_bytes = extra_live_bytes
            .saturating_add(buffered_arrays_bytes)
            .saturating_add(buffered_repdefs_struct_bytes)
            .saturating_add(buffered_repdefs_retained_bytes)
            .saturating_add(incoming_repdef_retained_bytes)
            .saturating_add(temp_views_bytes);
        if pre_probe_live_bytes >= config.cache_bytes_per_column {
            return Ok(None);
        }

        let mut views = Vec::with_capacity(chunk_count);
        let mut repdefs_ref = Vec::with_capacity(chunk_count);
        let mut total_values = 0u64;
        let mut total_payload_bytes = 0u64;
        let mut total_raw_bytes = 0u64;
        let mut add_repdef_retained = 0u64;
        let mut any_nulls = false;
        let mut layer_count = incoming_repdef.layer_count();

        for (arr, rd) in buffered_arrays.iter().zip(buffered_repdefs.iter()) {
            // Preserve normal fallback for compatible alternate layouts such as
            // `Utf8View`/`BinaryView` written into a `Utf8`/`Binary` column.
            if !rd.has_only_validity() || arr.data_type() != &config.data_type {
                return Ok(None);
            }
            let view = ByteArrayView::from_array(arr, &config.data_type)?;
            total_values = total_values.saturating_add(view.len() as u64);
            total_payload_bytes = total_payload_bytes.saturating_add(view.payload_bytes());
            total_raw_bytes = total_raw_bytes.saturating_add(view.raw_block_bytes());
            add_repdef_retained = add_repdef_retained.saturating_add(rd.retained_heap_bytes());
            any_nulls |= rd.has_any_nulls();
            layer_count = layer_count.max(rd.layer_count());
            views.push(view);
            repdefs_ref.push(rd);
        }
        if !incoming_repdef.has_only_validity() || incoming_array.data_type() != &config.data_type {
            return Ok(None);
        }
        let incoming_view = ByteArrayView::from_array(incoming_array, &config.data_type)?;
        total_values = total_values.saturating_add(incoming_view.len() as u64);
        total_payload_bytes = total_payload_bytes.saturating_add(incoming_view.payload_bytes());
        total_raw_bytes = total_raw_bytes.saturating_add(incoming_view.raw_block_bytes());
        add_repdef_retained =
            add_repdef_retained.saturating_add(incoming_repdef.retained_heap_bytes());
        any_nulls |= incoming_repdef.has_any_nulls();
        views.push(incoming_view);
        repdefs_ref.push(incoming_repdef);

        if !(2..=MAX_STREAMING_DICT_VALUES).contains(&total_values) || total_raw_bytes == 0 {
            return Ok(None);
        }
        if total_num_rows != total_values {
            return Ok(None);
        }

        // Honor explicit `LANCE_ENCODING_DICT_TOO_SMALL = K` override strictly
        // at activation so flush-time de-expansion is never required.
        if let Some(explicit_min) = config.explicit_min_values
            && total_values < explicit_min
        {
            return Ok(None);
        }

        // Wide-value activation guard: skip narrow columns (>= min_values rows
        // with average value width < 256 B) to keep zero overhead on narrow data.
        let avg_value_bytes = total_payload_bytes / total_values;
        if avg_value_bytes < MIN_WIDE_AVG_VALUE_BYTES && total_values >= config.min_values {
            return Ok(None);
        }

        let max_dict_entries = config.entry_limit(total_values);
        if max_dict_entries == 0 {
            return Ok(None);
        }
        let max_encoded_size =
            usize::try_from((total_raw_bytes as f64 * config.threshold_ratio) as u64)
                .unwrap_or(usize::MAX);
        let total_indices_bytes =
            (total_values as usize).saturating_mul(std::mem::size_of::<i32>());
        if total_indices_bytes.saturating_add(config.offset_byte_width() * 2) > max_encoded_size {
            return Ok(None);
        }

        // `plan_peak_and_caps` already charges `add_repdef_retained` (covering
        // the Arc-shared validity bitmaps and one copy of each `RawRepDef` Vec),
        // so `activation_external_bytes` charges the remaining coexisting queue
        // and temporary allocations without double-counting shared validity Arcs.
        let activation_external_bytes = extra_live_bytes
            .saturating_add(buffered_arrays_bytes)
            .saturating_add(buffered_repdefs_struct_bytes)
            .saturating_add(cloned_layer_vec_bytes)
            .saturating_add(temp_views_bytes)
            .saturating_add(temp_owned_repdefs_bytes);
        if activation_external_bytes.saturating_add(add_repdef_retained)
            >= config.cache_bytes_per_column
        {
            return Ok(None);
        }

        // Zero-false-negative bounded fingerprint pre-filter (capped to fit
        // remaining headroom above `pre_probe_live_bytes`).
        if fingerprint_prefilter_rejects(
            &views,
            &repdefs_ref,
            total_values,
            max_dict_entries,
            max_encoded_size,
            pre_probe_live_bytes,
            &config,
        ) {
            return Ok(None);
        }

        // Verify the tiny empty accumulator shell itself fits in remaining headroom
        // before allocating its initial interner and offset vectors.
        let init_interner_entries = (max_dict_entries.min(64) as usize)
            .min((total_values as usize).min(64))
            .clamp(16, 1024);
        let init_shell_bytes = (((init_interner_entries * 2).next_power_of_two()
            * std::mem::size_of::<u32>())
            + 16 * config.offset_byte_width()) as u64;
        if pre_probe_live_bytes.saturating_add(init_shell_bytes) > config.cache_bytes_per_column {
            return Ok(None);
        }

        // Build empty accumulator shell and run the exact single-pass two-phase
        // probe + atomic commit across all chunks.
        let mut acc = Self {
            interner: CompactInterner::new(
                max_dict_entries.min(64),
                (total_values as usize).min(64),
            ),
            dict_data: Vec::new(),
            dict_offsets: DictOffsets::new(config.bits_per_offset, 16),
            hashes: Vec::new(),
            indices: Vec::new(),
            repdefs: Vec::new(),
            repdef_retained_bytes: 0,
            layer_count,
            has_any_nulls: false,
            row_number,
            num_rows: 0,
            num_values: 0,
            valid_count: 0,
            raw_bytes: 0,
            decoded_payload_bytes: 0,
            max_value_len: 0,
            null_placeholder_idx: None,
            valid_idx_state: ValidIdxState::None,
            config,
        };

        let ok = acc.probe_and_commit_views(
            &views,
            &repdefs_ref,
            total_values,
            total_raw_bytes,
            add_repdef_retained,
            any_nulls,
            activation_external_bytes,
            || {
                let mut owned = Vec::with_capacity(chunk_count);
                owned.extend(buffered_repdefs.iter().cloned());
                owned.push(incoming_repdef.clone());
                owned
            },
        );
        if ok { Ok(Some(acc)) } else { Ok(None) }
    }

    /// Atomically attempts to append one incoming chunk into an active
    /// `StreamingDictAccumulator`.
    ///
    /// Returns `Ok(true)` if the chunk was committed, or `Ok(false)` if any
    /// budget/invariant would be exceeded (leaving `self` 100% untouched).
    pub(super) fn try_append(
        &mut self,
        incoming_array: &ArrayRef,
        incoming_repdef: &RepDefBuilder,
        num_rows: u64,
    ) -> Result<bool> {
        if !incoming_repdef.has_only_validity()
            || incoming_array.data_type() != &self.config.data_type
        {
            return Ok(false);
        }
        let view = ByteArrayView::from_array(incoming_array, &self.config.data_type)?;
        let add_values = view.len() as u64;
        if add_values != num_rows {
            return Ok(false);
        }
        let add_raw_bytes = view.raw_block_bytes();
        let add_repdef_retained = incoming_repdef.retained_heap_bytes();
        let next_has_nulls = self.has_any_nulls || incoming_repdef.has_any_nulls();
        if incoming_repdef.layer_count() > self.layer_count {
            return Ok(false);
        }
        let temp_repdef_vec_bytes = std::mem::size_of::<RepDefBuilder>() as u64;
        let views = [view];
        let repdefs = [incoming_repdef];
        Ok(self.probe_and_commit_views(
            &views,
            &repdefs,
            add_values,
            add_raw_bytes,
            add_repdef_retained,
            next_has_nulls,
            temp_repdef_vec_bytes,
            || vec![incoming_repdef.clone()],
        ))
    }

    /// Single-pass two-phase probe + atomic commit.
    ///
    /// Phase 1 reads borrowed slices only, lazily allocates a tiny local probe
    /// table ONLY if at least one value is missing from `self.interner`, and
    /// checks every dictionary, offset, and worst-case peak-memory bound before
    /// touching `self`.
    #[allow(clippy::too_many_arguments)]
    fn probe_and_commit_views<'a>(
        &mut self,
        views: &[ByteArrayView<'a>],
        repdefs: &[&RepDefBuilder],
        add_values: u64,
        add_raw_bytes: u64,
        add_repdef_retained: u64,
        next_has_any_nulls: bool,
        external_live_bytes: u64,
        take_repdefs: impl FnOnce() -> Vec<RepDefBuilder>,
    ) -> bool {
        let Some(next_num_values) = self.num_values.checked_add(add_values) else {
            return false;
        };
        if next_num_values > MAX_STREAMING_DICT_VALUES {
            return false;
        }
        let max_dict_entries = self.config.entry_limit(next_num_values);
        if max_dict_entries == 0 || self.distinct_count() > max_dict_entries as usize {
            return false;
        }
        let next_raw_bytes = self.raw_bytes.saturating_add(add_raw_bytes);
        let max_encoded_size =
            usize::try_from((next_raw_bytes as f64 * self.config.threshold_ratio) as u64)
                .unwrap_or(usize::MAX);
        let off_sz = self.config.offset_byte_width();
        let max_signed_offset = self.config.max_signed_offset();
        let next_indices_bytes =
            (next_num_values as usize).saturating_mul(std::mem::size_of::<i32>());

        // Check basic feasibility before allocating `batch_indices`.
        let base_indices_alloc = (add_values as usize).saturating_mul(std::mem::size_of::<i32>());
        if self
            .plan_peak_and_caps(
                0,
                0,
                add_values as usize,
                views.len(),
                add_repdef_retained,
                next_has_any_nulls,
                external_live_bytes.saturating_add(base_indices_alloc as u64),
            )
            .is_none()
        {
            return false;
        }

        let mut batch_indices: Vec<i32> = Vec::new();
        batch_indices.reserve_exact(add_values as usize);

        // Lazily initialized ONLY when a value is not already in `self.interner`.
        // Hit-only batches allocate 0 bytes here.
        let mut new_entries: Vec<(&'a [u8], u64)> = Vec::new();
        let mut local_interner: Option<CompactInterner> = None;
        let mut new_dict_bytes = 0usize;
        let mut next_decoded_payload = self.decoded_payload_bytes;
        let mut next_valid_count = self.valid_count;
        let mut next_max_value_len = self.max_value_len;
        let mut next_null_placeholder = self.null_placeholder_idx;
        let mut next_valid_idx_state = self.valid_idx_state;
        let base_distinct = self.distinct_count();
        let mut prev_valid: Option<(&'a [u8], i32)> = None;

        let probe_workspace = |batch_idx: &Vec<i32>,
                               entries: &Vec<(&'a [u8], u64)>,
                               local: &Option<CompactInterner>|
         -> u64 {
            let b = (batch_idx.capacity() * std::mem::size_of::<i32>()) as u64;
            let e = (entries.capacity() * std::mem::size_of::<(&[u8], u64)>()) as u64;
            let l = local.as_ref().map_or(0, |i| {
                (i.slots.capacity() * std::mem::size_of::<u32>()) as u64
            });
            b.saturating_add(e).saturating_add(l)
        };

        let intern_key = |key: &'a [u8],
                          batch_idx: &Vec<i32>,
                          entries: &mut Vec<(&'a [u8], u64)>,
                          local: &mut Option<CompactInterner>,
                          new_bytes: &mut usize|
         -> Option<i32> {
            let hash = xxh3_64(key);
            if let Some(existing) = self.lookup_existing(key, hash) {
                return Some(existing);
            }
            if let Some(local_tbl) = local.as_mut() {
                let mut slot = (hash as usize) & local_tbl.mask;
                loop {
                    let entry = local_tbl.slots[slot];
                    if entry == EMPTY_INTERNER_SLOT {
                        break;
                    }
                    let local_i = entry as usize;
                    if entries[local_i].1 == hash && entries[local_i].0 == key {
                        return Some((base_distinct + local_i) as i32);
                    }
                    slot = (slot + 1) & local_tbl.mask;
                }
            }

            // Genuinely new distinct entry — check every hard limit BEFORE pushing.
            let next_distinct = base_distinct.checked_add(entries.len() + 1)?;
            if next_distinct > max_dict_entries as usize || next_distinct > i32::MAX as usize {
                return None;
            }
            let next_new_bytes = new_bytes.checked_add(key.len())?;
            let total_dict_bytes = self.dict_data.len().checked_add(next_new_bytes)?;
            if total_dict_bytes > self.config.max_dict_bytes
                || (total_dict_bytes as u64) > max_signed_offset
            {
                return None;
            }
            let projected_encoded = total_dict_bytes
                .saturating_add(next_indices_bytes)
                .saturating_add((next_distinct + 1).saturating_mul(off_sz));
            if projected_encoded > max_encoded_size {
                return None;
            }

            // Initialize or grow local probe table, accounting its bytes (and
            // any `grow` transient where old + new slots coexist) in peak budget
            // BEFORE allocating.
            let local_init_bytes = if local.is_none() {
                let init_entries = (max_dict_entries.min(64) as usize)
                    .min((add_values as usize).min(64))
                    .clamp(16, 1024);
                ((init_entries * 2).next_power_of_two() * std::mem::size_of::<u32>()) as u64
            } else {
                0
            };
            let local_grow_transient = match local.as_ref() {
                Some(tbl) if (entries.len() + 1) * 2 > tbl.slots.len() => {
                    (tbl.slots.len().checked_mul(2)? * std::mem::size_of::<u32>()) as u64
                }
                _ => 0,
            };
            let entries_grow_transient = if entries.len() == entries.capacity() {
                let next_cap = entries.capacity().saturating_mul(2).max(4);
                (next_cap * std::mem::size_of::<(&[u8], u64)>()) as u64
            } else {
                0
            };
            let pre_ws = external_live_bytes
                .saturating_add(probe_workspace(batch_idx, entries, local))
                .saturating_add(local_init_bytes)
                .saturating_add(local_grow_transient)
                .saturating_add(entries_grow_transient);
            self.plan_peak_and_caps(
                next_new_bytes,
                entries.len() + 1,
                add_values as usize,
                views.len(),
                add_repdef_retained,
                next_has_any_nulls,
                pre_ws,
            )?;

            let local_tbl = local.get_or_insert_with(|| {
                CompactInterner::new(max_dict_entries.min(64), (add_values as usize).min(64))
            });
            if (entries.len() + 1) * 2 > local_tbl.slots.len() {
                local_tbl.grow(entries.len(), |i| entries[i].1)?;
            }
            let local_idx = entries.len();
            entries.push((key, hash));
            *new_bytes = next_new_bytes;

            let mut slot = (hash as usize) & local_tbl.mask;
            while local_tbl.slots[slot] != EMPTY_INTERNER_SLOT {
                slot = (slot + 1) & local_tbl.mask;
            }
            local_tbl.slots[slot] = local_idx as u32;

            Some((base_distinct + local_idx) as i32)
        };

        for (view, repdef) in views.iter().zip(repdefs.iter()) {
            let has_nulls = repdef.has_any_nulls();
            for i in 0..view.len() {
                if has_nulls && !repdef.validity_slot_is_valid(i) {
                    let placeholder = match next_null_placeholder {
                        Some(idx) => idx,
                        None => {
                            let Some(idx) = intern_key(
                                b"",
                                &batch_indices,
                                &mut new_entries,
                                &mut local_interner,
                                &mut new_dict_bytes,
                            ) else {
                                return false;
                            };
                            next_null_placeholder = Some(idx);
                            idx
                        }
                    };
                    batch_indices.push(placeholder);
                    continue;
                }

                let val = view.value(i);
                let val_len = val.len() as u64;
                next_decoded_payload = next_decoded_payload.saturating_add(val_len);
                if next_decoded_payload > max_signed_offset {
                    return false;
                }
                next_valid_count += 1;
                if val_len > next_max_value_len {
                    next_max_value_len = val_len;
                }

                let idx = if let Some((prev_key, prev_idx)) = prev_valid
                    && prev_key == val
                {
                    prev_idx
                } else {
                    let Some(resolved) = intern_key(
                        val,
                        &batch_indices,
                        &mut new_entries,
                        &mut local_interner,
                        &mut new_dict_bytes,
                    ) else {
                        return false;
                    };
                    prev_valid = Some((val, resolved));
                    resolved
                };
                // Update on EVERY valid row (hit or miss) so `[null, <blob>, ""]`
                // cannot mistake `<blob>` for a Constant page.
                next_valid_idx_state.record(idx);
                batch_indices.push(idx);
            }
        }

        // Final end-of-batch budget & ratio verification (also covers hit-only
        // batches where `intern_key` never pushed a new entry).
        let final_distinct = base_distinct + new_entries.len();
        let final_dict_bytes = self.dict_data.len() + new_dict_bytes;
        let final_encoded = final_dict_bytes
            .saturating_add(next_indices_bytes)
            .saturating_add((final_distinct + 1).saturating_mul(off_sz));
        if final_distinct > max_dict_entries as usize
            || final_dict_bytes > self.config.max_dict_bytes
            || (final_dict_bytes as u64) > max_signed_offset
            || final_encoded > max_encoded_size
        {
            return false;
        }

        let ws = external_live_bytes.saturating_add(probe_workspace(
            &batch_indices,
            &new_entries,
            &local_interner,
        ));
        let Some((_peak, plan)) = self.plan_peak_and_caps(
            new_dict_bytes,
            new_entries.len(),
            add_values as usize,
            views.len(),
            add_repdef_retained,
            next_has_any_nulls,
            ws,
        ) else {
            return false;
        };

        // Drop local probe table BEFORE committing allocations so commit peak is
        // even tighter than accounted.
        drop(local_interner);

        // Phase 2: Atomic commit using exact planned capacities (no runaway doubling).
        if plan.interner_slots > self.interner.slots.len() {
            let hashes = &self.hashes;
            let grown = self
                .interner
                .grow_to(plan.interner_slots, hashes.len(), |i| hashes[i]);
            debug_assert!(grown.is_some());
        }
        if plan.dict_data_cap > self.dict_data.capacity() {
            self.dict_data
                .reserve_exact(plan.dict_data_cap - self.dict_data.len());
        }
        self.dict_offsets.reserve_to(plan.offsets_cap);
        if plan.hashes_cap > self.hashes.capacity() {
            self.hashes
                .reserve_exact(plan.hashes_cap - self.hashes.len());
        }
        if plan.indices_cap > self.indices.capacity() {
            self.indices
                .reserve_exact(plan.indices_cap - self.indices.len());
        }
        if plan.repdefs_cap > self.repdefs.capacity() {
            self.repdefs
                .reserve_exact(plan.repdefs_cap - self.repdefs.len());
        }

        for (key, hash) in new_entries {
            self.dict_data.extend_from_slice(key);
            let pushed = self.dict_offsets.push_end(self.dict_data.len());
            debug_assert!(pushed.is_some());
            let assigned = self.hashes.len() as u32;
            self.hashes.push(hash);
            let mut slot = (hash as usize) & self.interner.mask;
            while self.interner.slots[slot] != EMPTY_INTERNER_SLOT {
                slot = (slot + 1) & self.interner.mask;
            }
            self.interner.slots[slot] = assigned;
        }

        self.indices.extend_from_slice(&batch_indices);
        self.repdefs.extend(take_repdefs());
        self.repdef_retained_bytes = self
            .repdef_retained_bytes
            .saturating_add(add_repdef_retained);
        self.has_any_nulls = next_has_any_nulls;
        self.num_rows = self.num_rows.saturating_add(add_values);
        self.num_values = next_num_values;
        self.valid_count = next_valid_count;
        self.raw_bytes = next_raw_bytes;
        self.decoded_payload_bytes = next_decoded_payload;
        self.max_value_len = next_max_value_len;
        self.null_placeholder_idx = next_null_placeholder;
        self.valid_idx_state = next_valid_idx_state;
        true
    }

    /// Consumes the accumulator and produces a ready-to-encode page plus its
    /// aligned `RepDefBuilder` chunks, starting `row_number`, and `num_rows`.
    pub(super) fn finish(self) -> Result<(PreEncodedPage, Vec<RepDefBuilder>, u64, u64)> {
        let row_number = self.row_number;
        let num_rows = self.num_rows;
        let num_values = self.num_values;
        let repdefs = self.repdefs;

        if self.valid_count == 0 {
            return Ok((
                PreEncodedPage::AllNull { num_values },
                repdefs,
                row_number,
                num_rows,
            ));
        }

        let is_constant = matches!(self.valid_idx_state, ValidIdxState::Single(_));
        let retained_bytes = (self.dict_data.capacity() as u64)
            .saturating_add(self.dict_offsets.capacity_bytes())
            .saturating_add((self.indices.capacity() * std::mem::size_of::<i32>()) as u64);

        let mut dictionary_block = DataBlock::VariableWidth(VariableWidthBlock {
            data: LanceBuffer::reinterpret_vec(self.dict_data),
            offsets: self.dict_offsets.into_lance_buffer(),
            bits_per_offset: self.config.bits_per_offset,
            num_values: self.hashes.len() as u64,
            block_info: BlockInfo::default(),
        });
        dictionary_block.compute_stat();

        let mut indices_block = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(self.indices),
            bits_per_value: DICT_INDICES_BITS_PER_VALUE,
            num_values,
            block_info: BlockInfo::default(),
        });
        indices_block.compute_stat();

        Ok((
            PreEncodedPage::Dictionary(Box::new(PreEncodedDictionary {
                indices: indices_block,
                dictionary: dictionary_block,
                num_values,
                valid_count: self.valid_count,
                max_value_len: self.max_value_len,
                retained_bytes,
                is_constant,
            })),
            repdefs,
            row_number,
            num_rows,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer};

    fn test_config(data_type: DataType, cache_bytes: u64) -> StreamingDictConfig {
        let bits_per_offset = match data_type {
            DataType::Utf8 | DataType::Binary => 32,
            DataType::LargeUtf8 | DataType::LargeBinary => 64,
            _ => unreachable!(),
        };
        StreamingDictConfig {
            data_type,
            bits_per_offset,
            divisor: 2,
            max_cardinality: 65_536,
            threshold_ratio: 0.8,
            max_dict_bytes: 128 * 1024 * 1024,
            cache_bytes_per_column: cache_bytes,
            explicit_min_values: None,
            min_values: 100,
        }
    }

    fn make_pseudo_random_bytes(seed: u64, len: usize) -> Vec<u8> {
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

    fn exact_large_binary_array<'a>(values: impl IntoIterator<Item = &'a [u8]>) -> ArrayRef {
        let items: Vec<&'a [u8]> = values.into_iter().collect();
        let total_bytes: usize = items.iter().map(|s| s.len()).sum();
        let mut data = Vec::with_capacity(total_bytes);
        let mut offsets = Vec::with_capacity(items.len() + 1);
        offsets.push(0i64);
        for item in items {
            data.extend_from_slice(item);
            offsets.push(data.len() as i64);
        }
        Arc::new(
            LargeBinaryArray::try_new(
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                Buffer::from(data),
                None,
            )
            .unwrap(),
        )
    }

    fn repdef_from_array(arr: &ArrayRef) -> RepDefBuilder {
        let mut rd = RepDefBuilder::default();
        if let Some(nulls) = arr.nulls() {
            rd.add_validity_bitmap(nulls.clone());
        } else {
            rd.add_no_null(arr.len());
        }
        rd
    }

    #[test]
    fn test_streaming_dict_null_placeholder_and_valid_idx_state() {
        let blob = make_pseudo_random_bytes(1, 256 * 1024);
        // [null, <256 KiB blob>, ""] -> valid rows have TWO distinct entries (<blob> and ""),
        // so `constant_scalar` MUST be None even though `""` shares the null placeholder index!
        let arr: ArrayRef = Arc::new(LargeBinaryArray::from(vec![
            None,
            Some(blob.as_slice()),
            Some(b"".as_slice()),
            None,
            Some(blob.as_slice()),
            Some(b"".as_slice()),
        ]));
        let rd = repdef_from_array(&arr);
        let cfg = test_config(DataType::LargeBinary, 6 << 20);
        let acc = StreamingDictAccumulator::try_from_chunks(cfg, &[], &[], &arr, &rd, 0, 6)
            .unwrap()
            .expect("should activate for [null, blob, empty]");
        assert_eq!(acc.distinct_count(), 2);
        let (page, _, _, _) = acc.finish().unwrap();
        let PreEncodedPage::Dictionary(dict) = page else {
            panic!("expected dictionary page");
        };
        assert!(
            !dict.is_constant,
            "[null, blob, \"\"] must NOT produce constant page"
        );
        assert_eq!(dict.valid_count, 4);

        // [null, "", "", null] -> all valid rows are `""` -> `is_constant` MUST be true.
        let empty_arr: ArrayRef = Arc::new(LargeBinaryArray::from(vec![
            None,
            Some(b"".as_slice()),
            Some(b"".as_slice()),
            None,
        ]));
        let rd2 = repdef_from_array(&empty_arr);
        let cfg2 = test_config(DataType::LargeBinary, 6 << 20);
        let acc2 =
            StreamingDictAccumulator::try_from_chunks(cfg2, &[], &[], &empty_arr, &rd2, 0, 4)
                .unwrap()
                .expect("should activate for [null, empty]");
        let (page2, _, _, _) = acc2.finish().unwrap();
        let PreEncodedPage::Dictionary(dict2) = page2 else {
            panic!("expected dictionary page");
        };
        assert!(dict2.is_constant, "[null, \"\"] must produce constant page");
        let scalar = dict2.into_constant_scalar(&DataType::LargeBinary).unwrap();
        assert_eq!(scalar.as_binary::<i64>().value(0), b"");

        // [null, <blob>, <blob>, null] -> `is_constant` MUST be true and zero-copy extract <blob>.
        let single_arr: ArrayRef = Arc::new(LargeBinaryArray::from(vec![
            None,
            Some(blob.as_slice()),
            Some(blob.as_slice()),
            None,
        ]));
        let rd3 = repdef_from_array(&single_arr);
        let cfg3 = test_config(DataType::LargeBinary, 6 << 20);
        let acc3 =
            StreamingDictAccumulator::try_from_chunks(cfg3, &[], &[], &single_arr, &rd3, 0, 4)
                .unwrap()
                .expect("should activate for [null, blob, blob]");
        let (page3, _, _, _) = acc3.finish().unwrap();
        let PreEncodedPage::Dictionary(dict3) = page3 else {
            panic!("expected dictionary page");
        };
        assert!(
            dict3.is_constant,
            "[null, blob, blob] must produce constant page"
        );
        let scalar3 = dict3.into_constant_scalar(&DataType::LargeBinary).unwrap();
        assert_eq!(scalar3.as_binary::<i64>().value(0), blob.as_slice());
    }

    #[test]
    fn test_streaming_dict_prefilter_zero_false_negatives() {
        // Periodic 88 + 88 rows x 44 KiB with 64 distinct values (period 64):
        // buffered queue (~3.8 MiB) + 64 distinct values (~2.8 MiB) fits inside 8 MiB
        // and must NOT suffer a false negative from sampling.
        let distinct: Vec<Vec<u8>> = (0..64)
            .map(|i| make_pseudo_random_bytes(100 + i as u64, 44 * 1024))
            .collect();
        let batch0 = exact_large_binary_array((0..88).map(|i| distinct[i % 64].as_slice()));
        let batch1 = exact_large_binary_array((0..88).map(|i| distinct[(88 + i) % 64].as_slice()));
        let rd0 = repdef_from_array(&batch0);
        let rd1 = repdef_from_array(&batch1);
        let periodic_budget = 8 << 20;
        let cfg = test_config(DataType::LargeBinary, periodic_budget);
        let acc = StreamingDictAccumulator::try_from_chunks(
            cfg,
            std::slice::from_ref(&batch0),
            &[rd0],
            &batch1,
            &rd1,
            0,
            176,
        )
        .unwrap()
        .expect("88+88 period-64 wide candidate must activate without false negative");
        assert_eq!(acc.distinct_count(), 64);
        assert!(
            (batch0.get_array_memory_size() as u64).saturating_add(acc.accounted_memory_bytes())
                <= periodic_budget
        );

        // Adjacent equal pairs (64 + 64 rows x 96 KiB, 32 distinct values):
        // buffered queue (~6 MiB) + 32 distinct values (~3 MiB) fits inside 12 MiB and activates.
        let pairs: Vec<Vec<u8>> = (0..32)
            .map(|i| make_pseudo_random_bytes(500 + i as u64, 96 * 1024))
            .collect();
        let p0 = exact_large_binary_array((0..64).map(|i| pairs[(i / 2) % 32].as_slice()));
        let p1 = exact_large_binary_array((0..64).map(|i| pairs[(i / 2) % 32].as_slice()));
        let prd0 = repdef_from_array(&p0);
        let prd1 = repdef_from_array(&p1);
        let pair_budget = 12 << 20;
        let pcfg = test_config(DataType::LargeBinary, pair_budget);
        let pacc = StreamingDictAccumulator::try_from_chunks(
            pcfg,
            std::slice::from_ref(&p0),
            &[prd0],
            &p1,
            &prd1,
            0,
            128,
        )
        .unwrap()
        .expect("adjacent-pair wide candidate must activate");
        assert_eq!(pacc.distinct_count(), 32);
        assert!(
            (p0.get_array_memory_size() as u64).saturating_add(pacc.accounted_memory_bytes())
                <= pair_budget
        );

        // Shared 64-byte prefix + 64-byte suffix with unique middles: fingerprint collides,
        // so pre-filter MUST NOT reject falsely, and full-value exact interner cleanly rejects
        // because all values are distinct.
        let head = make_pseudo_random_bytes(777, 64);
        let tail = make_pseudo_random_bytes(888, 64);
        let unique_mid: Vec<Vec<u8>> = (0..32)
            .map(|i| {
                let mut v = Vec::with_capacity(4096);
                v.extend_from_slice(&head);
                v.extend_from_slice(&make_pseudo_random_bytes(1000 + i as u64, 4096 - 128));
                v.extend_from_slice(&tail);
                v
            })
            .collect();
        let uarr: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values(
            unique_mid.iter().map(Vec::as_slice),
        ));
        let urd = repdef_from_array(&uarr);
        let ucfg = test_config(DataType::LargeBinary, 6 << 20);
        assert!(
            StreamingDictAccumulator::try_from_chunks(ucfg, &[], &[], &uarr, &urd, 0, 32)
                .unwrap()
                .is_none(),
            "all-unique values sharing head/tail must be rejected by exact interner"
        );
    }

    #[test]
    fn test_streaming_dict_explicit_min_values_and_guards() {
        let b0 = make_pseudo_random_bytes(10, 512 * 1024);
        let b1 = make_pseudo_random_bytes(11, 512 * 1024);
        let chunk: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values((0..8).map(|i| {
            if i % 2 == 0 {
                b0.as_slice()
            } else {
                b1.as_slice()
            }
        })));
        let rd = repdef_from_array(&chunk);

        // Explicit K=1000 with 8-row candidate must NOT activate (prevents flush-time de-expansion OOM).
        let mut cfg = test_config(DataType::LargeBinary, 6 << 20);
        cfg.explicit_min_values = Some(1000);
        cfg.min_values = 1000;
        assert!(
            StreamingDictAccumulator::try_from_chunks(cfg.clone(), &[], &[], &chunk, &rd, 0, 8)
                .unwrap()
                .is_none()
        );

        // Candidate already satisfying K=1000 MUST activate.
        let big: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values((0..1000).map(|i| {
            if i % 2 == 0 {
                b0.as_slice()
            } else {
                b1.as_slice()
            }
        })));
        let big_rd = repdef_from_array(&big);
        assert!(
            StreamingDictAccumulator::try_from_chunks(cfg, &[], &[], &big, &big_rd, 0, 1000)
                .unwrap()
                .is_some()
        );

        // Tiny cache (< 64 KiB) must NOT activate.
        let tiny_cfg = test_config(DataType::LargeBinary, 4096);
        assert!(
            StreamingDictAccumulator::try_from_chunks(tiny_cfg, &[], &[], &chunk, &rd, 0, 8)
                .unwrap()
                .is_none()
        );

        // Narrow columns (< 256 B/val and >= min_values) must NOT activate.
        let narrow: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..200).map(|i| if i % 2 == 0 { "alpha" } else { "beta" }),
        ));
        let nrd = repdef_from_array(&narrow);
        let ncfg = test_config(DataType::Utf8, 6 << 20);
        assert!(
            StreamingDictAccumulator::try_from_chunks(ncfg, &[], &[], &narrow, &nrd, 0, 200)
                .unwrap()
                .is_none()
        );

        // DICT_DIVISOR = 1_000_000 disables dictionary (entry_limit == 0).
        let mut div_cfg = test_config(DataType::LargeBinary, 6 << 20);
        div_cfg.divisor = 1_000_000;
        assert!(
            StreamingDictAccumulator::try_from_chunks(div_cfg, &[], &[], &chunk, &rd, 0, 8)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn test_streaming_dict_peak_memory_and_repdef_accounting() {
        // 1) Thousands of 1-row all-valid chunks must stay strictly <= cache_bytes_per_column
        // and reject cleanly once RepDefVec + concat_layers overhead reaches budget.
        let budget = 256 * 1024u64;
        let payload = make_pseudo_random_bytes(42, 4096);
        let init: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values([
            payload.as_slice(),
            payload.as_slice(),
        ]));
        let init_rd = repdef_from_array(&init);
        let cfg = test_config(DataType::LargeBinary, budget);
        let mut acc =
            StreamingDictAccumulator::try_from_chunks(cfg, &[], &[], &init, &init_rd, 0, 2)
                .unwrap()
                .expect("init should succeed");
        let one_row: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values([payload.as_slice()]));
        let one_rd = repdef_from_array(&one_row);
        let mut accepted = 0usize;
        let mut rejected = false;
        for _ in 0..8000 {
            if acc.try_append(&one_row, &one_rd, 1).unwrap() {
                accepted += 1;
                assert!(
                    acc.accounted_memory_bytes() <= budget,
                    "accounted memory {} exceeded budget {}",
                    acc.accounted_memory_bytes(),
                    budget
                );
            } else {
                rejected = true;
                break;
            }
        }
        assert!(accepted > 100);
        assert!(
            rejected,
            "1-row chunk stream must hit RepDef/concat_layers budget and flush cleanly"
        );

        // 2) Over-allocated sliced validity buffer (keep_original_array = true) with at least
        // one null (so `add_validity_bitmap` retains the buffer rather than folding to NoNull)
        // must charge its full backing `inner().capacity()` so it cannot blow past budget.
        let backing = Buffer::from(vec![0xFEu8; 512 * 1024]); // 512 KiB backing buffer, bit 0 is null
        let sliced_bb = BooleanBuffer::new(backing, 0, 4);
        let mut oversized_rd = RepDefBuilder::default();
        oversized_rd.add_validity_bitmap(NullBuffer::new(sliced_bb));
        assert!(oversized_rd.retained_heap_bytes() >= 512 * 1024);
        let small_arr: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values([
            payload.as_slice(),
            payload.as_slice(),
            payload.as_slice(),
            payload.as_slice(),
        ]));
        let tight_cfg = test_config(DataType::LargeBinary, 256 * 1024);
        assert!(
            StreamingDictAccumulator::try_from_chunks(
                tight_cfg,
                &[],
                &[],
                &small_arr,
                &oversized_rd,
                0,
                4,
            )
            .unwrap()
            .is_none(),
            "oversized backing validity buffer must be rejected under 256 KiB budget"
        );
    }

    #[test]
    fn test_streaming_dict_signed_i32_decoded_payload_limit() {
        // 32-bit `Binary` enforces decoded_payload_bytes <= i32::MAX across the page!
        // A 1 MiB blob repeated 2048 times exceeds i32::MAX (2 GiB) decoded payload bytes
        // even though dictionary data is only 1 MiB.
        let blob = make_pseudo_random_bytes(99, 1024 * 1024);
        let batch: ArrayRef = Arc::new(BinaryArray::from_iter_values(
            (0..256).map(|_| blob.as_slice()),
        ));
        let rd = repdef_from_array(&batch);
        let cfg = test_config(DataType::Binary, 64 << 20);
        let mut acc = StreamingDictAccumulator::try_from_chunks(cfg, &[], &[], &batch, &rd, 0, 256)
            .unwrap()
            .expect("first 256 MiB logical batch fits");
        let mut batches_accepted = 1usize;
        for _ in 0..10 {
            if acc.try_append(&batch, &rd, 256).unwrap() {
                batches_accepted += 1;
            } else {
                break;
            }
        }
        // 7 * 256 MiB = 1792 MiB <= 2047.99 MiB, 8 * 256 MiB = 2048 MiB > i32::MAX -> rejected!
        assert_eq!(batches_accepted, 7);
        assert!(acc.decoded_payload_bytes <= i32::MAX as u64);
    }

    #[test]
    fn test_streaming_dict_atomic_rejection_on_cardinality_shift() {
        let b0 = make_pseudo_random_bytes(1, 64 * 1024);
        let b1 = make_pseudo_random_bytes(2, 64 * 1024);
        let low_card: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values((0..16).map(|i| {
            if i % 2 == 0 {
                b0.as_slice()
            } else {
                b1.as_slice()
            }
        })));
        let low_rd = repdef_from_array(&low_card);
        let cfg = test_config(DataType::LargeBinary, 1 << 20);
        let mut acc =
            StreamingDictAccumulator::try_from_chunks(cfg, &[], &[], &low_card, &low_rd, 0, 16)
                .unwrap()
                .expect("low-cardinality init");
        assert_eq!(acc.num_values, 16);
        assert_eq!(acc.distinct_count(), 2);

        // Shift to 16 unique 64 KiB blobs (1 MiB > budget and > ratio): must reject
        // atomically without mutating `acc`.
        let unique: Vec<Vec<u8>> = (0..16)
            .map(|i| make_pseudo_random_bytes(1000 + i as u64, 64 * 1024))
            .collect();
        let high_card: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values(
            unique.iter().map(Vec::as_slice),
        ));
        let high_rd = repdef_from_array(&high_card);
        assert!(!acc.try_append(&high_card, &high_rd, 16).unwrap());
        assert_eq!(acc.num_values, 16);
        assert_eq!(acc.distinct_count(), 2);
        assert_eq!(acc.indices.len(), 16);
        assert_eq!(acc.repdefs.len(), 1);

        // Single mixed chunk: long repeated prefix (16 rows of b0/b1) + unique tail (16 unique
        // 64 KiB values) in one chunk -> total raw 2 MiB, distinct 18 (~1.125 MiB > 1 MiB budget)
        // -> rejected cleanly without partial mutation.
        let mut mixed_vals: Vec<&[u8]> = (0..16)
            .map(|i| {
                if i % 2 == 0 {
                    b0.as_slice()
                } else {
                    b1.as_slice()
                }
            })
            .collect();
        mixed_vals.extend(unique.iter().map(Vec::as_slice));
        let mixed_chunk: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values(mixed_vals));
        let mixed_rd = repdef_from_array(&mixed_chunk);
        assert!(!acc.try_append(&mixed_chunk, &mixed_rd, 32).unwrap());
        assert_eq!(acc.num_values, 16);
        assert_eq!(acc.distinct_count(), 2);
    }

    #[test]
    fn test_streaming_dict_view_type_fallback_no_error() {
        use arrow_array::{BinaryViewArray, StringViewArray};

        let s0 = "a".repeat(64 * 1024);
        let s1 = "b".repeat(64 * 1024);
        let utf8_arr: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..8).map(|i| if i % 2 == 0 { s0.as_str() } else { s1.as_str() }),
        ));
        let utf8_view_arr: ArrayRef = Arc::new(StringViewArray::from_iter_values(
            (0..8).map(|i| if i % 2 == 0 { s0.as_str() } else { s1.as_str() }),
        ));
        let utf8_rd = repdef_from_array(&utf8_arr);
        let utf8_view_rd = repdef_from_array(&utf8_view_arr);
        let utf8_cfg = test_config(DataType::Utf8, 256 * 1024);

        // Activation with Utf8View (either incoming or buffered) must return Ok(None), not Err.
        assert!(
            StreamingDictAccumulator::try_from_chunks(
                utf8_cfg.clone(),
                &[],
                &[],
                &utf8_view_arr,
                &utf8_view_rd,
                0,
                8,
            )
            .unwrap()
            .is_none()
        );
        assert!(
            StreamingDictAccumulator::try_from_chunks(
                utf8_cfg.clone(),
                std::slice::from_ref(&utf8_view_arr),
                std::slice::from_ref(&utf8_view_rd),
                &utf8_arr,
                &utf8_rd,
                0,
                16,
            )
            .unwrap()
            .is_none()
        );

        // Appending Utf8View to an active Utf8 accumulator must return Ok(false), leaving acc intact.
        let mut utf8_acc = StreamingDictAccumulator::try_from_chunks(
            utf8_cfg,
            &[],
            &[],
            &utf8_arr,
            &utf8_rd,
            0,
            8,
        )
        .unwrap()
        .expect("utf8 activation should succeed");
        assert!(
            !utf8_acc
                .try_append(&utf8_view_arr, &utf8_view_rd, 8)
                .unwrap()
        );
        assert_eq!(utf8_acc.num_values, 8);
        assert_eq!(utf8_acc.distinct_count(), 2);

        // Same checks for Binary / BinaryView.
        let b0 = make_pseudo_random_bytes(501, 64 * 1024);
        let b1 = make_pseudo_random_bytes(502, 64 * 1024);
        let bin_arr: ArrayRef = Arc::new(BinaryArray::from_iter_values((0..8).map(|i| {
            if i % 2 == 0 {
                b0.as_slice()
            } else {
                b1.as_slice()
            }
        })));
        let bin_view_arr: ArrayRef = Arc::new(BinaryViewArray::from_iter_values((0..8).map(|i| {
            if i % 2 == 0 {
                b0.as_slice()
            } else {
                b1.as_slice()
            }
        })));
        let bin_rd = repdef_from_array(&bin_arr);
        let bin_view_rd = repdef_from_array(&bin_view_arr);
        let bin_cfg = test_config(DataType::Binary, 256 * 1024);

        assert!(
            StreamingDictAccumulator::try_from_chunks(
                bin_cfg.clone(),
                &[],
                &[],
                &bin_view_arr,
                &bin_view_rd,
                0,
                8,
            )
            .unwrap()
            .is_none()
        );
        let mut bin_acc =
            StreamingDictAccumulator::try_from_chunks(bin_cfg, &[], &[], &bin_arr, &bin_rd, 0, 8)
                .unwrap()
                .expect("binary activation should succeed");
        assert!(!bin_acc.try_append(&bin_view_arr, &bin_view_rd, 8).unwrap());
        assert_eq!(bin_acc.num_values, 8);
        assert_eq!(bin_acc.distinct_count(), 2);
    }

    #[test]
    fn test_streaming_dict_activation_charges_buffered_queue_memory() {
        // 8 MiB cache with 15 buffered distinct 512 KiB values (~7.5 MiB exact capacity)
        // followed by the same 15 values (~7.5 MiB): keeping the buffered queue alive
        // while copying all 7.5 MiB into `dict_data` would reach ~15 MiB > 8 MiB and
        // must be rejected AFTER passing the initial `pre_probe_live_bytes < budget` check.
        let budget = 8 << 20;
        let vals: Vec<Vec<u8>> = (0..15)
            .map(|i| make_pseudo_random_bytes(2000 + i as u64, 512 * 1024))
            .collect();
        let buffered = exact_large_binary_array(vals.iter().map(Vec::as_slice));
        let incoming = exact_large_binary_array(vals.iter().map(Vec::as_slice));
        assert!(
            (buffered.get_array_memory_size() as u64) < budget - (256 * 1024),
            "precondition: exact-capacity buffered array must be strictly < 8 MiB (got {})",
            buffered.get_array_memory_size()
        );
        let buffered_rd = repdef_from_array(&buffered);
        let incoming_rd = repdef_from_array(&incoming);
        let cfg = test_config(DataType::LargeBinary, budget);
        assert!(
            StreamingDictAccumulator::try_from_chunks(
                cfg,
                std::slice::from_ref(&buffered),
                std::slice::from_ref(&buffered_rd),
                &incoming,
                &incoming_rd,
                0,
                30,
            )
            .unwrap()
            .is_none(),
            "buffered queue (~7.5 MiB) + copied dict (~7.5 MiB) exceeds 8 MiB cache"
        );

        // Positive control: 4 MiB buffered of 2 distinct 256 KiB values (~512 KiB dict)
        // under a 6 MiB cache fits strictly within 6 MiB even while buffered arrays coexist.
        let tight_budget = 6 << 20;
        let d0 = make_pseudo_random_bytes(3001, 256 * 1024);
        let d1 = make_pseudo_random_bytes(3002, 256 * 1024);
        let buf4m = exact_large_binary_array((0..16).map(|i| {
            if i % 2 == 0 {
                d0.as_slice()
            } else {
                d1.as_slice()
            }
        }));
        let inc4m = exact_large_binary_array((0..16).map(|i| {
            if i % 2 == 0 {
                d0.as_slice()
            } else {
                d1.as_slice()
            }
        }));
        let buf4m_rd = repdef_from_array(&buf4m);
        let inc4m_rd = repdef_from_array(&inc4m);
        let tight_cfg = test_config(DataType::LargeBinary, tight_budget);
        let acc = StreamingDictAccumulator::try_from_chunks(
            tight_cfg,
            std::slice::from_ref(&buf4m),
            std::slice::from_ref(&buf4m_rd),
            &inc4m,
            &inc4m_rd,
            0,
            32,
        )
        .unwrap()
        .expect("4 MiB buffered + 512 KiB dict fits inside 6 MiB cache");
        let combined =
            (buf4m.get_array_memory_size() as u64).saturating_add(acc.accounted_memory_bytes());
        assert!(
            combined <= tight_budget,
            "buffered + accounted {} exceeded budget {}",
            combined,
            tight_budget
        );

        // Tight 64 KiB cache with exact ~60 KiB buffered and 4,096 incoming repeated 256 B
        // values: passes initial guard (< 64 KiB), caps fingerprint pre-filter slots to fit
        // remaining headroom instead of allocating 32 KiB, and rejects cleanly because
        // 60 KiB buffered + 16 KiB indices > 64 KiB.
        let min_budget = MIN_STREAMING_DICT_CACHE_BYTES; // 64 KiB
        let b256 = make_pseudo_random_bytes(4001, 256);
        let buf60k = exact_large_binary_array((0..235).map(|_| b256.as_slice()));
        let inc4k = exact_large_binary_array((0..4096).map(|_| b256.as_slice()));
        assert!(
            (buf60k.get_array_memory_size() as u64) < min_budget - 2048,
            "precondition: exact-capacity buffered array must be strictly < 62 KiB (got {})",
            buf60k.get_array_memory_size()
        );
        let buf60k_rd = repdef_from_array(&buf60k);
        let inc4k_rd = repdef_from_array(&inc4k);
        let min_cfg = test_config(DataType::LargeBinary, min_budget);
        assert!(
            StreamingDictAccumulator::try_from_chunks(
                min_cfg.clone(),
                std::slice::from_ref(&buf60k),
                std::slice::from_ref(&buf60k_rd),
                &inc4k,
                &inc4k_rd,
                0,
                235 + 4096,
            )
            .unwrap()
            .is_none(),
            "60 KiB buffered + 4,096 indices exceeds 64 KiB cache"
        );

        // Spare Vec capacity on buffered_arrays / buffered_repdefs must be charged too:
        // a tiny buffered array with 4,096 spare ArrayRef slots (64 KiB) exceeds a 64 KiB cache.
        let tiny_buf = exact_large_binary_array((0..4).map(|_| b256.as_slice()));
        let tiny_buf_rd = repdef_from_array(&tiny_buf);
        let tiny_inc = exact_large_binary_array((0..4).map(|_| b256.as_slice()));
        let tiny_inc_rd = repdef_from_array(&tiny_inc);
        assert!(
            StreamingDictAccumulator::try_from_chunks_with_queue_capacity(
                min_cfg.clone(),
                std::slice::from_ref(&tiny_buf),
                4096,
                std::slice::from_ref(&tiny_buf_rd),
                1,
                0,
                &tiny_inc,
                &tiny_inc_rd,
                0,
                8,
            )
            .unwrap()
            .is_none(),
            "spare buffered_arrays Vec capacity alone fills 64 KiB budget and must reject"
        );

        // Incoming deep-copied validity bytes must be charged in `pre_probe_live_bytes`
        // BEFORE sizing the fingerprint prefilter or initial accumulator shell:
        // 112 x 256 B (~28 KiB) buffered + 32,768-row nullable incoming of 320 B values
        // (avg 280 B/row >= 256 B wide-value guard, with 4 KiB copied validity) leaves
        // < 32 KiB headroom under a 64 KiB cache, so the prefilter shrinks to <= 16 KiB
        // (`<= 2048` slots) instead of allocating 32 KiB (`4096` slots).
        let buf112 = exact_large_binary_array((0..112).map(|_| b256.as_slice()));
        let buf112_rd = repdef_from_array(&buf112);
        let b320 = make_pseudo_random_bytes(4002, 320);
        let nullable_32k: ArrayRef = Arc::new(LargeBinaryArray::from_iter((0..32_768).map(|i| {
            if i % 8 == 0 {
                None
            } else {
                Some(b320.as_slice())
            }
        })));
        let nullable_32k_rd = repdef_from_array(&nullable_32k);
        assert!(nullable_32k_rd.retained_heap_bytes() >= 4096);
        let pre_probe_with_incoming = (buf112.get_array_memory_size() as u64)
            .saturating_add(buf112_rd.retained_heap_bytes())
            .saturating_add(nullable_32k_rd.retained_heap_bytes());
        let headroom = min_budget.saturating_sub(pre_probe_with_incoming);
        assert!(
            headroom < 32 * 1024,
            "precondition: remaining headroom ({headroom}) must be < 32 KiB"
        );
        let shrunk_slots = prefilter_table_len(MAX_FP_ENTRIES, headroom)
            .expect("headroom ~30 KiB should still allow a shrunk prefilter table");
        assert!(
            shrunk_slots <= 2048,
            "prefilter must shrink below 32 KiB (4096 slots), got {shrunk_slots}"
        );
        assert!(
            pre_probe_with_incoming
                .saturating_add((shrunk_slots * std::mem::size_of::<u64>()) as u64)
                <= min_budget
        );
        assert!(
            StreamingDictAccumulator::try_from_chunks(
                min_cfg.clone(),
                std::slice::from_ref(&buf112),
                std::slice::from_ref(&buf112_rd),
                &nullable_32k,
                &nullable_32k_rd,
                0,
                112 + 32_768,
            )
            .unwrap()
            .is_none(),
            "buffered payload + incoming validity + indices exceeds 64 KiB cache"
        );

        // Caller-held `extra_live_bytes` (e.g. an unpolled flush future from the same
        // `maybe_encode` call) must also be charged against `cache_bytes_per_column`.
        assert!(
            StreamingDictAccumulator::try_from_chunks_with_queue_capacity(
                min_cfg,
                &[],
                0,
                &[],
                0,
                min_budget - 512,
                &tiny_inc,
                &tiny_inc_rd,
                0,
                4,
            )
            .unwrap()
            .is_none(),
            "extra_live_bytes leaving 512 B headroom must reject activation"
        );
    }
}
