// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

pub(super) struct BatchStats {
    min: Accounted<ScalarValue>,
    /// `None` when identical to `min` (e.g., 1-row or constant pages) so we
    /// never allocate or reserve a duplicate copy of wide extrema.
    max: Option<Accounted<ScalarValue>>,
    null_count: u32,
}

impl BatchStats {
    #[inline]
    fn max_value(&self) -> &ScalarValue {
        self.max.as_ref().map_or(self.min.value(), Accounted::value)
    }

    #[inline]
    fn max_bytes(&self) -> usize {
        self.max.as_ref().map_or(0, Accounted::bytes)
    }
}

/// A trait that must be implemented by anything that wishes to act as a btree subindex
#[async_trait]
pub trait BTreeSubIndex: Debug + Send + Sync + DeepSizeOf {
    /// Trains the subindex on a single batch of data and serializes it to Arrow
    async fn train(&self, batch: RecordBatch) -> Result<RecordBatch>;

    /// Deserialize a subindex from Arrow
    async fn load_subindex(&self, serialized: RecordBatch) -> Result<Arc<dyn ScalarIndex>>;

    /// Retrieve the data used to originally train this page
    ///
    /// In order to perform an update we need to merge the old data in with the new data which
    /// means we need to access the new data.  Right now this is convenient for flat indices but
    /// we may need to take a different approach if we ever decide to use a sub-index other than
    /// flat
    async fn retrieve_data(&self, serialized: RecordBatch) -> Result<RecordBatch>;

    /// The schema of the subindex when serialized to Arrow
    fn schema(&self) -> &Arc<Schema>;

    /// Given a serialized page, deserialize it, remap the row ids, and re-serialize it
    async fn remap_subindex(
        &self,
        serialized: RecordBatch,
        mapping: &RowAddrRemap,
    ) -> Result<RecordBatch>;
}

pub(super) struct EncodedBatch {
    stats: BatchStats,
    page_number: u32,
}

pub(super) fn btree_lookup_schema(value_type: &DataType) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        // min and max can be null if the entire batch is null values
        Field::new(BTREE_LOOKUP_MIN_COLUMN, value_type.clone(), true),
        Field::new("max", value_type.clone(), true),
        Field::new("null_count", DataType::UInt32, false),
        Field::new("page_idx", DataType::UInt32, false),
    ]))
}

pub(super) fn array_varlen_span_bytes(arr: &dyn Array) -> u64 {
    match arr.data_type() {
        DataType::Utf8 => {
            let offsets = arr.as_string::<i32>().value_offsets();
            (i64::from(offsets[arr.len()]) - i64::from(offsets[0])).max(0) as u64
        }
        DataType::Binary => {
            let offsets = arr.as_binary::<i32>().value_offsets();
            (i64::from(offsets[arr.len()]) - i64::from(offsets[0])).max(0) as u64
        }
        _ => 0,
    }
}

fn scalar_varlen_bytes(val: &ScalarValue) -> u64 {
    match val {
        ScalarValue::Utf8(Some(s)) => s.len() as u64,
        ScalarValue::Binary(Some(b)) => b.len() as u64,
        _ => 0,
    }
}

fn encoded_batch_memory_bytes(entry: &EncodedBatch) -> usize {
    std::mem::size_of::<EncodedBatch>()
        .saturating_add(entry.stats.min.bytes())
        .saturating_add(entry.stats.max_bytes())
}

fn is_borrowed_lookup_array_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
    )
}

/// Build an Arrow array directly from borrowed `&ScalarValue` items without
/// cloning wide string/binary payloads into temporary owned `ScalarValue`s.
/// Pre-sizes variable-length builders to exact total payload bytes to avoid
/// growth doubling during tight-memory lookup flushes.
fn borrowed_scalars_to_array<'a, I>(scalars: I, value_type: &DataType) -> Result<ArrayRef>
where
    I: ExactSizeIterator<Item = &'a ScalarValue> + Clone,
{
    use arrow_array::builder::{
        BinaryBuilder, BinaryViewBuilder, FixedSizeBinaryBuilder, LargeBinaryBuilder,
        LargeStringBuilder, StringBuilder, StringViewBuilder,
    };

    let len = scalars.len();
    match value_type {
        DataType::Utf8 => {
            let total_bytes: usize = scalars
                .clone()
                .map(|v| match v {
                    ScalarValue::Utf8(Some(s)) => s.len(),
                    _ => 0,
                })
                .sum();
            let mut builder = StringBuilder::with_capacity(len, total_bytes);
            for v in scalars {
                match v {
                    ScalarValue::Utf8(opt) => builder.append_option(opt.as_deref()),
                    other if other.is_null() => builder.append_null(),
                    other => {
                        return Err(Error::internal(format!(
                            "unexpected scalar {other:?} for Utf8 lookup column"
                        )));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::LargeUtf8 => {
            let total_bytes: usize = scalars
                .clone()
                .map(|v| match v {
                    ScalarValue::LargeUtf8(Some(s)) => s.len(),
                    _ => 0,
                })
                .sum();
            let mut builder = LargeStringBuilder::with_capacity(len, total_bytes);
            for v in scalars {
                match v {
                    ScalarValue::LargeUtf8(opt) => builder.append_option(opt.as_deref()),
                    other if other.is_null() => builder.append_null(),
                    other => {
                        return Err(Error::internal(format!(
                            "unexpected scalar {other:?} for LargeUtf8 lookup column"
                        )));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Utf8View => {
            let mut builder = StringViewBuilder::with_capacity(len);
            for v in scalars {
                match v {
                    ScalarValue::Utf8View(opt) => builder.append_option(opt.as_deref()),
                    other if other.is_null() => builder.append_null(),
                    other => {
                        return Err(Error::internal(format!(
                            "unexpected scalar {other:?} for Utf8View lookup column"
                        )));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Binary => {
            let total_bytes: usize = scalars
                .clone()
                .map(|v| match v {
                    ScalarValue::Binary(Some(b)) => b.len(),
                    _ => 0,
                })
                .sum();
            let mut builder = BinaryBuilder::with_capacity(len, total_bytes);
            for v in scalars {
                match v {
                    ScalarValue::Binary(opt) => builder.append_option(opt.as_deref()),
                    other if other.is_null() => builder.append_null(),
                    other => {
                        return Err(Error::internal(format!(
                            "unexpected scalar {other:?} for Binary lookup column"
                        )));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::LargeBinary => {
            let total_bytes: usize = scalars
                .clone()
                .map(|v| match v {
                    ScalarValue::LargeBinary(Some(b)) => b.len(),
                    _ => 0,
                })
                .sum();
            let mut builder = LargeBinaryBuilder::with_capacity(len, total_bytes);
            for v in scalars {
                match v {
                    ScalarValue::LargeBinary(opt) => builder.append_option(opt.as_deref()),
                    other if other.is_null() => builder.append_null(),
                    other => {
                        return Err(Error::internal(format!(
                            "unexpected scalar {other:?} for LargeBinary lookup column"
                        )));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::BinaryView => {
            let mut builder = BinaryViewBuilder::with_capacity(len);
            for v in scalars {
                match v {
                    ScalarValue::BinaryView(opt) => builder.append_option(opt.as_deref()),
                    other if other.is_null() => builder.append_null(),
                    other => {
                        return Err(Error::internal(format!(
                            "unexpected scalar {other:?} for BinaryView lookup column"
                        )));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::FixedSizeBinary(byte_width) => {
            let mut builder = FixedSizeBinaryBuilder::with_capacity(len, *byte_width);
            for v in scalars {
                match v {
                    ScalarValue::FixedSizeBinary(_, Some(b)) => builder.append_value(b)?,
                    ScalarValue::FixedSizeBinary(_, None) => builder.append_null(),
                    other if other.is_null() => builder.append_null(),
                    other => {
                        return Err(Error::internal(format!(
                            "unexpected scalar {other:?} for FixedSizeBinary lookup column"
                        )));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        _ => Ok(ScalarValue::iter_to_array(scalars.cloned())?),
    }
}

/// Borrowed equality check for wide/null/dictionary Arrow array elements against
/// an already-retained `ScalarValue`, avoiding an unreserved temporary owned
/// allocation when a page's trailing value equals `page_min` (e.g., constant
/// pages across consecutive singleton batches).
/// Returns `false` for unhandled fixed-width primitive types so callers fall
/// back to `ScalarValue::try_from_array`.
fn array_value_equals_scalar(array: &dyn Array, index: usize, scalar: &ScalarValue) -> bool {
    if array.is_null(index) {
        return scalar.is_null();
    }
    if scalar.is_null() {
        return false;
    }
    match (array.data_type(), scalar) {
        (DataType::Utf8, ScalarValue::Utf8(Some(s))) => {
            array.as_string::<i32>().value(index) == s.as_str()
        }
        (DataType::LargeUtf8, ScalarValue::LargeUtf8(Some(s))) => {
            array.as_string::<i64>().value(index) == s.as_str()
        }
        (DataType::Utf8View, ScalarValue::Utf8View(Some(s))) => {
            array.as_string_view().value(index) == s.as_str()
        }
        (DataType::Binary, ScalarValue::Binary(Some(b))) => {
            array.as_binary::<i32>().value(index) == b.as_slice()
        }
        (DataType::LargeBinary, ScalarValue::LargeBinary(Some(b))) => {
            array.as_binary::<i64>().value(index) == b.as_slice()
        }
        (DataType::BinaryView, ScalarValue::BinaryView(Some(b))) => {
            array.as_binary_view().value(index) == b.as_slice()
        }
        (DataType::FixedSizeBinary(_), ScalarValue::FixedSizeBinary(_, Some(b))) => {
            array.as_fixed_size_binary().value(index) == b.as_slice()
        }
        (DataType::Dictionary(key_type, _), ScalarValue::Dictionary(_, inner)) => {
            macro_rules! check_dict {
                ($kt:ty) => {{
                    let dict = array.as_dictionary::<$kt>();
                    let val_idx = dict.keys().value(index) as usize;
                    array_value_equals_scalar(dict.values().as_ref(), val_idx, inner.as_ref())
                }};
            }
            match key_type.as_ref() {
                DataType::Int8 => check_dict!(Int8Type),
                DataType::Int16 => check_dict!(Int16Type),
                DataType::Int32 => check_dict!(Int32Type),
                DataType::Int64 => check_dict!(Int64Type),
                DataType::UInt8 => check_dict!(UInt8Type),
                DataType::UInt16 => check_dict!(UInt16Type),
                DataType::UInt32 => check_dict!(UInt32Type),
                DataType::UInt64 => check_dict!(UInt64Type),
                _ => false,
            }
        }
        _ => false,
    }
}

fn encoded_batch_chunk_peak_extra(
    entries: &std::collections::VecDeque<EncodedBatch>,
    len: usize,
    value_type: &DataType,
) -> usize {
    let borrowed = is_borrowed_lookup_array_type(value_type);
    let mut est_mins = 0usize;
    let mut est_mins_same = 0usize;
    let mut est_maxs = 0usize;
    for e in entries.iter().take(len) {
        let min_s = e.stats.min.value().size().saturating_add(16);
        let max_s = e.stats.max_value().size().saturating_add(16);
        est_mins = est_mins.saturating_add(min_s);
        est_maxs = est_maxs.saturating_add(max_s);
        if e.stats.max.is_none() {
            est_mins_same = est_mins_same.saturating_add(min_s);
        }
    }
    // Non-borrowed fallback types call `ScalarValue::iter_to_array(scalars.cloned())`,
    // which holds the cloned scalar Vec alongside the output Arrow array (2×).
    let step1_peak = if borrowed {
        est_mins
    } else {
        est_mins.saturating_mul(2)
    };
    let step2_peak = if borrowed {
        est_mins_same.saturating_add(est_maxs)
    } else {
        est_mins_same.saturating_add(est_maxs.saturating_mul(2))
    };
    step1_peak
        .max(step2_peak)
        .saturating_add(len.saturating_mul(2 * std::mem::size_of::<u32>() + 32))
}

fn empty_btree_lookup_batch(value_type: &DataType) -> Result<RecordBatch> {
    let mins = new_empty_array(value_type);
    let maxs = Arc::clone(&mins);
    let null_counts = UInt32Array::from(Vec::<u32>::new());
    let page_numbers = UInt32Array::from(Vec::<u32>::new());
    let schema = btree_lookup_schema(value_type);
    Ok(RecordBatch::try_new(
        schema,
        vec![
            mins,
            maxs,
            Arc::new(null_counts) as Arc<dyn Array>,
            Arc::new(page_numbers) as Arc<dyn Array>,
        ],
    )?)
}

fn singleton_conversion_extra_bytes(val: &ScalarValue) -> usize {
    match val {
        ScalarValue::Utf8(Some(s)) if s.len() <= i32::MAX as usize => 16,
        ScalarValue::LargeUtf8(Some(_)) => 16,
        ScalarValue::Binary(Some(b)) if b.len() <= i32::MAX as usize => 16,
        ScalarValue::LargeBinary(Some(_)) => 16,
        ScalarValue::FixedSizeBinary(n, Some(b)) if *n >= 0 && b.len() == *n as usize => 16,
        _ => val.size().saturating_add(16),
    }
}

/// Convert a single owned `ScalarValue` into a 1-row Arrow array, moving the
/// heap buffer zero-copy for wide variable/fixed-length binary/UTF-8 scalars
/// so tight-headroom reactive lookup flushes need only offset metadata.
fn scalar_into_singleton_array(val: ScalarValue) -> Result<ArrayRef> {
    use arrow::buffer::{Buffer, OffsetBuffer};
    use arrow_array::{
        BinaryArray, FixedSizeBinaryArray, LargeBinaryArray, LargeStringArray, StringArray,
    };

    match val {
        ScalarValue::Utf8(Some(s)) if s.len() <= i32::MAX as usize => {
            let len = s.len();
            let values = Buffer::from_vec(s.into_bytes());
            let offsets = OffsetBuffer::<i32>::from_lengths([len]);
            Ok(Arc::new(StringArray::try_new(offsets, values, None)?))
        }
        ScalarValue::LargeUtf8(Some(s)) => {
            let len = s.len();
            let values = Buffer::from_vec(s.into_bytes());
            let offsets = OffsetBuffer::<i64>::from_lengths([len]);
            Ok(Arc::new(LargeStringArray::try_new(offsets, values, None)?))
        }
        ScalarValue::Binary(Some(b)) if b.len() <= i32::MAX as usize => {
            let len = b.len();
            let values = Buffer::from_vec(b);
            let offsets = OffsetBuffer::<i32>::from_lengths([len]);
            Ok(Arc::new(BinaryArray::try_new(offsets, values, None)?))
        }
        ScalarValue::LargeBinary(Some(b)) => {
            let len = b.len();
            let values = Buffer::from_vec(b);
            let offsets = OffsetBuffer::<i64>::from_lengths([len]);
            Ok(Arc::new(LargeBinaryArray::try_new(offsets, values, None)?))
        }
        ScalarValue::FixedSizeBinary(n, Some(b)) if n >= 0 && b.len() == n as usize => {
            let values = Buffer::from_vec(b);
            Ok(Arc::new(FixedSizeBinaryArray::try_new(n, values, None)?))
        }
        other => Ok(other.to_array_of_size(1)?),
    }
}

/// Shared BTree merge per-input batch byte budget and constrained-pool flag
/// used by segment merges, page merges, and range-partitioned lookup merges.
pub(super) fn btree_merge_batch_budget(pool: &dyn MemoryPool, num_inputs: usize) -> (usize, bool) {
    let pool_limit = pool_limit_bytes(pool);
    let constrained = pool_limit.is_some_and(|l| l < 256 * 1024 * 1024);
    let per_input = match pool_limit {
        Some(limit) => {
            let available = limit.saturating_sub(pool.reserved());
            let merge_budget = (available / 2).max(256 * 1024);
            (merge_budget / (2 * num_inputs.max(1) + 2)).clamp(1024, 4 * 1024 * 1024)
        }
        None => 4 * 1024 * 1024,
    };
    (per_input, constrained)
}

pub struct BTreeWriteOptions {
    pub lookup_max_buffered_bytes: usize,
    pub max_aggregate_lookup_varlen_bytes: u64,
    pub max_page_varlen_bytes: u64,
}

impl BTreeWriteOptions {
    pub fn for_pool(pool: &dyn MemoryPool) -> Self {
        let lookup_max_buffered_bytes = match pool_limit_bytes(pool) {
            Some(limit) => {
                let available = limit.saturating_sub(pool.reserved());
                (32 << 20).min((available / 8).max(64 * 1024))
            }
            None => 32 << 20,
        };
        Self {
            lookup_max_buffered_bytes,
            max_aggregate_lookup_varlen_bytes: i32::MAX as u64,
            max_page_varlen_bytes: i32::MAX as u64,
        }
    }
}

pub(super) struct BTreeLookupBuffer {
    entries: Vec<EncodedBatch>,
    buffered_bytes: usize,
    max_buffered_bytes: usize,
    total_min_varlen_bytes: u64,
    total_max_varlen_bytes: u64,
    max_aggregate_varlen_bytes: u64,
    value_type: DataType,
    file_schema: Arc<Schema>,
    lookup_file_name: String,
    lookup_file: Option<Box<dyn IndexWriter>>,
    pub(super) reservation: ScalarBuildReservation,
    stats: Arc<ScalarMemoryStats>,
}

impl BTreeLookupBuffer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        value_type: DataType,
        file_schema: Arc<Schema>,
        lookup_file_name: String,
        max_buffered_bytes: usize,
        max_aggregate_varlen_bytes: u64,
        pool: Arc<dyn MemoryPool>,
        stats: Arc<ScalarMemoryStats>,
    ) -> Self {
        Self {
            entries: Vec::new(),
            buffered_bytes: 0,
            max_buffered_bytes: max_buffered_bytes.max(1024),
            total_min_varlen_bytes: 0,
            total_max_varlen_bytes: 0,
            max_aggregate_varlen_bytes,
            value_type,
            file_schema,
            lookup_file_name,
            lookup_file: None,
            reservation: ScalarBuildReservation::new(pool, "BTreeLookupBuffer", Arc::clone(&stats)),
            stats,
        }
    }

    /// Reserve `bytes` on the shared pool (reactively flushing buffered lookup
    /// entries before falling back to an oversize grant for a single indivisible
    /// item) and bind the reservation directly to `value`.
    async fn reserve_accounted<T>(
        &mut self,
        value: T,
        bytes: usize,
        store: &dyn IndexStore,
    ) -> Result<Accounted<T>> {
        if self.reservation.try_grow(bytes).is_err() {
            if !self.entries.is_empty() {
                self.stats.record_reactive_flush();
                self.flush(store).await?;
            }
            if self.reservation.try_grow(bytes).is_err() {
                self.reservation.grow_oversize(bytes);
            }
        }
        Ok(Accounted::from_split(value, bytes, &mut self.reservation))
    }

    /// Flush buffered lookup entries when an upstream `MemoryPool` consumer
    /// (e.g., `byte_bounded_kway_merge_with_pressure_yield`) yields a 0-row
    /// pressure signal requesting reclaimable memory.
    pub(super) async fn flush_for_upstream_pressure(
        &mut self,
        store: &dyn IndexStore,
    ) -> Result<()> {
        if !self.entries.is_empty() {
            self.stats.record_reactive_flush();
            self.flush(store).await?;
        }
        Ok(())
    }

    /// Serialize `entries` into Arrow lookup batches while strictly accounting
    /// simultaneous `entries + serialized_batch` memory on `self.reservation`.
    ///
    /// Builds `mins` first, drops distinct `min` extrema before allocating
    /// `maxs`, and splits `entries` into smaller sub-batches whenever the full
    /// batch's peak conversion scratch would exceed remaining pool headroom so
    /// simultaneous serialization stays strictly within `MemoryPool`.
    async fn write_entries_to_writer(
        &mut self,
        entries: Vec<EncodedBatch>,
        writer: &mut dyn IndexWriter,
    ) -> Result<()> {
        if entries.is_empty() {
            let batch = empty_btree_lookup_batch(&self.value_type)?;
            writer.write_record_batch(batch).await?;
            return Ok(());
        }

        let mut remaining = std::collections::VecDeque::from(entries);
        while !remaining.is_empty() {
            // Choose the largest prefix (>= 1) whose peak conversion scratch
            // fits via strict `try_grow` (checked via temporary probe).
            let mut chunk_len = remaining.len();
            if let Some(limit) = pool_limit_bytes(self.reservation.pool().as_ref()) {
                let free = limit.saturating_sub(self.reservation.pool().reserved());
                while chunk_len > 1
                    && encoded_batch_chunk_peak_extra(&remaining, chunk_len, &self.value_type)
                        > free
                {
                    chunk_len = (chunk_len / 2).max(1);
                }
            }
            while chunk_len > 1 {
                let probe = encoded_batch_chunk_peak_extra(&remaining, chunk_len, &self.value_type);
                if self.reservation.try_grow(probe).is_ok() {
                    self.reservation.shrink(probe);
                    break;
                }
                chunk_len = (chunk_len / 2).max(1);
            }

            if chunk_len == 1 {
                let entry = remaining.pop_front().unwrap();
                let struct_bytes = std::mem::size_of::<EncodedBatch>();
                self.reservation.shrink(struct_bytes);

                let BatchStats {
                    min,
                    max,
                    null_count,
                } = entry.stats;
                let page_number = entry.page_number;

                let min_extra = singleton_conversion_extra_bytes(min.value());
                if min_extra > 0 && self.reservation.try_grow(min_extra).is_err() {
                    self.reservation.grow_oversize(min_extra);
                }
                let mins_res = min.try_map(scalar_into_singleton_array);
                self.reservation.shrink(min_extra);
                let mins_acc = match mins_res {
                    Ok(acc) => acc,
                    Err(e) => {
                        drop(max);
                        let rem_struct = remaining
                            .len()
                            .saturating_mul(std::mem::size_of::<EncodedBatch>());
                        drop(remaining);
                        self.reservation.shrink(rem_struct);
                        return Err(e);
                    }
                };

                let maxs_acc = match max {
                    Some(max_val) => {
                        let max_extra = singleton_conversion_extra_bytes(max_val.value());
                        if max_extra > 0 && self.reservation.try_grow(max_extra).is_err() {
                            self.reservation.grow_oversize(max_extra);
                        }
                        let maxs_res = max_val.try_map(scalar_into_singleton_array);
                        self.reservation.shrink(max_extra);
                        match maxs_res {
                            Ok(acc) => Some(acc),
                            Err(e) => {
                                drop(mins_acc);
                                let rem_struct = remaining
                                    .len()
                                    .saturating_mul(std::mem::size_of::<EncodedBatch>());
                                drop(remaining);
                                self.reservation.shrink(rem_struct);
                                return Err(e);
                            }
                        }
                    }
                    None => None,
                };

                let extra_cols_bytes = 2 * std::mem::size_of::<u32>() + 16;
                if self.reservation.try_grow(extra_cols_bytes).is_err() {
                    self.reservation.grow_oversize(extra_cols_bytes);
                }
                let mins = Arc::clone(mins_acc.value());
                let maxs = maxs_acc
                    .as_ref()
                    .map_or_else(|| Arc::clone(&mins), |m| Arc::clone(m.value()));
                let batch = match RecordBatch::try_new(
                    btree_lookup_schema(&self.value_type),
                    vec![
                        mins,
                        maxs,
                        Arc::new(UInt32Array::from(vec![null_count])) as Arc<dyn Array>,
                        Arc::new(UInt32Array::from(vec![page_number])) as Arc<dyn Array>,
                    ],
                ) {
                    Ok(b) => b,
                    Err(e) => {
                        drop(maxs_acc);
                        drop(mins_acc);
                        let rem_struct = remaining
                            .len()
                            .saturating_mul(std::mem::size_of::<EncodedBatch>());
                        drop(remaining);
                        self.reservation
                            .shrink(extra_cols_bytes.saturating_add(rem_struct));
                        return Err(e.into());
                    }
                };
                // Hold `mins_acc`, `maxs_acc`, and `batch_guard` across the
                // async write so cancellation/error releases 100% via RAII.
                let batch_guard =
                    Accounted::from_split(batch, extra_cols_bytes, &mut self.reservation);
                let write_res = writer.write_record_batch(batch_guard.value().clone()).await;
                drop(batch_guard);
                drop(maxs_acc);
                drop(mins_acc);
                if let Err(e) = write_res {
                    let rem_struct = remaining
                        .len()
                        .saturating_mul(std::mem::size_of::<EncodedBatch>());
                    drop(remaining);
                    self.reservation.shrink(rem_struct);
                    return Err(e);
                }
                continue;
            }

            let chunk: Vec<EncodedBatch> = remaining.drain(..chunk_len).collect();
            let struct_bytes = chunk
                .len()
                .saturating_mul(std::mem::size_of::<EncodedBatch>());

            let mut mins_acc: Vec<Option<Accounted<ScalarValue>>> = Vec::with_capacity(chunk.len());
            let mut maxs_acc: Vec<Option<Accounted<ScalarValue>>> = Vec::with_capacity(chunk.len());
            let mut null_counts_vec = Vec::with_capacity(chunk.len());
            let mut page_numbers_vec = Vec::with_capacity(chunk.len());
            let mut est_mins = 0usize;
            let mut est_maxs = 0usize;
            let mut any_distinct_max = false;
            for entry in chunk {
                est_mins =
                    est_mins.saturating_add(entry.stats.min.value().size().saturating_add(16));
                if entry.stats.max.is_some() {
                    any_distinct_max = true;
                }
                est_maxs =
                    est_maxs.saturating_add(entry.stats.max_value().size().saturating_add(16));
                null_counts_vec.push(entry.stats.null_count);
                page_numbers_vec.push(entry.page_number);
                mins_acc.push(Some(entry.stats.min));
                maxs_acc.push(entry.stats.max);
            }
            self.reservation.shrink(struct_bytes);

            // Step 1: Reserve & materialize `mins` via borrowed conversion
            // (zero intermediate `ScalarValue::clone()` for variable/fixed
            // binary & UTF-8 types; 2× reservation for fallback types that
            // clone inside `iter_to_array`), then immediately drop every
            // distinct `min` (where `max` is `Some`) before allocating `maxs`.
            let borrowed = is_borrowed_lookup_array_type(&self.value_type);
            let step1_est = if borrowed {
                est_mins
            } else {
                est_mins.saturating_mul(2)
            };
            if self.reservation.try_grow(step1_est).is_err() {
                self.reservation.grow_oversize(step1_est);
            }
            let mins = match borrowed_scalars_to_array(
                mins_acc.iter().map(|m| m.as_ref().unwrap().value()),
                &self.value_type,
            ) {
                Ok(arr) => arr,
                Err(e) => {
                    drop(mins_acc);
                    drop(maxs_acc);
                    let rem_struct = remaining
                        .len()
                        .saturating_mul(std::mem::size_of::<EncodedBatch>());
                    drop(remaining);
                    self.reservation
                        .shrink(step1_est.saturating_add(rem_struct));
                    return Err(e);
                }
            };
            let mins_bytes = mins
                .to_data()
                .get_slice_memory_size()
                .unwrap_or_else(|_| mins.get_array_memory_size());
            if mins_bytes < step1_est {
                self.reservation.shrink(step1_est - mins_bytes);
            } else if mins_bytes > step1_est {
                let extra = mins_bytes - step1_est;
                if self.reservation.try_grow(extra).is_err() {
                    self.reservation.grow_oversize(extra);
                }
            }
            for (m, mx) in mins_acc.iter_mut().zip(maxs_acc.iter()) {
                if mx.is_some() {
                    *m = None;
                }
            }

            // Step 2: Materialize `maxs` via borrowed conversion (sharing
            // `mins` when all entries in this chunk have identical min/max
            // extrema), then drop all remaining `Accounted<ScalarValue>`
            // entries and build the batch.
            let extra_cols_bytes = chunk_len
                .saturating_mul(2 * std::mem::size_of::<u32>())
                .saturating_add(32);
            let maxs_build_est = if borrowed {
                est_maxs
            } else {
                est_maxs.saturating_mul(2)
            };
            let step2_est = if any_distinct_max {
                maxs_build_est.saturating_add(extra_cols_bytes)
            } else {
                extra_cols_bytes
            };
            if self.reservation.try_grow(step2_est).is_err() {
                self.reservation.grow_oversize(step2_est);
            }
            let maxs = if any_distinct_max {
                match borrowed_scalars_to_array(
                    mins_acc
                        .iter()
                        .zip(maxs_acc.iter())
                        .map(|(m, mx)| mx.as_ref().or(m.as_ref()).unwrap().value()),
                    &self.value_type,
                ) {
                    Ok(arr) => arr,
                    Err(e) => {
                        drop(mins);
                        drop(mins_acc);
                        drop(maxs_acc);
                        let rem_struct = remaining
                            .len()
                            .saturating_mul(std::mem::size_of::<EncodedBatch>());
                        drop(remaining);
                        self.reservation.shrink(
                            mins_bytes
                                .saturating_add(step2_est)
                                .saturating_add(rem_struct),
                        );
                        return Err(e);
                    }
                }
            } else {
                Arc::clone(&mins)
            };
            drop(mins_acc);
            drop(maxs_acc);

            let null_counts = UInt32Array::from(null_counts_vec);
            let page_numbers = UInt32Array::from(page_numbers_vec);
            let batch = match RecordBatch::try_new(
                btree_lookup_schema(&self.value_type),
                vec![
                    mins,
                    maxs,
                    Arc::new(null_counts) as Arc<dyn Array>,
                    Arc::new(page_numbers) as Arc<dyn Array>,
                ],
            ) {
                Ok(b) => b,
                Err(e) => {
                    let rem_struct = remaining
                        .len()
                        .saturating_mul(std::mem::size_of::<EncodedBatch>());
                    drop(remaining);
                    self.reservation.shrink(
                        mins_bytes
                            .saturating_add(step2_est)
                            .saturating_add(rem_struct),
                    );
                    return Err(e.into());
                }
            };

            let reserved_so_far = mins_bytes.saturating_add(step2_est);
            let actual_batch_bytes = if any_distinct_max {
                batch_logical_memory_size(&batch)
            } else {
                mins_bytes.saturating_add(chunk_len.saturating_mul(2 * std::mem::size_of::<u32>()))
            };
            if actual_batch_bytes < reserved_so_far {
                self.reservation
                    .shrink(reserved_so_far - actual_batch_bytes);
            } else if actual_batch_bytes > reserved_so_far {
                let extra = actual_batch_bytes - reserved_so_far;
                if self.reservation.try_grow(extra).is_err() {
                    self.reservation.grow_oversize(extra);
                }
            }

            // Bind `batch` to an `Accounted<RecordBatch>` split from
            // `self.reservation` so cancellation/error inside `write_record_batch`
            // releases 100% via RAII Drop.
            let accounted_batch =
                Accounted::from_split(batch, actual_batch_bytes, &mut self.reservation);
            let write_res = writer
                .write_record_batch(accounted_batch.value().clone())
                .await;
            drop(accounted_batch);
            if let Err(e) = write_res {
                let rem_struct = remaining
                    .len()
                    .saturating_mul(std::mem::size_of::<EncodedBatch>());
                drop(remaining);
                self.reservation.shrink(rem_struct);
                return Err(e);
            }
        }
        Ok(())
    }

    async fn flush(&mut self, store: &dyn IndexStore) -> Result<()> {
        if self.entries.is_empty() {
            return Ok(());
        }
        let entries = std::mem::take(&mut self.entries);
        self.buffered_bytes = 0;
        let mut writer = match self.lookup_file.take() {
            Some(writer) => writer,
            None => {
                store
                    .new_index_file(&self.lookup_file_name, self.file_schema.clone())
                    .await?
            }
        };
        let write_res = self.write_entries_to_writer(entries, writer.as_mut()).await;
        self.lookup_file = Some(writer);
        write_res
    }

    pub(super) async fn push(&mut self, entry: EncodedBatch, store: &dyn IndexStore) -> Result<()> {
        let min_var = scalar_varlen_bytes(entry.stats.min.value());
        let max_var = scalar_varlen_bytes(entry.stats.max_value());
        let next_min = self.total_min_varlen_bytes.saturating_add(min_var);
        let next_max = self.total_max_varlen_bytes.saturating_add(max_var);
        if next_min > self.max_aggregate_varlen_bytes || next_max > self.max_aggregate_varlen_bytes
        {
            return Err(Error::invalid_input(format!(
                "BTree lookup file would exceed Arrow i32 variable-length offset limit \
                 (min_bytes={next_min}, max_bytes={next_max}, limit={})",
                self.max_aggregate_varlen_bytes
            )));
        }

        // `entry.stats.min` and `entry.stats.max` ALREADY own their exact
        // `Accounted<ScalarValue>` reservations transferred from
        // `BTreePageAccumulator`; reserve only the `EncodedBatch` struct shell.
        let struct_bytes = std::mem::size_of::<EncodedBatch>();
        let entry_bytes = encoded_batch_memory_bytes(&entry);
        let mut flush_after_push = entry_bytes > self.max_buffered_bytes;
        if !self.entries.is_empty()
            && self.buffered_bytes.saturating_add(entry_bytes) > self.max_buffered_bytes
        {
            self.flush(store).await?;
        }
        if self.reservation.try_grow(struct_bytes).is_err() {
            if !self.entries.is_empty() {
                self.stats.record_reactive_flush();
                self.flush(store).await?;
            }
            if self.reservation.try_grow(struct_bytes).is_err() {
                self.reservation.grow_oversize(struct_bytes);
                flush_after_push = true;
            }
        }

        self.total_min_varlen_bytes = next_min;
        self.total_max_varlen_bytes = next_max;
        self.buffered_bytes = self.buffered_bytes.saturating_add(entry_bytes);
        self.entries.push(entry);

        if flush_after_push {
            self.flush(store).await?;
        }
        Ok(())
    }

    pub(super) async fn finish(
        mut self,
        store: &dyn IndexStore,
        extra_metadata: Option<HashMap<String, String>>,
    ) -> Result<IndexFile> {
        let mut writer = if let Some(mut writer) = self.lookup_file.take() {
            if !self.entries.is_empty() {
                let entries = std::mem::take(&mut self.entries);
                self.buffered_bytes = 0;
                self.write_entries_to_writer(entries, writer.as_mut())
                    .await?;
            }
            writer
        } else {
            // Ample-memory fast path: open `page_lookup.lance` only after
            // `sub_index_file` is finished, preserving exact I/O order and
            // emitting a single (possibly 0-row) lookup batch.
            let entries = std::mem::take(&mut self.entries);
            self.buffered_bytes = 0;
            let mut writer = store
                .new_index_file(&self.lookup_file_name, self.file_schema.clone())
                .await?;
            self.write_entries_to_writer(entries, writer.as_mut())
                .await?;
            writer
        };
        self.reservation.free();
        match extra_metadata {
            Some(metadata) => writer.finish_with_metadata(metadata).await,
            None => writer.finish().await,
        }
    }
}

/// O(1)-state streaming BTree logical page accumulator shared by
/// `write_btree_index_with_memory_pool` and `merge_pages`.
///
/// Coalesces narrow sub-page pieces up to `batch_size` rows when the buffered
/// page fits comfortably within `coalesce_bytes` (strictly pool-reserved,
/// immediately streaming on pressure or wide keys `> coalesce_bytes`) so
/// narrow-key merges emit one `write_record_batch` per logical page while wide
/// pages stream directly without concatenating full pages in RAM.
pub(super) struct BTreePageAccumulator {
    batch_size: usize,
    max_page_varlen_bytes: u64,
    coalesce_bytes: usize,
    page_rows_written: usize,
    page_min: Option<Accounted<ScalarValue>>,
    page_max: Option<Accounted<ScalarValue>>,
    page_null_count: u32,
    page_varlen_bytes: u64,
    pub(super) pending_pieces: Vec<Accounted<RecordBatch>>,
    pending_bytes: usize,
    batch_idx: u32,
}

impl BTreePageAccumulator {
    #[cfg(test)]
    pub(super) fn new(batch_size: usize, max_page_varlen_bytes: u64) -> Self {
        Self::with_coalesce_bytes(batch_size, max_page_varlen_bytes, 0)
    }

    pub(super) fn with_coalesce_bytes(
        batch_size: usize,
        max_page_varlen_bytes: u64,
        coalesce_bytes: usize,
    ) -> Self {
        Self {
            batch_size,
            max_page_varlen_bytes,
            coalesce_bytes,
            page_rows_written: 0,
            page_min: None,
            page_max: None,
            page_null_count: 0,
            page_varlen_bytes: 0,
            pending_pieces: Vec::new(),
            pending_bytes: 0,
            batch_idx: 0,
        }
    }

    pub(super) fn coalesce_bytes_for_pool(pool: &dyn MemoryPool) -> usize {
        const MAX_COALESCE_BYTES: usize = 256 * 1024;
        const MIN_POOL_FOR_COALESCE: usize = 8 * 1024 * 1024;
        match pool_limit_bytes(pool) {
            Some(limit) if limit < MIN_POOL_FOR_COALESCE => 0,
            Some(limit) => (limit / 32).min(MAX_COALESCE_BYTES),
            None => MAX_COALESCE_BYTES,
        }
    }

    pub(super) async fn flush_pending_pieces(
        &mut self,
        flat_schema: &Arc<Schema>,
        sub_index_file: &mut dyn IndexWriter,
        lookup_buf: &mut BTreeLookupBuffer,
    ) -> Result<()> {
        if self.pending_pieces.is_empty() {
            return Ok(());
        }
        let pieces = std::mem::take(&mut self.pending_pieces);
        let pending_bytes = std::mem::take(&mut self.pending_bytes);
        if pieces.len() == 1 {
            let batch = pieces[0].value().clone();
            sub_index_file.write_record_batch(batch).await?;
            drop(pieces);
            return Ok(());
        }
        if lookup_buf.reservation.try_grow(pending_bytes).is_ok() {
            let refs: Vec<&RecordBatch> = pieces.iter().map(|p| p.value()).collect();
            let combined = arrow_select::concat::concat_batches(flat_schema, refs);
            drop(pieces);
            let write_res = match combined {
                Ok(batch) => sub_index_file.write_record_batch(batch).await,
                Err(e) => Err(Error::from(e)),
            };
            lookup_buf.reservation.shrink(pending_bytes);
            write_res.map(|_| ())
        } else {
            for piece in pieces {
                let batch = piece.value().clone();
                sub_index_file.write_record_batch(batch).await?;
                drop(piece);
            }
            Ok(())
        }
    }

    pub(super) async fn write_batch(
        &mut self,
        batch: RecordBatch,
        flat_schema: &Arc<Schema>,
        sub_index_file: &mut dyn IndexWriter,
        lookup_buf: &mut BTreeLookupBuffer,
        store: &dyn IndexStore,
        use_named_columns: bool,
    ) -> Result<u32> {
        if batch.num_rows() == 0 {
            return Ok(0);
        }
        // Use logical (IPC-buffer-deduplicated) batch size for incoming batch
        // reservation, and track physical backing allocation to guard narrow
        // page coalescing against sliced batches retaining wide parent buffers.
        let batch_bytes = batch_logical_memory_size(&batch);
        let physical_batch_bytes = batch.get_array_memory_size();
        // Bind incoming `batch` to an `Accounted<RecordBatch>` so its
        // reservation is held for its exact lifetime and released as soon as
        // its last row is written to `sub_index_file` (before any lookup flush).
        let mut maybe_batch = Some(
            lookup_buf
                .reserve_accounted(batch, batch_bytes, store)
                .await?,
        );
        let num_rows = maybe_batch.as_ref().unwrap().value().num_rows();
        let mut offset = 0usize;
        let mut completed_pages = 0u32;
        while offset < num_rows {
            let take = (self.batch_size - self.page_rows_written).min(num_rows - offset);
            let (values_piece, ids_piece) = {
                let b = maybe_batch.as_ref().unwrap().value();
                let values_col = if use_named_columns {
                    b.column_by_name(VALUE_COLUMN_NAME).expect_ok()?
                } else {
                    b.column(0)
                };
                let ids_col = if use_named_columns {
                    b.column_by_name(ROW_ADDR).expect_ok()?
                } else {
                    b.column(1)
                };
                (values_col.slice(offset, take), ids_col.slice(offset, take))
            };

            // Per-logical-page Arrow i32 offset guard BEFORE publishing to
            // `sub_index_file` (since `CurrentIndexReader::read_record_batch`
            // concatenates all pieces of a logical page into one Arrow batch).
            let piece_varlen = array_varlen_span_bytes(values_piece.as_ref());
            let next_page_varlen = self.page_varlen_bytes.saturating_add(piece_varlen);
            if next_page_varlen > self.max_page_varlen_bytes {
                return Err(Error::invalid_input(format!(
                    "BTree logical data page {} would exceed Arrow i32 variable-length \
                     offset limit (page_varlen_bytes={next_page_varlen}, limit={})",
                    self.batch_idx, self.max_page_varlen_bytes
                )));
            }

            let started_new_page = self.page_rows_written == 0;
            let completes_page = self.page_rows_written + take == self.batch_size;
            if started_new_page {
                let min_val =
                    ScalarValue::try_from_array(values_piece.as_ref(), 0).map_err(|e| {
                        Error::internal(format!("failed to get min value from batch: {e}"))
                    })?;
                let min_bytes = min_val.size();
                self.page_min = Some(
                    lookup_buf
                        .reserve_accounted(min_val, min_bytes, store)
                        .await?,
                );
                self.page_max = None;
            }
            // Only allocate/reserve `page_max` when distinct from `page_min`
            // (so 1-row partial pages and constant pages never hold two copies
            // of a wide key). Compare the borrowed array element BEFORE
            // materializing an owned `ScalarValue`, and release previous
            // `page_max` before reserving any replacement.
            if !(started_new_page && take == 1) {
                self.page_max = None;
                let page_min = self.page_min.as_ref().unwrap().value();
                if !array_value_equals_scalar(values_piece.as_ref(), take - 1, page_min) {
                    let max_val = ScalarValue::try_from_array(values_piece.as_ref(), take - 1)
                        .map_err(|e| {
                            Error::internal(format!("failed to get max value from batch: {e}"))
                        })?;
                    if &max_val != page_min {
                        let max_bytes = max_val.size();
                        self.page_max = Some(
                            lookup_buf
                                .reserve_accounted(max_val, max_bytes, store)
                                .await?,
                        );
                    }
                }
            }
            self.page_null_count += values_piece.logical_null_count() as u32;
            self.page_varlen_bytes = next_page_varlen;

            let trained_piece =
                RecordBatch::try_new(flat_schema.clone(), vec![values_piece, ids_piece])?;
            let piece_bytes = batch_logical_memory_size(&trained_piece);
            // A sliced batch or tail piece retains its parent Arrow backing
            // buffers, so gate coalescing on `physical_batch_bytes` and charge
            // the full retained allocation whenever coalescing.
            let piece_retain_bytes = physical_batch_bytes.max(batch_bytes).max(piece_bytes);

            if !completes_page
                && self.coalesce_bytes > 0
                && physical_batch_bytes <= self.coalesce_bytes
                && self.pending_bytes.saturating_add(piece_retain_bytes) <= self.coalesce_bytes
            {
                match Accounted::try_new(
                    trained_piece.clone(),
                    piece_retain_bytes,
                    lookup_buf.reservation.pool().clone(),
                    "BTreePageCoalesce",
                    lookup_buf.stats.clone(),
                ) {
                    Ok(accounted_piece) => {
                        drop(trained_piece);
                        self.pending_bytes = self.pending_bytes.saturating_add(piece_retain_bytes);
                        self.pending_pieces.push(accounted_piece);
                    }
                    Err(_) => {
                        self.flush_pending_pieces(flat_schema, sub_index_file, lookup_buf)
                            .await?;
                        sub_index_file.write_record_batch(trained_piece).await?;
                    }
                }
            } else if !self.pending_pieces.is_empty() {
                let combined_bytes = self.pending_bytes.saturating_add(piece_bytes);
                if lookup_buf.reservation.try_grow(combined_bytes).is_ok() {
                    let pieces = std::mem::take(&mut self.pending_pieces);
                    self.pending_bytes = 0;
                    let mut refs: Vec<&RecordBatch> = Vec::with_capacity(pieces.len() + 1);
                    for p in &pieces {
                        refs.push(p.value());
                    }
                    refs.push(&trained_piece);
                    let combined = arrow_select::concat::concat_batches(flat_schema, refs);
                    drop(pieces);
                    drop(trained_piece);
                    let write_res = match combined {
                        Ok(batch) => sub_index_file.write_record_batch(batch).await,
                        Err(e) => Err(Error::from(e)),
                    };
                    lookup_buf.reservation.shrink(combined_bytes);
                    write_res?;
                } else {
                    self.flush_pending_pieces(flat_schema, sub_index_file, lookup_buf)
                        .await?;
                    sub_index_file.write_record_batch(trained_piece).await?;
                }
            } else {
                sub_index_file.write_record_batch(trained_piece).await?;
            }

            self.page_rows_written += take;
            offset += take;

            // Release the incoming batch as soon as its last row is written so
            // any completed-page lookup flush does not hold `batch + entries + out`.
            if offset == num_rows {
                maybe_batch = None;
            }

            if self.page_rows_written == self.batch_size {
                let encoded = EncodedBatch {
                    stats: BatchStats {
                        min: self.page_min.take().unwrap(),
                        max: self.page_max.take(),
                        null_count: self.page_null_count,
                    },
                    page_number: self.batch_idx,
                };
                self.page_rows_written = 0;
                self.page_null_count = 0;
                self.page_varlen_bytes = 0;
                self.batch_idx += 1;
                completed_pages += 1;
                lookup_buf.push(encoded, store).await?;
            }
        }
        Ok(completed_pages)
    }

    pub(super) async fn finish_partial_page(
        &mut self,
        flat_schema: &Arc<Schema>,
        sub_index_file: &mut dyn IndexWriter,
        lookup_buf: &mut BTreeLookupBuffer,
        store: &dyn IndexStore,
    ) -> Result<bool> {
        self.flush_pending_pieces(flat_schema, sub_index_file, lookup_buf)
            .await?;
        if self.page_rows_written == 0 {
            return Ok(false);
        }
        let encoded = EncodedBatch {
            stats: BatchStats {
                min: self.page_min.take().unwrap(),
                max: self.page_max.take(),
                null_count: self.page_null_count,
            },
            page_number: self.batch_idx,
        };
        self.page_rows_written = 0;
        self.page_null_count = 0;
        self.page_varlen_bytes = 0;
        self.batch_idx += 1;
        lookup_buf.push(encoded, store).await?;
        Ok(true)
    }
}

/// Train a BTree index from sorted values and row addresses.
///
/// Passing `Some(range_id)` is deprecated. It still writes range-partitioned files
/// for existing callers. For new distributed builds, pass `None` and build
/// independent segments over disjoint sets of fragments.
pub async fn train_btree_index(
    batches_source: SendableRecordBatchStream,
    index_store: &dyn IndexStore,
    batch_size: u64,
    fragment_ids: Option<Vec<u32>>,
    range_id: Option<u32>,
) -> Result<Vec<IndexFile>> {
    if range_id.is_some() {
        warn!(
            "Passing range_id to train_btree_index is deprecated and will be removed in a \
             future release. Build independent BTree segments and publish them with \
             commit_existing_index_segments(...)."
        );
    }
    let pool = default_scalar_memory_pool();
    let opts = BTreeWriteOptions::for_pool(pool.as_ref());
    write_btree_index_with_memory_pool(
        batches_source,
        index_store,
        batch_size,
        fragment_ids,
        range_id,
        pool,
        opts,
        Arc::new(ScalarMemoryStats::default()),
    )
    .await
}

pub(super) fn constrained_write_store(
    index_store: &dyn IndexStore,
    memory_pool: &dyn MemoryPool,
) -> Option<Arc<dyn IndexStore>> {
    let cgroup_limit = lance_core::memory::cgroup_memory_limit_bytes()
        .map(|c| usize::try_from(c).unwrap_or(usize::MAX));
    let effective_limit = match (pool_limit_bytes(memory_pool), cgroup_limit) {
        (Some(p), Some(c)) => Some(p.min(c)),
        (Some(p), None) => Some(p),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    };
    effective_limit
        .map(|lim| (lim / 8).clamp(64 * 1024, 16 * 1024 * 1024))
        .filter(|&buf| buf < 16 * 1024 * 1024)
        .and_then(|buf| index_store.with_write_buffer_size(buf as u64).ok())
}

// Remapping preserves the existing layout without requesting a deprecated build.
#[allow(clippy::too_many_arguments)]
pub async fn write_btree_index_with_memory_pool(
    mut batches_source: SendableRecordBatchStream,
    index_store: &dyn IndexStore,
    batch_size: u64,
    fragment_ids: Option<Vec<u32>>,
    range_id: Option<u32>,
    memory_pool: Arc<dyn MemoryPool>,
    options: BTreeWriteOptions,
    stats: Arc<ScalarMemoryStats>,
) -> Result<Vec<IndexFile>> {
    crate::resources::admission::check_unscoped_index_build("btree build")?;
    let batch_size_usize = checked_batch_size(batch_size).map_err(Error::invalid_input)?;
    let partition_id = fragment_ids
        .as_ref()
        .and_then(|frag_ids| frag_ids.first())
        .map(|&first_frag_id| (first_frag_id as u64) << 32)
        .or_else(|| range_id.map(|id| (id as u64) << 32));

    let scoped_store = constrained_write_store(index_store, memory_pool.as_ref());
    let write_store: &dyn IndexStore = scoped_store.as_deref().unwrap_or(index_store);

    let value_type = batches_source
        .schema()
        .field_with_name(VALUE_COLUMN_NAME)?
        .data_type()
        .clone();

    let flat_schema = Arc::new(Schema::new(vec![
        Field::new(BTREE_VALUES_COLUMN, value_type.clone(), true),
        Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
    ]));

    let mut sub_index_file = match partition_id {
        None => {
            write_store
                .new_index_file(BTREE_PAGES_NAME, flat_schema.clone())
                .await?
        }
        Some(partition_id) => {
            write_store
                .new_index_file(
                    part_page_data_file_path(partition_id).as_str(),
                    flat_schema.clone(),
                )
                .await?
        }
    };

    let mut file_schema = btree_lookup_schema(&value_type).as_ref().clone();
    file_schema
        .metadata
        .insert(BATCH_SIZE_META_KEY.to_string(), batch_size.to_string());
    file_schema.metadata.insert(
        RANGE_PARTITIONED_META_KEY.to_string(),
        range_id.is_some().to_string(),
    );
    let lookup_file_name = match partition_id {
        None => BTREE_LOOKUP_NAME.to_string(),
        Some(partition_id) => part_lookup_file_path(partition_id),
    };

    let coalesce_bytes = BTreePageAccumulator::coalesce_bytes_for_pool(memory_pool.as_ref());
    let mut lookup_buf = BTreeLookupBuffer::new(
        value_type,
        Arc::new(file_schema),
        lookup_file_name,
        options.lookup_max_buffered_bytes,
        options.max_aggregate_lookup_varlen_bytes,
        memory_pool,
        stats.clone(),
    );
    let mut page_acc = BTreePageAccumulator::with_coalesce_bytes(
        batch_size_usize,
        options.max_page_varlen_bytes,
        coalesce_bytes,
    );

    // Stream incoming batches directly into `sub_index_file` without buffering
    // full `batch_size`-row logical pages in memory; release each batch's
    // transient reservation BEFORE polling the upstream stream for the next.
    while let Some(batch) = batches_source.try_next().await? {
        if batch.num_rows() == 0 {
            page_acc
                .flush_pending_pieces(&flat_schema, sub_index_file.as_mut(), &mut lookup_buf)
                .await?;
            lookup_buf.flush_for_upstream_pressure(write_store).await?;
            continue;
        }
        page_acc
            .write_batch(
                batch,
                &flat_schema,
                sub_index_file.as_mut(),
                &mut lookup_buf,
                write_store,
                true,
            )
            .await?;
    }
    page_acc
        .finish_partial_page(
            &flat_schema,
            sub_index_file.as_mut(),
            &mut lookup_buf,
            write_store,
        )
        .await?;

    let pages_file = sub_index_file.finish().await?;
    let lookup_file = lookup_buf.finish(write_store, None).await?;
    tracing::info!(
        target: "lance_index::scalar::memory_pool",
        index_type = "btree",
        try_grow_failures = stats.try_grow_failures(),
        reactive_flushes = stats.reactive_flushes(),
        oversize_grants = stats.oversize_grants(),
        "Scalar index memory pool stats"
    );
    Ok(vec![pages_file, lookup_file])
}
