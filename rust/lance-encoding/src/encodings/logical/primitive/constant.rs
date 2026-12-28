// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    any::Any,
    collections::VecDeque,
    ops::Range,
    sync::{Arc, Weak},
};

use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BooleanArray, FixedSizeBinaryArray, GenericByteArray,
    OffsetSizeTrait, PrimitiveArray,
    cast::AsArray,
    downcast_primitive, make_array, new_empty_array, new_null_array,
    types::{BinaryType, ByteArrayType, LargeBinaryType, LargeUtf8Type, Utf8Type},
};
use arrow_buffer::{ArrowNativeType, BooleanBuffer, Buffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::DataType;
use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;

use lance_core::{
    Error, Result,
    cache::{Context, DeepSizeOf},
};

use crate::{
    EncodingsIo,
    buffer::LanceBuffer,
    compression::VariableWidthOffsets,
    decoder::{DecodePageTask, DecodedPage, PageEncoding, VariablePageDecodePlan},
    encoder::EncodedPage,
    encodings::logical::primitive::{
        CachedPageData, PageInitialization, PageInitializationBuffers, PageLoadTask,
        structure::valid_placeholder,
    },
    format::EncodingUtils,
    repdef::{DefinitionInterpretation, RepDefUnraveler, max_visible_level},
};

pub(crate) fn encode_constant_page(
    column_idx: u32,
    scalar: ArrayRef,
    repdef: crate::repdef::SerializedRepDefs,
    row_number: u64,
    num_rows: u64,
) -> Result<EncodedPage> {
    let inline_value = lance_arrow::scalar::try_inline_value(&scalar);
    let value_buffer = if inline_value.is_some() {
        None
    } else {
        Some(LanceBuffer::from(
            lance_arrow::scalar::encode_scalar_value_buffer(&scalar)?,
        ))
    };

    let description = EncodingUtils::constant_layout(&repdef.def_meaning, inline_value);

    let has_repdef = repdef.repetition_levels.is_some() || repdef.definition_levels.is_some();

    let data = if !has_repdef {
        value_buffer.into_iter().collect::<Vec<_>>()
    } else {
        let rep_bytes = repdef
            .repetition_levels
            .as_ref()
            .map(|rep| LanceBuffer::reinterpret_slice(rep.clone()))
            .unwrap_or_else(LanceBuffer::empty);
        let def_bytes = repdef
            .definition_levels
            .as_ref()
            .map(|def| LanceBuffer::reinterpret_slice(def.clone()))
            .unwrap_or_else(LanceBuffer::empty);

        match value_buffer {
            Some(value_buffer) => vec![value_buffer, rep_bytes, def_bytes],
            None => vec![rep_bytes, def_bytes],
        }
    };

    Ok(EncodedPage {
        column_idx,
        data,
        description: PageEncoding::from(description),
        num_rows,
        row_number,
    })
}

#[derive(Debug)]
struct CachedConstantState {
    scalar: ArrayRef,
    rep: Option<ScalarBuffer<u16>>,
    def: Option<ScalarBuffer<u16>>,
}

impl DeepSizeOf for CachedConstantState {
    fn deep_size_of_children(&self, ctx: &mut Context) -> usize {
        self.scalar.deep_size_of_children(ctx)
            + self.rep.deep_size_of_children(ctx)
            + self.def.deep_size_of_children(ctx)
    }
}

impl CachedPageData for CachedConstantState {
    fn as_arc_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync + 'static> {
        self
    }
}

#[derive(Debug, Clone)]
enum ScalarSource {
    Inline(Vec<u8>),
    ValueBuffer(usize),
}

/// The (scalar, rep, def) file ranges a constant page reads, in the order
/// `init_layout` declares and `init_from_buffers` consumes them.  Any field is
/// `None` when that buffer is absent. Computed once at construction so the two
/// halves share one source of truth and their buffer order cannot drift.
#[derive(Debug)]
struct ConstantBufferLayout {
    scalar: Option<Range<u64>>,
    rep: Option<Range<u64>>,
    def: Option<Range<u64>>,
}

#[derive(Debug)]
pub struct ConstantPageScheduler {
    pub(super) structural_projection: Option<super::structure::StructuralProjection>,
    scalar_source: ScalarSource,
    data_type: DataType,
    def_meaning: Arc<[DefinitionInterpretation]>,
    max_rep: u16,
    max_visible_def: u16,
    layout: ConstantBufferLayout,
    repdef: Option<Weak<CachedConstantState>>,
}

impl ConstantPageScheduler {
    pub fn try_new(
        buffer_offsets_and_sizes: Arc<[(u64, u64)]>,
        inline_value: Option<Bytes>,
        data_type: DataType,
        def_meaning: Arc<[DefinitionInterpretation]>,
    ) -> Result<Self> {
        let max_rep = def_meaning.iter().filter(|d| d.is_list()).count() as u16;
        let max_visible_def = max_visible_level(&def_meaning);

        let (scalar_source, rep_buf_idx, def_buf_idx) =
            match (inline_value, buffer_offsets_and_sizes.len()) {
                (Some(inline), 0) => (ScalarSource::Inline(inline.to_vec()), None, None),
                (Some(inline), 2) => (ScalarSource::Inline(inline.to_vec()), Some(0), Some(1)),
                (None, 1) => (ScalarSource::ValueBuffer(0), None, None),
                (None, 3) => (ScalarSource::ValueBuffer(0), Some(1), Some(2)),
                (Some(_inline), 1) => {
                    return Err(Error::invalid_input(format!(
                        "Invalid constant layout: inline_value present with {} buffers",
                        1
                    )));
                }
                (Some(_inline), 3) => {
                    return Err(Error::invalid_input(
                        "Invalid constant layout: inline_value present with 3 buffers",
                    ));
                }
                (None, 0) => {
                    return Err(Error::invalid_input(
                        "Invalid constant layout: missing scalar source",
                    ));
                }
                (None, 2) => {
                    return Err(Error::invalid_input(
                        "Invalid constant layout: ambiguous (2 buffers and no inline_value)",
                    ));
                }
                (Some(_), n) => {
                    return Err(Error::invalid_input(format!(
                        "Invalid constant layout: inline_value present with {} buffers",
                        n
                    )));
                }
                (None, n) => {
                    return Err(Error::invalid_input(format!(
                        "Invalid constant layout: unexpected buffer count {}",
                        n
                    )));
                }
            };

        let range_of = |idx: usize| {
            let (pos, len) = buffer_offsets_and_sizes[idx];
            pos..pos + len
        };
        let layout = ConstantBufferLayout {
            scalar: match &scalar_source {
                ScalarSource::ValueBuffer(idx) => Some(range_of(*idx)),
                ScalarSource::Inline(_) => None,
            },
            rep: rep_buf_idx
                .filter(|&idx| buffer_offsets_and_sizes[idx].1 > 0)
                .map(range_of),
            def: def_buf_idx
                .filter(|&idx| buffer_offsets_and_sizes[idx].1 > 0)
                .map(range_of),
        };

        Ok(Self {
            scalar_source,
            structural_projection: None,
            data_type,
            def_meaning,
            max_rep,
            max_visible_def,
            layout,
            repdef: None,
        })
    }
}

impl crate::encodings::logical::primitive::StructuralPageScheduler for ConstantPageScheduler {
    fn init_layout(&self) -> Result<PageInitialization> {
        // Order must match `init_from_buffers`' consumption: scalar, rep, def.
        Ok(PageInitialization::new([
            self.layout
                .scalar
                .clone()
                .filter(|_| self.structural_projection.is_none()),
            self.layout.rep.clone(),
            self.layout.def.clone(),
        ]))
    }

    fn init_from_buffers<'a>(
        &'a mut self,
        buffers: PageInitializationBuffers,
        _io: &Arc<dyn EncodingsIo>,
    ) -> BoxFuture<'a, Result<Arc<dyn CachedPageData>>> {
        // Consume `buffers` in the same scalar, rep, def order `init_layout`
        // declared them, using the shared layout's presence flags.
        let scalar_source = self.scalar_source.clone();
        let data_type = self.data_type.clone();
        let structural_projection = self.structural_projection.clone();
        async move {
            let [scalar_buffer, rep_buffer, def_buffer] = buffers.try_into_array("constant")?;

            let scalar = if let Some(projection) = structural_projection {
                arrow_array::make_array(
                    projection
                        .placeholder_values(1)?
                        .into_arrow(data_type, true)?,
                )
            } else {
                match (scalar_source, scalar_buffer) {
                    (ScalarSource::Inline(inline), None) => {
                        lance_arrow::scalar::decode_scalar_from_inline_value(&data_type, &inline)?
                    }
                    (ScalarSource::ValueBuffer(_), Some(bytes)) => {
                        let buf = LanceBuffer::from_bytes(bytes, 1);
                        lance_arrow::scalar::decode_scalar_from_value_buffer(
                            &data_type,
                            buf.as_ref(),
                        )?
                    }
                    _ => {
                        return Err(Error::internal(
                            "Constant page scalar buffer does not match its initialization layout",
                        ));
                    }
                }
            };

            let rep = rep_buffer.map(|rep| {
                let rep = LanceBuffer::from_bytes(rep, 2);
                rep.borrow_to_typed_slice::<u16>()
            });

            let def = def_buffer.map(|def| {
                let def = LanceBuffer::from_bytes(def, 2);
                def.borrow_to_typed_slice::<u16>()
            });

            let cached = Arc::new(CachedConstantState { scalar, rep, def });
            Ok(cached as Arc<dyn CachedPageData>)
        }
        .boxed()
    }

    fn try_load(&mut self, data: &Arc<dyn CachedPageData>) -> Result<()> {
        let cached: Arc<CachedConstantState> =
            data.clone().as_arc_any().downcast().map_err(|_| {
                Error::invalid_input_source(
                    "Cached constant page data has an unexpected type".into(),
                )
            })?;
        if cached.scalar.data_type() != &self.data_type {
            return Err(Error::invalid_input_source(
                format!(
                    "Cached constant page scalar has data type {:?}, expected {:?}",
                    cached.scalar.data_type(),
                    self.data_type
                )
                .into(),
            ));
        }
        self.repdef = Some(Arc::downgrade(&cached));
        Ok(())
    }

    fn schedule_ranges(
        &self,
        ranges: &[Range<u64>],
        _io: &Arc<dyn EncodingsIo>,
    ) -> Result<Vec<PageLoadTask>> {
        let num_rows = ranges.iter().map(|r| r.end - r.start).sum::<u64>();
        let repdef = self
            .repdef
            .as_ref()
            .and_then(Weak::upgrade)
            .ok_or_else(|| {
                Error::internal("Constant page was scheduled before its cached state was pinned")
            })?;
        let decoder = Box::new(ConstantPageDecoder {
            structural_projection: self.structural_projection.clone(),
            ranges: VecDeque::from_iter(ranges.iter().cloned()),
            scalar: repdef.scalar.clone(),
            rep: repdef.rep.clone(),
            def: repdef.def.clone(),
            def_meaning: self.def_meaning.clone(),
            max_rep: self.max_rep,
            max_visible_def: self.max_visible_def,
            cursor_row: 0,
            cursor_level: 0,
            num_rows,
        })
            as Box<dyn crate::encodings::logical::primitive::StructuralPageDecoder>;
        Ok(vec![PageLoadTask {
            decoder_fut: std::future::ready(Ok(decoder)).boxed(),
            num_rows,
        }])
    }
}

#[derive(Debug, Clone)]
struct ConstantPageDecoder {
    structural_projection: Option<super::structure::StructuralProjection>,
    ranges: VecDeque<Range<u64>>,
    scalar: ArrayRef,
    rep: Option<ScalarBuffer<u16>>,
    def: Option<ScalarBuffer<u16>>,
    def_meaning: Arc<[DefinitionInterpretation]>,
    max_rep: u16,
    max_visible_def: u16,
    cursor_row: u64,
    cursor_level: usize,
    num_rows: u64,
}

impl ConstantPageDecoder {
    fn planned_items(&self, num_rows: u64) -> Result<u64> {
        let mut cursor = self.clone();
        let mut remaining = num_rows;
        let mut items = 0_u64;
        for range in &self.ranges {
            let take = remaining.min(range.end - range.start);
            if take == 0 {
                continue;
            }
            cursor.skip_to_row(range.start)?;
            let start = cursor.cursor_level;
            cursor.skip_to_row(range.start + take)?;
            items = items
                .checked_add((cursor.cursor_level - start) as u64)
                .ok_or_else(|| Error::not_supported("Constant item count overflowed u64"))?;
            remaining -= take;
            if remaining == 0 {
                break;
            }
        }
        if remaining != 0 {
            return Err(Error::invalid_input(format!(
                "Constant planning requested {num_rows} rows but {remaining} are unavailable"
            )));
        }
        Ok(items)
    }

    fn drain_ranges(&mut self, num_rows: u64) -> Vec<Range<u64>> {
        let mut rows_desired = num_rows;
        let mut ranges = Vec::with_capacity(self.ranges.len());
        while rows_desired > 0 {
            let front = self.ranges.front_mut().unwrap();
            let avail = front.end - front.start;
            if avail > rows_desired {
                ranges.push(front.start..front.start + rows_desired);
                front.start += rows_desired;
                rows_desired = 0;
            } else {
                ranges.push(self.ranges.pop_front().unwrap());
                rows_desired -= avail;
            }
        }
        ranges
    }

    fn take_row(&mut self) -> Result<()> {
        let start = self.cursor_level;
        let end = if let Some(rep) = &self.rep {
            if start >= rep.len() {
                return Err(Error::internal(
                    "Invalid constant layout: repetition buffer too short",
                ));
            }
            if rep[start] != self.max_rep {
                return Err(Error::internal(
                    "Invalid constant layout: row did not start at max_rep",
                ));
            }
            let mut end = start + 1;
            while end < rep.len() && rep[end] != self.max_rep {
                end += 1;
            }
            end
        } else {
            start + 1
        };

        self.cursor_level = end;
        self.cursor_row += 1;
        Ok(())
    }

    fn skip_to_row(&mut self, target_row: u64) -> Result<()> {
        debug_assert!(
            target_row >= self.cursor_row,
            "rows must be requested in order"
        );
        if self.rep.is_none() {
            // Without repetition every row is exactly one level, so jump straight there
            self.cursor_row = self.cursor_row.max(target_row);
            self.cursor_level = self.cursor_row as usize;
            return Ok(());
        }
        while self.cursor_row < target_row {
            self.take_row()?;
        }
        Ok(())
    }
}

impl ConstantPageDecoder {
    fn count_planned_items(&self, num_rows: u64) -> Result<(u64, u64, u64)> {
        if num_rows == 0 {
            return Ok((0, 0, 0));
        }
        if self.rep.is_none() && self.def.is_none() {
            return Ok((num_rows, num_rows, num_rows));
        }

        let mut rows_desired = num_rows;
        let mut cursor_row = self.cursor_row;
        let mut cursor_level = self.cursor_level;
        let mut level_count = 0_u64;
        let mut visible_items = 0_u64;
        let mut non_null_items = 0_u64;

        let advance_to_row =
            |target_row: u64, cur_row: &mut u64, cur_level: &mut usize| -> Result<()> {
                if let Some(rep) = &self.rep {
                    while *cur_row < target_row {
                        let start = *cur_level;
                        if start >= rep.len() {
                            return Err(Error::internal(
                                "Invalid constant layout: repetition buffer too short",
                            ));
                        }
                        if rep[start] != self.max_rep {
                            return Err(Error::internal(
                                "Invalid constant layout: row did not start at max_rep",
                            ));
                        }
                        let mut end = start + 1;
                        while end < rep.len() && rep[end] != self.max_rep {
                            end += 1;
                        }
                        *cur_level = end;
                        *cur_row += 1;
                    }
                } else {
                    *cur_row = (*cur_row).max(target_row);
                    *cur_level = *cur_row as usize;
                }
                Ok(())
            };

        for range in &self.ranges {
            if rows_desired == 0 {
                break;
            }
            let avail = range.end - range.start;
            let take = avail.min(rows_desired);
            let sub_end = range.start + take;
            advance_to_row(range.start, &mut cursor_row, &mut cursor_level)?;
            let level_start = cursor_level;
            advance_to_row(sub_end, &mut cursor_row, &mut cursor_level)?;
            let level_end = cursor_level;
            let slice_levels = (level_end - level_start) as u64;
            level_count = level_count.checked_add(slice_levels).ok_or_else(|| {
                Error::not_supported("decoded_bytes: constant level count overflowed u64")
            })?;
            if let Some(def) = &self.def {
                if level_end > def.len() {
                    return Err(Error::internal(
                        "Invalid constant layout: definition buffer too short",
                    ));
                }
                for &level in &def[level_start..level_end] {
                    if level <= self.max_visible_def {
                        visible_items += 1;
                        if level == 0 {
                            non_null_items += 1;
                        }
                    }
                }
            } else {
                visible_items += slice_levels;
                non_null_items += slice_levels;
            }
            rows_desired -= take;
        }
        if rows_desired > 0 {
            return Err(Error::invalid_input(format!(
                "decoded_bytes requested {num_rows} rows from constant page, {rows_desired} short"
            )));
        }
        Ok((level_count, visible_items, non_null_items))
    }

    fn estimate_items_bytes(&self, visible_items: u64, non_null_items: u64) -> Result<u64> {
        let overflow = || Error::not_supported("decoded_bytes: constant page size overflowed u64");
        let is_valid_scalar = self.scalar.len() == 1 && self.scalar.null_count() == 0;
        let mut bytes = match self.scalar.data_type() {
            DataType::Utf8 => {
                let val_len = if is_valid_scalar {
                    self.scalar
                        .as_string_opt::<i32>()
                        .map(|a| a.value(0).len() as u64)
                        .unwrap_or(0)
                } else {
                    0
                };
                let data = non_null_items.checked_mul(val_len).ok_or_else(overflow)?;
                let offsets = visible_items
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(overflow)?;
                data.checked_add(offsets).ok_or_else(overflow)?
            }
            DataType::LargeUtf8 => {
                let val_len = if is_valid_scalar {
                    self.scalar
                        .as_string_opt::<i64>()
                        .map(|a| a.value(0).len() as u64)
                        .unwrap_or(0)
                } else {
                    0
                };
                let data = non_null_items.checked_mul(val_len).ok_or_else(overflow)?;
                let offsets = visible_items
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(8))
                    .ok_or_else(overflow)?;
                data.checked_add(offsets).ok_or_else(overflow)?
            }
            DataType::Binary => {
                let val_len = if is_valid_scalar {
                    self.scalar
                        .as_binary_opt::<i32>()
                        .map(|a| a.value(0).len() as u64)
                        .unwrap_or(0)
                } else {
                    0
                };
                let data = non_null_items.checked_mul(val_len).ok_or_else(overflow)?;
                let offsets = visible_items
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(overflow)?;
                data.checked_add(offsets).ok_or_else(overflow)?
            }
            DataType::LargeBinary => {
                let val_len = if is_valid_scalar {
                    self.scalar
                        .as_binary_opt::<i64>()
                        .map(|a| a.value(0).len() as u64)
                        .unwrap_or(0)
                } else {
                    0
                };
                let data = non_null_items.checked_mul(val_len).ok_or_else(overflow)?;
                let offsets = visible_items
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(8))
                    .ok_or_else(overflow)?;
                data.checked_add(offsets).ok_or_else(overflow)?
            }
            DataType::Boolean => visible_items.div_ceil(8),
            DataType::Null => 0,
            DataType::FixedSizeBinary(width) => {
                let w = u64::try_from(*width).map_err(|_| overflow())?;
                visible_items.checked_mul(w).ok_or_else(overflow)?
            }
            dt => {
                if let Some(w) = lance_arrow::DataTypeExt::byte_width_opt(dt) {
                    visible_items.checked_mul(w as u64).ok_or_else(overflow)?
                } else {
                    return Err(Error::not_supported(format!(
                        "decoded_bytes is not implemented for constant scalar type {dt:?}"
                    )));
                }
            }
        };
        if self.def.is_some() || !is_valid_scalar {
            bytes = bytes
                .checked_add(visible_items.div_ceil(8))
                .ok_or_else(overflow)?;
        }
        Ok(bytes)
    }
}

impl crate::encodings::logical::primitive::StructuralPageDecoder for ConstantPageDecoder {
    fn decoded_bytes(&self, num_rows: u64) -> Result<u64> {
        if num_rows == 0 {
            return Ok(0);
        }
        let (_level_count, visible_items, non_null_items) = self.count_planned_items(num_rows)?;
        self.estimate_items_bytes(visible_items, non_null_items)
    }

    fn decoded_projection_size(
        &self,
        num_rows: u64,
    ) -> Result<Option<crate::decoder::RepeatedSizeEstimate>> {
        let Some(projection) = &self.structural_projection else {
            return Ok(None);
        };
        if num_rows == 0 {
            return Ok(Some(crate::decoder::RepeatedSizeEstimate::default()));
        }
        let max_items = self.planned_items(num_rows)?;
        Ok(Some(
            projection.estimate(max_items, self.def_meaning.len())?,
        ))
    }

    fn decoded_repeated_bytes(
        &self,
        num_rows: u64,
        _bits_per_value: Option<u64>,
    ) -> Result<crate::decoder::RepeatedSizeEstimate> {
        if num_rows == 0 {
            return Ok(crate::decoder::RepeatedSizeEstimate::default());
        }
        let max_items = self.planned_items(num_rows)?;
        // Taking a scalar repeats its payload; null restoration also needs
        // offsets and validity even when the scalar has no payload buffers.
        let bytes = (self.scalar.get_buffer_memory_size() as u64)
            .checked_mul(max_items)
            .and_then(|bytes| bytes.checked_mul(2))
            .ok_or_else(|| Error::not_supported("Repeated constant buffers overflowed u64"))?
            .checked_add(super::field::empty_materialization_bytes(
                self.scalar.data_type(),
                max_items,
                super::field::EmptyMaterialization::Rewrapped,
            )?)
            .and_then(|bytes| {
                (self.def_meaning.len() as u64)
                    .checked_mul(64)?
                    .checked_add(bytes)
            })
            .ok_or_else(|| Error::not_supported("Repeated constant buffers overflowed u64"))?;
        Ok(crate::decoder::RepeatedSizeEstimate { bytes, max_items })
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn DecodePageTask>> {
        let drained_ranges = self.drain_ranges(num_rows);

        let mut level_slices: Vec<Range<usize>> = Vec::new();
        let mut visible_items_total: u64 = 0;

        // Each row range is one contiguous level slice, so locate both ends rather than
        // stepping through it row by row
        for range in drained_ranges {
            self.skip_to_row(range.start)?;
            let level_start = self.cursor_level;
            self.skip_to_row(range.end)?;
            let level_range = level_start..self.cursor_level;
            // With definition levels `decode` counts the visible items from the sliced levels
            if self.def.is_none() {
                visible_items_total += level_range.len() as u64;
            }
            if let Some(last) = level_slices.last_mut()
                && last.end == level_range.start
            {
                last.end = level_range.end;
                continue;
            }
            level_slices.push(level_range);
        }

        Ok(Box::new(DecodeConstantTask {
            scalar: self.scalar.clone(),
            rep: self.rep.clone(),
            def: self.def.clone(),
            level_slices,
            visible_items_total,
            def_meaning: self.def_meaning.clone(),
            max_visible_def: self.max_visible_def,
        }))
    }

    fn num_rows(&self) -> u64 {
        self.num_rows
    }
}

#[derive(Debug)]
struct DecodeConstantTask {
    scalar: ArrayRef,
    rep: Option<ScalarBuffer<u16>>,
    def: Option<ScalarBuffer<u16>>,
    level_slices: Vec<Range<usize>>,
    visible_items_total: u64,
    def_meaning: Arc<[DefinitionInterpretation]>,
    max_visible_def: u16,
}

impl DecodeConstantTask {
    fn variable_scalar(&self) -> Option<(u8, &[u8])> {
        if self.scalar.len() != 1 || self.scalar.null_count() != 0 {
            return None;
        }
        match self.scalar.data_type() {
            DataType::Utf8 => Some((32, self.scalar.as_string_opt::<i32>()?.value(0).as_bytes())),
            DataType::LargeUtf8 => {
                Some((64, self.scalar.as_string_opt::<i64>()?.value(0).as_bytes()))
            }
            DataType::Binary => Some((32, self.scalar.as_binary_opt::<i32>()?.value(0))),
            DataType::LargeBinary => Some((64, self.scalar.as_binary_opt::<i64>()?.value(0))),
            _ => None,
        }
    }

    fn append_variable<O: ArrowNativeType>(
        &self,
        scalar: &[u8],
        def: Option<&[u16]>,
        out_data: &mut Vec<u8>,
        out_offsets: &mut Vec<O>,
    ) -> u64 {
        let start = out_offsets.len();
        if let Some(def) = def {
            for &level in def.iter().filter(|&&level| level <= self.max_visible_def) {
                if level == 0 {
                    out_data.extend_from_slice(scalar);
                }
                out_offsets.push(O::usize_as(out_data.len()));
            }
        } else {
            for _ in 0..self.visible_items_total {
                out_data.extend_from_slice(scalar);
                out_offsets.push(O::usize_as(out_data.len()));
            }
        }
        (out_offsets.len() - start) as u64
    }

    fn slice_levels(
        levels: &Option<ScalarBuffer<u16>>,
        slices: &[Range<usize>],
    ) -> Option<Vec<u16>> {
        levels.as_ref().map(|levels| {
            let total = slices.iter().map(|r| r.end - r.start).sum();
            let mut out = Vec::with_capacity(total);
            for r in slices {
                out.extend(levels[r.start..r.end].iter().copied());
            }
            out
        })
    }

    fn repeat_bytes(value: &[u8], num_values: usize) -> Option<Buffer> {
        let value_len = value.len();
        let total_bytes = num_values.checked_mul(value_len)?;
        if total_bytes == 0 {
            return Some(Buffer::from(&[] as &[u8]));
        }
        let mut buf = Vec::with_capacity(total_bytes);
        if value_len == 1 {
            buf.resize(total_bytes, value[0]);
        } else {
            let mut filled = value_len;
            buf.extend_from_slice(value);
            while filled < total_bytes {
                let copy = filled.min(total_bytes - filled);
                buf.extend_from_within(..copy);
                filled += copy;
            }
        }
        Some(Buffer::from(buf))
    }

    fn fill_primitive<T: ArrowPrimitiveType>(
        scalar: &ArrayRef,
        data_type: &DataType,
        num_values: usize,
    ) -> ArrayRef {
        let value = scalar.as_primitive::<T>().value(0);
        let values = ScalarBuffer::from(vec![value; num_values]);
        Arc::new(PrimitiveArray::<T>::new(values, None).with_data_type(data_type.clone()))
    }

    fn fill_variable_width<T: ByteArrayType>(value: &[u8], num_values: usize) -> Option<ArrayRef> {
        let value_len = value.len();
        let total_bytes = num_values.checked_mul(value_len)?;
        if !T::Offset::IS_LARGE && i32::try_from(total_bytes).is_err() {
            return None;
        }
        let num_offsets = num_values.checked_add(1)?;
        let values = Self::repeat_bytes(value, num_values)?;
        let mut offsets = Vec::with_capacity(num_offsets);
        if value_len == 0 {
            offsets.resize(num_offsets, T::Offset::from_usize(0)?);
        } else {
            let mut cur = 0usize;
            offsets.push(T::Offset::from_usize(0)?);
            for _ in 0..num_values {
                cur += value_len;
                offsets.push(T::Offset::from_usize(cur)?);
            }
        }
        let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
        // SAFETY: `value` comes from an existing valid array of type `T`, and `offsets`
        // starts at 0, ends at `total_bytes`, and is monotonically non-decreasing.
        let array = unsafe { GenericByteArray::<T>::new_unchecked(offsets, values, None) };
        Some(Arc::new(array))
    }

    fn repeat_scalar_fast(&self, num_values: usize) -> Option<ArrayRef> {
        if self.scalar.len() != 1 {
            return None;
        }
        let data_type = self.scalar.data_type();
        if self.scalar.is_null(0) {
            return Some(new_null_array(data_type, num_values));
        }
        if matches!(data_type, DataType::Boolean) {
            let value = self.scalar.as_boolean().value(0);
            let buffer = if value {
                BooleanBuffer::new_set(num_values)
            } else {
                BooleanBuffer::new_unset(num_values)
            };
            return Some(Arc::new(BooleanArray::new(buffer, None)));
        }

        macro_rules! fill_prim_helper {
            ($t:ty) => {
                return Some(Self::fill_primitive::<$t>(
                    &self.scalar,
                    data_type,
                    num_values,
                ))
            };
        }
        downcast_primitive! {
            data_type => (fill_prim_helper),
            _ => {}
        }

        match data_type {
            DataType::Utf8 => Self::fill_variable_width::<Utf8Type>(
                self.scalar.as_string::<i32>().value(0).as_bytes(),
                num_values,
            ),
            DataType::LargeUtf8 => Self::fill_variable_width::<LargeUtf8Type>(
                self.scalar.as_string::<i64>().value(0).as_bytes(),
                num_values,
            ),
            DataType::Binary => Self::fill_variable_width::<BinaryType>(
                self.scalar.as_binary::<i32>().value(0),
                num_values,
            ),
            DataType::LargeBinary => Self::fill_variable_width::<LargeBinaryType>(
                self.scalar.as_binary::<i64>().value(0),
                num_values,
            ),
            DataType::FixedSizeBinary(byte_width) if *byte_width > 0 => {
                let value = self.scalar.as_fixed_size_binary().value(0);
                let values = Self::repeat_bytes(value, num_values)?;
                Some(Arc::new(FixedSizeBinaryArray::new(
                    *byte_width,
                    values,
                    None,
                )))
            }
            _ => None,
        }
    }

    /// Repeats the scalar once per visible item.  Items that are null (definition
    /// level > 0) are materialized as nulls instead of copies of the scalar so that
    /// a large scalar with many null slots does not amplify into an oversized array
    /// (e.g. overflowing i32 offsets for utf8/binary).
    ///
    /// When the leaf layer itself is all valid, the hidden items are null only because
    /// of an ancestor such as a fixed-size list.  Those are materialized as empty or zero
    /// values.  A null would stay on the leaf, where a non-nullable struct field rejects it.
    fn materialize_values(&self, def: Option<&[u16]>, num_values: u64) -> Result<ArrayRef> {
        if num_values == 0 {
            return Ok(new_empty_array(self.scalar.data_type()));
        }

        if let DataType::Struct(fields) = self.scalar.data_type()
            && fields.is_empty()
        {
            return Ok(Arc::new(arrow_array::StructArray::new_empty_fields(
                num_values as usize,
                None,
            )) as ArrayRef);
        }

        if let Some(def) = def
            && self.scalar.null_count() == 0
            && def.iter().any(|d| *d != 0 && *d <= self.max_visible_def)
        {
            let mut hidden_slot = new_null_array(self.scalar.data_type(), 1);
            if self.def_meaning.first() == Some(&DefinitionInterpretation::AllValidItem) {
                hidden_slot = make_array(valid_placeholder(hidden_slot.to_data())?);
            }
            let source =
                arrow_select::concat::concat(&[self.scalar.as_ref(), hidden_slot.as_ref()])?;
            let indices = arrow_array::UInt64Array::from(
                def.iter()
                    .filter(|d| **d <= self.max_visible_def)
                    .map(|d| if *d == 0 { 0u64 } else { 1u64 })
                    .collect::<Vec<_>>(),
            );
            debug_assert_eq!(indices.len() as u64, num_values);
            return Ok(arrow_select::take::take(source.as_ref(), &indices, None)?);
        }

        if let Some(array) = self.repeat_scalar_fast(num_values as usize) {
            return Ok(array);
        }

        let indices = arrow_array::UInt64Array::from(vec![0u64; num_values as usize]);
        Ok(arrow_select::take::take(
            self.scalar.as_ref(),
            &indices,
            None,
        )?)
    }
}

impl DecodePageTask for DecodeConstantTask {
    fn decode(self: Box<Self>) -> Result<DecodedPage> {
        let rep = Self::slice_levels(&self.rep, &self.level_slices);
        let def = Self::slice_levels(&self.def, &self.level_slices);

        let visible_items_total = if let Some(def) = &def {
            def.iter().filter(|d| **d <= self.max_visible_def).count() as u64
        } else {
            self.visible_items_total
        };

        let values = self.materialize_values(def.as_deref(), visible_items_total)?;
        let data = crate::data::DataBlock::from_decoded_array(values);
        let unraveler =
            RepDefUnraveler::new(rep, def, self.def_meaning.clone(), visible_items_total);

        Ok(DecodedPage {
            data,
            repdef: unraveler,
        })
    }

    fn variable_decode_plan(&self) -> Option<VariablePageDecodePlan> {
        let (bits_per_offset, scalar) = self.variable_scalar()?;
        let (num_values, num_non_null) = if let Some(def) = &self.def {
            self.level_slices
                .iter()
                .flat_map(|range| &def[range.clone()])
                .fold((0, 0), |(visible, valid), &level| {
                    (
                        visible + u64::from(level <= self.max_visible_def),
                        valid + u64::from(level == 0),
                    )
                })
        } else {
            (self.visible_items_total, self.visible_items_total)
        };
        Some(VariablePageDecodePlan {
            num_values,
            decompressed_bytes: num_non_null.checked_mul(scalar.len() as u64)?,
            bits_per_offset,
        })
    }

    fn decode_variable_into(
        self: Box<Self>,
        out_data: &mut Vec<u8>,
        out_offsets: &mut VariableWidthOffsets,
    ) -> Result<RepDefUnraveler> {
        let (bits, scalar) = self.variable_scalar().ok_or_else(|| {
            Error::internal("Cannot bridge a constant page without a variable-width scalar")
        })?;
        let def = Self::slice_levels(&self.def, &self.level_slices);
        let num_values = match (bits, out_offsets) {
            (32, VariableWidthOffsets::U32(offsets)) => {
                self.append_variable(scalar, def.as_deref(), out_data, offsets)
            }
            (64, VariableWidthOffsets::U64(offsets)) => {
                self.append_variable(scalar, def.as_deref(), out_data, offsets)
            }
            _ => {
                return Err(Error::internal(
                    "Constant page offset width does not match output",
                ));
            }
        };
        let rep = Self::slice_levels(&self.rep, &self.level_slices);
        Ok(RepDefUnraveler::new(rep, def, self.def_meaning, num_values))
    }
}

#[cfg(test)]
mod tests {
    use crate::decoder::StructuralPageDecoder;
    use arrow_array::{BooleanArray, LargeBinaryArray, LargeStringArray, StringArray};

    use super::*;
    use crate::encodings::logical::primitive::StructuralPageScheduler;

    #[rstest::rstest]
    #[case::large_string(Arc::new(LargeStringArray::from(vec![""])) as ArrayRef)]
    #[case::large_binary(Arc::new(LargeBinaryArray::from(vec![b"".as_slice()])) as ArrayRef)]
    #[case::short_string(Arc::new(StringArray::from(vec!["abc"])) as ArrayRef)]
    fn test_plan_decoded_bytes_repeated_constant(#[case] scalar: ArrayRef) {
        let mut decoder = ConstantPageDecoder {
            structural_projection: None,
            scalar: scalar.clone(),
            ranges: [2..102, 113..213].into(),
            rep: None,
            def: None,
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            max_rep: 0,
            max_visible_def: 0,
            cursor_row: 0,
            cursor_level: 0,
            num_rows: 200,
        };
        for rows in [1, 128, 71] {
            assert_eq!(
                decoder.decoded_repeated_bytes(0, None).unwrap(),
                Default::default()
            );
            let bound = decoder.decoded_repeated_bytes(rows, None).unwrap();
            assert_eq!(decoder.decoded_repeated_bytes(rows, None).unwrap(), bound);
            let decoded = decoder.drain(rows).unwrap().decode().unwrap();
            let array = arrow_array::make_array(
                decoded
                    .data
                    .into_arrow(scalar.data_type().clone(), true)
                    .unwrap(),
            );
            assert_eq!(array.len(), rows as usize);
            assert!(
                bound.bytes >= array.get_buffer_memory_size() as u64,
                "planned {}, retained {}",
                bound.bytes,
                array.get_buffer_memory_size()
            );
        }
        assert!(matches!(
            decoder.decoded_repeated_bytes(1, None),
            Err(Error::InvalidInput { .. })
        ));
    }

    #[test]
    fn rejects_cached_scalar_with_different_data_type() {
        let mut scheduler = ConstantPageScheduler::try_new(
            Arc::from([]),
            Some(Bytes::new()),
            DataType::UInt8,
            Arc::from([DefinitionInterpretation::AllValidItem]),
        )
        .unwrap();
        let cached: Arc<dyn CachedPageData> = Arc::new(CachedConstantState {
            scalar: Arc::new(BooleanArray::from(vec![true])),
            rep: None,
            def: None,
        });

        let error = scheduler.try_load(&cached).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("Boolean"));
        assert!(error.to_string().contains("UInt8"));
    }

    #[test]
    fn constant_repeated_bytes_counts_empty_nested_list_levels() {
        use crate::encodings::logical::primitive::StructuralPageDecoder as _;
        use arrow_array::Int32Array;

        // 32 rows of List<List<Int32>> where each outer row has 256 empty inner lists
        // plus one singleton `[7]` => 257 levels per row (8,224 levels total), only 32
        // visible leaf items. `max_items` MUST count all 8,224 levels so enclosing
        // list decoders budget the ~32.9 KiB of inner offsets.
        let rows = 32_u64;
        let empties_per_row = 256_usize;
        let max_rep = 2_u16;
        let max_visible_def = 0_u16;
        let mut rep = Vec::with_capacity(rows as usize * (empties_per_row + 1));
        let mut def = Vec::with_capacity(rows as usize * (empties_per_row + 1));
        for _ in 0..rows {
            // First empty inner list starts the outer row (`rep = max_rep`).
            rep.push(max_rep);
            def.push(1); // empty inner list marker (> max_visible_def)
            for _ in 1..empties_per_row {
                rep.push(1); // next inner list within same outer row
                def.push(1);
            }
            // Final singleton `[7]` within the same outer row.
            rep.push(1);
            def.push(0); // visible leaf item
        }
        let mut decoder = ConstantPageDecoder {
            structural_projection: None,
            ranges: VecDeque::from([0..rows]),
            scalar: Arc::new(Int32Array::from(vec![7_i32])),
            rep: Some(ScalarBuffer::from(rep)),
            def: Some(ScalarBuffer::from(def)),
            def_meaning: Arc::from([
                DefinitionInterpretation::EmptyableList,
                DefinitionInterpretation::EmptyableList,
                DefinitionInterpretation::AllValidItem,
            ]),
            max_rep,
            max_visible_def,
            cursor_row: 0,
            cursor_level: 0,
            num_rows: rows,
        };
        let estimate = decoder.decoded_repeated_bytes(rows, Some(32)).unwrap();
        assert_eq!(estimate.max_items, rows * (empties_per_row as u64 + 1));
        // 32 visible Int32 items * 4 bytes + validity bitmap (ceil(32/8) = 4 bytes)
        assert_eq!(
            decoder.decoded_bytes(rows).unwrap(),
            rows * 4 + rows.div_ceil(8)
        );
        assert_eq!(
            decoder.decoded_repeated_bytes(rows, Some(32)).unwrap(),
            estimate
        );
        let decoded = decoder.drain(rows).unwrap().decode().unwrap();
        let array =
            arrow_array::make_array(decoded.data.into_arrow(DataType::Int32, true).unwrap());
        assert!(estimate.bytes >= array.get_buffer_memory_size() as u64);
    }

    fn make_task(
        scalar: ArrayRef,
        def_meaning: Arc<[DefinitionInterpretation]>,
        max_visible_def: u16,
    ) -> DecodeConstantTask {
        DecodeConstantTask {
            scalar,
            rep: None,
            def: None,
            level_slices: vec![],
            visible_items_total: 0,
            def_meaning,
            max_visible_def,
        }
    }

    fn take_oracle(scalar: &ArrayRef, num_values: u64) -> ArrayRef {
        let indices = arrow_array::UInt64Array::from(vec![0u64; num_values as usize]);
        arrow_select::take::take(scalar.as_ref(), &indices, None).unwrap()
    }

    #[test]
    fn materialize_values_matches_take_oracle() {
        use arrow_array::{
            BinaryArray, Decimal128Array, Float64Array, Int32Array, ListArray, NullArray,
            StructArray, TimestampNanosecondArray,
        };
        use arrow_schema::Field;

        let ts_tz = TimestampNanosecondArray::from(vec![1_700_000_000_000_000_000_i64])
            .with_timezone("UTC");
        let dec = Decimal128Array::from(vec![12345_i128])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let fsb = FixedSizeBinaryArray::try_from_iter(std::iter::once(&[1u8, 2, 3, 4])).unwrap();
        let fsb_empty = FixedSizeBinaryArray::from(
            arrow_data::ArrayData::builder(DataType::FixedSizeBinary(0))
                .len(1)
                .add_buffer(Buffer::from(&[] as &[u8]))
                .build()
                .unwrap(),
        );
        let struct_arr = StructArray::from(vec![(
            Arc::new(Field::new("a", DataType::Int32, false)),
            Arc::new(Int32Array::from(vec![99])) as ArrayRef,
        )]);
        let empty_struct = StructArray::new_empty_fields(1, None);
        let list_arr =
            ListArray::from_iter_primitive::<arrow_array::types::Int32Type, _, _>(vec![Some(
                vec![Some(1), Some(2)],
            )]);

        let scalars: Vec<ArrayRef> = vec![
            Arc::new(NullArray::new(1)),
            new_null_array(&DataType::Int32, 1),
            new_null_array(&DataType::Utf8, 1),
            new_null_array(&DataType::Boolean, 1),
            Arc::new(BooleanArray::from(vec![true])),
            Arc::new(BooleanArray::from(vec![false])),
            Arc::new(Int32Array::from(vec![42])),
            Arc::new(Float64Array::from(vec![3.25])),
            Arc::new(ts_tz),
            Arc::new(dec),
            Arc::new(StringArray::from(vec![""])),
            Arc::new(StringArray::from(vec!["hello"])),
            Arc::new(StringArray::from(vec!["a"])),
            Arc::new(LargeStringArray::from(vec![""])),
            Arc::new(LargeStringArray::from(vec!["world"])),
            Arc::new(BinaryArray::from(vec![b"".as_slice()])),
            Arc::new(BinaryArray::from(vec![b"\x01\x02\x03".as_slice()])),
            Arc::new(LargeBinaryArray::from(vec![b"".as_slice()])),
            Arc::new(LargeBinaryArray::from(vec![b"xyz".as_slice()])),
            Arc::new(fsb),
            Arc::new(fsb_empty),
            Arc::new(struct_arr),
            Arc::new(empty_struct),
            Arc::new(list_arr),
        ];

        for scalar in scalars {
            let task = make_task(
                scalar.clone(),
                Arc::from([DefinitionInterpretation::AllValidItem]),
                0,
            );
            for num_values in [0u64, 1, 17, 1024] {
                let actual = task.materialize_values(None, num_values).unwrap();
                let expected = if num_values == 0 {
                    new_empty_array(scalar.data_type())
                } else {
                    take_oracle(&scalar, num_values)
                };
                assert_eq!(actual.data_type(), expected.data_type());
                assert_eq!(actual.as_ref(), expected.as_ref());
            }
        }

        // Verify empty struct with explicit empty fields
        let empty_fields_struct = Arc::new(StructArray::new_empty_fields(1, None));
        let task = make_task(
            empty_fields_struct,
            Arc::from([DefinitionInterpretation::AllValidItem]),
            0,
        );
        let out = task.materialize_values(None, 5).unwrap();
        assert_eq!(out.len(), 5);
        assert_eq!(out.null_count(), 0);
    }

    #[test]
    fn materialize_values_all_valid_item_hidden_slot() {
        use arrow_array::Int32Array;

        let task = make_task(
            Arc::new(Int32Array::from(vec![42])),
            Arc::from([DefinitionInterpretation::AllValidItem]),
            1,
        );
        let def = [0u16, 1, 0, 2, 1];
        let out = task.materialize_values(Some(&def), 4).unwrap();
        let arr = out.as_primitive::<arrow_array::types::Int32Type>();
        assert_eq!(arr.values(), &[42, 0, 42, 0]);
        assert_eq!(arr.null_count(), 0);
    }

    #[test]
    fn fill_variable_width_i32_overflow_returns_none() {
        // `i32::MAX as usize + 1` bytes must fall back instead of wrapping offsets.
        let half = vec![b'a'; 1 << 20]; // 1 MiB
        assert!(DecodeConstantTask::fill_variable_width::<Utf8Type>(&half, 2048).is_none());
    }

    #[test]
    fn cached_constant_state_deep_size_deduplicates_shared_buffers() {
        let payload = vec![0xAB_u8; 64 * 1024];
        let backing = Buffer::from_vec(payload);
        let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0_i64, 32 * 1024, 64 * 1024]));
        let array = LargeBinaryArray::new(offsets, backing, None);

        let left = CachedConstantState {
            scalar: Arc::new(array.slice(0, 1)),
            rep: None,
            def: None,
        };
        let left_same_arc = CachedConstantState {
            scalar: left.scalar.clone(),
            rep: None,
            def: None,
        };
        let right = CachedConstantState {
            scalar: Arc::new(array.slice(1, 1)),
            rep: None,
            def: None,
        };

        let mut single_ctx = Context::new();
        let single = left.deep_size_of_children(&mut single_ctx);
        assert!(
            single >= 64 * 1024,
            "expected backing buffer capacity >= 64 KiB, got {single}"
        );

        let mut same_arc_ctx = Context::new();
        let combined_same_arc = left.deep_size_of_children(&mut same_arc_ctx)
            + left_same_arc.deep_size_of_children(&mut same_arc_ctx);
        assert_eq!(
            combined_same_arc, single,
            "cloned Arc<dyn Array> must deduplicate completely across CachedConstantState entries"
        );

        let mut shared_buf_ctx = Context::new();
        let combined_slices = left.deep_size_of_children(&mut shared_buf_ctx)
            + right.deep_size_of_children(&mut shared_buf_ctx);
        assert_eq!(
            combined_slices,
            single + std::mem::size_of_val(right.scalar.as_ref()),
            "shared Arrow backing buffer must be counted once across sliced CachedConstantState entries"
        );
    }
}
