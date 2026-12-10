// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Encoding support for complex FixedSizeList types (FSL with non-primitive children).
//!
//! Primitive FSL (e.g., `FixedSizeList<Int32>`) is handled in the physical encoding layer.
//! This module handles FSL with complex children (Struct, Map, List) which require
//! structural encoding.

use std::{ops::Range, sync::Arc};

use arrow_array::{Array, ArrayRef, GenericListArray, OffsetSizeTrait, StructArray, cast::AsArray};
use arrow_buffer::{BooleanBufferBuilder, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::DataType;
use futures::{FutureExt, future::BoxFuture};
use lance_arrow::{DataTypeExt, FieldExt, deepcopy::deep_copy_nulls};
use lance_core::{Error, Result};

use super::primitive::fixed_width_decoded_bytes;
use crate::{
    decoder::{
        DecodedArray, DrainLimit, FilterExpression, MessageType, RepeatedSizeEstimate,
        ScheduledScanLine, SchedulerContext, StructuralDecodeArrayTask, StructuralFieldDecoder,
        StructuralFieldScheduler, StructuralSchedulingJob,
    },
    encoder::{EncodeTask, FieldEncoder, OutOfLineBuffers},
    repdef::RepDefBuilder,
};

/// A structural encoder for complex fixed-size list fields
///
/// The FSL's validity is added to the rep/def builder along with the dimension
/// and the FSL array's values are passed to the child encoder.
pub struct FixedSizeListStructuralEncoder {
    keep_original_array: bool,
    child: Box<dyn FieldEncoder>,
}

impl FixedSizeListStructuralEncoder {
    pub fn new(keep_original_array: bool, child: Box<dyn FieldEncoder>) -> Self {
        Self {
            keep_original_array,
            child,
        }
    }
}

impl FieldEncoder for FixedSizeListStructuralEncoder {
    fn maybe_encode(
        &mut self,
        array: ArrayRef,
        external_buffers: &mut OutOfLineBuffers,
        mut repdef: RepDefBuilder,
        row_number: u64,
        num_rows: u64,
    ) -> Result<Vec<EncodeTask>> {
        let fsl_arr = array.as_fixed_size_list_opt().ok_or_else(|| {
            Error::internal("FixedSizeList encoder used for non-fixed-size-list data".to_string())
        })?;

        let dimension = fsl_arr.value_length() as usize;
        let values = fsl_arr.values().clone();

        let validity = if self.keep_original_array {
            array.nulls().cloned()
        } else {
            deep_copy_nulls(array.nulls())
        };
        repdef.add_fsl(validity.clone(), dimension, fsl_arr.len());

        // FSL forces child elements to exist even under null rows. Normalize any
        // nested lists under null FSL rows to null empty lists.
        let values = if let Some(ref fsl_validity) = validity {
            if needs_garbage_filtering(values.data_type()) {
                let is_garbage =
                    expand_garbage_mask(&fsl_validity_to_garbage_mask(fsl_validity), dimension);
                filter_fsl_child_garbage(values, &is_garbage)
            } else {
                values
            }
        } else {
            values
        };

        self.child.maybe_encode(
            values,
            external_buffers,
            repdef,
            row_number,
            num_rows * dimension as u64,
        )
    }

    fn prepare_for_flush(&mut self) {
        self.child.prepare_for_flush();
    }

    fn flush(&mut self, external_buffers: &mut OutOfLineBuffers) -> Result<Vec<EncodeTask>> {
        self.child.flush(external_buffers)
    }

    fn num_columns(&self) -> u32 {
        self.child.num_columns()
    }

    fn finish(
        &mut self,
        external_buffers: &mut OutOfLineBuffers,
    ) -> BoxFuture<'_, Result<Vec<crate::encoder::EncodedColumn>>> {
        self.child.finish(external_buffers)
    }
}

/// A scheduler for complex fixed-size list fields
///
/// Scales row ranges by the FSL dimension when scheduling child rows,
/// and scales scheduled rows back when reporting to the parent.
#[derive(Debug)]
pub struct StructuralFixedSizeListScheduler {
    child: Box<dyn StructuralFieldScheduler>,
    dimension: u64,
}

impl StructuralFixedSizeListScheduler {
    pub fn new(child: Box<dyn StructuralFieldScheduler>, dimension: i32) -> Self {
        Self {
            child,
            dimension: dimension as u64,
        }
    }

    fn child_ranges(&self, ranges: &[Range<u64>]) -> Result<Vec<Range<u64>>> {
        ranges
            .iter()
            .map(|range| {
                let start = range.start.checked_mul(self.dimension).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "fixed-size-list child range start overflowed: {} * {}",
                        range.start, self.dimension
                    ))
                })?;
                let end = range.end.checked_mul(self.dimension).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "fixed-size-list child range end overflowed: {} * {}",
                        range.end, self.dimension
                    ))
                })?;
                Ok(start..end)
            })
            .collect()
    }
}

impl StructuralFieldScheduler for StructuralFixedSizeListScheduler {
    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
    ) -> Result<Box<dyn StructuralSchedulingJob + 'a>> {
        // Scale ranges by dimension for the child - each FSL row becomes `dimension` child rows
        let child_ranges = self.child_ranges(ranges)?;
        let child = self.child.schedule_ranges(&child_ranges, filter)?;
        Ok(Box::new(StructuralFixedSizeListSchedulingJob::new(
            child,
            self.dimension,
        )))
    }

    fn initialize<'a>(
        &'a mut self,
        requested_ranges: Option<&'a [Range<u64>]>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        let child_ranges = match requested_ranges.map(|ranges| self.child_ranges(ranges)) {
            Some(Ok(child_ranges)) => Some(child_ranges),
            Some(Err(error)) => return std::future::ready(Err(error)).boxed(),
            None => None,
        };
        async move {
            self.child
                .initialize(child_ranges.as_deref(), filter, context)
                .await
        }
        .boxed()
    }
}

#[derive(Debug)]
pub(crate) struct ReusableFixedSizeListScheduler {
    child: Box<dyn crate::decoder::ReusableFieldScheduler>,
    dimension: u64,
}

impl ReusableFixedSizeListScheduler {
    pub(crate) fn new(
        child: Box<dyn crate::decoder::ReusableFieldScheduler>,
        dimension: i32,
    ) -> Self {
        Self {
            child,
            dimension: dimension as u64,
        }
    }

    fn child_ranges(&self, ranges: &[Range<u64>]) -> Result<Vec<Range<u64>>> {
        ranges
            .iter()
            .map(|range| {
                let start = range.start.checked_mul(self.dimension).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "fixed-size-list child range start overflowed: {} * {}",
                        range.start, self.dimension
                    ))
                })?;
                let end = range.end.checked_mul(self.dimension).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "fixed-size-list child range end overflowed: {} * {}",
                        range.end, self.dimension
                    ))
                })?;
                Ok(start..end)
            })
            .collect()
    }
}

impl StructuralFieldScheduler for ReusableFixedSizeListScheduler {
    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
    ) -> Result<Box<dyn StructuralSchedulingJob + 'a>> {
        let child_ranges = self.child_ranges(ranges)?;
        let child = self.child.schedule_ranges(&child_ranges, filter)?;
        Ok(Box::new(StructuralFixedSizeListSchedulingJob::new(
            child,
            self.dimension,
        )))
    }

    fn initialize<'a>(
        &'a mut self,
        requested_ranges: Option<&'a [Range<u64>]>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        let child_ranges = match requested_ranges.map(|ranges| self.child_ranges(ranges)) {
            Some(Ok(child_ranges)) => Some(child_ranges),
            Some(Err(error)) => return std::future::ready(Err(error)).boxed(),
            None => None,
        };
        async move {
            self.child
                .initialize(child_ranges.as_deref(), filter, context)
                .await
        }
        .boxed()
    }
}

impl crate::decoder::ReusableFieldScheduler for ReusableFixedSizeListScheduler {
    fn try_pin_initialized(
        &self,
        requested_ranges: Option<&[Range<u64>]>,
        pinned: &mut crate::decoder::PinnedPages,
    ) -> bool {
        match requested_ranges.map(|ranges| self.child_ranges(ranges)) {
            Some(Ok(child_ranges)) => self.child.try_pin_initialized(Some(&child_ranges), pinned),
            Some(Err(_)) => false,
            None => self.child.try_pin_initialized(None, pinned),
        }
    }

    fn initialize_and_pin<'a>(
        &'a self,
        requested_ranges: Option<&'a [Range<u64>]>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<crate::decoder::PinnedPages>> {
        let child_ranges = match requested_ranges.map(|ranges| self.child_ranges(ranges)) {
            Some(Ok(child_ranges)) => Some(child_ranges),
            Some(Err(error)) => return std::future::ready(Err(error)).boxed(),
            None => None,
        };
        async move {
            self.child
                .initialize_and_pin(child_ranges.as_deref(), filter, context)
                .await
        }
        .boxed()
    }
}

#[derive(Debug)]
struct StructuralFixedSizeListSchedulingJob<'a> {
    child: Box<dyn StructuralSchedulingJob + 'a>,
    dimension: u64,
    remainder: u64,
    pending_decoders: Vec<MessageType>,
}

impl<'a> StructuralFixedSizeListSchedulingJob<'a> {
    fn new(child: Box<dyn StructuralSchedulingJob + 'a>, dimension: u64) -> Self {
        Self {
            child,
            dimension,
            remainder: 0,
            pending_decoders: Vec::new(),
        }
    }
}

impl StructuralSchedulingJob for StructuralFixedSizeListSchedulingJob<'_> {
    fn schedule_next(&mut self, context: &mut SchedulerContext) -> Result<Vec<ScheduledScanLine>> {
        let mut out = Vec::new();
        let mut pending_decoders = std::mem::take(&mut self.pending_decoders);
        loop {
            // Get the child's scan lines (scheduled in terms of child struct rows)
            let child_scan_lines = self.child.schedule_next(context)?;
            if child_scan_lines.is_empty() {
                if !pending_decoders.is_empty() {
                    out.push(ScheduledScanLine {
                        decoders: pending_decoders,
                        rows_scheduled: 0,
                    });
                }
                return Ok(out);
            }

            // Carry child-row remainders across scan lines so shards that split
            // mid-parent-row never drop parent FSL rows, and keep pulling until
            // at least one parent row is complete (parent struct treats empty as EOF).
            for scan_line in child_scan_lines {
                pending_decoders.extend(scan_line.decoders);
                let total = self.remainder + scan_line.rows_scheduled;
                let rows_scheduled = total / self.dimension;
                self.remainder = total % self.dimension;
                if rows_scheduled > 0 {
                    out.push(ScheduledScanLine {
                        decoders: std::mem::take(&mut pending_decoders),
                        rows_scheduled,
                    });
                }
            }
            if !out.is_empty() {
                self.pending_decoders = pending_decoders;
                return Ok(out);
            }
        }
    }
}

/// A decoder for complex fixed-size list fields
///
/// Drains `num_rows * dimension` from the child decoder and reconstructs
/// the FSL array with validity from the rep/def information.
#[derive(Debug)]
pub struct StructuralFixedSizeListDecoder {
    child: Box<dyn StructuralFieldDecoder>,
    data_type: DataType,
}

impl StructuralFixedSizeListDecoder {
    pub fn new(child: Box<dyn StructuralFieldDecoder>, data_type: DataType) -> Self {
        Self { child, data_type }
    }
}

fn has_unsupported_packed_or_blob_field(field: &arrow_schema::Field) -> Result<bool> {
    if field.is_blob()
        || field.is_packed_struct()
            && (!matches!(field.data_type(), DataType::Struct(fields) if !fields.is_empty())
                || fixed_width_decoded_bytes(field.data_type(), 0, field.is_nullable())?.is_none())
    {
        return Ok(true);
    }
    match field.data_type() {
        DataType::Struct(fields) => {
            for field in fields {
                if has_unsupported_packed_or_blob_field(field)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        DataType::FixedSizeList(child, _)
        | DataType::List(child)
        | DataType::LargeList(child)
        | DataType::Map(child, _) => has_unsupported_packed_or_blob_field(child),
        _ => Ok(false),
    }
}

impl StructuralFieldDecoder for StructuralFixedSizeListDecoder {
    fn max_rows_to_drain(&self, num_rows: u64, byte_budget: u64) -> Result<DrainLimit> {
        let dimension = match &self.data_type {
            DataType::FixedSizeList(_, dimension) => *dimension as u64,
            _ => {
                return Err(Error::internal(
                    "FixedSizeListDecoder has non-FSL data type".to_string(),
                ));
            }
        };
        if dimension == 0 {
            return Ok(DrainLimit {
                rows: num_rows,
                bytes: 0,
                dictionary_rows: None,
            });
        }

        let child_rows = num_rows.checked_mul(dimension).ok_or_else(|| {
            Error::invalid_input(format!(
                "Planning {} FixedSizeList rows with dimension {} overflows child row count",
                num_rows, dimension
            ))
        })?;
        let child_limit = self.child.max_rows_to_drain(child_rows, byte_budget)?;
        let safe_rows = child_limit.rows / dimension;
        let dictionary_rows = child_limit
            .dictionary_rows
            .map(|dictionary_rows| dictionary_rows / dimension);
        if safe_rows == 0 {
            return Ok(DrainLimit {
                rows: 0,
                bytes: 0,
                dictionary_rows,
            });
        }

        let planned_child_rows = safe_rows * dimension;
        let bytes = if planned_child_rows == child_limit.rows {
            child_limit.bytes
        } else {
            self.child
                .max_rows_to_drain(planned_child_rows, byte_budget)?
                .bytes
        };
        Ok(DrainLimit {
            rows: safe_rows,
            bytes,
            dictionary_rows,
        })
    }

    fn accept_page(&mut self, child: crate::decoder::LoadedPageShard) -> Result<()> {
        self.child.accept_page(child)
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn StructuralDecodeArrayTask>> {
        // For FixedSizeList, we need to drain num_rows * dimension from the child
        let dimension = match &self.data_type {
            DataType::FixedSizeList(_, d) => *d as u64,
            _ => {
                return Err(Error::internal(
                    "FixedSizeListDecoder has non-FSL data type".to_string(),
                ));
            }
        };
        let child_task = self.child.drain(num_rows * dimension)?;
        Ok(Box::new(StructuralFixedSizeListDecodeTask::new(
            child_task,
            self.data_type.clone(),
        )))
    }

    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn decoded_repeated_bytes(&self, num_rows: u64) -> Result<RepeatedSizeEstimate> {
        if num_rows == 0 {
            return Ok(RepeatedSizeEstimate::default());
        }
        let DataType::FixedSizeList(child_field, dimension) = &self.data_type else {
            return Err(Error::internal(
                "FixedSizeListDecoder has non-FSL data type",
            ));
        };
        let has_supported_children = match child_field.data_type() {
            DataType::Struct(_) if child_field.is_packed_struct() => {
                fixed_width_decoded_bytes(child_field.data_type(), 0, child_field.is_nullable())?
                    .is_some()
            }
            DataType::Struct(fields) if !fields.is_empty() => fields.iter().all(|field| {
                // byte_width_opt also accepts primitive FSL, whose repeated
                // composition is outside this structural FSL bound.
                !matches!(field.data_type(), DataType::FixedSizeList(..))
                    && (field.data_type().byte_width_opt().is_some()
                        || matches!(
                            field.data_type(),
                            DataType::Null
                                | DataType::Boolean
                                | DataType::Utf8
                                | DataType::Binary
                                | DataType::LargeUtf8
                                | DataType::LargeBinary
                        ))
            }),
            _ => false,
        };
        if !has_supported_children || has_unsupported_packed_or_blob_field(child_field)? {
            return Err(Error::not_supported(format!(
                "Repeated FixedSizeList byte planning requires a nonempty ordinary Struct with scalar children or a fixed-width packed Struct, got {child_field:?}"
            )));
        }
        let dimension = u64::try_from(*dimension)
            .ok()
            .filter(|&dimension| dimension > 0)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "FixedSizeList dimension must be positive, got {dimension}"
                ))
            })?;
        let child_rows = num_rows.checked_mul(dimension).ok_or_else(|| {
            Error::not_supported(format!(
                "Planning {num_rows} repeated FixedSizeList rows with dimension {dimension} overflows child row count"
            ))
        })?;
        // Scheduling and draining scale the requested row domain by dimension.
        let mut estimate = self.child.decoded_repeated_bytes(child_rows)?;
        // Keep the child's full level bound: empty/null enclosing lists and
        // partial boundary chunks need not contain whole groups of FSL values.
        // It bounds both FSL slots and every enclosing List/Struct layer.
        estimate.bytes = estimate
            .bytes
            .checked_add(estimate.max_items.div_ceil(8))
            .ok_or_else(|| {
                Error::not_supported("Repeated FixedSizeList bytes plus validity overflowed u64")
            })?;
        Ok(estimate)
    }

    fn decoded_bytes(&self, num_rows: u64) -> Result<u64> {
        if num_rows == 0 {
            return Ok(0);
        }
        let DataType::FixedSizeList(child_field, dimension) = &self.data_type else {
            return Err(Error::internal(
                "FixedSizeListDecoder has non-FSL data type",
            ));
        };
        // Fixed-width packed children include inherited validity in their schema
        // bound. Other packed schemas and blob payloads need separate bounds.
        if has_unsupported_packed_or_blob_field(child_field)? {
            return Err(Error::not_supported(
                "FixedSizeList byte planning is unavailable for unsupported packed Struct or blob children",
            ));
        }
        let dimension = u64::try_from(*dimension)
            .ok()
            .filter(|&dimension| dimension > 0)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "FixedSizeList dimension must be positive, got {dimension}"
                ))
            })?;
        let child_rows = num_rows.checked_mul(dimension).ok_or_else(|| {
            Error::not_supported(format!(
                "Planning {num_rows} FixedSizeList rows with dimension {dimension} overflows child row count"
            ))
        })?;
        let child_bytes = self.child.decoded_bytes(child_rows)?;
        // The rep/def layer may restore a bitmap even when this field has no
        // nulls. Reserve one parent bit per row in addition to child validity.
        child_bytes
            .checked_add(num_rows.div_ceil(8))
            .ok_or_else(|| Error::not_supported("FixedSizeList bytes plus validity overflowed u64"))
    }
}

#[derive(Debug)]
struct StructuralFixedSizeListDecodeTask {
    child_task: Box<dyn StructuralDecodeArrayTask>,
    data_type: DataType,
}

impl StructuralFixedSizeListDecodeTask {
    fn new(child_task: Box<dyn StructuralDecodeArrayTask>, data_type: DataType) -> Self {
        Self {
            child_task,
            data_type,
        }
    }
}

impl StructuralDecodeArrayTask for StructuralFixedSizeListDecodeTask {
    fn decode(self: Box<Self>) -> Result<DecodedArray> {
        let DecodedArray {
            array,
            mut repdef,
            data_size,
        } = self.child_task.decode()?;
        match &self.data_type {
            DataType::FixedSizeList(child_field, dimension) => {
                let dimension = usize::try_from(*dimension).map_err(|_| {
                    Error::invalid_input("Fixed-size-list dimension must be positive")
                })?;
                if dimension == 0 || !array.len().is_multiple_of(dimension) {
                    return Err(Error::invalid_input(
                        "Fixed-size-list child count is not a whole number of slots",
                    ));
                }
                // A surrounding variable list can contain a different number
                // of FSL values than the top-level rows requested by the scan.
                let num_rows = array.len() / dimension;
                let validity = repdef.unravel_fsl_validity(num_rows, dimension)?;
                let fsl_array = arrow_array::FixedSizeListArray::try_new(
                    child_field.clone(),
                    dimension as i32,
                    array,
                    validity,
                )?;
                Ok(DecodedArray {
                    array: Arc::new(fsl_array),
                    repdef,
                    data_size,
                })
            }
            _ => Err(Error::internal(
                "FixedSizeList decoder did not have a fixed-size list field".to_string(),
            )),
        }
    }
}

// =======================
// Garbage filtering
// =======================

/// Returns true if the data type contains any variable-length list-like types
/// (List, LargeList, ListView, LargeListView, Map) that need garbage filtering.
fn needs_garbage_filtering(data_type: &DataType) -> bool {
    match data_type {
        DataType::List(_)
        | DataType::LargeList(_)
        | DataType::ListView(_)
        | DataType::LargeListView(_)
        | DataType::Map(_, _) => true,
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| needs_garbage_filtering(f.data_type())),
        DataType::FixedSizeList(field, _) => needs_garbage_filtering(field.data_type()),
        _ => false,
    }
}

/// Filters garbage (undefined data under null FSL rows) from nested list-like types.
/// Unlike variable-length lists which can remove null children entirely, FSL children
/// always exist, so we must clean any nested lists before encoding.
///
/// NB: Nested FSL is currently precluded at a higher level in our system. However, this code
/// supports and tests it.
fn filter_fsl_child_garbage(array: ArrayRef, is_garbage: &[bool]) -> ArrayRef {
    debug_assert_eq!(array.len(), is_garbage.len());

    match array.data_type() {
        DataType::List(_) => filter_list_garbage(array.as_list::<i32>(), is_garbage),
        DataType::LargeList(_) => filter_list_garbage(array.as_list::<i64>(), is_garbage),
        DataType::ListView(_) | DataType::LargeListView(_) => {
            unimplemented!("ListView inside complex FSL is not yet supported")
        }
        DataType::Map(_, _) => filter_map_garbage(array.as_map(), is_garbage),
        DataType::FixedSizeList(_, dim) => {
            filter_nested_fsl_garbage(array.as_fixed_size_list(), is_garbage, *dim as usize)
        }
        DataType::Struct(_) => filter_struct_garbage(array.as_struct(), is_garbage),
        _ => array,
    }
}

fn filter_struct_garbage(struct_arr: &StructArray, is_garbage: &[bool]) -> ArrayRef {
    let needs_filtering = struct_arr
        .fields()
        .iter()
        .any(|f| needs_garbage_filtering(f.data_type()));

    if !needs_filtering {
        return Arc::new(struct_arr.clone());
    }

    let new_columns: Vec<ArrayRef> = struct_arr
        .columns()
        .iter()
        .zip(struct_arr.fields().iter())
        .map(|(col, field)| {
            if needs_garbage_filtering(field.data_type()) {
                filter_fsl_child_garbage(col.clone(), is_garbage)
            } else {
                col.clone()
            }
        })
        .collect();

    Arc::new(StructArray::new(
        struct_arr.fields().clone(),
        new_columns,
        struct_arr.nulls().cloned(),
    ))
}

fn expand_garbage_mask(is_garbage: &[bool], dimension: usize) -> Vec<bool> {
    let mut expanded = Vec::with_capacity(is_garbage.len() * dimension);
    for &garbage in is_garbage {
        for _ in 0..dimension {
            expanded.push(garbage);
        }
    }
    expanded
}

fn fsl_validity_to_garbage_mask(fsl_validity: &NullBuffer) -> Vec<bool> {
    fsl_validity.iter().map(|valid| !valid).collect()
}

fn filter_list_garbage<O: OffsetSizeTrait>(
    list_arr: &GenericListArray<O>,
    is_garbage: &[bool],
) -> ArrayRef {
    debug_assert_eq!(
        list_arr.len(),
        is_garbage.len(),
        "list length must match garbage mask length"
    );

    let old_offsets = list_arr.offsets();
    let value_field = match list_arr.data_type() {
        DataType::List(f) | DataType::LargeList(f) => f.clone(),
        _ => unreachable!(),
    };

    let mut new_offsets: Vec<O> = Vec::with_capacity(list_arr.len() + 1);
    let mut values_to_keep: Vec<usize> = Vec::new();
    let mut validity_builder = BooleanBufferBuilder::new(list_arr.len());
    let mut current_offset = O::usize_as(0);
    new_offsets.push(current_offset);
    let old_validity = list_arr.nulls();

    for (i, &garbage) in is_garbage.iter().enumerate() {
        if garbage {
            new_offsets.push(current_offset);
            validity_builder.append(false);
        } else {
            let start = old_offsets[i].as_usize();
            let end = old_offsets[i + 1].as_usize();
            values_to_keep.extend(start..end);
            current_offset += O::usize_as(end - start);
            new_offsets.push(current_offset);
            validity_builder.append(old_validity.map(|v| v.is_valid(i)).unwrap_or(true));
        }
    }

    let new_values = if values_to_keep.is_empty() {
        list_arr.values().slice(0, 0)
    } else {
        let indices =
            arrow_array::UInt64Array::from_iter_values(values_to_keep.iter().map(|&i| i as u64));
        arrow_select::take::take(list_arr.values().as_ref(), &indices, None)
            .expect("take should succeed")
    };

    let new_values = if needs_garbage_filtering(value_field.data_type()) && !new_values.is_empty() {
        let len = new_values.len();
        filter_fsl_child_garbage(new_values, &vec![false; len])
    } else {
        new_values
    };

    let new_validity = NullBuffer::new(validity_builder.finish());
    Arc::new(GenericListArray::new(
        value_field,
        OffsetBuffer::new(ScalarBuffer::from(new_offsets)),
        new_values,
        Some(new_validity),
    ))
}

fn filter_map_garbage(map_arr: &arrow_array::MapArray, is_garbage: &[bool]) -> ArrayRef {
    debug_assert_eq!(map_arr.len(), is_garbage.len());

    let old_offsets = map_arr.offsets();
    let entries_field = match map_arr.data_type() {
        DataType::Map(field, _) => field.clone(),
        _ => unreachable!(),
    };

    let mut new_offsets: Vec<i32> = Vec::with_capacity(map_arr.len() + 1);
    let mut values_to_keep: Vec<usize> = Vec::new();
    let mut validity_builder = BooleanBufferBuilder::new(map_arr.len());
    let mut current_offset: i32 = 0;
    new_offsets.push(current_offset);
    let old_validity = map_arr.nulls();

    for (i, &garbage) in is_garbage.iter().enumerate() {
        if garbage {
            new_offsets.push(current_offset);
            validity_builder.append(false);
        } else {
            let start = old_offsets[i] as usize;
            let end = old_offsets[i + 1] as usize;
            values_to_keep.extend(start..end);
            current_offset += (end - start) as i32;
            new_offsets.push(current_offset);
            validity_builder.append(old_validity.map(|v| v.is_valid(i)).unwrap_or(true));
        }
    }

    let new_entries: ArrayRef = if values_to_keep.is_empty() {
        Arc::new(map_arr.entries().slice(0, 0))
    } else {
        let indices =
            arrow_array::UInt64Array::from_iter_values(values_to_keep.iter().map(|&i| i as u64));
        arrow_select::take::take(map_arr.entries(), &indices, None).expect("take should succeed")
    };

    let new_entries =
        if needs_garbage_filtering(entries_field.data_type()) && !new_entries.is_empty() {
            let len = new_entries.len();
            filter_fsl_child_garbage(new_entries, &vec![false; len])
        } else {
            new_entries
        };

    let new_validity = NullBuffer::new(validity_builder.finish());
    let keys_sorted = matches!(map_arr.data_type(), DataType::Map(_, true));

    Arc::new(
        arrow_array::MapArray::try_new(
            entries_field,
            OffsetBuffer::new(ScalarBuffer::from(new_offsets)),
            new_entries.as_struct().clone(),
            Some(new_validity),
            keys_sorted,
        )
        .expect("MapArray construction should succeed"),
    )
}

/// Filters garbage from nested FSL arrays that contain list-like children.
fn filter_nested_fsl_garbage(
    fsl_arr: &arrow_array::FixedSizeListArray,
    is_garbage: &[bool],
    dimension: usize,
) -> ArrayRef {
    debug_assert_eq!(fsl_arr.len(), is_garbage.len());

    let child_field = match fsl_arr.data_type() {
        DataType::FixedSizeList(field, _) => field.clone(),
        _ => unreachable!(),
    };

    if !needs_garbage_filtering(child_field.data_type()) {
        return Arc::new(fsl_arr.clone());
    }

    let child_garbage = expand_garbage_mask(is_garbage, dimension);
    let new_values = filter_fsl_child_garbage(fsl_arr.values().clone(), &child_garbage);

    Arc::new(arrow_array::FixedSizeListArray::new(
        child_field,
        dimension as i32,
        new_values,
        fsl_arr.nulls().cloned(),
    ))
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use arrow_array::{
        Array, ArrayRef, BooleanArray, FixedSizeListArray,
        builder::{Int32Builder, ListBuilder},
        cast::AsArray,
    };
    use arrow_buffer::NullBuffer;
    use arrow_schema::{DataType, Field, Fields};
    use lance_arrow::BLOB_META_KEY;
    use lance_core::{Error, Result};
    use rstest::rstest;

    use super::{StructuralFixedSizeListDecoder, filter_nested_fsl_garbage};
    use crate::{
        constants::{
            PACKED_STRUCT_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
            STRUCTURAL_ENCODING_MINIBLOCK,
        },
        decoder::{
            LoadedPageShard, RepeatedSizeEstimate, StructuralDecodeArrayTask,
            StructuralFieldDecoder,
        },
        testing::{
            TestCases, TestEncoding, check_round_trip_encoding_of_data, check_specific_random,
        },
    };

    fn make_fsl_struct_type(struct_fields: Fields, dimension: i32) -> DataType {
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Struct(struct_fields), true)),
            dimension,
        )
    }

    #[derive(Debug)]
    struct RepeatedChildDecoder {
        data_type: DataType,
        expected_rows: u64,
        estimate: RepeatedSizeEstimate,
    }

    impl StructuralFieldDecoder for RepeatedChildDecoder {
        fn accept_page(&mut self, _: LoadedPageShard) -> Result<()> {
            Err(Error::internal("planning-only test decoder"))
        }

        fn drain(&mut self, _: u64) -> Result<Box<dyn StructuralDecodeArrayTask>> {
            Err(Error::internal("planning-only test decoder"))
        }

        fn data_type(&self) -> &DataType {
            &self.data_type
        }

        fn decoded_repeated_bytes(&self, num_rows: u64) -> Result<RepeatedSizeEstimate> {
            assert_eq!(num_rows, self.expected_rows);
            Ok(self.estimate)
        }
    }

    #[test]
    fn test_repeated_fsl_row_and_item_bounds() {
        let data_type = make_fsl_struct_type(simple_struct_fields(), 3);
        let decoder = StructuralFixedSizeListDecoder::new(
            Box::new(RepeatedChildDecoder {
                data_type: DataType::Struct(simple_struct_fields()),
                expected_rows: 6,
                estimate: RepeatedSizeEstimate {
                    bytes: 100,
                    max_items: 23,
                },
            }),
            data_type,
        );
        assert_eq!(
            decoder.decoded_repeated_bytes(0).unwrap(),
            RepeatedSizeEstimate::default()
        );
        let estimate = decoder.decoded_repeated_bytes(2).unwrap();
        // Boundary chunks and empty/null lists need not align with dimension.
        assert_eq!(
            estimate,
            RepeatedSizeEstimate {
                bytes: 103,
                max_items: 23
            }
        );
        assert_eq!(decoder.decoded_repeated_bytes(2).unwrap(), estimate);
    }

    #[rstest]
    #[case::child_rows(u64::MAX, 0, 1, "child row count")]
    #[case::fsl_validity(2, u64::MAX, 1, "plus validity")]
    fn test_repeated_fsl_overflow(
        #[case] num_rows: u64,
        #[case] bytes: u64,
        #[case] max_items: u64,
        #[case] message: &str,
    ) {
        let decoder = StructuralFixedSizeListDecoder::new(
            Box::new(RepeatedChildDecoder {
                data_type: DataType::Struct(simple_struct_fields()),
                expected_rows: 6,
                estimate: RepeatedSizeEstimate { bytes, max_items },
            }),
            make_fsl_struct_type(simple_struct_fields(), 3),
        );
        let error = decoder.decoded_repeated_bytes(num_rows).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[rstest]
    #[case::zero(0)]
    #[case::negative(-3)]
    fn test_repeated_fsl_invalid_dimension(#[case] dimension: i32) {
        let decoder = StructuralFixedSizeListDecoder::new(
            Box::new(RepeatedChildDecoder {
                data_type: DataType::Struct(simple_struct_fields()),
                expected_rows: 0,
                estimate: RepeatedSizeEstimate::default(),
            }),
            make_fsl_struct_type(simple_struct_fields(), dimension),
        );
        let error = decoder.decoded_repeated_bytes(1).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("dimension must be positive"));
    }

    #[rstest]
    #[case::dictionary(DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)))]
    #[case::list(DataType::List(Arc::new(Field::new("item", DataType::Int32, true))))]
    #[case::large_list(DataType::LargeList(Arc::new(Field::new("item", DataType::Int32, true))))]
    #[case::map(DataType::Map(
        Arc::new(Field::new("entries", DataType::Struct(simple_struct_fields()), false)),
        false
    ))]
    #[case::primitive_fsl(DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::Int32, true)),
        3
    ))]
    #[case::structural_fsl(make_fsl_struct_type(simple_struct_fields(), 3))]
    #[case::nested_struct(DataType::Struct(simple_struct_fields()))]
    #[case::utf8_view(DataType::Utf8View)]
    #[case::binary_view(DataType::BinaryView)]
    fn test_repeated_fsl_unsupported_scalar(#[case] value_type: DataType) {
        let fields = vec![Field::new("value", value_type, true)].into();
        let decoder = StructuralFixedSizeListDecoder::new(
            Box::new(RepeatedChildDecoder {
                data_type: DataType::Struct(simple_struct_fields()),
                expected_rows: 0,
                estimate: RepeatedSizeEstimate::default(),
            }),
            make_fsl_struct_type(fields, 3),
        );
        assert_eq!(
            decoder.decoded_repeated_bytes(0).unwrap(),
            RepeatedSizeEstimate::default()
        );
        let error = decoder.decoded_repeated_bytes(1).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("Struct with scalar children"));
    }

    #[rstest]
    #[case::packed(PACKED_STRUCT_META_KEY)]
    #[case::blob(BLOB_META_KEY)]
    fn test_repeated_fsl_metadata(
        #[case] metadata_key: &str,
        #[values(false, true)] on_scalar: bool,
    ) {
        let metadata = HashMap::from([(metadata_key.to_string(), "true".to_string())]);
        let scalar = Field::new("value", DataType::Int32, true);
        let scalar = if on_scalar {
            scalar.with_metadata(metadata.clone())
        } else {
            scalar
        };
        let child = Field::new("item", DataType::Struct(vec![scalar].into()), true);
        let child = if on_scalar {
            child
        } else {
            child.with_metadata(metadata)
        };
        let is_supported = metadata_key == PACKED_STRUCT_META_KEY && !on_scalar;
        let decoder = StructuralFixedSizeListDecoder::new(
            Box::new(RepeatedChildDecoder {
                data_type: child.data_type().clone(),
                expected_rows: if is_supported { 3 } else { 0 },
                estimate: RepeatedSizeEstimate {
                    bytes: 19,
                    max_items: 7,
                },
            }),
            DataType::FixedSizeList(Arc::new(child), 3),
        );
        if is_supported {
            assert_eq!(
                decoder.decoded_repeated_bytes(1).unwrap(),
                RepeatedSizeEstimate {
                    bytes: 20,
                    max_items: 7
                },
            );
            return;
        }
        let error = decoder.decoded_repeated_bytes(1).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("Struct with scalar children"));
    }

    #[rstest]
    #[case::empty_struct(DataType::Struct(Fields::empty()))]
    #[case::non_struct(DataType::Int32)]
    fn test_repeated_fsl_unsupported_child(#[case] child_type: DataType) {
        let decoder = StructuralFixedSizeListDecoder::new(
            Box::new(RepeatedChildDecoder {
                data_type: child_type.clone(),
                expected_rows: 0,
                estimate: RepeatedSizeEstimate::default(),
            }),
            DataType::FixedSizeList(Arc::new(Field::new("item", child_type, true)), 3),
        );
        let error = decoder.decoded_repeated_bytes(1).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("Struct with scalar children"));
    }

    fn simple_struct_fields() -> Fields {
        Fields::from(vec![
            Field::new("x", DataType::Float64, false),
            Field::new("y", DataType::Float64, false),
        ])
    }

    fn nested_struct_fields() -> Fields {
        let inner = Fields::from(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]);
        Fields::from(vec![
            Field::new("outer_val", DataType::Float64, false),
            Field::new("inner", DataType::Struct(inner), true),
        ])
    }

    fn nested_struct_with_list_fields() -> Fields {
        let inner = Fields::from(vec![Field::new(
            "values",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        )]);
        Fields::from(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("inner", DataType::Struct(inner), true),
        ])
    }

    fn struct_with_list_fields() -> Fields {
        Fields::from(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "values",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            ),
        ])
    }

    fn struct_with_large_list_fields() -> Fields {
        Fields::from(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "values",
                DataType::LargeList(Arc::new(Field::new("item", DataType::Int64, true))),
                true,
            ),
        ])
    }

    fn struct_with_nested_fsl_fields() -> Fields {
        Fields::from(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vectors",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                true,
            ),
        ])
    }

    fn struct_with_map_fields() -> Fields {
        let entries_field = Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("keys", DataType::Utf8, false),
                Field::new("values", DataType::Int32, true),
            ])),
            false,
        ));
        Fields::from(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("props", DataType::Map(entries_field, false), true),
        ])
    }

    fn make_fsl_of_list() -> DataType {
        DataType::FixedSizeList(
            Arc::new(Field::new(
                "item",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            )),
            2,
        )
    }

    fn make_fsl_of_large_list() -> DataType {
        DataType::FixedSizeList(
            Arc::new(Field::new(
                "item",
                DataType::LargeList(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            )),
            2,
        )
    }

    fn make_fsl_of_map() -> DataType {
        DataType::FixedSizeList(
            Arc::new(Field::new(
                "item",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("key", DataType::Utf8, false),
                            Field::new("value", DataType::Int32, true),
                        ])),
                        false,
                    )),
                    false,
                ),
                true,
            )),
            2,
        )
    }

    fn make_fsl_of_nested_fsl_struct() -> DataType {
        DataType::FixedSizeList(
            Arc::new(Field::new(
                "item",
                DataType::FixedSizeList(
                    Arc::new(Field::new(
                        "item",
                        DataType::Struct(Fields::from(vec![Field::new(
                            "x",
                            DataType::Int32,
                            true,
                        )])),
                        true,
                    )),
                    4,
                ),
                true,
            )),
            2,
        )
    }

    #[rstest]
    #[case::simple(simple_struct_fields(), 2)]
    #[case::nested_struct(nested_struct_fields(), 2)]
    #[case::struct_with_list(struct_with_list_fields(), 2)]
    #[case::struct_with_large_list(struct_with_large_list_fields(), 2)]
    #[case::nested_struct_with_list(nested_struct_with_list_fields(), 2)]
    #[case::struct_with_nested_fsl(struct_with_nested_fsl_fields(), 2)]
    #[case::struct_with_map(struct_with_map_fields(), 2)]
    #[test_log::test(tokio::test)]
    async fn test_fsl_struct_random(
        #[case] struct_fields: Fields,
        #[case] dimension: i32,
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
        #[values(4096, 1024 * 1024)] page_size: u64,
        // Slicing a single ingest batch is a no-op, so that pair is omitted.
        #[values((false, 1), (false, 5), (false, 10), (true, 5), (true, 10))] ingest: (bool, u32),
    ) {
        let (use_slicing, ingest_batch_count) = ingest;
        let data_type = make_fsl_struct_type(struct_fields, dimension);
        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );
        let field = Field::new("", data_type, true).with_metadata(field_metadata);
        let test_cases = TestCases::basic()
            .with_encoding(encoding)
            .with_page_sizes(vec![page_size])
            .with_slicing_modes([use_slicing])
            .with_ingest_batch_counts([ingest_batch_count]);
        check_specific_random(field, test_cases).await;
    }

    #[rstest]
    #[case::list(make_fsl_of_list())]
    #[case::large_list(make_fsl_of_large_list())]
    #[case::map(make_fsl_of_map())]
    #[case::nested_fsl_struct(make_fsl_of_nested_fsl_struct())]
    fn test_unsupported_fsl_child_types_return_error(#[case] data_type: DataType) {
        let arrow_field = Field::new("test", data_type, true);
        let err = lance_core::datatypes::Field::try_from(&arrow_field).unwrap_err();
        assert!(err.to_string().contains("Unsupported data type"));
    }

    /// Only fixed-size lists that carry string values are refused. Null lists and
    /// lists of null items still round-trip.
    #[rstest]
    #[case::null_lists(true)]
    #[case::null_items(false)]
    #[tokio::test]
    async fn test_null_fsl_of_strings_round_trip(#[case] null_lists: bool) {
        let num_lists = 300;
        let (items, nulls): (ArrayRef, _) = if null_lists {
            let items = (0..num_lists * 2).map(|i| format!("s{i}"));
            (
                Arc::new(arrow_array::StringArray::from_iter_values(items)),
                Some(arrow_buffer::NullBuffer::new_null(num_lists)),
            )
        } else {
            (
                arrow_array::new_null_array(&DataType::Utf8, num_lists * 2),
                None,
            )
        };
        let fsl = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Utf8, true)),
            2,
            items,
            nulls,
        );
        let test_cases = TestCases::default()
            .with_encodings([TestEncoding::StructuralU16, TestEncoding::StructuralU32]);
        check_round_trip_encoding_of_data(vec![Arc::new(fsl)], &test_cases, HashMap::new()).await;
    }

    #[test]
    fn test_filter_nested_fsl_garbage() {
        // Create FSL<List<Int32>> with dimension 2: [[[1], [2]], [[3], [4]], [[5], [6]]]
        let mut list_builder = ListBuilder::new(Int32Builder::new());
        for i in 1..=6 {
            list_builder.values().append_value(i);
            list_builder.append(true);
        }
        let list_arr = list_builder.finish();

        let fsl_field = Arc::new(Field::new(
            "item",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ));
        let fsl = FixedSizeListArray::new(fsl_field, 2, Arc::new(list_arr), None);

        // Mark second FSL row as garbage
        let result = filter_nested_fsl_garbage(&fsl, &[false, true, false], 2);
        let result = result.as_fixed_size_list();

        // Child lists at positions 2,3 (garbage row 1) should be filtered to null
        let child_list = result.values().as_list::<i32>();
        assert_eq!(
            (0..6).map(|i| child_list.is_valid(i)).collect::<Vec<_>>(),
            vec![true, true, false, false, true, true]
        );
    }

    #[test]
    fn test_filter_nested_fsl_no_list_child() {
        // FSL<Int32> - no list child, should return unchanged
        let fsl_field = Arc::new(Field::new("item", DataType::Int32, true));
        let values = arrow_array::Int32Array::from(vec![1, 2, 3, 4, 5, 6]);
        let fsl = FixedSizeListArray::new(fsl_field, 2, Arc::new(values), None);

        let result = filter_nested_fsl_garbage(&fsl, &[false, true, false], 2);
        // Should return the same array unchanged
        assert_eq!(result.len(), 3);
    }

    /// A null-free nested FSL written with a forced full-zip layout goes through the
    /// per-value path that flattens it. Both layers are nullable, as Arrow and pyarrow
    /// build them by default, and the data carries no nulls.
    #[rstest]
    #[case::outer_wider(22, 3)]
    #[case::inner_wider(3, 22)]
    #[tokio::test]
    async fn test_nested_fsl_full_zip_round_trip(#[case] outer_dim: i32, #[case] inner_dim: i32) {
        let num_rows = 3;
        let inner_field = Arc::new(Field::new("item", DataType::Int32, true));
        let leaf = Arc::new(arrow_array::Int32Array::from_iter_values(
            0..num_rows * outer_dim * inner_dim,
        ));
        let inner = FixedSizeListArray::new(inner_field.clone(), inner_dim, leaf, None);
        let outer = FixedSizeListArray::new(
            Arc::new(Field::new(
                "item",
                DataType::FixedSizeList(inner_field, inner_dim),
                true,
            )),
            outer_dim,
            Arc::new(inner),
            None,
        );

        check_round_trip_encoding_of_data(
            vec![Arc::new(outer)],
            &TestCases::default()
                .with_structural_encodings()
                .with_range(0..1)
                .with_range(1..3)
                .with_indices(vec![0, 2]),
            HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_FULLZIP.to_string(),
            )]),
        )
        .await;
    }

    fn boolean_fsl(num_rows: i32, dimension: i32, has_null_items: bool) -> ArrayRef {
        let items = BooleanArray::from_iter(
            (0..num_rows * dimension)
                .map(|i| (!has_null_items || i % 5 != 0).then_some(i % 3 == 0)),
        );
        Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Boolean, true)),
            dimension,
            Arc::new(items),
            Some(NullBuffer::from(
                (0..num_rows).map(|i| i % 7 != 0).collect::<Vec<_>>(),
            )),
        ))
    }

    fn structural_encoding_metadata(structural_encoding: Option<&str>) -> HashMap<String, String> {
        structural_encoding
            .map(|encoding| {
                HashMap::from([(
                    STRUCTURAL_ENCODING_META_KEY.to_string(),
                    encoding.to_string(),
                )])
            })
            .unwrap_or_default()
    }

    /// Fixed-size lists of booleans that keep their items bit-packed, which every
    /// 2.1 and 2.2 reader can read. Lists too wide for mini-block chunks take the
    /// full-zip layout without being asked to.
    #[rstest]
    #[case::mini_block_partial_byte_rows(3, false, None)]
    #[case::mini_block_null_items(3, true, None)]
    #[case::mini_block_whole_byte_rows_null_items(16, true, None)]
    #[case::full_zip_whole_byte_rows(16, false, Some(STRUCTURAL_ENCODING_FULLZIP))]
    #[case::wide_whole_byte_rows(32768, false, None)]
    #[tokio::test]
    async fn test_boolean_fsl_bit_packed_round_trip(
        #[case] dimension: i32,
        #[case] has_null_items: bool,
        #[case] structural_encoding: Option<&str>,
    ) {
        let num_rows = 20;
        check_round_trip_encoding_of_data(
            vec![boolean_fsl(num_rows, dimension, has_null_items)],
            &TestCases::default()
                .with_structural_encodings()
                .with_range(0..num_rows as u64)
                .with_range(10..13)
                .with_indices(vec![0, 9, 19]),
            structural_encoding_metadata(structural_encoding),
        )
        .await;
    }

    /// Full-zip copies whole bytes per row, so a fixed-size list of booleans whose
    /// rows do not fill whole bytes, or whose items can be null, needs one byte per
    /// item there. Released 2.1 and 2.2 readers misread that layout, so only 2.3
    /// writes it and earlier versions return an error.
    #[rstest]
    #[case::full_zip_null_items_one(1, true, Some(STRUCTURAL_ENCODING_FULLZIP))]
    #[case::full_zip_null_items_three(3, true, Some(STRUCTURAL_ENCODING_FULLZIP))]
    #[case::full_zip_null_items_eight(8, true, Some(STRUCTURAL_ENCODING_FULLZIP))]
    #[case::full_zip_null_items_sixteen(16, true, Some(STRUCTURAL_ENCODING_FULLZIP))]
    #[case::full_zip_partial_byte_rows(3, false, Some(STRUCTURAL_ENCODING_FULLZIP))]
    #[case::wide_partial_byte_rows(4095, false, None)]
    #[case::wide_null_items(4095, true, None)]
    #[tokio::test]
    async fn test_boolean_fsl_byte_wide_items(
        #[case] dimension: i32,
        #[case] has_null_items: bool,
        #[case] structural_encoding: Option<&str>,
    ) {
        use crate::encoder::{EncodingOptions, encode_batch};
        use crate::testing::test_encoding_strategy;
        use arrow_array::RecordBatch;

        let num_rows = 20;
        let lists = boolean_fsl(num_rows, dimension, has_null_items);
        let metadata = structural_encoding_metadata(structural_encoding);

        let field =
            Field::new("lists", lists.data_type().clone(), true).with_metadata(metadata.clone());
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![field])),
            vec![lists.clone()],
        )
        .unwrap();
        let schema =
            Arc::new(lance_core::datatypes::Schema::try_from(batch.schema().as_ref()).unwrap());
        for encoding in [TestEncoding::StructuralU16, TestEncoding::StructuralU32] {
            let strategy = test_encoding_strategy(encoding);
            let err = encode_batch(
                &batch,
                schema.clone(),
                strategy.as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap_err();
            assert!(
                err.to_string().contains("write it with file version 2.3"),
                "{encoding}: {err}"
            );
        }

        check_round_trip_encoding_of_data(
            vec![lists],
            &TestCases::default()
                .with_encoding(TestEncoding::StructuralSparse)
                .with_range(0..num_rows as u64)
                .with_range(10..13)
                .with_indices(vec![0, 9, 19]),
            metadata,
        )
        .await;
    }

    #[test]
    fn test_fsl_scheduling_job_preserves_remainder_across_shards() {
        use super::{
            ScheduledScanLine, StructuralFixedSizeListSchedulingJob, StructuralSchedulingJob,
        };
        use crate::decoder::SchedulerContext;
        use std::collections::VecDeque;

        #[derive(Debug)]
        struct MockChildJob {
            batches: VecDeque<Vec<ScheduledScanLine>>,
        }

        impl StructuralSchedulingJob for MockChildJob {
            fn schedule_next(
                &mut self,
                _context: &mut SchedulerContext,
            ) -> lance_core::Result<Vec<ScheduledScanLine>> {
                Ok(self.batches.pop_front().unwrap_or_default())
            }
        }

        let io: Arc<dyn crate::EncodingsIo> =
            Arc::new(crate::BufferScheduler::new(bytes::Bytes::new()));
        let cache = Arc::new(lance_core::cache::LanceCache::no_cache());
        let mut ctx = SchedulerContext::new(io, cache);

        // Case 1: dimension 3, one call emits two child shards [4, 2] -> 2 parent rows [1, 1].
        let mut job = StructuralFixedSizeListSchedulingJob::new(
            Box::new(MockChildJob {
                batches: VecDeque::from([vec![
                    ScheduledScanLine {
                        decoders: Vec::new(),
                        rows_scheduled: 4,
                    },
                    ScheduledScanLine {
                        decoders: Vec::new(),
                        rows_scheduled: 2,
                    },
                ]]),
            }),
            3,
        );
        let lines = job.schedule_next(&mut ctx).unwrap();
        assert_eq!(
            lines.iter().map(|l| l.rows_scheduled).collect::<Vec<_>>(),
            vec![1, 1]
        );
        assert!(job.schedule_next(&mut ctx).unwrap().is_empty());

        // Case 2: dimension 3, separate calls return [1] then [2] child elements.
        // The job must keep pulling until a complete parent row is formed instead
        // of returning empty (which parent RepDefStructSchedulingJob treats as EOF).
        let mut job = StructuralFixedSizeListSchedulingJob::new(
            Box::new(MockChildJob {
                batches: VecDeque::from([
                    vec![ScheduledScanLine {
                        decoders: Vec::new(),
                        rows_scheduled: 1,
                    }],
                    vec![ScheduledScanLine {
                        decoders: Vec::new(),
                        rows_scheduled: 2,
                    }],
                ]),
            }),
            3,
        );
        let lines = job.schedule_next(&mut ctx).unwrap();
        assert_eq!(
            lines.iter().map(|l| l.rows_scheduled).collect::<Vec<_>>(),
            vec![1]
        );
        assert!(job.schedule_next(&mut ctx).unwrap().is_empty());
    }
}
