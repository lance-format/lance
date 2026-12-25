// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::{BinaryHeap, VecDeque},
    ops::Range,
    sync::Arc,
};

use super::{
    fixed_size_list::StructuralFixedSizeListDecoder,
    list::StructuralListDecoder,
    map::StructuralMapDecoder,
    primitive::{StructuralPrimitiveFieldDecoder, StructuralSelection},
};
use crate::{
    decoder::{
        ColumnContext, DecodedArray, DrainLimit, FilterExpression, LoadedPageShard, NextDecodeTask,
        PageEncoding, ScheduledScanLine, SchedulerContext, StructuralDecodeArrayTask,
        StructuralFieldDecoder, StructuralFieldScheduler, StructuralSchedulingJob,
        with_column_context,
    },
    encoder::{EncodeTask, EncodedColumn, EncodedPage, FieldEncoder, OutOfLineBuffers},
    format::pb,
    repdef::{CompositeRepDefUnraveler, RepDefBuilder},
};
use arrow_array::{Array, ArrayRef, StructArray, cast::AsArray};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Fields, SchemaRef};
use futures::{
    FutureExt, StreamExt, TryStreamExt,
    future::BoxFuture,
    stream::{FuturesOrdered, FuturesUnordered},
};
use itertools::Itertools;
use lance_arrow::FieldExt;
use lance_arrow::{deepcopy::deep_copy_nulls, r#struct::StructArrayExt};
use lance_core::{Error, Result, datatypes::validate_fixed_size_list_dimensions};
use log::trace;

#[derive(Debug)]
struct StructuralSchedulingJobWithStatus<'a> {
    col_idx: u32,
    job: Box<dyn StructuralSchedulingJob + 'a>,
    rows_scheduled: u64,
    rows_remaining: u64,
    ready_scan_lines: VecDeque<ScheduledScanLine>,
}

impl PartialEq for StructuralSchedulingJobWithStatus<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.col_idx == other.col_idx
    }
}

impl Eq for StructuralSchedulingJobWithStatus<'_> {}

impl PartialOrd for StructuralSchedulingJobWithStatus<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for StructuralSchedulingJobWithStatus<'_> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Note this is reversed to make it min-heap
        other.rows_scheduled.cmp(&self.rows_scheduled)
    }
}

/// Scheduling job for struct data
///
/// The order in which we schedule the children is important.  We want to schedule the child
/// with the least amount of data first.
///
/// This allows us to decode entire rows as quickly as possible
#[derive(Debug)]
struct RepDefStructSchedulingJob<'a> {
    /// Unscheduled children for the initial linear pass (all start at 0 rows).
    initial_children: Option<Vec<StructuralSchedulingJobWithStatus<'a>>>,
    /// A min-heap whose key is the # of rows currently scheduled (used only
    /// when scheduling spans more than one step).
    children: BinaryHeap<StructuralSchedulingJobWithStatus<'a>>,
    rows_scheduled: u64,
    num_rows: u64,
    is_empty_struct: bool,
}

impl<'a> RepDefStructSchedulingJob<'a> {
    fn new(children: Vec<Box<dyn StructuralSchedulingJob + 'a>>, num_rows: u64) -> Self {
        let is_empty_struct = children.is_empty();
        let initial_children = (!is_empty_struct).then(|| {
            children
                .into_iter()
                .enumerate()
                .map(|(idx, job)| StructuralSchedulingJobWithStatus {
                    col_idx: idx as u32,
                    job,
                    rows_scheduled: 0,
                    rows_remaining: num_rows,
                    ready_scan_lines: VecDeque::new(),
                })
                .collect()
        });
        Self {
            initial_children,
            children: BinaryHeap::new(),
            rows_scheduled: 0,
            num_rows,
            is_empty_struct,
        }
    }
}

impl StructuralSchedulingJob for RepDefStructSchedulingJob<'_> {
    fn schedule_next(&mut self, context: &mut SchedulerContext) -> Result<Vec<ScheduledScanLine>> {
        if self.is_empty_struct {
            // Special path for empty structs
            if self.rows_scheduled == self.num_rows {
                return Ok(Vec::new());
            }
            self.rows_scheduled = self.num_rows;
            return Ok(vec![ScheduledScanLine {
                decoders: Vec::new(),
                rows_scheduled: self.num_rows,
            }]);
        }

        // First step: every child starts at 0 rows scheduled, so every child must
        // be scheduled once. A linear pass avoids O(N log N) heap churn and skips
        // building the BinaryHeap entirely for single-step reads (all takes and
        // single-page scans).
        if let Some(initial) = self.initial_children.take() {
            let num_children = initial.len();
            let mut decoders = Vec::with_capacity(num_children);
            let mut remaining = Vec::with_capacity(num_children);
            let mut min_rows = u64::MAX;

            for mut child in initial {
                context.push_index(child.col_idx);
                let child_scans = child.job.schedule_next(context);
                context.pop_index();
                let child_scans = child_scans?;
                if child_scans.is_empty() {
                    continue;
                }
                let mut scan_iter = child_scans.into_iter();
                let child_scan = scan_iter.next().unwrap();
                trace!(
                    "Scheduled {} rows for child {}",
                    child_scan.rows_scheduled, child.col_idx
                );
                child.rows_scheduled += child_scan.rows_scheduled;
                child.rows_remaining -= child_scan.rows_scheduled;
                decoders.extend(child_scan.decoders);
                if scan_iter.len() > 0 {
                    child.ready_scan_lines.extend(scan_iter);
                }
                min_rows = min_rows.min(child.rows_scheduled);
                remaining.push(child);
            }

            if remaining.is_empty() {
                return Ok(Vec::new());
            }
            self.rows_scheduled = min_rows;
            if self.rows_scheduled < self.num_rows {
                self.children = BinaryHeap::from(remaining);
            }
            return Ok(vec![ScheduledScanLine {
                decoders,
                rows_scheduled: self.rows_scheduled,
            }]);
        }

        let mut decoders = Vec::new();
        let old_rows_scheduled = self.rows_scheduled;
        // Schedule as many children as we need to until we have scheduled at least one
        // complete row
        while old_rows_scheduled == self.rows_scheduled {
            if self.children.is_empty() {
                // Early exit when schedulers are exhausted prematurely (TODO: does this still happen?)
                return Ok(Vec::new());
            }
            let mut next_child = self.children.pop().unwrap();
            if next_child.ready_scan_lines.is_empty() {
                context.push_index(next_child.col_idx);
                let child_scans = next_child.job.schedule_next(context);
                context.pop_index();
                let child_scans = child_scans?;
                if child_scans.is_empty() {
                    // Continue without pushing next_child back onto the heap (it is done)
                    continue;
                }
                next_child.ready_scan_lines.extend(child_scans);
            }
            let child_scan = next_child.ready_scan_lines.pop_front().unwrap();
            trace!(
                "Scheduled {} rows for child {}",
                child_scan.rows_scheduled, next_child.col_idx
            );
            next_child.rows_scheduled += child_scan.rows_scheduled;
            next_child.rows_remaining -= child_scan.rows_scheduled;
            decoders.extend(child_scan.decoders);
            self.children.push(next_child);
            self.rows_scheduled = self.children.peek().unwrap().rows_scheduled;
        }
        let struct_rows_scheduled = self.rows_scheduled - old_rows_scheduled;
        Ok(vec![ScheduledScanLine {
            decoders,
            rows_scheduled: struct_rows_scheduled,
        }])
    }
}

/// A scheduler for structs
///
/// The implementation is actually a bit more tricky than one might initially think.  We can't just
/// go through and schedule each column one after the other.  This would mean our decode can't start
/// until nearly all the data has arrived (since we need data from each column to yield a batch)
///
/// Instead, we schedule in row-major fashion
///
/// Note: this scheduler is the starting point for all decoding.  This is because we treat the top-level
/// record batch as a non-nullable struct.
#[derive(Debug)]
pub struct StructuralStructScheduler {
    children: Vec<Box<dyn StructuralFieldScheduler>>,
    _child_fields: Fields,
}

impl StructuralStructScheduler {
    pub fn new(children: Vec<Box<dyn StructuralFieldScheduler>>, child_fields: Fields) -> Self {
        Self {
            children,
            _child_fields: child_fields,
        }
    }
}

// Both scheduler trees share row coordinates across struct children.
// Build page mappings only during scheduling, after metadata is available.
async fn initialize_children<S: StructuralFieldScheduler + ?Sized>(
    children: &mut [Box<S>],
    ranges: Option<&[Range<u64>]>,
    filter: &FilterExpression,
    context: &SchedulerContext,
) -> Result<()> {
    let selection = ranges.map(StructuralSelection::try_new).transpose()?;
    let mut pending = children
        .iter_mut()
        .map(|child| match &selection {
            Some(selection) => child.initialize_selection(selection, filter, context),
            None => child.initialize(None, filter, context),
        })
        .collect::<FuturesUnordered<_>>();
    while pending.try_next().await?.is_some() {}
    Ok(())
}

fn schedule_children<'a, S: StructuralFieldScheduler + ?Sized>(
    children: &'a [Box<S>],
    ranges: &[Range<u64>],
    filter: &FilterExpression,
) -> Result<Box<dyn StructuralSchedulingJob + 'a>> {
    let mut selection = StructuralSelection::try_new(ranges)?;
    let num_rows = ranges.iter().map(|r| r.end - r.start).sum();
    let jobs = children
        .iter()
        .map(|child| child.schedule_selection(&mut selection, filter))
        .collect::<Result<Vec<_>>>()?;
    Ok(Box::new(RepDefStructSchedulingJob::new(jobs, num_rows)))
}

impl StructuralFieldScheduler for StructuralStructScheduler {
    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
    ) -> Result<Box<dyn StructuralSchedulingJob + 'a>> {
        schedule_children(&self.children, ranges, filter)
    }

    fn initialize<'a>(
        &'a mut self,
        requested_ranges: Option<&'a [Range<u64>]>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        initialize_children(&mut self.children, requested_ranges, filter, context).boxed()
    }
}

#[derive(Debug)]
pub(crate) struct ReusableStructScheduler {
    children: Vec<Box<dyn crate::decoder::ReusableFieldScheduler>>,
    _child_fields: Fields,
}

impl ReusableStructScheduler {
    pub(crate) fn new(
        children: Vec<Box<dyn crate::decoder::ReusableFieldScheduler>>,
        child_fields: Fields,
    ) -> Self {
        Self {
            children,
            _child_fields: child_fields,
        }
    }
}

impl StructuralFieldScheduler for ReusableStructScheduler {
    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
    ) -> Result<Box<dyn StructuralSchedulingJob + 'a>> {
        schedule_children(&self.children, ranges, filter)
    }

    fn initialize<'a>(
        &'a mut self,
        requested_ranges: Option<&'a [Range<u64>]>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        initialize_children(&mut self.children, requested_ranges, filter, context).boxed()
    }
}

impl crate::decoder::ReusableFieldScheduler for ReusableStructScheduler {
    fn try_pin_initialized(
        &self,
        requested_ranges: Option<&[Range<u64>]>,
        pinned: &mut crate::decoder::PinnedPages,
    ) -> bool {
        for child in &self.children {
            if !child.try_pin_initialized(requested_ranges, pinned) {
                return false;
            }
        }
        true
    }

    fn initialize_and_pin<'a>(
        &'a self,
        requested_ranges: Option<&'a [Range<u64>]>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<crate::decoder::PinnedPages>> {
        if let Some(ranges) = requested_ranges
            && let Err(err) = StructuralSelection::validate(ranges)
        {
            return futures::future::ready(Err(err)).boxed();
        }
        let mut pinned = crate::decoder::PinnedPages::new();
        let pending = FuturesUnordered::new();
        for child in &self.children {
            if !child.try_pin_initialized(requested_ranges, &mut pinned) {
                pending.push(child.initialize_and_pin(requested_ranges, filter, context));
            }
        }
        if pending.is_empty() {
            return futures::future::ready(Ok(pinned)).boxed();
        }
        async move {
            let mut stream = pending;
            while let Some(child_pinned) = stream.try_next().await? {
                pinned.extend(child_pinned);
            }
            Ok(pinned)
        }
        .boxed()
    }
}

#[derive(Debug)]
pub struct StructuralStructDecoder {
    children: Vec<Box<dyn StructuralFieldDecoder>>,
    data_type: DataType,
    child_fields: Fields,
    pub(crate) view_schema: Option<SchemaRef>,
    // The root decoder is slightly different because it cannot have nulls
    is_root: bool,
    // Includes inherited Struct nulls, which do not change the child schema.
    nullable: bool,
    // The struct is an item of a fixed-size list that can be null, or sits in a
    // struct inside such an item. A null fixed-size list keeps its items.
    in_nullable_fsl: bool,
    // Column context for top-level fields, if known.
    column_contexts: Option<Arc<[ColumnContext]>>,
}

impl StructuralStructDecoder {
    pub fn new(
        fields: Fields,
        should_validate: bool,
        is_root: bool,
        nullable: bool,
    ) -> Result<Self> {
        Self::new_with_output(fields, None, should_validate, is_root, nullable)
    }

    pub(crate) fn new_with_output(
        fields: Fields,
        view_schema: Option<SchemaRef>,
        should_validate: bool,
        is_root: bool,
        nullable: bool,
    ) -> Result<Self> {
        Self::new_impl(
            fields,
            view_schema,
            should_validate,
            is_root,
            nullable,
            false,
        )
    }

    fn new_impl(
        fields: Fields,
        view_schema: Option<SchemaRef>,
        should_validate: bool,
        is_root: bool,
        nullable: bool,
        in_nullable_fsl: bool,
    ) -> Result<Self> {
        let nullable = !is_root && nullable;
        let output = view_schema
            .as_ref()
            .map_or_else(|| fields.clone(), |schema| schema.fields.clone());
        if fields.len() != output.len() {
            return Err(Error::internal(format!(
                "Expected {} output fields, got {}",
                fields.len(),
                output.len()
            )));
        }
        let children = fields
            .iter()
            .zip(output.iter())
            .map(|(field, projected)| {
                if is_root
                    && matches!(
                        projected.data_type(),
                        DataType::BinaryView | DataType::Utf8View
                    )
                    && field.data_type() != projected.data_type()
                {
                    return Ok(Box::new(
                        StructuralPrimitiveFieldDecoder::new(field, should_validate)
                            .with_byte_views(),
                    ) as Box<dyn StructuralFieldDecoder>);
                }
                Self::field_to_decoder(field, should_validate, nullable, in_nullable_fsl)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            // Width estimates and scheduling use the physical type, while
            // the final StructArray must advertise the projected children.
            data_type: DataType::Struct(fields),
            children,
            child_fields: output,
            view_schema,
            is_root,
            nullable,
            in_nullable_fsl,
            column_contexts: None,
        })
    }

    /// Attach top-level column context so decode errors name the failing column.
    pub(crate) fn with_column_contexts(mut self, contexts: Vec<ColumnContext>) -> Self {
        self.column_contexts = Some(contexts.into());
        self
    }

    /// Attach pre-built shared top-level column context.
    pub(crate) fn with_shared_column_contexts(mut self, contexts: Arc<[ColumnContext]>) -> Self {
        self.column_contexts = Some(contexts);
        self
    }

    fn field_to_decoder(
        field: &Arc<arrow_schema::Field>,
        should_validate: bool,
        parent_nullable: bool,
        in_nullable_fsl: bool,
    ) -> Result<Box<dyn StructuralFieldDecoder>> {
        match field.data_type() {
            DataType::Struct(fields) => {
                if field.is_packed_struct() || field.is_blob() || fields.is_empty() {
                    let decoder = StructuralPrimitiveFieldDecoder::new(field, should_validate)
                        .with_nullable_ancestor(parent_nullable);
                    Ok(Box::new(decoder))
                } else {
                    Ok(Box::new(Self::new_impl(
                        fields.clone(),
                        None,
                        should_validate,
                        false,
                        field.is_nullable() || parent_nullable,
                        in_nullable_fsl,
                    )?))
                }
            }
            DataType::List(child_field) | DataType::LargeList(child_field) => {
                let child_decoder =
                    Self::field_to_decoder(child_field, should_validate, false, false)?;
                Ok(Box::new(StructuralListDecoder::new(
                    child_decoder,
                    field.data_type().clone(),
                )))
            }
            DataType::FixedSizeList(child_field, _)
                if matches!(child_field.data_type(), DataType::Struct(_)) =>
            {
                // The scheduler factories run the same guard, but the decoder tree can be
                // built independently (e.g. `create_decode_stream`) so a zero dimension from
                // a malformed schema must be rejected here as well.  Draining and unraveling
                // validity both scale by the dimension and a zero would make that math
                // degenerate.
                validate_fixed_size_list_dimensions(field.name(), field.data_type())?;
                // FixedSizeList containing Struct needs structural decoding
                // Null FSL rows can mask null Struct/items even if their fields
                // are non-nullable, so their estimates must allow those bitmaps.
                let nullable = field.is_nullable() || parent_nullable;
                let child_decoder =
                    Self::field_to_decoder(child_field, should_validate, nullable, nullable)?;
                Ok(Box::new(
                    StructuralFixedSizeListDecoder::new(child_decoder, field.data_type().clone())
                        .with_in_nullable_fsl(in_nullable_fsl),
                ))
            }
            DataType::Map(entries_field, keys_sorted) => {
                if *keys_sorted {
                    return Err(Error::not_supported_source(
                        "Map data type with keys_sorted=true is not supported yet"
                            .to_string()
                            .into(),
                    ));
                }
                let child_decoder =
                    Self::field_to_decoder(entries_field, should_validate, false, false)?;
                Ok(Box::new(StructuralMapDecoder::new(
                    child_decoder,
                    field.data_type().clone(),
                )))
            }
            DataType::RunEndEncoded(_, _) => todo!(),
            DataType::ListView(_) | DataType::LargeListView(_) => todo!(),
            DataType::Union(_, _) => todo!(),
            _ => Ok(Box::new(
                StructuralPrimitiveFieldDecoder::new(field, should_validate)
                    .with_nullable_ancestor(parent_nullable),
            )),
        }
    }

    pub fn drain_batch_task(&mut self, num_rows: u64) -> Result<NextDecodeTask> {
        let array_drain = self.drain(num_rows)?;
        Ok(NextDecodeTask {
            num_rows,
            task: Box::new(array_drain),
        })
    }
}

impl StructuralFieldDecoder for StructuralStructDecoder {
    fn max_rows_to_drain(&self, num_rows: u64, byte_budget: u64) -> Result<DrainLimit> {
        self.children.iter().try_fold(
            DrainLimit {
                rows: num_rows,
                bytes: 0,
                dictionary_rows: None,
            },
            |limit, child| {
                child
                    .max_rows_to_drain(num_rows, byte_budget)
                    .map(|child_limit| DrainLimit {
                        rows: limit.rows.min(child_limit.rows),
                        bytes: limit.bytes.max(child_limit.bytes),
                        dictionary_rows: match (limit.dictionary_rows, child_limit.dictionary_rows)
                        {
                            (Some(current), Some(child)) => Some(current.min(child)),
                            (Some(current), None) => Some(current),
                            (None, Some(child)) => Some(child),
                            (None, None) => None,
                        },
                    })
            },
        )
    }

    fn accept_page(&mut self, mut child: LoadedPageShard) -> Result<()> {
        // children with empty path should not be delivered to this method
        let child_idx = child.path.pop_front().unwrap();
        // This decoder is intended for one of our children
        self.children[child_idx as usize].accept_page(child)?;
        Ok(())
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn StructuralDecodeArrayTask>> {
        let child_tasks = self
            .children
            .iter_mut()
            .map(|child| child.drain(num_rows))
            .collect::<Result<Vec<_>>>()?;
        Ok(Box::new(RepDefStructDecodeTask {
            children: child_tasks,
            child_fields: self.child_fields.clone(),
            column_contexts: self.column_contexts.clone(),
            is_root: self.is_root,
            in_nullable_fsl: self.in_nullable_fsl,
            num_rows,
        }))
    }

    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn decoded_repeated_bytes(
        &self,
        num_rows: u64,
    ) -> Result<crate::decoder::RepeatedSizeEstimate> {
        let mut estimate = crate::decoder::RepeatedSizeEstimate::default();
        if self.children.is_empty() && num_rows > 0 {
            return Err(Error::not_supported(
                "Repeated Struct planning requires a child",
            ));
        }
        for child in &self.children {
            let child = child.decoded_repeated_bytes(num_rows)?;
            estimate.bytes = estimate.bytes.checked_add(child.bytes).ok_or_else(|| {
                Error::not_supported("Repeated Struct child bytes overflowed u64")
            })?;
            // Children can use different chunk boundaries. Every child's count
            // bounds this Struct's length; retain a bound for all enclosing layers.
            estimate.max_items = estimate.max_items.max(child.max_items);
        }
        if self.nullable {
            estimate.bytes = estimate
                .bytes
                .checked_add(estimate.max_items.div_ceil(8))
                .ok_or_else(|| Error::not_supported("Repeated Struct validity overflowed u64"))?;
        }
        Ok(estimate)
    }

    fn decoded_bytes(&self, num_rows: u64) -> Result<u64> {
        let mut bytes = 0u64;
        for child in &self.children {
            let child_bytes = child.decoded_bytes(num_rows)?;
            bytes = bytes.checked_add(child_bytes).ok_or_else(|| {
                Error::not_supported(format!(
                    "plan_decoded_bytes: {bytes} struct bytes plus {child_bytes} child bytes overflowed u64"
                ))
            })?;
        }
        if self.nullable {
            let validity_bytes = num_rows.div_ceil(8);
            bytes = bytes.checked_add(validity_bytes).ok_or_else(|| {
                Error::not_supported(format!(
                    "plan_decoded_bytes: {bytes} struct bytes plus {validity_bytes} validity bytes overflowed u64"
                ))
            })?;
        }
        Ok(bytes)
    }
}

#[derive(Debug)]
struct RepDefStructDecodeTask {
    children: Vec<Box<dyn StructuralDecodeArrayTask>>,
    child_fields: Fields,
    column_contexts: Option<Arc<[ColumnContext]>>,
    is_root: bool,
    in_nullable_fsl: bool,
    num_rows: u64,
}

impl StructuralDecodeArrayTask for RepDefStructDecodeTask {
    fn decode(self: Box<Self>) -> Result<DecodedArray> {
        if self.children.is_empty() {
            return Ok(DecodedArray {
                array: Arc::new(StructArray::new_empty_fields(self.num_rows as usize, None)),
                repdef: CompositeRepDefUnraveler::new(vec![]),
                data_size: 0,
            });
        }

        let contexts = self.column_contexts;
        let arrays = self
            .children
            .into_iter()
            .enumerate()
            .map(|(index, task)| {
                task.decode().map_err(|source| {
                    match contexts.as_ref().and_then(|contexts| contexts.get(index)) {
                        Some(context) => with_column_context(&context.name, context.id, source),
                        None => source,
                    }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut children = Vec::with_capacity(arrays.len());
        let mut repdefs = Vec::with_capacity(arrays.len());
        let mut data_size = 0u64;
        let mut arrays_iter = arrays.into_iter();
        let first_array = arrays_iter.next().ok_or_else(|| {
            Error::internal("Struct decoder unexpectedly has no child arrays".to_string())
        })?;
        let length = first_array.array.len();

        // The repdef should be identical across all children at this point
        repdefs.push(first_array.repdef);
        data_size += first_array.data_size;
        children.push(first_array.array);

        for array in arrays_iter {
            if length != array.array.len() {
                return Err(Error::invalid_input_source(
                    format!(
                        "Struct child array length {} does not match sibling length {}",
                        array.array.len(),
                        length
                    )
                    .into(),
                ));
            }
            data_size += array.data_size;
            children.push(array.array);
            repdefs.push(array.repdef);
        }

        // Dense rep/def state can retain child-specific repetition information after a child
        // decoder finishes, so comparing dense siblings is not meaningful. If any child carries
        // sparse state, keep a sparse child as the canonical structural plan and compare it with
        // every other sparse sibling so sparse metadata is never silently discarded.
        let primary_repdef = repdefs
            .iter()
            .position(CompositeRepDefUnraveler::has_sparse)
            .unwrap_or(0);
        let mut repdef = repdefs.swap_remove(primary_repdef);
        if repdef.has_sparse() {
            for sibling in repdefs {
                if sibling.has_sparse() {
                    repdef.add_compatibility_check(sibling);
                }
            }
        }

        let validity = if self.is_root {
            repdef.ensure_exhausted()?;
            None
        } else {
            let validity = repdef.unravel_validity_in_fsl(length, self.in_nullable_fsl)?;
            // A null fixed-size list keeps its items, and a required child can be null
            // in those hidden slots: its dense page marks them null once the page holds
            // a null struct. The struct validity comes from the pages of one child,
            // which may keep the same slots valid. A sparse page always does, and so
            // does a dense page without a null struct. Arrow rejects a null in a
            // required child unless the struct is null there too, so make the struct
            // null wherever a required child is. Only a struct inside such a list has
            // hidden slots, so every other struct keeps Arrow's check. A validity of
            // the wrong length is left for `StructArray::try_new` to report.
            if self.in_nullable_fsl
                && validity
                    .as_ref()
                    .is_none_or(|validity| validity.len() == length)
            {
                self.child_fields
                    .iter()
                    .zip(&children)
                    .filter(|(field, _)| !field.is_nullable())
                    .filter_map(|(_, child)| child.nulls().filter(|nulls| nulls.null_count() > 0))
                    .fold(validity, |validity, nulls| {
                        NullBuffer::union(validity.as_ref(), Some(nulls))
                    })
            } else {
                validity
            }
        };

        let array = StructArray::try_new(self.child_fields, children, validity)
            .map_err(|e| Error::invalid_input_source(e.to_string().into()))?;
        Ok(DecodedArray {
            array: Arc::new(array),
            repdef,
            data_size,
        })
    }
}

/// A structural encoder for struct fields
///
/// The struct's validity is added to the rep/def builder
/// and the builder is cloned to all children.
pub struct StructStructuralEncoder {
    keep_original_array: bool,
    children: Vec<Box<dyn FieldEncoder>>,
}

impl StructStructuralEncoder {
    pub fn new(keep_original_array: bool, children: Vec<Box<dyn FieldEncoder>>) -> Self {
        Self {
            keep_original_array,
            children,
        }
    }
}

impl FieldEncoder for StructStructuralEncoder {
    fn maybe_encode(
        &mut self,
        array: ArrayRef,
        external_buffers: &mut OutOfLineBuffers,
        mut repdef: RepDefBuilder,
        row_number: u64,
        num_rows: u64,
    ) -> Result<Vec<EncodeTask>> {
        let struct_array = array.as_struct();
        let mut struct_array = struct_array.normalize_slicing()?;
        if let Some(validity) = struct_array.nulls() {
            if self.keep_original_array {
                repdef.add_validity_bitmap(validity.clone())
            } else {
                repdef.add_validity_bitmap(deep_copy_nulls(Some(validity)).unwrap())
            }
            struct_array = struct_array.pushdown_nulls()?;
        } else {
            repdef.add_no_null(struct_array.len());
        }
        let child_tasks = self
            .children
            .iter_mut()
            .zip(struct_array.columns().iter())
            .map(|(encoder, arr)| {
                encoder.maybe_encode(
                    arr.clone(),
                    external_buffers,
                    repdef.clone(),
                    row_number,
                    num_rows,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(child_tasks.into_iter().flatten().collect::<Vec<_>>())
    }

    fn prepare_for_flush(&mut self) {
        for encoder in &mut self.children {
            encoder.prepare_for_flush();
        }
    }

    fn flush(&mut self, external_buffers: &mut OutOfLineBuffers) -> Result<Vec<EncodeTask>> {
        self.children
            .iter_mut()
            .map(|encoder| encoder.flush(external_buffers))
            .flatten_ok()
            .collect::<Result<Vec<_>>>()
    }

    fn num_columns(&self) -> u32 {
        self.children
            .iter()
            .map(|child| child.num_columns())
            .sum::<u32>()
    }

    fn finish(
        &mut self,
        external_buffers: &mut OutOfLineBuffers,
    ) -> BoxFuture<'_, Result<Vec<crate::encoder::EncodedColumn>>> {
        let mut child_columns = self
            .children
            .iter_mut()
            .map(|child| child.finish(external_buffers))
            .collect::<FuturesOrdered<_>>();
        async move {
            let mut encoded_columns = Vec::with_capacity(child_columns.len());
            while let Some(child_cols) = child_columns.next().await {
                encoded_columns.extend(child_cols?);
            }
            Ok(encoded_columns)
        }
        .boxed()
    }
}

pub struct StructFieldEncoder {
    children: Vec<Box<dyn FieldEncoder>>,
    column_index: u32,
    num_rows_seen: u64,
}

impl StructFieldEncoder {
    pub fn new(children: Vec<Box<dyn FieldEncoder>>, column_index: u32) -> Self {
        Self {
            children,
            column_index,
            num_rows_seen: 0,
        }
    }
}

impl FieldEncoder for StructFieldEncoder {
    fn maybe_encode(
        &mut self,
        array: ArrayRef,
        external_buffers: &mut OutOfLineBuffers,
        repdef: RepDefBuilder,
        row_number: u64,
        num_rows: u64,
    ) -> Result<Vec<EncodeTask>> {
        let struct_array = array.as_struct();
        self.num_rows_seen += array.len() as u64;
        let child_tasks = self
            .children
            .iter_mut()
            .zip(struct_array.columns().iter())
            .map(|(encoder, arr)| {
                encoder.maybe_encode(
                    arr.clone(),
                    external_buffers,
                    repdef.clone(),
                    row_number,
                    num_rows,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(child_tasks.into_iter().flatten().collect::<Vec<_>>())
    }

    fn flush(&mut self, external_buffers: &mut OutOfLineBuffers) -> Result<Vec<EncodeTask>> {
        let child_tasks = self
            .children
            .iter_mut()
            .map(|encoder| encoder.flush(external_buffers))
            .collect::<Result<Vec<_>>>()?;
        Ok(child_tasks.into_iter().flatten().collect::<Vec<_>>())
    }

    fn num_columns(&self) -> u32 {
        self.children
            .iter()
            .map(|child| child.num_columns())
            .sum::<u32>()
            + 1
    }

    fn finish(
        &mut self,
        external_buffers: &mut OutOfLineBuffers,
    ) -> BoxFuture<'_, Result<Vec<crate::encoder::EncodedColumn>>> {
        let mut child_columns = self
            .children
            .iter_mut()
            .map(|child| child.finish(external_buffers))
            .collect::<FuturesOrdered<_>>();
        let num_rows_seen = self.num_rows_seen;
        let column_index = self.column_index;
        async move {
            let mut columns = Vec::new();
            // Add a column for the struct header
            let mut header = EncodedColumn::default();
            header.final_pages.push(EncodedPage {
                data: Vec::new(),
                description: PageEncoding::Legacy(pb::ArrayEncoding {
                    array_encoding: Some(pb::array_encoding::ArrayEncoding::Struct(
                        pb::SimpleStruct {},
                    )),
                }),
                num_rows: num_rows_seen,
                column_idx: column_index,
                row_number: 0, // Not used by legacy encoding
            });
            columns.push(header);
            // Now run finish on the children
            while let Some(child_cols) = child_columns.next().await {
                columns.extend(child_cols?);
            }
            Ok(columns)
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use lance_core::datatypes::{BLOB_V2_DESC_FIELDS, BLOB_V2_PREPARED_FIELDS, BlobKind, FieldId};

    use std::{collections::HashMap, ops::Range, sync::Arc};

    use arrow_array::{
        Array, ArrayRef, BinaryArray, BooleanArray, DictionaryArray, FixedSizeBinaryArray,
        FixedSizeListArray, Float64Array, Int8Array, Int32Array, Int64Array, LargeBinaryArray,
        LargeListArray, ListArray, NullArray, RecordBatch, StringArray, StructArray,
        builder::{Int32Builder, ListBuilder},
        cast::AsArray,
        make_array,
    };
    use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
    use arrow_data::ArrayData;
    use arrow_ord::ord::make_comparator;
    use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema, SortOptions};
    use lance_arrow::FieldExt;
    use lance_core::{cache::LanceCache, datatypes::Schema};

    use super::StructuralStructDecoder;
    use crate::constants::{
        COMPRESSION_META_KEY, DICT_DIVISOR_META_KEY, PACKED_STRUCT_META_KEY,
        STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK,
        STRUCTURAL_ENCODING_SPARSE,
    };
    use crate::decoder::{
        CANDIDATE_BATCH_SIZES, DecodeBatchScheduler, DecoderConfig, DecoderPlugins,
        FilterExpression, PageEncoding, StructuralFieldDecoder,
    };
    use crate::encoder::{EncodedBatch, EncodingOptions, encode_batch};
    use crate::format::{metadata, pb23};
    use crate::testing::{
        TestCases, TestEncoding, check_basic_random_case, check_round_trip_encoding_of_data,
        test_encoding_strategy,
    };
    use crate::{BufferScheduler, EncodingsIo};

    #[test]
    fn test_zero_dimension_fsl_decoder_errors() {
        // Simulates a stored schema declaring a zero-dimension FixedSizeList (writers reject
        // it but old files may contain one).  Building the decoder must fail cleanly instead
        // of letting the zero dimension reach the rep/def decimation.
        let item_fields = Fields::from(vec![Field::new("x", DataType::Int32, true)]);
        let fields = Fields::from(vec![Field::new(
            "vecs",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Struct(item_fields), true)),
                0,
            ),
            true,
        )]);

        let err = StructuralStructDecoder::new(
            fields, false, /*is_root=*/ true, /*nullable=*/ false,
        )
        .unwrap_err();
        assert!(matches!(err, lance_core::Error::Schema { .. }));
        assert!(
            err.to_string()
                .contains("dimension must be a positive integer"),
            "unexpected error: {}",
            err
        );
    }

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_simple_struct(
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
        let data_type = DataType::Struct(Fields::from(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let field = Field::new("", data_type, false);
        check_basic_random_case(field, encoding, page_size, use_slicing).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_nullable_struct() {
        // Test data struct<score: int32, location: struct<x: int32, y: int32>>
        // - score: null
        //   location:
        //     x: 1
        //     y: 6
        // - score: 12
        //   location:
        //     x: 2
        //     y: null
        // - score: 13
        //   location:
        //     x: 3
        //     y: 8
        // - score: 14
        //   location: null
        // - null
        //
        let inner_fields = Fields::from(vec![
            Field::new("x", DataType::Int32, false),
            Field::new("y", DataType::Int32, true),
        ]);
        let inner_struct = DataType::Struct(inner_fields.clone());
        let outer_fields = Fields::from(vec![
            Field::new("score", DataType::Int32, true),
            Field::new("location", inner_struct, true),
        ]);

        let x_vals = Int32Array::from(vec![Some(1), Some(2), Some(3), Some(4), Some(5)]);
        let y_vals = Int32Array::from(vec![Some(6), None, Some(8), Some(9), Some(10)]);
        let scores = Int32Array::from(vec![None, Some(12), Some(13), Some(14), Some(15)]);

        let location_validity = NullBuffer::from(vec![true, true, true, false, true]);
        let locations = StructArray::new(
            inner_fields,
            vec![Arc::new(x_vals), Arc::new(y_vals)],
            Some(location_validity),
        );

        let rows_validity = NullBuffer::from(vec![true, true, true, true, false]);
        let rows = StructArray::new(
            outer_fields,
            vec![Arc::new(scores), Arc::new(locations)],
            Some(rows_validity),
        );

        let test_cases = TestCases::default().with_structural_encodings();

        check_round_trip_encoding_of_data(vec![Arc::new(rows)], &test_cases, HashMap::new()).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_nullable_struct_with_null_typed_child() {
        // A field that is null in every input row is inferred as the Null type, e.g.
        // `pa.Table.from_pylist([{"s": {"a": 1, "b": None}}, {"s": None}])`.
        let fields = Fields::from(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Null, true),
        ]);
        let rows = StructArray::new(
            fields,
            vec![
                Arc::new(Int32Array::from(vec![Some(1), None, Some(3), Some(4)])),
                Arc::new(NullArray::new(4)),
            ],
            Some(NullBuffer::from(vec![true, false, true, true])),
        );

        let test_cases = TestCases::default().with_structural_encodings();

        check_round_trip_encoding_of_data(vec![Arc::new(rows)], &test_cases, HashMap::new()).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_simple_masked_nonempty_list() {
        // [[1, 2], [NULL], [4], [], NULL, NULL-STRUCT]
        //
        let items = Int32Array::from(vec![Some(1), Some(2), None, Some(4), Some(5), Some(6)]);
        let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 2, 3, 4, 4, 4, 5]));
        let list_validity = BooleanBuffer::from(vec![true, true, true, true, false, true]);
        let list_array = ListArray::new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            offsets,
            Arc::new(items),
            Some(NullBuffer::new(list_validity)),
        );
        let struct_validity = BooleanBuffer::from(vec![true, true, true, true, true, false]);
        let struct_array = StructArray::new(
            Fields::from(vec![Field::new(
                "inner_list",
                list_array.data_type().clone(),
                true,
            )]),
            vec![Arc::new(list_array)],
            Some(NullBuffer::new(struct_validity)),
        );
        check_round_trip_encoding_of_data(
            vec![Arc::new(struct_array)],
            &TestCases::default().with_structural_encodings(),
            HashMap::new(),
        )
        .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_simple_struct_list() {
        // [[1, 2], [NULL], [4], [], NULL, NULL-STRUCT]
        //
        let items = Int32Array::from(vec![Some(1), Some(2), None, Some(4)]);
        let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 2, 3, 4, 4, 4, 4]));
        let list_validity = BooleanBuffer::from(vec![true, true, true, true, false, true]);
        let list_array = ListArray::new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            offsets,
            Arc::new(items),
            Some(NullBuffer::new(list_validity)),
        );
        let struct_validity = BooleanBuffer::from(vec![true, true, true, true, true, false]);
        let struct_array = StructArray::new(
            Fields::from(vec![Field::new(
                "inner_list",
                list_array.data_type().clone(),
                true,
            )]),
            vec![Arc::new(list_array)],
            Some(NullBuffer::new(struct_validity)),
        );
        check_round_trip_encoding_of_data(
            vec![Arc::new(struct_array)],
            &TestCases::default().with_structural_encodings(),
            HashMap::new(),
        )
        .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_struct_list_nulls_in_only_some_pages() {
        // Two pages of STRUCT<LIST<INT32>>, only the second has null structs.  A batch that
        // spans both must count the first page's struct validity per list, not per item.
        let make_page = |nulls: Option<NullBuffer>| -> ArrayRef {
            let list = ListArray::new(
                Arc::new(Field::new("item", DataType::Int32, true)),
                OffsetBuffer::from_lengths(std::iter::repeat_n(3, 1050)),
                Arc::new(Int32Array::from_iter_values(0..3150)),
                None,
            );
            let fields = Fields::from(vec![Field::new("l", list.data_type().clone(), true)]);
            Arc::new(StructArray::new(fields, vec![Arc::new(list)], nulls))
        };
        let nulls = NullBuffer::from_iter((0..1050).map(|i| i % 7 != 0));
        check_round_trip_encoding_of_data(
            vec![make_page(None), make_page(Some(nulls))],
            &TestCases::default().with_structural_encodings(),
            HashMap::new(),
        )
        .await;
    }

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_struct_list(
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
        let data_type = DataType::Struct(Fields::from(vec![
            Field::new(
                "inner_list",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            ),
            Field::new("outer_int", DataType::Int32, true),
        ]));
        let field = Field::new("row", data_type, false);
        check_basic_random_case(field, encoding, page_size, use_slicing).await;
    }

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_empty_struct(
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
        // It's technically legal for a struct to have 0 children, need to
        // make sure we support that
        let data_type = DataType::Struct(Fields::from(Vec::<Field>::default()));
        let field = Field::new("row", data_type, false);
        check_basic_random_case(field, encoding, page_size, use_slicing).await;
    }

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_complicated_struct(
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
        let data_type = DataType::Struct(Fields::from(vec![
            Field::new("int", DataType::Int32, true),
            Field::new(
                "inner",
                DataType::Struct(Fields::from(vec![
                    Field::new("inner_int", DataType::Int32, true),
                    Field::new(
                        "inner_list",
                        DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                        true,
                    ),
                ])),
                true,
            ),
            Field::new("outer_binary", DataType::Binary, true),
        ]));
        let field = Field::new("row", data_type, false);
        check_basic_random_case(field, encoding, page_size, use_slicing).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_list_of_struct_with_null_struct_element() {
        // Regression: a list containing structs where most struct elements are null
        // causes a length mismatch during decoding with V2_2 encoding.
        use arrow_array::StringArray;

        let tag_array = StringArray::from(vec![
            Some("valid"),
            Some("null_struct"),
            Some("valid"),
            Some("valid"),
        ]);
        let struct_fields = Fields::from(vec![Field::new("tag", DataType::Utf8, true)]);
        // 3 out of 4 struct elements are null
        let struct_validity = NullBuffer::from(vec![false, true, false, false]);
        let struct_array = StructArray::new(
            struct_fields.clone(),
            vec![Arc::new(tag_array)],
            Some(struct_validity),
        );

        let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 4]));
        let list_field = Field::new("item", DataType::Struct(struct_fields), true);
        let list_array =
            ListArray::new(Arc::new(list_field), offsets, Arc::new(struct_array), None);

        check_round_trip_encoding_of_data(
            vec![Arc::new(list_array)],
            &TestCases::default().with_u32_structural_encodings(),
            HashMap::new(),
        )
        .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_list_of_struct_with_nested_list_beside_null_list() {
        // [{[[10, 11]]}], NULL, [NULL-STRUCT]
        //
        // Regression: the inner list has no nulls, so its layer has no level, and the null
        // outer list was counted as a struct.  The read failed on the struct length.
        let items = Int32Array::from(vec![10, 11]);
        let inner_lists = ListArray::new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 2])),
            Arc::new(items),
            None,
        );
        let nested_lists = ListArray::new(
            Arc::new(Field::new("item", inner_lists.data_type().clone(), true)),
            OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 1, 1])),
            Arc::new(inner_lists),
            Some(NullBuffer::from(vec![true, false])),
        );
        let struct_fields = Fields::from(vec![Field::new(
            "nested",
            nested_lists.data_type().clone(),
            true,
        )]);
        let struct_array = StructArray::new(
            struct_fields.clone(),
            vec![Arc::new(nested_lists)],
            Some(NullBuffer::from(vec![true, false])),
        );
        let list_array = ListArray::new(
            Arc::new(Field::new("item", DataType::Struct(struct_fields), true)),
            OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 1, 1, 2])),
            Arc::new(struct_array),
            Some(NullBuffer::from(vec![true, false, true])),
        );

        check_round_trip_encoding_of_data(
            vec![Arc::new(list_array)],
            &TestCases::default().with_structural_encodings(),
            HashMap::new(),
        )
        .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_list_of_struct_with_all_null_child() {
        use arrow_array::StringArray;

        let a_array = StringArray::from(vec![Some("w"), Some("x"), Some("y"), Some("z")]);
        let b_array = StringArray::from(vec![None::<&str>, None, None, None]);
        let struct_fields = Fields::from(vec![
            Field::new("a", DataType::Utf8, true),
            Field::new("b", DataType::Utf8, true),
        ]);
        let struct_array = StructArray::new(
            struct_fields.clone(),
            vec![Arc::new(a_array), Arc::new(b_array)],
            None,
        );

        let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 2, 4]));
        let list_field = Field::new("item", DataType::Struct(struct_fields), true);
        let list_array =
            ListArray::new(Arc::new(list_field), offsets, Arc::new(struct_array), None);

        check_round_trip_encoding_of_data(
            vec![Arc::new(list_array)],
            &TestCases::default()
                .with_range(0..1)
                .with_range(1..2)
                .with_indices(vec![0])
                .with_indices(vec![1])
                .with_structural_encodings(),
            HashMap::new(),
        )
        .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_list_of_struct_with_constant_child_and_empty_lists() {
        let item_fields = Fields::from(vec![
            Field::new("maneuver", DataType::Int64, true),
            Field::new("remaining_dist", DataType::Float64, true),
        ]);
        let item_array = StructArray::new(
            item_fields.clone(),
            vec![
                Arc::new(Int64Array::from(vec![Some(3), Some(3), Some(3)])),
                Arc::new(Float64Array::from(vec![Some(1.0), Some(2.0), Some(3.0)])),
            ],
            None,
        );

        let list_field = Field::new("item", DataType::Struct(item_fields), true);
        let list_array = ListArray::new(
            Arc::new(list_field),
            OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 1, 2, 3, 3, 3, 3])),
            Arc::new(item_array),
            None,
        );

        let data_fields = Fields::from(vec![Field::new(
            "maneuvers",
            list_array.data_type().clone(),
            true,
        )]);
        let data_array = StructArray::new(data_fields.clone(), vec![Arc::new(list_array)], None);
        let row_validity = NullBuffer::from(vec![true, true, true, true, true, false]);
        let row_array = StructArray::new(
            Fields::from(vec![Field::new(
                "data",
                DataType::Struct(data_fields),
                true,
            )]),
            vec![Arc::new(data_array)],
            Some(row_validity),
        );

        check_round_trip_encoding_of_data(
            vec![Arc::new(row_array)],
            &TestCases::default().with_structural_encodings(),
            HashMap::new(),
        )
        .await;
    }

    async fn load_struct_pages(
        decoder: &mut StructuralStructDecoder,
        encoded: &EncodedBatch,
        ranges: &[Range<u64>],
    ) {
        let io: Arc<dyn EncodingsIo> = Arc::new(BufferScheduler::new(encoded.data.clone()));
        let filter = FilterExpression::no_filter();
        let mut scheduler = DecodeBatchScheduler::try_new(
            &encoded.schema,
            &encoded.top_level_columns,
            &encoded.page_table,
            &Vec::new(),
            encoded.num_rows,
            Arc::new(DecoderPlugins::default()),
            io.clone(),
            Arc::new(LanceCache::with_capacity(1 << 20)),
            &filter,
            &DecoderConfig::default(),
        )
        .await
        .unwrap();
        for message in scheduler
            .schedule_ranges_to_vec(ranges, &filter, io, None)
            .unwrap()
        {
            for page in message.decoders {
                decoder
                    .accept_page(page.into_structural().0.await.unwrap())
                    .unwrap();
            }
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_struct_primitive(
        #[values(TestEncoding::StructuralU16, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
        #[values(false, true)] child_nullable: bool,
        #[values(false, true)] intermediate: bool,
    ) {
        // Align the buffers so retained capacity also exposes missing bitmaps.
        const N: usize = 1024;
        let values = Int32Array::from_iter(
            (0..N as i32).map(|i| (!child_nullable || i % 5 != 0).then_some(i)),
        );
        let fields = Fields::from(vec![
            Field::new("number", DataType::Int32, child_nullable),
            Field::new("flag", DataType::Boolean, false),
            Field::new("nothing", DataType::Null, true),
        ]);
        let children: Vec<ArrayRef> = vec![
            Arc::new(values),
            Arc::new(BooleanArray::from(
                (0..N).map(|i| i % 3 == 0).collect::<Vec<_>>(),
            )),
            Arc::new(NullArray::new(N)),
        ];
        let (fields, children) = if intermediate {
            let inner = Arc::new(StructArray::new(fields, children, None));
            (
                Fields::from(vec![Field::new("inner", inner.data_type().clone(), false)]),
                vec![inner as ArrayRef],
            )
        } else {
            (fields, children)
        };
        let parent = Arc::new(StructArray::new(
            fields,
            children,
            Some(NullBuffer::from_iter((0..N).map(|i| i % 2 == 0))),
        ));
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "parent",
                parent.data_type().clone(),
                true,
            )])),
            vec![parent],
        )
        .unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(encoding).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..N as u64]).await;
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
        let planned = decoder.plan_decoded_bytes(N as u64).unwrap();
        assert_eq!(decoder.plan_decoded_bytes(N as u64).unwrap(), planned);
        let decoded = decoder.drain(N as u64).unwrap().decode().unwrap();
        let output = RecordBatch::from(decoded.array.as_struct());
        assert_eq!(output, batch);
        assert_eq!(planned[5], decoded.array.get_buffer_memory_size() as u64);
        let parent = output["parent"].as_struct();
        let leaf_parent = if intermediate {
            let inner = parent.column(0).as_struct();
            assert_eq!(inner.nulls(), parent.nulls());
            inner
        } else {
            parent
        };
        assert!(leaf_parent.column(0).null_count() >= N / 2);
        assert_eq!(leaf_parent.column(1).null_count(), N / 2);
        assert!(leaf_parent.column(2).nulls().is_none());
    }

    fn logical_buffer_bytes(data: &arrow_data::ArrayData) -> u64 {
        data.buffers()
            .iter()
            .map(|buffer| buffer.len() as u64)
            .sum::<u64>()
            + data
                .nulls()
                .map_or(0, |nulls| nulls.len().div_ceil(8) as u64)
            + data
                .child_data()
                .iter()
                .map(logical_buffer_bytes)
                .sum::<u64>()
    }

    #[rstest::rstest]
    #[case::flat(0, true)]
    #[case::struct_non_nullable_child(1, false)]
    #[case::struct_nullable_child(1, true)]
    #[case::nested_non_nullable_child(4, false)]
    #[case::nested_nullable_child(4, true)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_retained_dictionary(
        #[values(DataType::Int32, DataType::Boolean, DataType::Utf8)] value_type: DataType,
        #[case] depth: usize,
        #[case] nullable_dictionary: bool,
    ) {
        let values: ArrayRef = match value_type {
            DataType::Int32 => Arc::new(Int32Array::from(vec![
                Some(10),
                (!nullable_dictionary).then_some(20),
                Some(30),
                Some(40),
            ])),
            DataType::Boolean => Arc::new(BooleanArray::from(vec![
                Some(true),
                (!nullable_dictionary).then_some(false),
                Some(false),
                Some(true),
            ])),
            _ => Arc::new(StringArray::from(vec![
                Some(""),
                (!nullable_dictionary).then_some("a"),
                Some("longer value"),
                Some("unused value"),
            ])),
        };
        // A null key may contain an invalid physical payload. The full writer
        // normalizes both this payload and keys pointing at null values.
        let keys = Int8Array::new(
            vec![
                0,
                1,
                2,
                0,
                if nullable_dictionary { -1 } else { 0 },
                1,
                2,
                0,
                2,
            ]
            .into(),
            nullable_dictionary.then(|| {
                NullBuffer::from(vec![true, true, true, true, false, true, true, true, true])
            }),
        );
        let mut array: ArrayRef = Arc::new(
            DictionaryArray::<arrow_array::types::Int8Type>::try_new(keys, values).unwrap(),
        );
        let mut field = Field::new("dictionary", array.data_type().clone(), nullable_dictionary);
        for level in 0..depth {
            let nullable = level + 1 == depth;
            array = Arc::new(StructArray::new(
                vec![field].into(),
                vec![array],
                nullable.then(|| {
                    NullBuffer::from(vec![true, true, false, true, true, true, false, true, true])
                }),
            ));
            field = Field::new("parent", array.data_type().clone(), nullable);
        }
        field.metadata_mut().insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_SPARSE.to_string(),
        );
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let pages = encoded
            .page_table
            .iter()
            .flat_map(|column| column.page_infos.iter())
            .collect::<Vec<_>>();
        assert_eq!(pages.len(), 1);
        let PageEncoding::Planar(layout) = &pages[0].encoding else {
            panic!("expected Planar page");
        };
        assert!(matches!(
            layout.structure.as_ref().unwrap().codec,
            Some(pb23::structural_plane::Codec::Sparse(_))
        ));
        assert!(
            matches!(layout.values.as_ref().unwrap().codec.as_ref(), Some(pb23::value_plane::Codec::Chunked(values)) if values.dictionary.is_some())
        );
        let stored_schema = ArrowSchema::from(encoded.schema.as_ref());
        assert_eq!(stored_schema.fields(), batch.schema().fields());
        let mut ordinary =
            StructuralStructDecoder::new(stored_schema.fields.clone(), true, true, false).unwrap();
        let mut planned =
            StructuralStructDecoder::new(stored_schema.fields.clone(), true, true, false).unwrap();
        let ranges = [0..3, 4..8];
        load_struct_pages(&mut ordinary, &encoded, &ranges).await;
        load_struct_pages(&mut planned, &encoded, &ranges).await;
        let input = StructArray::from(batch);
        let slices = ranges
            .iter()
            .map(|r| input.slice(r.start as usize, (r.end - r.start) as usize))
            .collect::<Vec<_>>();
        let expected = arrow_select::concat::concat(
            &slices.iter().map(|a| a as &dyn Array).collect::<Vec<_>>(),
        )
        .unwrap();
        let decoded = ordinary.drain(7).unwrap().decode().unwrap().array;
        let compare =
            make_comparator(decoded.as_ref(), expected.as_ref(), SortOptions::default()).unwrap();
        for row in 0..7 {
            assert_eq!(compare(row, row), std::cmp::Ordering::Equal);
        }
        let mut start = 0;
        for count in [1, 2, 4] {
            assert_eq!(planned.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let estimates = planned.plan_decoded_bytes(7 - start).unwrap();
            assert_eq!(planned.plan_decoded_bytes(7 - start).unwrap(), estimates);
            let bytes = planned.decoded_bytes(count).unwrap();
            let decoded = planned.drain(count).unwrap().decode().unwrap().array;
            assert_eq!(decoded.data_type(), expected.data_type());
            assert_eq!(decoded.len(), count as usize);
            let compare =
                make_comparator(decoded.as_ref(), expected.as_ref(), SortOptions::default())
                    .unwrap();
            for row in 0..count as usize {
                assert_eq!(
                    compare(row, start as usize + row),
                    std::cmp::Ordering::Equal
                );
            }
            assert!(bytes >= logical_buffer_bytes(&decoded.to_data()));
            assert!(
                decoded.get_buffer_memory_size() as u64 <= 2 * bytes + 64,
                "retained {}, planned {bytes}",
                decoded.get_buffer_memory_size()
            );
            start += count;
        }
    }

    fn list_estimate_field(name: &str, data_type: DataType, is_nullable: bool) -> Field {
        Field::new(name, data_type, is_nullable).with_metadata(HashMap::from([
            (COMPRESSION_META_KEY.to_string(), "none".to_string()),
            (DICT_DIVISOR_META_KEY.to_string(), u32::MAX.to_string()),
        ]))
    }

    fn list_estimate_array(field: &Field, rows: usize, has_long_row: bool) -> ArrayRef {
        let nulls = field
            .is_nullable()
            .then(|| NullBuffer::from_iter((0..rows).map(|i| i % 11 != 0)));
        let has_dictionary = field
            .metadata()
            .get(DICT_DIVISOR_META_KEY)
            .is_some_and(|value| value == "1");
        match field.data_type() {
            DataType::List(child) | DataType::LargeList(child) | DataType::Map(child, _) => {
                let mut offsets = vec![0_i64];
                for i in 0..rows {
                    let length = if nulls.as_ref().is_some_and(|nulls| nulls.is_null(i)) {
                        0
                    } else if has_long_row && i == 7 {
                        8193
                    } else {
                        [0, 1, 3, 4, 0, 2, 9, 5][i % 8]
                    };
                    offsets.push(offsets.last().unwrap() + length);
                }
                let values = list_estimate_array(child, *offsets.last().unwrap() as usize, false);
                if matches!(field.data_type(), DataType::Map(..)) {
                    Arc::new(arrow_array::MapArray::new(
                        child.clone(),
                        OffsetBuffer::new(
                            offsets
                                .into_iter()
                                .map(|offset| offset as i32)
                                .collect::<Vec<_>>()
                                .into(),
                        ),
                        values.as_struct().clone(),
                        nulls,
                        false,
                    ))
                } else if matches!(field.data_type(), DataType::List(_)) {
                    Arc::new(ListArray::new(
                        child.clone(),
                        OffsetBuffer::new(
                            offsets
                                .into_iter()
                                .map(|n| n as i32)
                                .collect::<Vec<_>>()
                                .into(),
                        ),
                        values,
                        nulls,
                    ))
                } else {
                    Arc::new(LargeListArray::new(
                        child.clone(),
                        OffsetBuffer::new(offsets.into()),
                        values,
                        nulls,
                    ))
                }
            }
            DataType::FixedSizeList(child, dimension) => Arc::new(FixedSizeListArray::new(
                child.clone(),
                *dimension,
                list_estimate_array(child, rows * *dimension as usize, false),
                nulls,
            )),
            DataType::Struct(fields) => Arc::new(StructArray::new(
                fields.clone(),
                fields
                    .iter()
                    .map(|child| {
                        // Packed fixtures vary structural nulls, not child codecs.
                        let child = if field.is_packed_struct() {
                            child.as_ref().clone().with_nullable(false)
                        } else {
                            child.as_ref().clone()
                        };
                        let array = list_estimate_array(&child, rows, has_long_row);
                        if field.is_packed_struct() {
                            assert_eq!(array.null_count(), 0);
                            make_array(array.to_data().into_builder().nulls(None).build().unwrap())
                        } else {
                            array
                        }
                    })
                    .collect(),
                nulls,
            )),
            DataType::Int32 => {
                Arc::new(Int32Array::from_iter((0..rows).map(|i| {
                    (!field.is_nullable() || i % 7 != 0).then_some(i as i32)
                })))
            }
            DataType::Int8 | DataType::Int16 => arrow_cast::cast(
                &Int32Array::from_iter(
                    (0..rows)
                        .map(|i| (!field.is_nullable() || i % 7 != 0).then_some((i % 31) as i32)),
                ),
                field.data_type(),
            )
            .unwrap(),
            DataType::Int64 | DataType::UInt64 | DataType::Decimal128(_, _) => arrow_cast::cast(
                &Int64Array::from_iter((0..rows).map(|i| {
                    (!field.is_nullable() || i % 7 != 0).then_some((i % 4) as i64 * 1_000_003)
                })),
                field.data_type(),
            )
            .unwrap(),
            DataType::Boolean => {
                Arc::new(BooleanArray::from_iter((0..rows).map(|i| {
                    (!field.is_nullable() || i % 7 != 0).then_some(i % 3 == 0)
                })))
            }
            DataType::Null => arrow_array::new_null_array(&DataType::Null, rows),
            DataType::FixedSizeBinary(width) => Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    (0..rows).map(|i| {
                        (!field.is_nullable() || i % 7 != 0).then(|| vec![i as u8; *width as usize])
                    }),
                    *width,
                )
                .unwrap(),
            ),
            DataType::Dictionary(_, value_type) => {
                let values = list_estimate_array(
                    &Field::new("values", value_type.as_ref().clone(), field.is_nullable()),
                    5,
                    false,
                );
                // Keep an unused entry and exercise null keys independently of
                // null dictionary values, which the writer normalizes into keys.
                let keys = Int32Array::from(
                    (0..rows)
                        .map(|i| (!field.is_nullable() || i % 7 != 0).then_some((i % 4) as i32))
                        .collect::<Vec<_>>(),
                );
                arrow_cast::cast(&DictionaryArray::new(keys, values), field.data_type()).unwrap()
            }
            data_type => arrow_cast::cast(
                &StringArray::from_iter((0..rows).map(|i| {
                    (!field.is_nullable() || i % 7 != 0).then(|| {
                        if has_dictionary {
                            if i == 17 {
                                "z".repeat(4097)
                            } else {
                                "x".repeat([0, 9, 31, 127][i % 4])
                            }
                        } else {
                            format!("{i:08x}").repeat(i % 4 + 1)
                        }
                    })
                })),
                data_type,
            )
            .unwrap(),
        }
    }

    fn expanded_dictionary_type(data_type: &DataType) -> DataType {
        let expand = |field: &Arc<Field>| {
            Arc::new(
                field
                    .as_ref()
                    .clone()
                    .with_data_type(expanded_dictionary_type(field.data_type())),
            )
        };
        match data_type {
            DataType::Dictionary(_, values) => values.as_ref().clone(),
            DataType::Struct(fields) => DataType::Struct(fields.iter().map(expand).collect()),
            DataType::FixedSizeList(child, dimension) => {
                DataType::FixedSizeList(expand(child), *dimension)
            }
            DataType::List(child) => DataType::List(expand(child)),
            DataType::LargeList(child) => DataType::LargeList(expand(child)),
            DataType::Map(child, sorted) => DataType::Map(expand(child), *sorted),
            _ => data_type.clone(),
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum DictionaryContainer {
        Struct,
        Fsl(i32),
        List,
        LargeList,
        Map,
    }

    fn nested_dictionary_field(
        value_type: DataType,
        containers: &[DictionaryContainer],
        sparse: bool,
    ) -> Field {
        let mut field = list_estimate_field("value", value_type, true);
        field
            .metadata_mut()
            .insert(DICT_DIVISOR_META_KEY.to_owned(), "1".to_owned());
        for container in containers.iter().rev() {
            let data_type = match container {
                DictionaryContainer::Struct => DataType::Struct(vec![field].into()),
                DictionaryContainer::Fsl(dimension) => {
                    DataType::FixedSizeList(Arc::new(field), *dimension)
                }
                DictionaryContainer::List => DataType::List(Arc::new(field)),
                DictionaryContainer::LargeList => DataType::LargeList(Arc::new(field)),
                DictionaryContainer::Map => DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(
                            vec![
                                list_estimate_field("key", DataType::Int32, false),
                                field.with_name("value"),
                            ]
                            .into(),
                        ),
                        false,
                    )),
                    false,
                ),
            };
            field = list_estimate_field("container", data_type, true);
        }
        field.metadata_mut().insert(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            if sparse {
                STRUCTURAL_ENCODING_SPARSE
            } else {
                STRUCTURAL_ENCODING_MINIBLOCK
            }
            .to_owned(),
        );
        field
    }

    async fn check_dictionary_composition(
        field: Field,
        array: ArrayRef,
        encoding: TestEncoding,
        expect_indexed: bool,
    ) {
        fn is_repeated(data_type: &DataType) -> bool {
            match data_type {
                DataType::List(_) | DataType::LargeList(_) | DataType::Map(..) => true,
                DataType::Struct(fields) => {
                    fields.iter().any(|field| is_repeated(field.data_type()))
                }
                DataType::FixedSizeList(child, _) => is_repeated(child.data_type()),
                _ => false,
            }
        }
        let repeated = is_repeated(field.data_type());
        let sparse = field
            .metadata()
            .get(STRUCTURAL_ENCODING_META_KEY)
            .is_some_and(|layout| layout == STRUCTURAL_ENCODING_SPARSE);
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(encoding).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let mut saw_dictionary = false;
        let mut saw_indexed = false;
        let mut saw_null = false;
        for column in &encoded.page_table {
            for page in column.page_infos.iter() {
                if let PageEncoding::Planar(planar) = &page.encoding {
                    assert_eq!(encoding, TestEncoding::StructuralSparse);
                    let no_values = matches!(
                        planar.values.as_ref().unwrap().codec,
                        Some(pb23::value_plane::Codec::None(_))
                    );
                    assert_eq!(
                        matches!(
                            planar.structure.as_ref().unwrap().codec,
                            Some(pb23::structural_plane::Codec::Sparse(_))
                        ),
                        sparse || no_values
                    );
                } else {
                    assert_eq!(encoding, TestEncoding::StructuralU32);
                }
                match &page.encoding {
                    PageEncoding::Structural(page) => match page.layout.as_ref().unwrap() {
                        metadata::page_layout::Layout::MiniBlockLayout(page) => {
                            saw_dictionary |= page.dictionary.is_some()
                        }
                        metadata::page_layout::Layout::ConstantLayout(_) => saw_null = true,
                        other => panic!("unexpected dictionary test layout: {other:?}"),
                    },
                    PageEncoding::Planar(page) => {
                        match page.values.as_ref().unwrap().codec.as_ref().unwrap() {
                            pb23::value_plane::Codec::Chunked(page) => {
                                saw_dictionary |= page.dictionary.is_some()
                            }
                            pb23::value_plane::Codec::Indexed(_) => {
                                saw_dictionary = true;
                                saw_indexed = true;
                            }
                            pb23::value_plane::Codec::None(_) => saw_null = true,
                            other => panic!("unexpected dictionary test values: {other:?}"),
                        }
                    }
                    other => panic!("unexpected dictionary test page: {other:?}"),
                }
            }
        }
        assert!(
            saw_dictionary || saw_null,
            "fixture must exercise a dictionary or all-null layout"
        );
        if expect_indexed {
            assert!(saw_indexed, "fixture must use Indexed dictionary values");
        }
        let schema = Arc::new(ArrowSchema::from(encoded.schema.as_ref()));
        let array = arrow_cast::cast(batch.column(0), schema.field(0).data_type()).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
        let ranges = [0..2, 5..10, 14..20, 31..48];
        let expected = arrow_select::concat::concat_batches(
            &schema,
            ranges
                .iter()
                .map(|range| batch.slice(range.start as usize, (range.end - range.start) as usize))
                .collect::<Vec<_>>()
                .iter(),
        )
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &ranges).await;
        let mut start = 0;
        for requested in [1, 3, 11, expected.num_rows() as u64] {
            let count = requested.min(expected.num_rows() as u64 - start);
            if count == 0 {
                break;
            }
            assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let bound = decoder.decoded_bytes(count).unwrap();
            assert_eq!(bound, decoder.decoded_bytes(count).unwrap());
            let decoded = decoder.drain(count).unwrap().decode().unwrap();
            let actual = decoded.array.as_struct().column(0);
            let expected = expected.slice(start as usize, count as usize);
            assert_eq!(actual.data_type(), expected.column(0).data_type());
            let plain_type = expanded_dictionary_type(actual.data_type());
            assert_eq!(
                arrow_cast::cast(actual, &plain_type).unwrap().to_data(),
                arrow_cast::cast(expected.column(0), &plain_type)
                    .unwrap()
                    .to_data()
            );
            let actual_bytes = if repeated {
                decoded.array.get_buffer_memory_size() as u64
            } else {
                logical_buffer_bytes(&decoded.array.to_data())
            };
            assert!(
                bound >= actual_bytes,
                "planned {bound}, decoded {actual_bytes} for {count} rows"
            );
            start += count;
        }
        assert_eq!(start, expected.num_rows() as u64);
    }

    #[rstest::rstest]
    #[case::flat(&[])]
    #[case::fsl(&[DictionaryContainer::Fsl(3), DictionaryContainer::Struct])]
    #[case::nested_fsl(&[DictionaryContainer::Fsl(2), DictionaryContainer::Struct, DictionaryContainer::Fsl(3), DictionaryContainer::Struct])]
    #[case::fsl_before_list(&[DictionaryContainer::Fsl(3), DictionaryContainer::Struct, DictionaryContainer::List])]
    #[case::fsl_before_large_list(&[DictionaryContainer::Fsl(2), DictionaryContainer::Struct, DictionaryContainer::LargeList])]
    #[case::fsl_after_list(&[DictionaryContainer::List, DictionaryContainer::Fsl(3), DictionaryContainer::Struct])]
    #[case::fsl_between_lists(&[DictionaryContainer::LargeList, DictionaryContainer::Fsl(2), DictionaryContainer::Struct, DictionaryContainer::List])]
    #[case::map(&[DictionaryContainer::Map])]
    #[case::nested_map(&[DictionaryContainer::Map, DictionaryContainer::Map])]
    #[case::list_map(&[DictionaryContainer::List, DictionaryContainer::Map])]
    #[case::fsl_map(&[DictionaryContainer::Fsl(3), DictionaryContainer::Struct, DictionaryContainer::Map])]
    #[case::map_fsl_list(&[DictionaryContainer::Map, DictionaryContainer::Fsl(2), DictionaryContainer::Struct, DictionaryContainer::List])]
    #[tokio::test]
    async fn test_plan_decoded_bytes_nested_dictionary(
        #[case] containers: &[DictionaryContainer],
        #[values(
            DataType::Int64,
            DataType::Utf8,
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            DataType::Dictionary(Box::new(DataType::UInt64), Box::new(DataType::Boolean))
        )]
        value_type: DataType,
        #[values((TestEncoding::StructuralU32, false), (TestEncoding::StructuralSparse, false), (TestEncoding::StructuralSparse, true))]
        layout: (TestEncoding, bool),
        #[values(false, true)] all_null: bool,
    ) {
        let field = nested_dictionary_field(value_type, containers, layout.1);
        // Flat physical dictionaries need enough repetitions to beat their payload cost.
        let rows = if containers.is_empty() { 1025 } else { 49 };
        let array = if all_null {
            arrow_array::new_null_array(field.data_type(), rows)
        } else {
            list_estimate_array(&field, rows, false)
        };
        check_dictionary_composition(field, array.slice(1, rows - 1), layout.0, false).await;
    }

    fn null_dictionary_leaves(data: ArrayData) -> ArrayData {
        if matches!(data.data_type(), DataType::Dictionary(..)) {
            return ArrayData::new_null(data.data_type(), data.len());
        }
        let children = data
            .child_data()
            .iter()
            .cloned()
            .map(null_dictionary_leaves)
            .collect();
        data.into_builder().child_data(children).build().unwrap()
    }

    #[rstest::rstest]
    #[case::fsl_list(&[DictionaryContainer::Fsl(3), DictionaryContainer::Struct, DictionaryContainer::List])]
    #[case::list_fsl(&[DictionaryContainer::List, DictionaryContainer::Fsl(3), DictionaryContainer::Struct])]
    #[case::nested_lists(&[DictionaryContainer::LargeList, DictionaryContainer::Fsl(2), DictionaryContainer::Struct, DictionaryContainer::List])]
    #[case::nested_map(&[DictionaryContainer::Map, DictionaryContainer::Map])]
    #[case::map_fsl(&[DictionaryContainer::Map, DictionaryContainer::Fsl(3), DictionaryContainer::Struct, DictionaryContainer::List])]
    #[tokio::test]
    async fn test_plan_decoded_bytes_all_null_dictionary_leaves(
        #[case] containers: &[DictionaryContainer],
        #[values(DataType::Utf8, DataType::Boolean)] value_type: DataType,
        #[values((TestEncoding::StructuralU32, false), (TestEncoding::StructuralSparse, false), (TestEncoding::StructuralSparse, true))]
        layout: (TestEncoding, bool),
    ) {
        let field = nested_dictionary_field(
            DataType::Dictionary(Box::new(DataType::UInt64), Box::new(value_type)),
            containers,
            layout.1,
        );
        let values = list_estimate_array(&field, 49, false);
        let array = make_array(null_dictionary_leaves(values.to_data()));
        check_dictionary_composition(field, array.slice(1, 48), layout.0, false).await;
    }

    fn indexed_dictionary_values(data: ArrayData) -> ArrayData {
        if data.data_type() == &DataType::Utf8 {
            return StringArray::from_iter((0..data.len()).map(|i| {
                (!data.is_null(i)).then(|| {
                    if i % 4 == 3 {
                        "z".repeat(70_000)
                    } else {
                        "x".repeat([0, 9, 127][i % 3])
                    }
                })
            }))
            .to_data();
        }
        let children = data
            .child_data()
            .iter()
            .cloned()
            .map(indexed_dictionary_values)
            .collect();
        data.into_builder().child_data(children).build().unwrap()
    }

    #[rstest::rstest]
    #[case::fsl(&[DictionaryContainer::Fsl(3), DictionaryContainer::Struct])]
    #[case::list_fsl(&[DictionaryContainer::List, DictionaryContainer::Fsl(2), DictionaryContainer::Struct])]
    #[case::fsl_list(&[DictionaryContainer::Fsl(3), DictionaryContainer::Struct, DictionaryContainer::List])]
    #[case::nested_map(&[DictionaryContainer::Map, DictionaryContainer::Map])]
    #[tokio::test]
    async fn test_plan_decoded_bytes_nested_indexed_dictionary(
        #[case] containers: &[DictionaryContainer],
    ) {
        let field = nested_dictionary_field(DataType::Utf8, containers, true);
        let array = make_array(indexed_dictionary_values(
            list_estimate_array(&field, 49, false).to_data(),
        ));
        check_dictionary_composition(
            field,
            array.slice(1, 48),
            TestEncoding::StructuralSparse,
            true,
        )
        .await;
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_map_dictionary_keys_and_values(
        #[values(
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64
        )]
        key_type: DataType,
        #[values((TestEncoding::StructuralU32, false), (TestEncoding::StructuralSparse, true))]
        layout: (TestEncoding, bool),
        #[values(false, true)] nested: bool,
        #[values(false, true)] empty: bool,
    ) {
        let dictionary_type = DataType::Dictionary(Box::new(key_type), Box::new(DataType::Utf8));
        let value_type =
            DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Boolean));
        let containers = if nested {
            &[
                DictionaryContainer::Fsl(2),
                DictionaryContainer::Struct,
                DictionaryContainer::Map,
            ][..]
        } else {
            &[]
        };
        let values = nested_dictionary_field(value_type, containers, layout.1).with_name("values");
        let keys = list_estimate_field("keys", dictionary_type, false);
        let entries = Field::new(
            "entries",
            DataType::Struct(vec![keys, values].into()),
            false,
        );
        let mut field = list_estimate_field("map", DataType::Map(Arc::new(entries), false), true);
        field.metadata_mut().insert(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            if layout.1 {
                STRUCTURAL_ENCODING_SPARSE
            } else {
                STRUCTURAL_ENCODING_MINIBLOCK
            }
            .to_owned(),
        );
        let array = if empty {
            // All-valid empty maps still have offsets; their dictionary keys are non-nullable.
            make_array(
                arrow_array::new_null_array(field.data_type(), 49)
                    .to_data()
                    .into_builder()
                    .nulls(None)
                    .build()
                    .unwrap(),
            )
        } else {
            list_estimate_array(&field, 49, false)
        };
        check_dictionary_composition(field, array.slice(1, 48), layout.0, false).await;
    }

    #[rstest::rstest]
    #[case::fsl(None)]
    #[case::null_list(Some(0))]
    #[case::nonempty_list(Some(2))]
    #[tokio::test]
    async fn test_plan_decoded_bytes_all_null_packed_dictionary(
        #[values((TestEncoding::StructuralU32, false), (TestEncoding::StructuralSparse, false), (TestEncoding::StructuralSparse, true))]
        layout: (TestEncoding, bool),
        #[case] list_items: Option<usize>,
    ) {
        let dictionary = list_estimate_field(
            "dictionary",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            true,
        );
        let mut packed =
            list_estimate_field("packed", DataType::Struct(vec![dictionary].into()), true);
        packed
            .metadata_mut()
            .insert(PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned());
        let fsl = list_estimate_field("fixed", DataType::FixedSizeList(Arc::new(packed), 3), true);
        let mut field = if list_items.is_some() {
            list_estimate_field("lists", DataType::List(Arc::new(fsl)), true)
        } else {
            fsl
        };
        field.metadata_mut().insert(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            if layout.1 {
                STRUCTURAL_ENCODING_SPARSE
            } else {
                STRUCTURAL_ENCODING_MINIBLOCK
            }
            .to_owned(),
        );
        let array = if let Some(items) = list_items.filter(|items| *items != 0) {
            let DataType::List(child) = field.data_type() else {
                unreachable!()
            };
            Arc::new(ListArray::new(
                child.clone(),
                OffsetBuffer::from_lengths(std::iter::repeat_n(items, 49)),
                arrow_array::new_null_array(child.data_type(), items * 49),
                None,
            )) as ArrayRef
        } else {
            arrow_array::new_null_array(field.data_type(), 49)
        };
        check_dictionary_composition(field, array.slice(1, 48), layout.0, false).await;
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_deep_all_null_dictionary_padding(
        #[values((TestEncoding::StructuralU32, false), (TestEncoding::StructuralSparse, false), (TestEncoding::StructuralSparse, true))]
        layout: (TestEncoding, bool),
    ) {
        let mut containers = vec![DictionaryContainer::List];
        for _ in 0..6 {
            containers.extend([DictionaryContainer::Fsl(1), DictionaryContainer::Struct]);
        }
        let field = nested_dictionary_field(
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            &containers,
            layout.1,
        );
        let DataType::List(child) = field.data_type() else {
            unreachable!()
        };
        // Every valid list has two null children. Tiny drains retain a separately
        // allocated validity bitmap at each structural layer.
        let array: ArrayRef = Arc::new(ListArray::new(
            child.clone(),
            OffsetBuffer::from_lengths(std::iter::repeat_n(2, 49)),
            arrow_array::new_null_array(child.data_type(), 98),
            None,
        ));
        check_dictionary_composition(field, array.slice(1, 48), layout.0, false).await;
    }

    enum NestedEstimateCase {
        List {
            has_continuations: bool,
            has_dictionary: bool,
        },
        FixedSizeList {
            has_page_estimates: bool,
        },
        StructuralFixedSizeList {
            has_continuations: bool,
        },
        PackedStruct {
            repeated: bool,
            adaptive: bool,
        },
        RetainedDictionary {
            has_continuations: bool,
            drain_together: bool,
        },
    }

    async fn check_nested_estimates(
        field: Field,
        array: ArrayRef,
        encoding: TestEncoding,
        ranges: &[Range<u64>],
        case: NestedEstimateCase,
    ) {
        let is_retained_dictionary = matches!(case, NestedEstimateCase::RetainedDictionary { .. });
        let is_adaptive_packed = matches!(
            case,
            NestedEstimateCase::PackedStruct { adaptive: true, .. }
        );
        let drain_together = matches!(
            case,
            NestedEstimateCase::RetainedDictionary {
                drain_together: true,
                ..
            }
        );
        let is_list = matches!(
            case,
            NestedEstimateCase::List { .. }
                | NestedEstimateCase::StructuralFixedSizeList { .. }
                | NestedEstimateCase::PackedStruct { repeated: true, .. }
                | NestedEstimateCase::RetainedDictionary { .. }
        );
        let has_continuations = matches!(
            case,
            NestedEstimateCase::List {
                has_continuations: true,
                ..
            } | NestedEstimateCase::RetainedDictionary {
                has_continuations: true,
                ..
            } | NestedEstimateCase::StructuralFixedSizeList {
                has_continuations: true,
            }
        );
        let has_dictionary = matches!(
            case,
            NestedEstimateCase::List {
                has_dictionary: true,
                ..
            } | NestedEstimateCase::RetainedDictionary { .. }
        );
        let has_page_estimates = match case {
            NestedEstimateCase::List { .. }
            | NestedEstimateCase::StructuralFixedSizeList { .. }
            | NestedEstimateCase::PackedStruct { repeated: true, .. }
            | NestedEstimateCase::RetainedDictionary { .. } => true,
            NestedEstimateCase::PackedStruct {
                repeated: false, ..
            } => false,
            NestedEstimateCase::FixedSizeList { has_page_estimates } => has_page_estimates,
        };
        let layout = field
            .metadata()
            .get(STRUCTURAL_ENCODING_META_KEY)
            .cloned()
            .unwrap_or_else(|| STRUCTURAL_ENCODING_MINIBLOCK.to_owned());
        let field = field.with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            layout.clone(),
        )]));
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(encoding).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        for column in &encoded.page_table {
            for page in column.page_infos.iter() {
                if has_continuations {
                    // Both tested formats use u32 chunk metadata. The long
                    // list must span at least three value chunks.
                    assert!(page.buffer_offsets_and_sizes[0].1 / 4 >= 3);
                }
                let compression = match &page.encoding {
                    PageEncoding::Structural(page) => match page.layout.as_ref().unwrap() {
                        metadata::page_layout::Layout::MiniBlockLayout(page) => {
                            assert_eq!(page.dictionary.is_some(), has_dictionary);
                            page.value_compression.as_ref().unwrap()
                        }
                        other => panic!("expected MiniBlock layout: {other:?}"),
                    },
                    PageEncoding::Planar(page) => {
                        assert_eq!(
                            matches!(
                                page.structure.as_ref().unwrap().codec,
                                Some(pb23::structural_plane::Codec::Sparse(_))
                            ),
                            layout == STRUCTURAL_ENCODING_SPARSE
                        );
                        match page.values.as_ref().unwrap().codec.as_ref().unwrap() {
                            pb23::value_plane::Codec::Chunked(page) => {
                                assert_eq!(page.dictionary.is_some(), has_dictionary);
                                page.compression.as_ref().unwrap()
                            }
                            pb23::value_plane::Codec::Zipped(page)
                                if matches!(case, NestedEstimateCase::PackedStruct { .. }) =>
                            {
                                assert!(layout == STRUCTURAL_ENCODING_SPARSE || is_adaptive_packed);
                                if is_list || layout == STRUCTURAL_ENCODING_SPARSE {
                                    assert!(page.levels.is_none());
                                }
                                assert!(matches!(
                                    page.addressing,
                                    Some(pb23::zipped_values::Addressing::BitsPerValue(bits)) if bits > 0
                                ));
                                page.compression.as_ref().unwrap()
                            }
                            other => panic!("expected chunked values: {other:?}"),
                        }
                    }
                    other => panic!("unexpected page encoding: {other:?}"),
                };
                if let NestedEstimateCase::PackedStruct { adaptive, .. } = case {
                    assert!(matches!(
                        (adaptive, &compression.compression),
                        (false, Some(metadata::compressive_encoding::Compression::PackedStruct(_)))
                            | (true, Some(metadata::compressive_encoding::Compression::VariablePackedStruct(_)))
                    ), "unexpected packed encoding: {compression:?}");
                }
                assert!(!matches!(
                    compression.compression,
                    Some(metadata::compressive_encoding::Compression::General(_))
                        | Some(metadata::compressive_encoding::Compression::Fsst(_))
                ));
                // Structural FSL can choose flat scalar offsets in either format.
                if matches!(
                    case,
                    NestedEstimateCase::List { .. } | NestedEstimateCase::RetainedDictionary { .. }
                ) && let Some(metadata::compressive_encoding::Compression::Variable(variable)) =
                    compression.compression.as_ref()
                {
                    let has_flat_offsets = matches!(
                        variable.offsets.as_ref().unwrap().compression,
                        Some(metadata::compressive_encoding::Compression::Flat(_))
                    );
                    assert_eq!(
                        has_flat_offsets,
                        encoding != TestEncoding::StructuralSparse,
                        "exercise Legacy offsets in 2.2 and Generic offsets in 2.3"
                    );
                }
            }
        }
        // Primitive FSL item fields read back as nullable. Match the reader's
        // stored schema when constructing the decoder and expected arrays.
        let stored_schema = Arc::new(ArrowSchema::from(encoded.schema.as_ref()));
        let expected_array =
            arrow_cast::cast(batch.column(0), stored_schema.field(0).data_type()).unwrap();
        let batch = RecordBatch::try_new(stored_schema, vec![expected_array]).unwrap();
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        let mut expected = Vec::new();
        // Queue separate pages so a later drain crosses page boundaries.
        for _ in 0..2 {
            load_struct_pages(&mut decoder, &encoded, ranges).await;
            expected.extend(ranges.iter().map(|range| {
                batch.slice(range.start as usize, (range.end - range.start) as usize)
            }));
        }
        let expected = arrow_select::concat::concat_batches(&batch.schema(), &expected).unwrap();
        if has_dictionary && !is_retained_dictionary
            || matches!(
                case,
                NestedEstimateCase::StructuralFixedSizeList { .. }
                    | NestedEstimateCase::PackedStruct { .. }
            )
        {
            // Establish that this reader composition works without byte planning.
            let mut ordinary =
                StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false)
                    .unwrap();
            for _ in 0..2 {
                load_struct_pages(&mut ordinary, &encoded, ranges).await;
            }
            let decoded = ordinary
                .drain(expected.num_rows() as u64)
                .unwrap()
                .decode()
                .unwrap();
            assert_eq!(RecordBatch::from(decoded.array.as_struct()), expected);
        }
        let mut start = 0;
        for requested in [1, 4, 16, expected.num_rows() as u64] {
            let remaining = expected.num_rows() as u64 - start;
            if remaining == 0 {
                break;
            }
            let count = if drain_together {
                remaining
            } else {
                requested.min(remaining)
            };
            assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let planned = decoder.plan_decoded_bytes(remaining).unwrap();
            assert_eq!(decoder.plan_decoded_bytes(remaining).unwrap(), planned);
            let direct = decoder.decoded_bytes(count).unwrap();
            assert_eq!(decoder.decoded_bytes(count).unwrap(), direct);
            let decoded = decoder.drain(count).unwrap().decode().unwrap();
            let expected_batch = expected.slice(start as usize, count as usize);
            let decoded_batch = RecordBatch::from(decoded.array.as_struct());
            if is_retained_dictionary {
                // The writer moves null dictionary values into null keys.
                // Compare logical values while requiring the retained schema.
                assert_eq!(decoded_batch.schema(), expected_batch.schema());
                assert_eq!(decoded_batch.num_rows(), expected_batch.num_rows());
                let expected_array = StructArray::from(expected_batch);
                let compare = make_comparator(
                    &expected_array,
                    decoded.array.as_ref(),
                    SortOptions::default(),
                )
                .unwrap();
                for row in 0..count as usize {
                    assert_eq!(
                        compare(row, row),
                        std::cmp::Ordering::Equal,
                        "row {}",
                        start as usize + row
                    );
                }
            } else {
                assert_eq!(decoded_batch, expected_batch);
            }
            let candidate = CANDIDATE_BATCH_SIZES
                .iter()
                .position(|&rows| u64::from(rows) >= count)
                .unwrap();
            let actual = logical_buffer_bytes(&decoded.array.to_data());
            assert!(direct >= actual, "planned {direct} bytes, decoded {actual}");
            assert!(
                planned[candidate] >= actual,
                "planned {} bytes, decoded {actual}",
                planned[candidate]
            );
            // List bounds include complete chunks. Fixed-width FSL children
            // retain the existing schema-based logical-size contract instead.
            if is_list {
                if layout == STRUCTURAL_ENCODING_SPARSE
                    || matches!(case, NestedEstimateCase::PackedStruct { .. })
                {
                    let retained = decoded.array.get_buffer_memory_size() as u64;
                    assert!(direct >= retained, "planned {direct}, retained {retained}");
                    assert!(planned[candidate] >= retained);
                }
                assert!(
                    decoded.array.get_buffer_memory_size() as u64 <= 2 * planned[candidate] + 64,
                    "retained {} bytes, planned {}",
                    decoded.array.get_buffer_memory_size(),
                    planned[candidate]
                );
            }
            if has_dictionary && !is_retained_dictionary {
                let retained = decoded.array.get_buffer_memory_size() as u64;
                assert!(direct >= retained, "planned {direct}, retained {retained}");
                assert!(planned[candidate] >= retained);
            }
            start += count;
        }
        assert_eq!(start as usize, expected.num_rows());
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
        if has_page_estimates {
            let err = decoder.plan_decoded_bytes(1).unwrap_err();
            assert!(matches!(err, lance_core::Error::NotSupported { .. }));
            assert!(err.to_string().contains("queued pages"));
        }
    }

    #[rstest::rstest]
    #[case::ordinary(1, false)]
    #[case::nested(2, false)]
    #[case::three_levels(3, false)]
    #[case::struct_items(1, true)]
    #[case::nested_struct_items(2, true)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list(
        #[case] depth: usize,
        #[case] has_struct_items: bool,
        #[values(
            DataType::Int32,
            DataType::Boolean,
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Binary,
            DataType::LargeBinary
        )]
        leaf_type: DataType,
        #[values(false, true)] is_large_outer: bool,
        #[values(false, true)] is_nullable: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let mut field = list_estimate_field("value", leaf_type, is_nullable && !has_struct_items);
        if has_struct_items {
            field = list_estimate_field(
                "item",
                DataType::Struct(
                    vec![
                        field,
                        list_estimate_field(
                            "lists",
                            DataType::List(Arc::new(list_estimate_field(
                                "item",
                                DataType::Int32,
                                true,
                            ))),
                            false,
                        ),
                    ]
                    .into(),
                ),
                is_nullable,
            );
        }
        for level in 0..depth {
            let child = Arc::new(field);
            let is_large = is_large_outer ^ !(depth - level - 1).is_multiple_of(2);
            field = list_estimate_field(
                "lists",
                if is_large {
                    DataType::LargeList(child)
                } else {
                    DataType::List(child)
                },
                is_nullable,
            );
        }
        // An enclosing nullable Struct can restore validity on a non-nullable list.
        field = field.with_nullable(false);
        field = list_estimate_field("parent", DataType::Struct(vec![field].into()), is_nullable);
        let array = list_estimate_array(&field, 49, false).slice(1, 48);
        check_nested_estimates(
            field,
            array,
            encoding,
            &[0..2, 5..10, 14..20, 31..48],
            NestedEstimateCase::List {
                has_continuations: false,
                has_dictionary: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::ordinary(&[3], false)]
    #[case::nested(&[3, 5], false)]
    #[case::continuation(&[3], true)]
    #[case::nested_continuation(&[3, 5], true)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_fsl(
        #[case] dimensions: &[i32],
        #[case] has_continuations: bool,
        #[values(DataType::Int32, DataType::Boolean)] leaf_type: DataType,
        #[values(false, true)] is_large: bool,
        #[values(false, true)] is_nullable: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let mut field = list_estimate_field("value", leaf_type, is_nullable);
        for &dimension in dimensions {
            field = list_estimate_field(
                "items",
                DataType::FixedSizeList(Arc::new(field), dimension),
                is_nullable,
            );
        }
        // A nullable Struct supplies inherited validity to a non-nullable FSL.
        field = list_estimate_field(
            "item",
            DataType::Struct(vec![field.with_nullable(false)].into()),
            is_nullable,
        );
        field = list_estimate_field(
            "lists",
            if is_large {
                DataType::LargeList(Arc::new(field))
            } else {
                DataType::List(Arc::new(field))
            },
            is_nullable,
        );
        let array = list_estimate_array(&field, 48, has_continuations);
        let (array, ranges) = if has_continuations {
            (array.slice(7, 1), vec![0..1])
        } else {
            (array, vec![0..2, 5..10, 14..20, 31..48])
        };
        check_nested_estimates(
            field,
            array,
            encoding,
            &ranges,
            NestedEstimateCase::List {
                has_continuations,
                has_dictionary: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::plain_int64(DataType::Int64, false)]
    #[case::dictionary_int64(DataType::Int64, true)]
    #[case::dictionary_utf8(DataType::Utf8, true)]
    #[case::retained_int64(
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Int64)),
        true
    )]
    #[case::retained_utf8(
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        true
    )]
    #[tokio::test]
    async fn test_plan_decoded_bytes_structural_fsl_dictionary(
        #[case] value_type: DataType,
        #[case] has_dictionary: bool,
        #[values(1, 3)] dimension: i32,
        #[values(false, true)] is_large: bool,
        #[values(false, true)] sparse: bool,
    ) {
        let is_retained = matches!(value_type, DataType::Dictionary(..));
        let value_field =
            list_estimate_field("value", value_type, true).with_metadata(HashMap::from([
                (COMPRESSION_META_KEY.to_owned(), "none".to_owned()),
                (
                    DICT_DIVISOR_META_KEY.to_owned(),
                    if has_dictionary {
                        "1".to_owned()
                    } else {
                        u32::MAX.to_string()
                    },
                ),
            ]));
        let item = list_estimate_field(
            "items",
            DataType::FixedSizeList(
                Arc::new(list_estimate_field(
                    "item",
                    DataType::Struct(vec![value_field].into()),
                    true,
                )),
                dimension,
            ),
            true,
        );
        let field = list_estimate_field(
            "lists",
            if is_large {
                DataType::LargeList(Arc::new(item))
            } else {
                DataType::List(Arc::new(item))
            },
            true,
        )
        .with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            if sparse {
                STRUCTURAL_ENCODING_SPARSE
            } else {
                STRUCTURAL_ENCODING_MINIBLOCK
            }
            .to_owned(),
        )]));
        let array = list_estimate_array(&field, 49, false).slice(1, 48);
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        for column in &encoded.page_table {
            for page in column.page_infos.iter() {
                let PageEncoding::Planar(page) = &page.encoding else {
                    panic!("expected current Planar writer");
                };
                assert_eq!(
                    matches!(
                        page.structure.as_ref().unwrap().codec,
                        Some(pb23::structural_plane::Codec::Sparse(_))
                    ),
                    sparse
                );
                match page.values.as_ref().unwrap().codec.as_ref().unwrap() {
                    pb23::value_plane::Codec::Chunked(values) => {
                        assert_eq!(values.dictionary.is_some(), has_dictionary)
                    }
                    pb23::value_plane::Codec::Indexed(_) => assert!(has_dictionary),
                    other => panic!("unexpected dictionary value plane: {other:?}"),
                }
            }
        }
        let schema = Arc::new(ArrowSchema::from(encoded.schema.as_ref()));
        let expected_array =
            arrow_cast::cast(batch.column(0), schema.field(0).data_type()).unwrap();
        let batch = RecordBatch::try_new(schema, vec![expected_array]).unwrap();
        let ranges = [0..2, 5..10, 14..20, 31..48];
        let expected = arrow_select::concat::concat_batches(
            &batch.schema(),
            ranges
                .iter()
                .map(|range| batch.slice(range.start as usize, (range.end - range.start) as usize))
                .collect::<Vec<_>>()
                .iter(),
        )
        .unwrap();
        let rows = expected.num_rows() as u64;
        let mut ordinary =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut ordinary, &encoded, &ranges).await;
        let decoded = ordinary.drain(rows).unwrap().decode().unwrap();
        if is_retained {
            let actual = decoded.array.as_struct().column(0);
            assert_eq!(actual.data_type(), expected.column(0).data_type());
            let expanded_type = expanded_dictionary_type(actual.data_type());
            let actual = arrow_cast::cast(actual, &expanded_type).unwrap();
            let expected = arrow_cast::cast(expected.column(0), &expanded_type).unwrap();
            assert_eq!(actual.to_data(), expected.to_data());
        } else {
            assert_eq!(RecordBatch::from(decoded.array.as_struct()), expected);
        }
        let mut planned =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut planned, &encoded, &ranges).await;
        let estimate = planned.decoded_bytes(rows).unwrap();
        assert!(estimate >= decoded.array.get_buffer_memory_size() as u64);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_structural_fsl(
        #[values(1, 3)] dimension: i32,
        #[values(
            DataType::Int32,
            DataType::Boolean,
            DataType::Utf8,
            DataType::Binary,
            DataType::LargeUtf8,
            DataType::LargeBinary
        )]
        value_type: DataType,
        #[values(false, true)] is_large: bool,
        #[values(false, true)] is_nullable: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let fields = vec![
            list_estimate_field("number", DataType::Int32, false),
            list_estimate_field("value", value_type, is_nullable),
        ];
        let items = list_estimate_field(
            "items",
            DataType::FixedSizeList(
                Arc::new(list_estimate_field(
                    "item",
                    DataType::Struct(fields.into()),
                    is_nullable,
                )),
                dimension,
            ),
            is_nullable,
        );
        let field = list_estimate_field(
            "lists",
            if is_large {
                DataType::LargeList(Arc::new(items))
            } else {
                DataType::List(Arc::new(items))
            },
            is_nullable,
        );
        let array = list_estimate_array(&field, 49, false).slice(1, 48);
        check_nested_estimates(
            field,
            array,
            encoding,
            &[0..2, 5..10, 14..20, 31..48],
            NestedEstimateCase::StructuralFixedSizeList {
                has_continuations: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::plain(0, false)]
    #[case::struct_ancestors(8, false)]
    #[case::list_ancestors(8, true)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_structural_fsl_small_buffers(
        #[case] depth: usize,
        #[case] has_list_layers: bool,
        #[values(1, 3)] dimension: i32,
        #[values(false, true)] is_nullable: bool,
        #[values(false, true)] is_large: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        // A Boolean-only Struct exposes bitmap allocations that a wide sibling
        // could otherwise hide in the complete-chunk bound.
        let fields = vec![list_estimate_field("value", DataType::Boolean, is_nullable)].into();
        let mut child = list_estimate_field(
            "items",
            DataType::FixedSizeList(
                Arc::new(list_estimate_field(
                    "item",
                    DataType::Struct(fields),
                    is_nullable,
                )),
                dimension,
            ),
            is_nullable,
        );
        // Keep both Boolean values after discarding the first, null item so
        // the current writer selects MiniBlock/Chunked rather than Constant.
        let mut values = list_estimate_array(&child, 4, false);
        for _ in 0..depth {
            let nulls = Some(NullBuffer::from(vec![false, true, true, true]));
            values = if has_list_layers {
                Arc::new(ListArray::new(
                    Arc::new(child),
                    OffsetBuffer::new(vec![0_i32, 1, 2, 3, 4].into()),
                    values,
                    nulls,
                ))
            } else {
                Arc::new(StructArray::new(vec![child].into(), vec![values], nulls))
            };
            child = list_estimate_field("items", values.data_type().clone(), true);
        }
        let array: ArrayRef = if is_large {
            Arc::new(LargeListArray::new(
                Arc::new(child),
                OffsetBuffer::new(vec![0_i64, 4].into()),
                values,
                None,
            ))
        } else {
            Arc::new(ListArray::new(
                Arc::new(child),
                OffsetBuffer::new(vec![0_i32, 4].into()),
                values,
                None,
            ))
        };
        check_nested_estimates(
            list_estimate_field("lists", array.data_type().clone(), false),
            array,
            encoding,
            &[0..1],
            NestedEstimateCase::StructuralFixedSizeList {
                has_continuations: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::single_row(true)]
    #[case::disjoint_ranges(false)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_structural_fsl_continuation(
        #[case] is_single_row: bool,
        #[values(false, true)] is_large: bool,
        #[values(false, true)] is_nullable: bool,
        #[values((TestEncoding::StructuralU32, false), (TestEncoding::StructuralSparse, false), (TestEncoding::StructuralSparse, true))]
        layout: (TestEncoding, bool),
        #[values(false, true)] retained: bool,
    ) {
        let dictionary = |values| {
            if retained {
                DataType::Dictionary(Box::new(DataType::UInt64), Box::new(values))
            } else {
                values
            }
        };
        let fields = vec![
            list_estimate_field("number", dictionary(DataType::Int32), false),
            list_estimate_field("value", dictionary(DataType::Utf8), is_nullable),
        ]
        .into();
        let items = Arc::new(list_estimate_field(
            "items",
            DataType::FixedSizeList(
                Arc::new(list_estimate_field(
                    "item",
                    DataType::Struct(fields),
                    is_nullable,
                )),
                3,
            ),
            is_nullable,
        ));
        let mut field = list_estimate_field(
            "lists",
            if is_large {
                DataType::LargeList(items)
            } else {
                DataType::List(items)
            },
            is_nullable,
        );
        field.metadata_mut().insert(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            if layout.1 {
                STRUCTURAL_ENCODING_SPARSE
            } else {
                STRUCTURAL_ENCODING_MINIBLOCK
            }
            .to_owned(),
        );
        let array = list_estimate_array(&field, 48, true);
        let (array, ranges) = if is_single_row {
            (array.slice(7, 1), vec![0..1])
        } else {
            (array, vec![0..2, 6..10, 14..20, 31..48])
        };
        check_nested_estimates(
            field,
            array,
            layout.0,
            &ranges,
            if retained {
                NestedEstimateCase::RetainedDictionary {
                    has_continuations: true,
                    drain_together: false,
                }
            } else {
                NestedEstimateCase::StructuralFixedSizeList {
                    has_continuations: true,
                }
            },
        )
        .await;
    }

    #[tokio::test]
    async fn masked_fsl_dictionary_does_not_consume_a_key_across_pages() {
        let values: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..128).map(|i| format!("value-{i}")),
        ));
        let keys = Int8Array::from_iter_values(0..=127);
        let dictionary = DictionaryArray::new(keys, values);
        let child = StructArray::from(vec![(
            Arc::new(Field::new("x", dictionary.data_type().clone(), false)),
            Arc::new(dictionary) as ArrayRef,
        )]);
        let item = Arc::new(Field::new("item", child.data_type().clone(), false));
        let field = Field::new("vectors", DataType::FixedSizeList(item.clone(), 2), true)
            .with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]));
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        for masked in [true, false] {
            let vectors = FixedSizeListArray::new(
                item.clone(),
                2,
                Arc::new(child.clone()),
                masked.then(|| NullBuffer::from_iter((0..64).map(|i| i != 0))),
            );
            let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
            let encoded = encode_batch(
                &batch,
                Arc::new(Schema::try_from(schema.as_ref()).unwrap()),
                test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap();
            load_struct_pages(&mut decoder, &encoded, &[0..if masked { 1 } else { 64 }]).await;
        }
        let decoded = decoder.drain(65).unwrap().decode().unwrap().array;
        decoded.to_data().validate_full().unwrap();
        let vectors = decoded.as_struct().column(0).as_fixed_size_list();
        assert!(vectors.is_null(0));
        assert_eq!(vectors.null_count(), 1);
        assert_eq!(vectors.values().null_count(), 0);
        assert_eq!(vectors.values().as_struct().column(0).null_count(), 0);
        assert_eq!(vectors.values().slice(2, 128).as_struct(), &child);
    }

    #[tokio::test]
    async fn sparse_null_fsl_with_valid_struct_children() {
        let child = StructArray::from(vec![(
            Arc::new(Field::new("x", DataType::Int32, false)),
            Arc::new(Int32Array::from_iter_values(0..6)) as ArrayRef,
        )]);
        let vectors = FixedSizeListArray::new(
            Arc::new(Field::new("item", child.data_type().clone(), false)),
            2,
            Arc::new(child),
            Some(NullBuffer::from(vec![false, true, true])),
        );
        let lists = ListArray::new(
            Arc::new(Field::new("item", vectors.data_type().clone(), true)),
            OffsetBuffer::new(vec![0_i32, 1, 3].into()),
            Arc::new(vectors),
            None,
        );
        let field =
            Field::new("lists", lists.data_type().clone(), false).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]));
        check_nested_estimates(
            field,
            Arc::new(lists),
            TestEncoding::StructuralSparse,
            &[0..1],
            NestedEstimateCase::StructuralFixedSizeList {
                has_continuations: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::null_items(&[0..1])]
    #[case::empty_and_null_lists(&[1..3])]
    #[case::all_rows(&[0..4])]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_fsl_null_selection(
        #[case] ranges: &[Range<u64>],
        #[values(DataType::Int32, DataType::Boolean)] leaf_type: DataType,
        #[values(false, true)] has_struct_items: bool,
        #[values(false, true)] is_large: bool,
        #[values(false, true)] is_child_nullable: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let leaf_type = if has_struct_items {
            DataType::Struct(
                vec![list_estimate_field("value", leaf_type, is_child_nullable)].into(),
            )
        } else {
            leaf_type
        };
        let items = Arc::new(list_estimate_field(
            "items",
            DataType::FixedSizeList(
                Arc::new(list_estimate_field("value", leaf_type, is_child_nullable)),
                3,
            ),
            true,
        ));
        let nulls = arrow_array::new_null_array(items.data_type(), 9);
        let populated = list_estimate_array(&items, 23, false);
        let values = arrow_select::concat::concat(&[nulls.as_ref(), populated.as_ref()]).unwrap();
        let validity = Some(NullBuffer::from(vec![true, true, false, true]));
        let array: ArrayRef = if is_large {
            Arc::new(LargeListArray::new(
                items,
                OffsetBuffer::new(vec![0_i64, 9, 9, 16, 32].into()),
                values,
                validity,
            ))
        } else {
            Arc::new(ListArray::new(
                items,
                OffsetBuffer::new(vec![0_i32, 9, 9, 16, 32].into()),
                values,
                validity,
            ))
        };
        // The selected rows may be all null/empty, but the page must contain
        // ordinary MiniBlock values rather than a separate all-null layout.
        array.to_data().validate_full().unwrap();
        check_nested_estimates(
            list_estimate_field("lists", array.data_type().clone(), true),
            array,
            encoding,
            ranges,
            if has_struct_items {
                NestedEstimateCase::StructuralFixedSizeList {
                    has_continuations: false,
                }
            } else {
                NestedEstimateCase::List {
                    has_continuations: false,
                    has_dictionary: false,
                }
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_fsl_small_buffers(
        #[values(1, 4, 8)] depth: usize,
        #[values(DataType::Int32, DataType::Boolean)] leaf_type: DataType,
        #[values(false, true)] is_large: bool,
    ) {
        let mut items = list_estimate_field("value", leaf_type, true);
        for _ in 0..depth {
            items = list_estimate_field("items", DataType::FixedSizeList(Arc::new(items), 1), true);
        }
        let values = list_estimate_array(&items, 3, false);
        let items = Arc::new(items);
        let array: ArrayRef = if is_large {
            Arc::new(LargeListArray::new(
                items,
                OffsetBuffer::new(vec![0_i64, 3].into()),
                values,
                None,
            ))
        } else {
            Arc::new(ListArray::new(
                items,
                OffsetBuffer::new(vec![0_i32, 3].into()),
                values,
                None,
            ))
        };
        check_nested_estimates(
            list_estimate_field("lists", array.data_type().clone(), false),
            array,
            TestEncoding::StructuralSparse,
            &[0..1],
            NestedEstimateCase::List {
                has_continuations: false,
                has_dictionary: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::ordinary(&[8], DictionaryListShape::Ordinary)]
    #[case::nested_fsl(&[3, 4], DictionaryListShape::Ordinary)]
    #[case::nested_lists(&[8], DictionaryListShape::Nested)]
    #[case::nullable_ancestor(&[3, 4], DictionaryListShape::NullableParent)]
    #[case::continuation(&[8], DictionaryListShape::Continuation)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_expanded_fsl_dictionary(
        #[case] dimensions: &[i32],
        #[case] shape: DictionaryListShape,
        #[values(DataType::Int8, DataType::Int64, DataType::Decimal128(18, 0))] leaf_type: DataType,
        #[values(false, true)] is_large: bool,
        #[values(false, true)] is_nullable: bool,
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_SPARSE)] layout: &str,
    ) {
        let has_continuations = matches!(shape, DictionaryListShape::Continuation);
        let has_nested_lists = matches!(shape, DictionaryListShape::Nested);
        let has_nullable_ancestor = matches!(shape, DictionaryListShape::NullableParent);
        let mut list_layers = Vec::new();
        let mut rows = 48;
        for depth in 0..if has_nested_lists { 2 } else { 1 } {
            let mut offsets = vec![0_i64];
            for row in 0..rows {
                let length = if row % 8 == 0 || is_nullable && row % 11 == 0 {
                    0
                } else if has_continuations && depth == 0 && row == 7 {
                    8193
                } else {
                    4
                };
                offsets.push(offsets.last().unwrap() + length);
            }
            let nulls = is_nullable.then(|| NullBuffer::from_iter((0..rows).map(|i| i % 11 != 0)));
            rows = *offsets.last().unwrap() as usize;
            list_layers.push((offsets, nulls));
        }
        let scalars_per_item = dimensions.iter().map(|&n| n as usize).product::<usize>();
        let scalars = Int64Array::from_iter((0..rows * scalars_per_item).map(|i| {
            let row = i / scalars_per_item;
            let item = i % scalars_per_item;
            // Two vector values, one with all-null children when nullable.
            (!is_nullable || row % 2 != 0).then_some(((row % 2) * 101 + item) as i64)
        }));
        let mut array = arrow_cast::cast(&scalars, &leaf_type).unwrap();
        for &dimension in dimensions.iter().rev() {
            let nulls = is_nullable.then(|| {
                NullBuffer::from_iter((0..array.len() / dimension as usize).map(|i| i % 11 != 0))
            });
            array = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", array.data_type().clone(), is_nullable)),
                dimension,
                array,
                nulls,
            ));
        }
        let mut field = Field::new("items", array.data_type().clone(), is_nullable).with_metadata(
            HashMap::from([
                (COMPRESSION_META_KEY.to_owned(), "none".to_owned()),
                (DICT_DIVISOR_META_KEY.to_owned(), "1".to_owned()),
            ]),
        );
        for (depth, (offsets, nulls)) in list_layers.into_iter().enumerate().rev() {
            array = if is_large ^ (depth % 2 != 0) {
                Arc::new(LargeListArray::new(
                    Arc::new(field),
                    OffsetBuffer::new(offsets.into()),
                    array,
                    nulls,
                ))
            } else {
                Arc::new(ListArray::new(
                    Arc::new(field),
                    OffsetBuffer::new(
                        offsets
                            .into_iter()
                            .map(|n| n as i32)
                            .collect::<Vec<_>>()
                            .into(),
                    ),
                    array,
                    nulls,
                ))
            };
            field = Field::new("lists", array.data_type().clone(), is_nullable);
        }
        if has_nullable_ancestor {
            let nulls = NullBuffer::from_iter((0..array.len()).map(|i| i % 11 != 0));
            array = Arc::new(StructArray::new(
                vec![field].into(),
                vec![array],
                Some(nulls),
            ));
            field = Field::new("parent", array.data_type().clone(), true);
        }
        field
            .metadata_mut()
            .insert(STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned());
        let (array, ranges) = if has_continuations {
            (array.slice(7, 1), vec![0..1])
        } else {
            (array, vec![0..2, 5..10, 14..20, 31..48])
        };
        check_nested_estimates(
            field,
            array,
            TestEncoding::StructuralSparse,
            &ranges,
            NestedEstimateCase::List {
                has_continuations,
                has_dictionary: true,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::dictionary_then_plain([Some(true), Some(false)])]
    #[case::plain_then_dictionary([Some(false), Some(true)])]
    #[case::different_dictionaries([Some(true), Some(true)])]
    #[case::dictionary_then_empty([Some(true), None])]
    #[case::empty_then_dictionary([None, Some(true)])]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_expanded_fsl_dictionary_mixed_pages(
        #[case] dictionaries: [Option<bool>; 2],
        #[values(false, true)] is_large: bool,
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_SPARSE)] layout: &str,
    ) {
        let mut pages = Vec::new();
        let mut batches = Vec::new();
        for (page_index, dictionary) in dictionaries.into_iter().enumerate() {
            let has_values = dictionary.is_some();
            let has_dictionary = dictionary == Some(true);
            let items_per_list = if has_values { 24 } else { 0 };
            // Keep over 100 materialized FSL items after parent nulls so the
            // current writer considers dictionary encoding on both pages.
            let values = Int32Array::from_iter((0..8 * items_per_list * 64).map(|i| {
                let value = if has_dictionary { i % 128 } else { i };
                (page_index == 0 || i % 17 != 0).then_some((page_index * 10_000 + value) as i32)
            }));
            let values = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", DataType::Int32, true)),
                64,
                Arc::new(values),
                None,
            ));
            let items = Arc::new(
                Field::new("items", values.data_type().clone(), false).with_metadata(
                    HashMap::from([
                        (COMPRESSION_META_KEY.to_owned(), "none".to_owned()),
                        (DICT_DIVISOR_META_KEY.to_owned(), "1".to_owned()),
                    ]),
                ),
            );
            let nulls = (page_index != 0)
                .then(|| NullBuffer::from(vec![true, false, true, true, false, true, true, true]));
            let array: ArrayRef = if is_large {
                Arc::new(LargeListArray::new(
                    items,
                    OffsetBuffer::new(
                        (0_i64..=8)
                            .map(|i| i * items_per_list as i64)
                            .collect::<Vec<_>>()
                            .into(),
                    ),
                    values,
                    nulls,
                ))
            } else {
                Arc::new(ListArray::new(
                    items,
                    OffsetBuffer::new(
                        (0_i32..=8)
                            .map(|i| i * items_per_list as i32)
                            .collect::<Vec<_>>()
                            .into(),
                    ),
                    values,
                    nulls,
                ))
            };
            let field = Field::new("lists", array.data_type().clone(), true).with_metadata(
                HashMap::from([(STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned())]),
            );
            let batch =
                RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
            let encoded = encode_batch(
                &batch,
                Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
                test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap();
            for column in &encoded.page_table {
                for page in column.page_infos.iter() {
                    let PageEncoding::Planar(page) = &page.encoding else {
                        panic!("expected Planar page")
                    };
                    assert_eq!(
                        matches!(
                            page.structure.as_ref().unwrap().codec,
                            Some(pb23::structural_plane::Codec::Sparse(_))
                        ),
                        layout == STRUCTURAL_ENCODING_SPARSE || !has_values
                    );
                    match page.values.as_ref().unwrap().codec.as_ref().unwrap() {
                        pb23::value_plane::Codec::Chunked(values) => {
                            assert!(has_values);
                            assert_eq!(values.dictionary.is_some(), has_dictionary);
                        }
                        pb23::value_plane::Codec::Zipped(_) => {
                            assert_eq!(layout, STRUCTURAL_ENCODING_SPARSE);
                            assert!(!has_dictionary);
                        }
                        pb23::value_plane::Codec::None(_) => assert!(!has_values),
                        other => panic!("unexpected FSL value plane: {other:?}"),
                    }
                }
            }
            let stored_schema = Arc::new(ArrowSchema::from(encoded.schema.as_ref()));
            let expected =
                arrow_cast::cast(batch.column(0), stored_schema.field(0).data_type()).unwrap();
            batches.push(RecordBatch::try_new(stored_schema, vec![expected]).unwrap());
            pages.push(encoded);
        }
        let schema = batches[0].schema();
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let mut ordinary =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let ranges = [0..2, 3..5, 6..8];
        let mut selected = Vec::new();
        for (page, batch) in pages.iter().zip(&batches) {
            load_struct_pages(&mut decoder, page, &ranges).await;
            load_struct_pages(&mut ordinary, page, &ranges).await;
            selected.extend(ranges.iter().map(|range| {
                batch.slice(range.start as usize, (range.end - range.start) as usize)
            }));
        }
        let expected = arrow_select::concat::concat_batches(&schema, &selected).unwrap();
        let decoded = ordinary.drain(12).unwrap().decode().unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), expected);
        let mut start = 0;
        // The second drain crosses pages after a partial drain of the first.
        for count in [1, 6, 5] {
            assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let planned = decoder.plan_decoded_bytes(12 - start).unwrap();
            assert_eq!(decoder.plan_decoded_bytes(12 - start).unwrap(), planned);
            let direct = decoder.decoded_bytes(count).unwrap();
            let decoded = decoder.drain(count).unwrap().decode().unwrap();
            assert_eq!(
                RecordBatch::from(decoded.array.as_struct()),
                expected.slice(start as usize, count as usize)
            );
            let retained = decoded.array.get_buffer_memory_size() as u64;
            let candidate = CANDIDATE_BATCH_SIZES
                .iter()
                .position(|&rows| u64::from(rows) >= count)
                .unwrap();
            assert!(direct >= retained, "planned {direct}, retained {retained}");
            assert!(planned[candidate] >= retained);
            start += count;
        }
    }

    #[rstest::rstest]
    #[case::empty_prefix(false, &[0..2])]
    #[case::empty_tail(false, &[1..3])]
    #[case::empty_only(false, &[0..1])]
    #[case::nested_empty(true, &[0..1])]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_expanded_fsl_dictionary_empty(
        #[case] nested_empty: bool,
        #[case] ranges: &[Range<u64>],
        #[values(false, true)] is_large: bool,
        #[values(false, true)] is_nullable: bool,
    ) {
        let values = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Int32, false)),
            3,
            Arc::new(Int32Array::from_iter_values((0..128 * 3).map(|i| i % 6))),
            None,
        ));
        let item = Arc::new(
            Field::new("items", values.data_type().clone(), false).with_metadata(HashMap::from([
                (COMPRESSION_META_KEY.to_owned(), "none".to_owned()),
                (DICT_DIVISOR_META_KEY.to_owned(), "1".to_owned()),
            ])),
        );
        let offsets = if nested_empty {
            let mut offsets = vec![0_i64; 130];
            offsets.push(128);
            offsets
        } else {
            vec![0, 0, 128, 128]
        };
        let nulls = is_nullable
            .then(|| NullBuffer::from_iter((0..offsets.len() - 1).map(|i| i == 129 || i % 3 != 0)));
        let mut array: ArrayRef = if is_large {
            Arc::new(LargeListArray::new(
                item,
                OffsetBuffer::new(offsets.into()),
                values,
                nulls,
            ))
        } else {
            Arc::new(ListArray::new(
                item,
                OffsetBuffer::new(
                    offsets
                        .into_iter()
                        .map(|n| n as i32)
                        .collect::<Vec<_>>()
                        .into(),
                ),
                values,
                nulls,
            ))
        };
        if nested_empty {
            // The selected parent has 129 empty/null lists and no FSL slots;
            // the unselected parent keeps a real dictionary on the page.
            array = Arc::new(ListArray::new(
                Arc::new(Field::new("items", array.data_type().clone(), is_nullable)),
                OffsetBuffer::new(vec![0_i32, 129, 130].into()),
                array,
                None,
            ));
        }
        let field = Field::new("lists", array.data_type().clone(), is_nullable).with_metadata(
            HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_owned(),
                STRUCTURAL_ENCODING_SPARSE.to_owned(),
            )]),
        );
        check_nested_estimates(
            field,
            array,
            TestEncoding::StructuralSparse,
            ranges,
            NestedEstimateCase::List {
                has_continuations: false,
                has_dictionary: true,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::ordinary(false, false)]
    #[case::nullable_parent(false, true)]
    #[case::continuation(true, false)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_retained_dictionary(
        #[case] has_continuations: bool,
        #[case] has_nullable_parent: bool,
        #[values(
            DataType::Int32,
            DataType::Boolean,
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Binary,
            DataType::LargeBinary
        )]
        value_type: DataType,
        #[values(DataType::Int8, DataType::UInt64)] key_type: DataType,
        #[values(false, true)] is_large: bool,
        #[values(false, true)] is_nullable: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let child = Arc::new(list_estimate_field(
            "items",
            DataType::Dictionary(Box::new(key_type), Box::new(value_type)),
            is_nullable,
        ));
        let field = list_estimate_field(
            "lists",
            if is_large {
                DataType::LargeList(child)
            } else {
                DataType::List(child)
            },
            is_nullable,
        );
        let field = if has_nullable_parent {
            Field::new(
                "parent",
                DataType::Struct(vec![field.with_nullable(false)].into()),
                is_nullable,
            )
        } else {
            field
        };
        let array = list_estimate_array(&field, 48, has_continuations);
        let (array, ranges) = if has_continuations {
            (array.slice(7, 1), vec![0..1])
        } else {
            (array, vec![0..2, 5..10, 14..20, 31..48])
        };
        check_nested_estimates(
            field,
            array,
            encoding,
            &ranges,
            NestedEstimateCase::RetainedDictionary {
                has_continuations,
                drain_together: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_retained_dictionary_small_buffers(
        #[values(DataType::Boolean, DataType::Utf8, DataType::Int32)] value_type: DataType,
        #[values(DataType::Int8, DataType::UInt64)] key_type: DataType,
        #[values(false, true)] is_large: bool,
        #[values(2, 3)] items: usize,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let child = Arc::new(list_estimate_field(
            "items",
            DataType::Dictionary(Box::new(key_type), Box::new(value_type)),
            true,
        ));
        let values = list_estimate_array(&child, items, false);
        let array: ArrayRef = if is_large {
            Arc::new(LargeListArray::new(
                child,
                OffsetBuffer::new(vec![0_i64, items as i64].into()),
                values,
                None,
            ))
        } else {
            Arc::new(ListArray::new(
                child,
                OffsetBuffer::new(vec![0_i32, items as i32].into()),
                values,
                None,
            ))
        };
        check_nested_estimates(
            list_estimate_field("lists", array.data_type().clone(), true),
            array,
            encoding,
            &[0..1],
            NestedEstimateCase::RetainedDictionary {
                has_continuations: false,
                drain_together: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::different([3, 5], usize::MAX, false)]
    #[case::key_capacity([64, 64], usize::MAX, false)]
    #[case::key_overflow([64, 65], usize::MAX, true)]
    #[case::unused_entries([100, 100], 2, false)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_retained_dictionary_cross_page(
        #[case] dictionary_lengths: [usize; 2],
        #[case] referenced: usize,
        #[case] exceeds_capacity: bool,
        #[values(DataType::Int32, DataType::Utf8)] value_type: DataType,
        #[values(false, true)] is_large: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let child = Arc::new(list_estimate_field(
            "items",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(value_type.clone())),
            true,
        ));
        let field = Field::new(
            "lists",
            if is_large {
                DataType::LargeList(child.clone())
            } else {
                DataType::List(child.clone())
            },
            true,
        )
        .with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
        )]));
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let mut expected = Vec::new();
        for (page_index, length) in dictionary_lengths.into_iter().enumerate() {
            let values = Int32Array::from(
                (0..length)
                    .map(|i| (page_index * 200 + i) as i32)
                    .collect::<Vec<_>>(),
            );
            let values = arrow_cast::cast(&values, &value_type).unwrap();
            let count = length.min(referenced);
            let keys = Int32Array::from(
                (0..count)
                    .map(|i| Some(i as i32))
                    .chain([None])
                    .collect::<Vec<_>>(),
            );
            let items =
                arrow_cast::cast(&DictionaryArray::new(keys, values), child.data_type()).unwrap();
            // An empty row permits a partial drain before the cross-page drain.
            let array: ArrayRef = if is_large {
                Arc::new(LargeListArray::new(
                    child.clone(),
                    OffsetBuffer::new(vec![0_i64, 0, count as i64, count as i64 + 1].into()),
                    items,
                    None,
                ))
            } else {
                Arc::new(ListArray::new(
                    child.clone(),
                    OffsetBuffer::new(vec![0_i32, 0, count as i32, count as i32 + 1].into()),
                    items,
                    None,
                ))
            };
            let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
            let encoded = encode_batch(
                &batch,
                Arc::new(Schema::try_from(schema.as_ref()).unwrap()),
                test_encoding_strategy(encoding).as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap();
            for column in &encoded.page_table {
                for page in column.page_infos.iter() {
                    let has_dictionary = match &page.encoding {
                        PageEncoding::Structural(page) => match page.layout.as_ref().unwrap() {
                            metadata::page_layout::Layout::MiniBlockLayout(page) => {
                                page.dictionary.is_some()
                            }
                            other => panic!("expected MiniBlock: {other:?}"),
                        },
                        PageEncoding::Planar(page) => {
                            match page.values.as_ref().unwrap().codec.as_ref().unwrap() {
                                pb23::value_plane::Codec::Chunked(page) => {
                                    page.dictionary.is_some()
                                }
                                other => panic!("expected Chunked: {other:?}"),
                            }
                        }
                        other => panic!("unexpected page: {other:?}"),
                    };
                    assert!(has_dictionary);
                }
            }
            load_struct_pages(&mut decoder, &encoded, &[0..3]).await;
            expected.push(batch);
        }
        let first_bound = decoder.decoded_bytes(1).unwrap();
        let first = decoder.drain(1).unwrap().decode().unwrap();
        assert_eq!(
            RecordBatch::from(first.array.as_struct()),
            expected[0].slice(0, 1)
        );
        assert!(first_bound >= logical_buffer_bytes(&first.array.to_data()));
        let planned = decoder.plan_decoded_bytes(5).unwrap();
        assert_eq!(decoder.plan_decoded_bytes(5).unwrap(), planned);
        let direct = decoder.decoded_bytes(5).unwrap();
        let result = decoder.drain(5).unwrap().decode();
        if exceeds_capacity {
            let error = result
                .err()
                .expect("the combined dictionary must exceed Int8 capacity");
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(
                error
                    .to_string()
                    .contains("could not merge the dictionaries"),
                "{error}"
            );
        } else {
            let decoded = result.unwrap();
            let batch = RecordBatch::from(decoded.array.as_struct());
            assert_eq!(batch.schema(), schema);
            assert_eq!(batch.slice(0, 2), expected[0].slice(1, 2));
            assert_eq!(batch.slice(2, 3), expected[1]);
            let actual = logical_buffer_bytes(&decoded.array.to_data());
            assert!(direct >= actual, "planned {direct}, decoded {actual}");
            assert!(planned[2] >= actual);
            assert!(decoded.array.get_buffer_memory_size() as u64 <= 2 * direct + 64);
        }
    }

    #[rstest::rstest]
    #[case::null_keys(&[0..1])]
    #[case::empty_null_lists(&[1..3])]
    #[case::all(&[0..4])]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_retained_dictionary_null_selection(
        #[case] ranges: &[Range<u64>],
        #[values(DataType::Boolean, DataType::Utf8, DataType::Int32)] value_type: DataType,
        #[values(false, true)] is_large: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let child = Arc::new(list_estimate_field(
            "items",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(value_type)),
            true,
        ));
        let values = list_estimate_array(&child, 32, false);
        let nulls = Some(NullBuffer::from(vec![true, true, false, true]));
        let array: ArrayRef = if is_large {
            Arc::new(LargeListArray::new(
                child,
                OffsetBuffer::new(vec![0_i64, 1, 1, 1, 32].into()),
                values,
                nulls,
            ))
        } else {
            Arc::new(ListArray::new(
                child,
                OffsetBuffer::new(vec![0_i32, 1, 1, 1, 32].into()),
                values,
                nulls,
            ))
        };
        check_nested_estimates(
            list_estimate_field("lists", array.data_type().clone(), true),
            array,
            encoding,
            ranges,
            NestedEstimateCase::RetainedDictionary {
                has_continuations: false,
                drain_together: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_retained_dictionary_all_null_page(
        #[values(false, true)] is_large: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let child = Arc::new(list_estimate_field(
            "items",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            true,
        ));
        let values = arrow_array::new_null_array(child.data_type(), 32);
        let array: ArrayRef = if is_large {
            Arc::new(LargeListArray::new(
                child,
                OffsetBuffer::new((0_i64..=32).collect::<Vec<_>>().into()),
                values,
                None,
            ))
        } else {
            Arc::new(ListArray::new(
                child,
                OffsetBuffer::new((0_i32..=32).collect::<Vec<_>>().into()),
                values,
                None,
            ))
        };
        let field = Field::new("lists", array.data_type().clone(), true);
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(encoding).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..32]).await;
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
        let estimates = decoder.plan_decoded_bytes(32).unwrap();
        assert_eq!(estimates, decoder.plan_decoded_bytes(32).unwrap());
        let decoded = decoder.drain(32).unwrap().decode().unwrap();
        assert!(decoder.data_type() == decoded.array.data_type());
        assert!(estimates[7] >= decoded.array.get_buffer_memory_size() as u64);
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), batch);
    }

    #[rstest::rstest]
    #[case::structs(false)]
    #[case::lists(true)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_retained_dictionary_nested_bitmaps(
        #[case] has_list_layers: bool,
        #[values(1, 4, 8)] depth: usize,
        #[values(DataType::Boolean, DataType::Int32)] value_type: DataType,
        #[values(false, true)] is_large: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let mut child = list_estimate_field(
            "items",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(value_type)),
            true,
        );
        let mut values = list_estimate_array(&child, 3, false);
        for _ in 0..depth {
            let nulls = Some(NullBuffer::from(vec![false, true, true]));
            values = if has_list_layers {
                Arc::new(ListArray::new(
                    Arc::new(child),
                    OffsetBuffer::new(vec![0_i32, 1, 2, 3].into()),
                    values,
                    nulls,
                ))
            } else {
                Arc::new(StructArray::new(vec![child].into(), vec![values], nulls))
            };
            child = list_estimate_field("items", values.data_type().clone(), true);
        }
        let array: ArrayRef = if is_large {
            Arc::new(LargeListArray::new(
                Arc::new(child),
                OffsetBuffer::new(vec![0_i64, 3].into()),
                values,
                None,
            ))
        } else {
            Arc::new(ListArray::new(
                Arc::new(child),
                OffsetBuffer::new(vec![0_i32, 3].into()),
                values,
                None,
            ))
        };
        check_nested_estimates(
            list_estimate_field("lists", array.data_type().clone(), true),
            array,
            encoding,
            &[0..1],
            NestedEstimateCase::RetainedDictionary {
                has_continuations: false,
                drain_together: true,
            },
        )
        .await;
    }

    enum DictionaryListShape {
        Ordinary,
        Nested,
        NullableParent,
        StructItems,
        Continuation,
        SingleRow,
    }

    #[rstest::rstest]
    #[case::ordinary(DictionaryListShape::Ordinary)]
    #[case::nested(DictionaryListShape::Nested)]
    #[case::struct_items(DictionaryListShape::StructItems)]
    #[case::continuation(DictionaryListShape::Continuation)]
    #[case::single_row(DictionaryListShape::SingleRow)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_dictionary(
        #[case] shape: DictionaryListShape,
        #[values(
            DataType::Int64,
            DataType::Decimal128(20, 0),
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Binary,
            DataType::LargeBinary
        )]
        leaf_type: DataType,
        #[values(false, true)] is_large_outer: bool,
        #[values(false, true)] is_nullable: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let depth: usize = if matches!(shape, DictionaryListShape::Ordinary) {
            1
        } else {
            2
        };
        let has_struct_items = matches!(shape, DictionaryListShape::StructItems);
        let has_continuations = matches!(
            shape,
            DictionaryListShape::Continuation | DictionaryListShape::SingleRow
        );
        let is_single_row = matches!(shape, DictionaryListShape::SingleRow);
        let mut field = list_estimate_field("value", leaf_type, is_nullable && !has_struct_items);
        field
            .metadata_mut()
            .insert(DICT_DIVISOR_META_KEY.to_string(), "1".to_string());
        if has_struct_items {
            field = Field::new("item", DataType::Struct(vec![field].into()), is_nullable);
        }
        for level in 0..depth {
            let child = Arc::new(field);
            let is_large = is_large_outer ^ !(depth - level - 1).is_multiple_of(2);
            field = Field::new(
                "lists",
                if is_large {
                    DataType::LargeList(child)
                } else {
                    DataType::List(child)
                },
                is_nullable,
            );
        }
        // Inherited parent validity also reaches a declared non-nullable list.
        field = Field::new(
            "parent",
            DataType::Struct(vec![field.with_nullable(false)].into()),
            is_nullable,
        );
        let array = list_estimate_array(&field, 128, has_continuations);
        let (array, ranges) = if is_single_row {
            (array.slice(7, 1), vec![0..1])
        } else {
            (array, vec![0..3, 6..10, 14..20, 31..128])
        };
        check_nested_estimates(
            field,
            array,
            encoding,
            &ranges,
            NestedEstimateCase::List {
                has_continuations,
                has_dictionary: true,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::empty(&[0..1])]
    #[case::values(&[1..2])]
    #[case::both(&[0..2])]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_dictionary_empty_inner(
        #[case] ranges: &[Range<u64>],
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let mut leaf = list_estimate_field("value", DataType::Utf8, true);
        leaf.metadata_mut()
            .insert(DICT_DIVISOR_META_KEY.to_string(), "1".to_string());
        let mut offsets = vec![0_i64; 1001];
        offsets.extend(1..=256);
        let values = StringArray::from_iter((0..256).map(|i| {
            (i % 7 != 0).then_some(if i % 2 == 0 {
                "short"
            } else {
                "a much longer dictionary entry"
            })
        }));
        let inner = LargeListArray::new(
            Arc::new(leaf),
            OffsetBuffer::new(offsets.into()),
            Arc::new(values),
            Some(NullBuffer::from_iter(
                (0..1256).map(|i| i >= 1000 || i % 3 != 0),
            )),
        );
        let outer = ListArray::new(
            Arc::new(Field::new("items", inner.data_type().clone(), true)),
            OffsetBuffer::new(vec![0_i32, 1000, 1256].into()),
            Arc::new(inner),
            None,
        );
        check_nested_estimates(
            Field::new("lists", outer.data_type().clone(), false),
            Arc::new(outer),
            encoding,
            ranges,
            NestedEstimateCase::List {
                has_continuations: false,
                has_dictionary: true,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_continuation(
        #[values(DataType::Int32, DataType::Utf8)] leaf_type: DataType,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
        #[values(false, true)] is_single_row: bool,
    ) {
        let field = list_estimate_field(
            "lists",
            DataType::LargeList(Arc::new(list_estimate_field(
                "items",
                DataType::List(Arc::new(list_estimate_field("value", leaf_type, true))),
                true,
            ))),
            true,
        );
        let array = list_estimate_array(&field, 48, true);
        if is_single_row {
            check_nested_estimates(
                field,
                array.slice(7, 1),
                encoding,
                &[0..1],
                NestedEstimateCase::List {
                    has_continuations: true,
                    has_dictionary: false,
                },
            )
            .await;
        } else {
            check_nested_estimates(
                field,
                array,
                encoding,
                &[0..2, 6..10, 14..20, 31..48],
                NestedEstimateCase::List {
                    has_continuations: true,
                    has_dictionary: false,
                },
            )
            .await;
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_empty_inner(
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let mut offsets = vec![0_i32; 1001];
        offsets.extend([1, 2]);
        let inner = ListArray::new(
            Arc::new(list_estimate_field("value", DataType::Int32, false)),
            OffsetBuffer::new(offsets.into()),
            Arc::new(Int32Array::from(vec![17, 29])),
            Some(NullBuffer::from_iter(
                (0..1002).map(|i| i >= 1000 || i % 3 != 0),
            )),
        );
        let outer = ListArray::new(
            Arc::new(list_estimate_field("item", inner.data_type().clone(), true)),
            OffsetBuffer::new(vec![0_i32, 1002].into()),
            Arc::new(inner),
            None,
        );
        let field = list_estimate_field("lists", outer.data_type().clone(), false);
        check_nested_estimates(
            field,
            Arc::new(outer),
            encoding,
            &[0..1],
            NestedEstimateCase::List {
                has_continuations: false,
                has_dictionary: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::candidates(5, [13, 49, 61, 61, 61, 61, 61, 61])]
    #[case::empty(0, [0; 8])]
    fn test_plan_decoded_bytes_fsl_dimension(
        #[case] rows_remaining: u64,
        #[case] expected: [u64; 8],
    ) {
        let fields = vec![Field::new("value", DataType::Int32, false)].into();
        let field = Field::new(
            "lists",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Struct(fields), false)),
                3,
            ),
            false,
        );
        let decoder = StructuralStructDecoder::new(vec![field].into(), true, true, false).unwrap();
        assert_eq!(
            decoder.plan_decoded_bytes(rows_remaining).unwrap(),
            expected
        );
        assert_eq!(decoder.decoded_bytes(16385).unwrap(), 198669);
    }

    #[test]
    fn test_decoded_bytes_fsl_repeated_parent_requires_loaded_pages() {
        let fields = vec![Field::new("value", DataType::Int32, false)].into();
        let fsl = Field::new(
            "lists",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Struct(fields), false)),
                3,
            ),
            false,
        );
        let list = Field::new("parent", DataType::List(Arc::new(fsl)), false);
        let decoder = StructuralStructDecoder::new(vec![list].into(), true, true, false).unwrap();
        let err = decoder.decoded_bytes(1).unwrap_err();
        assert!(matches!(err, lance_core::Error::NotSupported { .. }));
        assert!(err.to_string().contains("queued pages"));
    }

    #[rstest::rstest]
    #[case::child_rows(DataType::UInt8, u64::MAX, "child row count")]
    #[case::child_bytes(DataType::Int32, u64::MAX / 12 + 1, "byte count")]
    #[case::parent_validity(DataType::UInt8, u64::MAX / 3, "plus validity")]
    fn test_decoded_bytes_fsl_overflow(
        #[case] value_type: DataType,
        #[case] num_rows: u64,
        #[case] message: &str,
    ) {
        let fields = vec![Field::new("value", value_type, false)].into();
        let field = Field::new(
            "lists",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Struct(fields), false)),
                3,
            ),
            false,
        );
        let decoder = StructuralStructDecoder::new(vec![field].into(), true, true, false).unwrap();
        let err = decoder.decoded_bytes(num_rows).unwrap_err();
        assert!(matches!(err, lance_core::Error::NotSupported { .. }));
        assert!(err.to_string().contains(message), "{err}");
    }

    #[tokio::test]
    async fn test_plan_decoded_bytes_fsl_large_child_count() {
        let fields = vec![list_estimate_field("value", DataType::Utf8, false)].into();
        let field = list_estimate_field(
            "lists",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Struct(fields), false)),
                3,
            ),
            false,
        );
        let array = list_estimate_array(&field, 6000, false);
        check_nested_estimates(
            field,
            array,
            TestEncoding::StructuralSparse,
            &[0..6000],
            NestedEstimateCase::FixedSizeList {
                has_page_estimates: true,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::miniblock(TestEncoding::StructuralU32, STRUCTURAL_ENCODING_MINIBLOCK)]
    #[case::dense(TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_MINIBLOCK)]
    #[case::sparse(TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_SPARSE)]
    #[tokio::test]
    async fn test_decoded_bytes_fsl_packed_struct(
        #[case] encoding: TestEncoding,
        #[case] layout: &str,
        #[values(0, 1, 2)] nesting_depth: usize,
        #[values(1, 3)] dimension: i32,
        #[values(false, true)] inherited_nulls: bool,
    ) {
        let fields: Fields = (0..64)
            .map(|i| {
                Field::new(
                    format!("value{i}"),
                    DataType::Int32,
                    layout == STRUCTURAL_ENCODING_SPARSE,
                )
            })
            .collect();
        let mut field = list_estimate_field("packed", DataType::Struct(fields), !inherited_nulls);
        field
            .metadata_mut()
            .insert(PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned());
        for depth in 0..nesting_depth {
            if depth > 0 {
                field = Field::new("nested", DataType::FixedSizeList(Arc::new(field), 5), true);
            }
            field = Field::new(
                "item",
                DataType::Struct(vec![field].into()),
                inherited_nulls,
            );
        }
        field = Field::new(
            "lists",
            DataType::FixedSizeList(Arc::new(field), dimension),
            inherited_nulls,
        );
        field
            .metadata_mut()
            .insert(STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned());
        let array = list_estimate_array(&field, 33, false).slice(1, 32);
        check_nested_estimates(
            field,
            array,
            encoding,
            &[0..7, 11..19, 23..32],
            NestedEstimateCase::PackedStruct {
                repeated: false,
                adaptive: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::plain(None, false)]
    #[case::fsl(Some(3), false)]
    #[case::nested_fsl(Some(3), true)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_packed_struct(
        #[case] dimension: Option<i32>,
        #[case] is_nested: bool,
        #[values(false, true)] large: bool,
        #[values(false, true)] is_nullable: bool,
        #[values(false, true)] has_nullable_parent: bool,
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_SPARSE)] layout: &str,
        #[values(false, true)] unequal_widths: bool,
    ) {
        // Sparse FSL restoration materializes null children before attaching
        // packed validity, so the current reader requires nullable child fields.
        let child_nullable = layout == STRUCTURAL_ENCODING_SPARSE && dimension.is_some();
        let fields: Fields = if unequal_widths {
            (0..8)
                .map(|i| Field::new(format!("small{i}"), DataType::Int8, child_nullable))
                .chain([Field::new(
                    "large",
                    DataType::FixedSizeBinary(1024),
                    child_nullable,
                )])
                .collect()
        } else {
            (0..64)
                .map(|i| Field::new(format!("value{i}"), DataType::Int32, child_nullable))
                .collect()
        };
        let mut field = list_estimate_field("packed", DataType::Struct(fields), is_nullable);
        field
            .metadata_mut()
            .insert(PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned());
        if let Some(dimension) = dimension {
            field = Field::new(
                "fsl",
                DataType::FixedSizeList(Arc::new(field), dimension),
                is_nullable,
            );
        }
        for _ in 0..1 + usize::from(is_nested) {
            let data_type = if large {
                DataType::LargeList(Arc::new(field))
            } else {
                DataType::List(Arc::new(field))
            };
            field = Field::new("lists", data_type, is_nullable);
        }
        if has_nullable_parent {
            field = Field::new("parent", DataType::Struct(vec![field].into()), true);
        }
        field
            .metadata_mut()
            .insert(STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned());
        let array = list_estimate_array(&field, 65, false).slice(1, 64);
        check_nested_estimates(
            field,
            array,
            TestEncoding::StructuralSparse,
            &[0..7, 11..32, 47..64],
            NestedEstimateCase::PackedStruct {
                repeated: true,
                adaptive: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::inner_struct(DataType::Struct(vec![Field::new("value", DataType::Int32, false)].into()))]
    #[case::inner_fsl(DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::Int32, false)),
        3
    ))]
    #[case::nested_struct_fsl(DataType::Struct(vec![Field::new("vector", DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Int32, false)), 3), false)].into()))]
    #[case::wide_fsl(DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::FixedSizeBinary(1024), false)),
        3
    ))]
    #[tokio::test]
    async fn test_plan_decoded_bytes_adaptive_packed_struct(
        #[case] child_type: DataType,
        #[values(false, true)] outer_fsl: bool,
        #[values(false, true)] large: bool,
    ) {
        let mut field = list_estimate_field(
            "packed",
            DataType::Struct(
                vec![
                    Field::new("inner", child_type, false),
                    Field::new("tag", DataType::Int32, false),
                ]
                .into(),
            ),
            false,
        );
        field
            .metadata_mut()
            .insert(PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned());
        if outer_fsl {
            field = Field::new("fsl", DataType::FixedSizeList(Arc::new(field), 3), false);
        }
        field = Field::new(
            "lists",
            if large {
                DataType::LargeList(Arc::new(field))
            } else {
                DataType::List(Arc::new(field))
            },
            false,
        );
        field.metadata_mut().insert(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_SPARSE.to_owned(),
        );
        let array = list_estimate_array(&field, 33, false).slice(1, 32);
        check_nested_estimates(
            field,
            array,
            TestEncoding::StructuralSparse,
            &[0..7, 11..19, 23..32],
            NestedEstimateCase::PackedStruct {
                repeated: true,
                adaptive: true,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::inner_struct(DataType::Struct(vec![Field::new("value", DataType::Int32, false)].into()))]
    #[case::inner_fsl(DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::Int32, false)),
        3
    ))]
    #[tokio::test]
    async fn test_decoded_bytes_adaptive_packed_struct(
        #[case] child_type: DataType,
        #[values(false, true)] nullable_parent: bool,
    ) {
        let mut field = list_estimate_field(
            "packed",
            DataType::Struct(vec![Field::new("inner", child_type, false)].into()),
            false,
        );
        field
            .metadata_mut()
            .insert(PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned());
        field = Field::new("fsl", DataType::FixedSizeList(Arc::new(field), 3), false);
        if nullable_parent {
            field = Field::new("parent", DataType::Struct(vec![field].into()), true);
        }
        field.metadata_mut().insert(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_FULLZIP.to_owned(),
        );
        let array = list_estimate_array(&field, 33, false).slice(1, 32);
        check_nested_estimates(
            field,
            array,
            TestEncoding::StructuralSparse,
            &[0..7, 11..19, 23..32],
            NestedEstimateCase::PackedStruct {
                repeated: false,
                adaptive: true,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::values(false, false)]
    #[case::nullable(true, false)]
    #[case::all_null(true, true)]
    #[tokio::test]
    async fn test_repeated_adaptive_packed_struct_reservations(
        #[case] nullable: bool,
        #[case] all_null: bool,
    ) {
        let rows = 101;
        let values: ArrayRef = if nullable {
            Arc::new(Int32Array::from_iter(
                (0..rows * 3).map(|i| (!all_null && i % 7 != 0).then_some(i as i32)),
            ))
        } else {
            Arc::new(Int32Array::from_iter_values(0..rows as i32 * 3))
        };
        let vector: ArrayRef = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Int32, nullable)),
            3,
            values,
            None,
        ));
        let wide: ArrayRef = Arc::new(FixedSizeBinaryArray::new(
            1024,
            arrow_buffer::Buffer::from(vec![7_u8; rows * 1024]),
            None,
        ));
        let inner_fields: Fields = vec![
            Field::new("wide", wide.data_type().clone(), false),
            Field::new("vector", vector.data_type().clone(), false),
        ]
        .into();
        let inner: ArrayRef = Arc::new(StructArray::new(inner_fields, vec![wide, vector], None));
        let mut fields = vec![Field::new("inner", inner.data_type().clone(), false)];
        let mut columns = vec![inner];
        for i in 0..8 {
            fields.push(Field::new(format!("tag{i}"), DataType::Int8, false));
            columns.push(Arc::new(Int8Array::from(vec![7; rows])));
        }
        let array: ArrayRef = Arc::new(StructArray::new(fields.into(), columns, None));
        let mut field = list_estimate_field("packed", array.data_type().clone(), false);
        field.metadata_mut().extend([
            (PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned()),
            (
                STRUCTURAL_ENCODING_META_KEY.to_owned(),
                STRUCTURAL_ENCODING_FULLZIP.to_owned(),
            ),
        ]);
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        for column in &encoded.page_table {
            for page in column.page_infos.iter() {
                let PageEncoding::Planar(page) = &page.encoding else {
                    panic!("expected Planar");
                };
                let Some(pb23::value_plane::Codec::Zipped(values)) =
                    page.values.as_ref().unwrap().codec.as_ref()
                else {
                    panic!("expected fixed-address packed values");
                };
                let levels = values.levels.as_ref().unwrap();
                assert_eq!((levels.bits_repetition, levels.bits_definition), (0, 0));
                assert_eq!(
                    values.addressing,
                    Some(pb23::zipped_values::Addressing::BitsPerValue(if all_null {
                        8
                    } else if nullable {
                        104
                    } else {
                        96
                    }))
                );
                assert!(matches!(
                    values.compression.as_ref().unwrap().compression,
                    Some(metadata::compressive_encoding::Compression::VariablePackedStruct(_))
                ));
            }
        }
        let schema = Arc::new(ArrowSchema::from(encoded.schema.as_ref()));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![arrow_cast::cast(batch.column(0), schema.field(0).data_type()).unwrap()],
        )
        .unwrap();
        let expected = arrow_select::concat::concat_batches(
            &schema,
            &[batch.slice(0, 99), batch.slice(100, 1)],
        )
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..99, 100..101]).await;
        let ordinary = decoder.drain(100).unwrap().decode().unwrap();
        assert_eq!(RecordBatch::from(ordinary.array.as_struct()), expected);
        load_struct_pages(&mut decoder, &encoded, &[0..99, 100..101]).await;
        let estimate = decoder.decoded_repeated_bytes(100).unwrap();
        assert_eq!(estimate.max_items, 100);
        assert_eq!(decoder.decoded_repeated_bytes(100).unwrap(), estimate);
        let decoded = decoder.drain(100).unwrap().decode().unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), expected);
        let retained = decoded.array.get_buffer_memory_size() as u64;
        assert!(
            estimate.bytes >= retained,
            "planned {}, retained {retained}",
            estimate.bytes
        );
    }

    #[rstest::rstest]
    #[case::binary(DataType::Binary)]
    #[case::large_binary(DataType::LargeBinary)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_packed_struct_offsets(
        #[case] data_type: DataType,
        #[values(false, true)] is_large_list: bool,
    ) {
        // Restoring mostly null Struct slots must not multiply offset capacity
        // by the offset width a second time when rewrapping the binary child.
        let mut values = vec![None; 4096];
        values[17] = Some(b"a".as_slice());
        values[3072] = Some(b"bc".as_slice());
        let nulls = NullBuffer::from_iter(values.iter().map(Option::is_some));
        let child: ArrayRef = match data_type {
            DataType::Binary => Arc::new(BinaryArray::from(values)),
            DataType::LargeBinary => Arc::new(LargeBinaryArray::from(values)),
            _ => unreachable!(),
        };
        let fields: Fields = vec![list_estimate_field("value", data_type, true)].into();
        let values: ArrayRef = Arc::new(StructArray::new(fields.clone(), vec![child], Some(nulls)));
        let mut item = list_estimate_field("packed", DataType::Struct(fields), true);
        item.metadata_mut()
            .insert(PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned());
        let array: ArrayRef = if is_large_list {
            Arc::new(LargeListArray::new(
                Arc::new(item),
                OffsetBuffer::from_lengths([values.len()]),
                values,
                None,
            ))
        } else {
            Arc::new(ListArray::new(
                Arc::new(item),
                OffsetBuffer::from_lengths([values.len()]),
                values,
                None,
            ))
        };
        let field =
            Field::new("lists", array.data_type().clone(), false).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_owned(),
                STRUCTURAL_ENCODING_SPARSE.to_owned(),
            )]));
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(encoded.page_table.len(), 1);
        assert_eq!(encoded.page_table[0].page_infos.len(), 1);
        let PageEncoding::Planar(page) = &encoded.page_table[0].page_infos[0].encoding else {
            panic!("expected Planar");
        };
        assert!(matches!(
            page.structure.as_ref().unwrap().codec,
            Some(pb23::structural_plane::Codec::Sparse(_))
        ));
        let Some(pb23::value_plane::Codec::Zipped(values)) =
            page.values.as_ref().unwrap().codec.as_ref()
        else {
            panic!("expected Zipped packed values");
        };
        assert!(matches!(
            values.compression.as_ref().unwrap().compression,
            Some(metadata::compressive_encoding::Compression::VariablePackedStruct(_))
        ));
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..1]).await;
        let bound = decoder.decoded_bytes(1).unwrap();
        assert_eq!(decoder.decoded_bytes(1).unwrap(), bound);
        let decoded = decoder.drain(1).unwrap().decode().unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), batch);
        let retained = decoded.array.get_buffer_memory_size() as u64;
        assert!(bound >= retained, "planned {bound}, retained {retained}");
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_packed_struct_null_pages(
        #[values(false, true)] large: bool,
        #[values(false, true)] is_fsl: bool,
        #[values(false, true)] adaptive: bool,
    ) {
        let fields: Fields = if adaptive {
            vec![Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Int32, true)), 3),
                true,
            )]
            .into()
        } else {
            (0..8)
                .map(|i| Field::new(format!("value{i}"), DataType::Int32, true))
                .collect()
        };
        let mut item = list_estimate_field("packed", DataType::Struct(fields), true);
        item.metadata_mut()
            .insert(PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned());
        if is_fsl {
            item = Field::new("fsl", DataType::FixedSizeList(Arc::new(item), 3), true);
        }
        let item = Arc::new(item);
        let data_type = if large {
            DataType::LargeList(item.clone())
        } else {
            DataType::List(item.clone())
        };
        let field = Field::new("lists", data_type, true).with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_SPARSE.to_owned(),
        )]));
        let schema = Arc::new(ArrowSchema::new(vec![field.clone()]));
        let populated = list_estimate_array(&field, 8, false);
        let mut planned =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let mut ordinary =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let mut batches = Vec::new();
        for lengths in [Some([3, 0, 1, 2, 0, 3, 1, 2]), None, Some([0; 8])] {
            let array: ArrayRef = if let Some(lengths) = lengths {
                let values = arrow_array::new_null_array(item.data_type(), lengths.iter().sum());
                if large {
                    Arc::new(LargeListArray::new(
                        item.clone(),
                        OffsetBuffer::from_lengths(lengths),
                        values,
                        None,
                    ))
                } else {
                    Arc::new(ListArray::new(
                        item.clone(),
                        OffsetBuffer::from_lengths(lengths),
                        values,
                        None,
                    ))
                }
            } else {
                populated.clone()
            };
            let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
            let encoded = encode_batch(
                &batch,
                Arc::new(Schema::try_from(schema.as_ref()).unwrap()),
                test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap();
            for column in &encoded.page_table {
                for page in column.page_infos.iter() {
                    let PageEncoding::Planar(page) = &page.encoding else {
                        panic!("expected Planar");
                    };
                    assert!(matches!(
                        page.structure.as_ref().unwrap().codec,
                        Some(pb23::structural_plane::Codec::Sparse(_))
                    ));
                    if lengths.is_some() {
                        assert!(matches!(
                            page.values.as_ref().unwrap().codec,
                            Some(pb23::value_plane::Codec::None(_))
                        ));
                    }
                }
            }
            for decoder in [&mut planned, &mut ordinary] {
                load_struct_pages(decoder, &encoded, &[0..8]).await;
            }
            batches.push(batch);
        }
        let expected = arrow_select::concat::concat_batches(&schema, &batches).unwrap();
        let decoded = ordinary.drain(24).unwrap().decode().unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), expected);
        let mut start = 0;
        for count in [1, 3, 6, 7, 7] {
            assert_eq!(planned.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let bytes = planned.decoded_bytes(count).unwrap();
            assert_eq!(planned.decoded_bytes(count).unwrap(), bytes);
            let candidates = planned.plan_decoded_bytes(count).unwrap();
            let decoded = planned.drain(count).unwrap().decode().unwrap();
            assert_eq!(
                RecordBatch::from(decoded.array.as_struct()),
                expected.slice(start, count as usize)
            );
            let retained = decoded.array.get_buffer_memory_size() as u64;
            assert!(bytes >= retained, "planned {bytes}, retained {retained}");
            assert!(candidates[7] >= retained);
            start += count as usize;
        }
        assert_eq!(start, 24);
    }

    #[rstest::rstest]
    #[case::integer(DataType::Int32, false)]
    #[case::boolean(DataType::Boolean, false)]
    #[case::utf8(DataType::Utf8, true)]
    #[case::large_binary(DataType::LargeBinary, true)]
    #[case::list(
        DataType::List(Arc::new(list_estimate_field("item", DataType::Utf8, true))),
        true
    )]
    #[case::large_list(
        DataType::LargeList(Arc::new(list_estimate_field("item", DataType::Int32, true))),
        true
    )]
    #[case::primitive_fsl(
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Int32, true)), 5),
        false
    )]
    #[case::structural_fsl(
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Struct(vec![Field::new("value", DataType::Int32, true)].into()), true)),
            3
        ),
        false
    )]
    #[tokio::test]
    async fn test_plan_decoded_bytes_complex_fsl(
        #[case] value_type: DataType,
        #[case] has_page_estimates: bool,
        #[values(1, 3, 5)] dimension: i32,
        #[values(false, true)] is_nullable: bool,
        #[values(false, true)] has_nullable_parent: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        // The writer clears nested lists beneath null FSL rows, so those
        // fields must permit the null slots it introduces during encoding.
        let is_value_nullable =
            is_nullable || matches!(value_type, DataType::List(_) | DataType::LargeList(_));
        let fields = vec![
            list_estimate_field("number", DataType::Int32, false),
            list_estimate_field("value", value_type, is_value_nullable),
        ];
        let mut field = list_estimate_field(
            "lists",
            DataType::FixedSizeList(
                Arc::new(Field::new(
                    "item",
                    DataType::Struct(fields.into()),
                    is_nullable,
                )),
                dimension,
            ),
            is_nullable,
        );
        if has_nullable_parent {
            field = Field::new("parent", DataType::Struct(vec![field].into()), true);
        }
        let array = list_estimate_array(&field, 129, false).slice(1, 128);
        check_nested_estimates(
            field,
            array,
            encoding,
            &[0..7, 11..32, 47..128],
            NestedEstimateCase::FixedSizeList { has_page_estimates },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::stable_null_parent(TestEncoding::StructuralU32, false)]
    #[case::sparse_null_parent(TestEncoding::StructuralSparse, false)]
    #[case::sparse_valid_parent(TestEncoding::StructuralSparse, true)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_all_null_composites(
        #[values(
            DataType::Utf8,
            DataType::Binary,
            DataType::LargeUtf8,
            DataType::LargeBinary,
            DataType::Struct(Fields::empty())
        )]
        leaf: DataType,
        #[values(false, true)] large: bool,
        #[values(false, true)] nested: bool,
        #[case] encoding: TestEncoding,
        #[case] valid_parent: bool,
    ) {
        let value_type = if matches!(leaf, DataType::Struct(_)) {
            leaf
        } else {
            DataType::FixedSizeList(Arc::new(Field::new("item", leaf, true)), 3)
        };
        let mut array = arrow_array::new_null_array(&value_type, 32);
        if valid_parent {
            array = make_array(array.to_data().into_builder().nulls(None).build().unwrap());
        }
        for _ in 0..1 + usize::from(nested) {
            let item = Arc::new(Field::new("item", array.data_type().clone(), true));
            array = if large {
                Arc::new(LargeListArray::new(
                    item,
                    OffsetBuffer::from_lengths([1; 32]),
                    array,
                    None,
                ))
            } else {
                Arc::new(ListArray::new(
                    item,
                    OffsetBuffer::from_lengths([1; 32]),
                    array,
                    None,
                ))
            };
        }
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                Field::new("lists", array.data_type().clone(), false).with_metadata(HashMap::from(
                    [(
                        STRUCTURAL_ENCODING_META_KEY.to_owned(),
                        if encoding == TestEncoding::StructuralSparse {
                            STRUCTURAL_ENCODING_SPARSE
                        } else {
                            STRUCTURAL_ENCODING_MINIBLOCK
                        }
                        .to_owned(),
                    )],
                )),
            ])),
            vec![array],
        )
        .unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(encoding).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..32]).await;
        let mut offset = 0;
        for rows in [1, 7, 24] {
            assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
            let bytes = decoder.decoded_bytes(rows).unwrap();
            assert_eq!(decoder.decoded_bytes(rows).unwrap(), bytes);
            let decoded = decoder.drain(rows).unwrap().decode().unwrap();
            assert!(bytes >= decoded.array.get_buffer_memory_size() as u64);
            assert_eq!(
                RecordBatch::from(decoded.array.as_struct()),
                batch.slice(offset, rows as usize)
            );
            offset += rows as usize;
        }
    }

    #[rstest::rstest]
    #[case::utf8_view(DataType::Utf8View, Some("view descriptors and buffers"))]
    #[case::binary_view(DataType::BinaryView, Some("view descriptors and buffers"))]
    #[case::fsl_utf8_view(
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Utf8View, true)), 3,),
        Some("view descriptors and buffers")
    )]
    #[case::fsl_binary_view(
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::BinaryView, true)), 3,),
        Some("view descriptors and buffers")
    )]
    #[case::fsl_utf8(
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Utf8, true)), 3,),
        None
    )]
    #[case::fsl_binary(
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Binary, true)), 3,),
        None
    )]
    #[case::fsl_large_utf8(
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::LargeUtf8, true)), 3,),
        None
    )]
    #[case::fsl_large_binary(
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::LargeBinary, true)), 3,),
        None
    )]
    #[case::dictionary(
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8),),
        None
    )]
    #[tokio::test]
    async fn test_plan_decoded_bytes_all_null_field_support(
        #[case] value_type: DataType,
        #[case] error_message: Option<&str>,
        #[values(false, true)] is_fsl: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let mut field = Field::new("value", value_type.clone(), true);
        let mut array = arrow_array::new_null_array(&value_type, if is_fsl { 384 } else { 128 });
        if is_fsl {
            let fields = Fields::from(vec![field]);
            let items = StructArray::new(fields.clone(), vec![array], None);
            array = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", DataType::Struct(fields), false)),
                3,
                Arc::new(items),
                None,
            ));
            field = Field::new("lists", array.data_type().clone(), false);
        }
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(encoding).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..128]).await;
        if let Some(error_message) = error_message {
            let err = decoder.decoded_bytes(128).unwrap_err();
            assert!(matches!(err, lance_core::Error::NotSupported { .. }));
            assert!(err.to_string().contains(error_message));
        } else {
            assert!(decoder.decoded_bytes(128).unwrap() > 0);
        }
        let mut start = 0;
        for count in [1, 127] {
            assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
            assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let bound = if let Some(error_message) = error_message {
                for err in [
                    decoder.decoded_bytes(count).unwrap_err(),
                    decoder.plan_decoded_bytes(count).unwrap_err(),
                ] {
                    assert!(matches!(err, lance_core::Error::NotSupported { .. }));
                    assert!(err.to_string().contains(error_message));
                    assert!(err.to_string().contains(&value_type.to_string()));
                }
                None
            } else {
                let bound = decoder.decoded_bytes(count).unwrap();
                assert_eq!(decoder.decoded_bytes(count).unwrap(), bound);
                Some(bound)
            };
            let decoded = decoder.drain(count).unwrap().decode().unwrap();
            if let Some(bound) = bound {
                assert!(bound >= decoded.array.get_buffer_memory_size() as u64);
            }
            assert_eq!(
                RecordBatch::from(decoded.array.as_struct()),
                batch.slice(start, count as usize)
            );
            start += count as usize;
        }
        assert_eq!(start, batch.num_rows());
    }

    #[rstest::rstest]
    #[case::utf8(DataType::Utf8)]
    #[case::binary(DataType::Binary)]
    #[case::large_utf8(DataType::LargeUtf8)]
    #[case::large_binary(DataType::LargeBinary)]
    #[case::boolean(DataType::Boolean)]
    #[case::null(DataType::Null)]
    #[case::fsl_boolean(DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::Boolean, true)),
        3,
    ))]
    #[case::fsl_int32(DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::Int32, true)),
        3,
    ))]
    #[case::fsl_null(DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::Null, true)),
        3,
    ))]
    #[case::nested_fsl_boolean(DataType::FixedSizeList(
        Arc::new(Field::new(
            "item",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Boolean, true)), 3,),
            true
        )),
        5,
    ))]
    #[case::nested_fsl_null(DataType::FixedSizeList(
        Arc::new(Field::new(
            "item",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Null, true)), 3,),
            true
        )),
        5,
    ))]
    #[tokio::test]
    async fn test_plan_decoded_bytes_all_null_fields(
        #[case] value_type: DataType,
        #[values(false, true)] is_fsl: bool,
        #[values(false, true)] has_nullable_parent: bool,
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let mut field = list_estimate_field("value", value_type.clone(), true);
        let mut array = arrow_array::new_null_array(&value_type, if is_fsl { 384 } else { 128 });
        if is_fsl {
            let fields = Fields::from(vec![field]);
            let items = StructArray::new(fields.clone(), vec![array], None);
            array = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", DataType::Struct(fields), false)),
                3,
                Arc::new(items),
                None,
            ));
            field = Field::new("lists", array.data_type().clone(), false);
        }
        if has_nullable_parent {
            let fields = Fields::from(vec![field]);
            array = Arc::new(StructArray::new(
                fields.clone(),
                vec![array],
                Some(NullBuffer::from_iter((0..128).map(|i| i % 3 != 0))),
            ));
            field = Field::new("parent", DataType::Struct(fields), true);
        }
        let schema = Arc::new(ArrowSchema::new(vec![field.clone()]));
        let all_null = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
        let populated = RecordBatch::try_new(
            schema.clone(),
            vec![list_estimate_array(&field, 128, false)],
        )
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        // Keep all-null and populated pages separate so their offset bounds
        // must be combined when a later drain crosses the page boundary.
        let batches = [all_null.clone(), populated, all_null];
        for (page_num, batch) in batches.iter().enumerate() {
            let encoded = encode_batch(
                batch,
                Arc::new(Schema::try_from(schema.as_ref()).unwrap()),
                test_encoding_strategy(encoding).as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap_or_else(|err| panic!("Failed to encode page {page_num}: {err}"));
            load_struct_pages(&mut decoder, &encoded, &[0..128]).await;
        }
        let expected = arrow_select::concat::concat_batches(&schema, &batches).unwrap();
        let mut start = 0;
        for count in [128, 1, 4, 16, 128, 1, 4, 16, 86] {
            assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
            let planned = decoder.decoded_bytes(count).unwrap();
            assert_eq!(decoder.decoded_bytes(count).unwrap(), planned);
            let candidates = decoder.plan_decoded_bytes(count).unwrap();
            let decoded = decoder.drain(count).unwrap().decode().unwrap();
            assert_eq!(
                RecordBatch::from(decoded.array.as_struct()),
                expected.slice(start, count as usize)
            );
            let actual = logical_buffer_bytes(&decoded.array.to_data());
            assert!(planned >= actual, "planned {planned}, actual {actual}");
            assert!(candidates[7] >= actual);
            start += count as usize;
        }
        assert_eq!(start, expected.num_rows());
        assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_fsl_masked_nulls(
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
    ) {
        let dimension = 3;
        let validity = NullBuffer::from_iter((0..128).map(|i| i % 3 != 0));
        let child_validity = validity.expand(dimension);
        let fields = Fields::from(vec![Field::new("value", DataType::Int32, false)]);
        let values = Int32Array::from_iter(
            child_validity
                .iter()
                .enumerate()
                .map(|(i, is_valid)| is_valid.then_some(i as i32)),
        );
        let items = StructArray::new(fields.clone(), vec![Arc::new(values)], Some(child_validity));
        let array = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Struct(fields), false)),
            dimension as i32,
            Arc::new(items),
            Some(validity),
        ));
        let field = Field::new("lists", array.data_type().clone(), true);
        check_nested_estimates(
            field,
            array,
            encoding,
            &[0..128],
            NestedEstimateCase::FixedSizeList {
                has_page_estimates: false,
            },
        )
        .await;
    }

    #[rstest::rstest]
    #[case::empty(false, false, STRUCTURAL_ENCODING_MINIBLOCK)]
    #[case::all_null(true, false, STRUCTURAL_ENCODING_MINIBLOCK)]
    #[case::sparse(true, true, STRUCTURAL_ENCODING_SPARSE)]
    #[case::fullzip(true, true, STRUCTURAL_ENCODING_FULLZIP)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_layout_support(
        #[case] is_nullable: bool,
        #[case] has_values: bool,
        #[case] layout: &str,
        #[values(
            DataType::Int32,
            DataType::FixedSizeList(Arc::new(Field::new("value", DataType::Int32, true)), 3),
            DataType::FixedSizeList(Arc::new(Field::new("value", DataType::Boolean, true)), 3),
            DataType::FixedSizeList(Arc::new(Field::new(
                "item",
                DataType::Struct(vec![list_estimate_field("value", DataType::Int32, true)].into()),
                true
            )), 3)
        )]
        item_type: DataType,
    ) {
        let child = Arc::new(list_estimate_field("item", item_type.clone(), true));
        let field =
            list_estimate_field("lists", DataType::List(child.clone()), is_nullable).with_metadata(
                HashMap::from([(STRUCTURAL_ENCODING_META_KEY.to_string(), layout.to_string())]),
            );
        let array = if has_values {
            list_estimate_array(&field, 32, false)
        } else {
            Arc::new(ListArray::new(
                child,
                OffsetBuffer::new(vec![0_i32; 33].into()),
                arrow_array::new_empty_array(&item_type),
                is_nullable.then(|| NullBuffer::new_null(32)),
            )) as ArrayRef
        };
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..32]).await;
        if layout != STRUCTURAL_ENCODING_FULLZIP {
            // Empty/all-null pages also use sparse NoValues storage, even
            // when the field requests a dense layout for populated pages.
            let PageEncoding::Planar(page) = &encoded.page_table[0].page_infos[0].encoding else {
                panic!("expected Planar page");
            };
            assert!(matches!(
                page.structure.as_ref().unwrap().codec,
                Some(pb23::structural_plane::Codec::Sparse(_))
            ));
        }
        let planned = decoder.plan_decoded_bytes(32).unwrap();
        let decoded = decoder.drain(32).unwrap().decode().unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), batch);
        assert!(planned[7] >= decoded.array.get_buffer_memory_size() as u64);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_fsl_before_list(
        #[values(1, 3)] dimension: i32,
        #[values(false, true)] large: bool,
    ) {
        let leaf = Arc::new(list_estimate_field("item", DataType::Int32, true));
        let list = Field::new(
            "lists",
            if large {
                DataType::LargeList(leaf)
            } else {
                DataType::List(leaf)
            },
            true,
        );
        let field = Field::new(
            "fsl",
            DataType::FixedSizeList(
                Arc::new(Field::new(
                    "item",
                    DataType::Struct(vec![list].into()),
                    true,
                )),
                dimension,
            ),
            true,
        )
        .with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_SPARSE.to_string(),
        )]));
        let array = list_estimate_array(&field, 32, false);
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let PageEncoding::Planar(page) = &encoded.page_table[0].page_infos[0].encoding else {
            panic!("expected Planar");
        };
        assert!(matches!(
            page.structure.as_ref().unwrap().codec,
            Some(pb23::structural_plane::Codec::Sparse(_))
        ));
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..32]).await;
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
        let bound = decoder.decoded_bytes(32).unwrap();
        assert_eq!(decoder.decoded_bytes(32).unwrap(), bound);
        let candidates = decoder.plan_decoded_bytes(32).unwrap();
        let decoded = decoder.drain(32).unwrap().decode().unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), batch);
        assert!(bound >= decoded.array.get_buffer_memory_size() as u64);
        assert!(candidates[7] >= decoded.array.get_buffer_memory_size() as u64);
    }

    #[derive(Clone, Copy, Debug)]
    enum SparseListValues {
        Chunked,
        Zipped,
        Indexed,
    }

    #[rstest::rstest]
    #[case::empty(0, false, false)]
    #[case::null_list(0, true, false)]
    #[case::null_items(1, false, false)]
    #[case::nested_empty(0, false, true)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_without_values(
        #[case] items: usize,
        #[case] null_list: bool,
        #[case] nested: bool,
        #[values(
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Binary,
            DataType::LargeBinary,
            DataType::Int32,
            DataType::Boolean,
            DataType::Null,
            DataType::FixedSizeBinary(3),
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Int32, false)), 3),
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Boolean, false)), 9),
            DataType::FixedSizeList(
                Arc::new(Field::new(
                    "item",
                    DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Null, true)), 3),
                    true,
                )),
                5
            ),
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Struct(vec![Field::new("value", DataType::Int32, false)].into()), true)), 3),
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Struct(vec![Field::new("value", DataType::Boolean, false)].into()), true)), 3),
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Struct(vec![Field::new("value", DataType::Null, true)].into()), true)), 3)
        )]
        data_type: DataType,
        #[values(false, true)] large: bool,
    ) {
        let expected_items = if nested {
            129
        } else if let DataType::FixedSizeList(child, dimension) = &data_type
            && matches!(child.data_type(), DataType::Struct(_))
        {
            (items as u64 * *dimension as u64).max(1)
        } else {
            1
        };
        let mut array = arrow_array::new_null_array(&data_type, items);
        if nested {
            // More intermediate slots than either parent rows or leaf values.
            array = Arc::new(ListArray::new(
                Arc::new(Field::new("item", data_type, false)),
                OffsetBuffer::new(vec![0_i32; 130].into()),
                array,
                Some(NullBuffer::from_iter((0..129).map(|i| i % 3 != 0))),
            ));
        }
        let item_field = Arc::new(Field::new(
            "item",
            array.data_type().clone(),
            items > 0 || nested,
        ));
        let length = array.len();
        let nulls = null_list.then(|| NullBuffer::new_null(1));
        let array: ArrayRef = if large {
            Arc::new(LargeListArray::new(
                item_field,
                OffsetBuffer::new(vec![0_i64, length as i64].into()),
                array,
                nulls,
            ))
        } else {
            Arc::new(ListArray::new(
                item_field,
                OffsetBuffer::new(vec![0_i32, length as i32].into()),
                array,
                nulls,
            ))
        };
        let field = Field::new("lists", array.data_type().clone(), null_list).with_metadata(
            HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]),
        );
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let PageEncoding::Planar(page) = &encoded.page_table[0].page_infos[0].encoding else {
            panic!("expected Planar");
        };
        assert!(matches!(
            page.structure.as_ref().unwrap().codec,
            Some(pb23::structural_plane::Codec::Sparse(_))
        ));
        assert!(matches!(
            page.values.as_ref().unwrap().codec,
            Some(pb23::value_plane::Codec::None(_))
        ));
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..1]).await;
        let mut ordinary =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut ordinary, &encoded, &[0..1]).await;
        let decoded = ordinary.drain(1).unwrap().decode().unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), batch);
        let estimate = decoder.decoded_repeated_bytes(1).unwrap();
        assert_eq!(estimate.max_items, expected_items);
        assert_eq!(decoder.decoded_repeated_bytes(1).unwrap(), estimate);
        let decoded = decoder.drain(1).unwrap().decode().unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), batch);
        assert!(estimate.bytes >= logical_buffer_bytes(&decoded.array.to_data()));
        assert!(
            estimate.bytes >= decoded.array.get_buffer_memory_size() as u64,
            "planned {} bytes, retained {}",
            estimate.bytes,
            decoded.array.get_buffer_memory_size()
        );
    }

    fn sparse_list_variable_values(
        array: &ArrayRef,
        layout: SparseListValues,
        page: usize,
    ) -> ArrayRef {
        match array.data_type() {
            DataType::List(field) => {
                let list = array.as_list::<i32>();
                Arc::new(ListArray::new(
                    field.clone(),
                    list.offsets().clone(),
                    sparse_list_variable_values(list.values(), layout, page),
                    list.nulls().cloned(),
                ))
            }
            DataType::LargeList(field) => {
                let list = array.as_list::<i64>();
                Arc::new(LargeListArray::new(
                    field.clone(),
                    list.offsets().clone(),
                    sparse_list_variable_values(list.values(), layout, page),
                    list.nulls().cloned(),
                ))
            }
            DataType::Struct(fields) => Arc::new(StructArray::new(
                fields.clone(),
                array
                    .as_struct()
                    .columns()
                    .iter()
                    .map(|child| sparse_list_variable_values(child, layout, page))
                    .collect(),
                array.nulls().cloned(),
            )),
            data_type => arrow_cast::cast(
                &StringArray::from_iter((0..array.len()).map(|i| {
                    array.is_valid(i).then(|| match layout {
                        SparseListValues::Chunked => format!("{page}:{i:04x}"),
                        SparseListValues::Zipped => format!("{page}:{i:04x}").repeat(200),
                        SparseListValues::Indexed => {
                            format!("{page}:{:03}{}", i % 100, "x".repeat(1024))
                        }
                    })
                })),
                data_type,
            )
            .unwrap(),
        }
    }

    #[rstest::rstest]
    #[case::utf8(DataType::Utf8)]
    #[case::boolean(DataType::Boolean)]
    #[case::int32(DataType::Int32)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_bitmap_padding(#[case] data_type: DataType) {
        let values: ArrayRef = match data_type {
            DataType::Boolean => Arc::new(BooleanArray::from(vec![Some(true), None])),
            DataType::Int32 => Arc::new(Int32Array::from(vec![Some(7), None])),
            _ => Arc::new(StringArray::from(vec![Some("hidden"), None])),
        };
        let items = Arc::new(StructArray::new(
            vec![Field::new("value", data_type, true)].into(),
            vec![values],
            Some(NullBuffer::from(vec![false, true])),
        ));
        let lists = Arc::new(ListArray::new(
            Arc::new(Field::new("item", items.data_type().clone(), true)),
            OffsetBuffer::new(vec![0_i32, 2, 2, 2].into()),
            items,
            Some(NullBuffer::from(vec![true, false, true])),
        ));
        let parent = Arc::new(StructArray::new(
            vec![Field::new("lists", lists.data_type().clone(), true)].into(),
            vec![lists],
            Some(NullBuffer::from(vec![true, true, false])),
        ));
        let field =
            Field::new("parent", parent.data_type().clone(), true).with_metadata(HashMap::from([
                (
                    STRUCTURAL_ENCODING_META_KEY.to_string(),
                    STRUCTURAL_ENCODING_SPARSE.to_string(),
                ),
            ]));
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![parent]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..3]).await;
        let planned = decoder.decoded_bytes(3).unwrap();
        let decoded = decoder.drain(3).unwrap().decode().unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), batch);
        let parent = decoded.array.as_struct().column(0).as_struct();
        let lists = parent.column(0).as_list::<i32>();
        let items = lists.values().as_struct();
        // Each layer retains its own bitmap even though only three parent rows
        // and two child slots were selected. Offset overcount cannot hide one.
        for array in [parent as &dyn Array, lists, items, items.column(0).as_ref()] {
            assert!(array.nulls().is_some());
        }
        assert!(
            planned >= decoded.array.get_buffer_memory_size() as u64,
            "planned {planned}, retained {}",
            decoded.array.get_buffer_memory_size()
        );
    }

    #[rstest::rstest]
    #[case::chunked(SparseListValues::Chunked)]
    #[case::zipped(SparseListValues::Zipped)]
    #[case::indexed(SparseListValues::Indexed)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_variable(
        #[case] layout: SparseListValues,
        #[values(
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Binary,
            DataType::LargeBinary
        )]
        data_type: DataType,
        #[values(false, true)] large: bool,
        #[values(1, 2)] depth: usize,
        #[values(false, true)] child_nullable: bool,
        #[values(false, true)] struct_items: bool,
    ) {
        let mut field = list_estimate_field("item", data_type, child_nullable);
        if matches!(layout, SparseListValues::Indexed) {
            field = field.with_metadata(HashMap::from([
                (COMPRESSION_META_KEY.to_string(), "none".to_string()),
                (DICT_DIVISOR_META_KEY.to_string(), "1".to_string()),
            ]));
        }
        for _ in 0..depth {
            if struct_items {
                field = Field::new("item", DataType::Struct(vec![field].into()), true);
            }
            field = Field::new(
                "lists",
                if large {
                    DataType::LargeList(Arc::new(field))
                } else {
                    DataType::List(Arc::new(field))
                },
                child_nullable,
            );
        }
        field = Field::new("parent", DataType::Struct(vec![field].into()), true).with_metadata(
            HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]),
        );
        let schema = Arc::new(ArrowSchema::new(vec![field.clone()]));
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let mut ordinary =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let ranges = [0..3, 5..9, 16..24, 40..57];
        let mut expected = Vec::new();
        for page_index in 0..2 {
            let rows = if matches!(layout, SparseListValues::Indexed) {
                1024
            } else {
                64
            };
            let array = sparse_list_variable_values(
                &list_estimate_array(&field, rows, false),
                layout,
                page_index,
            );
            let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
            let encoded = encode_batch(
                &batch,
                Arc::new(Schema::try_from(schema.as_ref()).unwrap()),
                test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap();
            for column in &encoded.page_table {
                for page in column.page_infos.iter() {
                    let PageEncoding::Planar(page) = &page.encoding else {
                        panic!("expected Planar page");
                    };
                    assert!(matches!(
                        page.structure.as_ref().unwrap().codec,
                        Some(pb23::structural_plane::Codec::Sparse(_))
                    ));
                    assert!(matches!(
                        (
                            layout,
                            page.values.as_ref().unwrap().codec.as_ref().unwrap()
                        ),
                        (
                            SparseListValues::Chunked,
                            pb23::value_plane::Codec::Chunked(_)
                        ) | (
                            SparseListValues::Zipped,
                            pb23::value_plane::Codec::Zipped(_)
                        ) | (
                            SparseListValues::Indexed,
                            pb23::value_plane::Codec::Indexed(_)
                        )
                    ));
                }
            }
            load_struct_pages(&mut ordinary, &encoded, &ranges).await;
            load_struct_pages(&mut decoder, &encoded, &ranges).await;
            expected.extend(ranges.iter().map(|range| {
                batch.slice(range.start as usize, (range.end - range.start) as usize)
            }));
        }
        let expected = arrow_select::concat::concat_batches(&schema, &expected).unwrap();
        // Establish ordinary reads before exercising the missing planning path.
        let decoded = ordinary
            .drain(expected.num_rows() as u64)
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), expected);
        let mut start = 0;
        for requested in [1, 2, 4, 16, expected.num_rows() as u64] {
            let remaining = expected.num_rows() as u64 - start;
            let count = requested.min(remaining);
            assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let planned = decoder.plan_decoded_bytes(remaining).unwrap();
            assert_eq!(decoder.plan_decoded_bytes(remaining).unwrap(), planned);
            let direct = decoder.decoded_bytes(count).unwrap();
            assert_eq!(decoder.decoded_bytes(count).unwrap(), direct);
            let decoded = decoder.drain(count).unwrap().decode().unwrap();
            assert_eq!(
                RecordBatch::from(decoded.array.as_struct()),
                expected.slice(start as usize, count as usize)
            );
            let actual = logical_buffer_bytes(&decoded.array.to_data());
            assert!(direct >= actual, "planned {direct} bytes, decoded {actual}");
            let candidate = CANDIDATE_BATCH_SIZES
                .iter()
                .position(|&rows| u64::from(rows) >= count)
                .unwrap();
            assert!(planned[candidate] >= actual);
            assert!(
                decoded.array.get_buffer_memory_size() as u64 <= 2 * direct + 64,
                "retained {} bytes, planned {direct}",
                decoded.array.get_buffer_memory_size()
            );
            start += count;
        }
        assert_eq!(start as usize, expected.num_rows());
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
    }

    #[rstest::rstest]
    #[case::int32(DataType::Int32)]
    #[case::int64(DataType::Int64)]
    #[case::decimal(DataType::Decimal128(20, 3))]
    #[case::boolean(DataType::Boolean)]
    #[case::int8(DataType::Int8)]
    #[case::int16(DataType::Int16)]
    #[case::uint64(DataType::UInt64)]
    #[case::fixed_binary(DataType::FixedSizeBinary(3))]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_fixed_width(
        #[case] data_type: DataType,
        #[values((0, None), (1, None), (2, None), (0, Some(1)), (0, Some(3)))] fsl_layout: (
            usize,
            Option<i32>,
        ),
        #[values(false, true)] large: bool,
        #[values(1, 2)] depth: usize,
        #[values(false, true)] child_nullable: bool,
        #[values(false, true)] struct_items: bool,
    ) {
        let (fsl_depth, fsl_dimension) = fsl_layout;
        let mut field = list_estimate_field("item", data_type, child_nullable);
        for dimension in [3, 5].into_iter().take(fsl_depth) {
            field = list_estimate_field(
                "item",
                DataType::FixedSizeList(Arc::new(field), dimension),
                child_nullable,
            );
        }
        if let Some(dimension) = fsl_dimension {
            field = list_estimate_field(
                "item",
                DataType::FixedSizeList(
                    Arc::new(Field::new(
                        "item",
                        DataType::Struct(vec![field].into()),
                        child_nullable,
                    )),
                    dimension,
                ),
                child_nullable,
            );
        }
        for _ in 0..depth {
            if struct_items {
                field = Field::new("item", DataType::Struct(vec![field].into()), true);
            }
            field = Field::new(
                "lists",
                if large {
                    DataType::LargeList(Arc::new(field))
                } else {
                    DataType::List(Arc::new(field))
                },
                child_nullable,
            );
        }
        field = Field::new("parent", DataType::Struct(vec![field].into()), true).with_metadata(
            HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]),
        );
        let schema = Arc::new(ArrowSchema::new(vec![field.clone()]));
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let mut ordinary =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let ranges = [0..3, 5..9, 16..24, 40..57];
        let mut expected = Vec::new();
        let has_fsl = fsl_depth != 0 || fsl_dimension.is_some();
        for page_index in 0..if has_fsl { 3 } else { 2 } {
            let is_empty_page = has_fsl && page_index == 1;
            let array = if is_empty_page {
                arrow_array::new_null_array(field.data_type(), 64)
            } else {
                list_estimate_array(&field, 64 + page_index, false).slice(page_index, 64)
            };
            let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
            let encoded = encode_batch(
                &batch,
                Arc::new(Schema::try_from(schema.as_ref()).unwrap()),
                test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap();
            for column in &encoded.page_table {
                for page in column.page_infos.iter() {
                    let PageEncoding::Planar(page) = &page.encoding else {
                        panic!("expected Planar page");
                    };
                    let Some(pb23::structural_plane::Codec::Sparse(structure)) =
                        page.structure.as_ref().unwrap().codec.as_ref()
                    else {
                        panic!("expected sparse structure");
                    };
                    assert_eq!(
                        structure.layers.iter().any(|layer| matches!(
                            layer.layer,
                            Some(pb23::sparse_structural_layer::Layer::FixedSizeList(_))
                        )),
                        fsl_dimension.is_some()
                    );
                    match page.values.as_ref().unwrap().codec.as_ref().unwrap() {
                        pb23::value_plane::Codec::Chunked(values) => {
                            assert!(!is_empty_page);
                            assert!(values.dictionary.is_none());
                        }
                        pb23::value_plane::Codec::None(_) => assert!(is_empty_page),
                        other => panic!("unexpected value plane: {other:?}"),
                    }
                }
            }
            load_struct_pages(&mut ordinary, &encoded, &ranges).await;
            load_struct_pages(&mut decoder, &encoded, &ranges).await;
            expected.extend(ranges.iter().map(|range| {
                batch.slice(range.start as usize, (range.end - range.start) as usize)
            }));
        }
        let expected = arrow_select::concat::concat_batches(&schema, &expected).unwrap();
        let decoded = ordinary
            .drain(expected.num_rows() as u64)
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), expected);
        let mut start = 0;
        for requested in [1, 2, 4, 16, expected.num_rows() as u64] {
            let remaining = expected.num_rows() as u64 - start;
            let count = requested.min(remaining);
            assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let planned = decoder.plan_decoded_bytes(remaining).unwrap();
            assert_eq!(decoder.plan_decoded_bytes(remaining).unwrap(), planned);
            let direct = decoder.decoded_bytes(count).unwrap();
            assert_eq!(decoder.decoded_bytes(count).unwrap(), direct);
            let decoded = decoder.drain(count).unwrap().decode().unwrap();
            assert_eq!(
                RecordBatch::from(decoded.array.as_struct()),
                expected.slice(start as usize, count as usize)
            );
            let actual = logical_buffer_bytes(&decoded.array.to_data());
            assert!(direct >= actual, "planned {direct} bytes, decoded {actual}");
            let candidate = CANDIDATE_BATCH_SIZES
                .iter()
                .position(|&rows| u64::from(rows) >= count)
                .unwrap();
            assert!(planned[candidate] >= actual);
            assert!(
                direct >= decoded.array.get_buffer_memory_size() as u64,
                "planned {direct} bytes, retained {}",
                decoded.array.get_buffer_memory_size()
            );
            start += count;
        }
        assert_eq!(start as usize, expected.num_rows());
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
    }

    #[rstest::rstest]
    #[case::constant_int32(DataType::Int32, true, None)]
    #[case::constant_boolean(DataType::Boolean, true, None)]
    #[case::null(DataType::Null, false, None)]
    #[case::wide_binary(DataType::FixedSizeBinary(1024), false, None)]
    #[case::odd_binary(DataType::FixedSizeBinary(3), false, None)]
    #[case::structural_fsl_constant_int32(DataType::Int32, true, Some(3))]
    #[case::structural_fsl_constant_boolean(DataType::Boolean, true, Some(3))]
    #[case::structural_fsl_null(DataType::Null, false, Some(3))]
    #[case::structural_fsl_wide_binary(DataType::FixedSizeBinary(1024), false, Some(3))]
    #[case::structural_fsl_odd_binary(DataType::FixedSizeBinary(3), false, Some(3))]
    #[case::wide_fsl(
        DataType::FixedSizeList(Arc::new(Field::new("value", DataType::Int32, true)), 128),
        false,
        None
    )]
    #[case::wide_boolean_fsl(
        DataType::FixedSizeList(Arc::new(Field::new("value", DataType::Boolean, true)), 4097),
        false,
        None
    )]
    #[case::wide_nested_fsl(
        DataType::FixedSizeList(
            Arc::new(Field::new(
                "item",
                DataType::FixedSizeList(Arc::new(Field::new("value", DataType::Int32, true)), 32),
                true
            )),
            4
        ),
        false,
        None
    )]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_fixed_layouts(
        #[case] data_type: DataType,
        #[case] constant: bool,
        #[case] fsl_dimension: Option<i32>,
        #[values(false, true)] large: bool,
        #[values(false, true)] nullable: bool,
    ) {
        let scalar_rows = 17 * fsl_dimension.unwrap_or(1) as usize;
        let mut item = list_estimate_field(
            "item",
            data_type.clone(),
            nullable || data_type == DataType::Null,
        );
        let mut values = if constant {
            arrow_cast::cast(
                &Int32Array::from_iter(
                    (0..scalar_rows).map(|i| (!nullable || i % 5 != 0).then_some(7)),
                ),
                &data_type,
            )
            .unwrap()
        } else {
            list_estimate_array(&item, scalar_rows, false)
        };
        if let Some(dimension) = fsl_dimension {
            let flag = list_estimate_field("flag", DataType::Boolean, nullable);
            let fields = Fields::from(vec![item, flag.clone()]);
            let values_struct = StructArray::new(
                fields.clone(),
                vec![values, list_estimate_array(&flag, scalar_rows, false)],
                None,
            );
            values = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", DataType::Struct(fields), false)),
                dimension,
                Arc::new(values_struct),
                None,
            ));
            item = list_estimate_field("item", values.data_type().clone(), false);
        }
        let lists: ArrayRef = if large {
            Arc::new(LargeListArray::new(
                Arc::new(item),
                OffsetBuffer::new(vec![0_i64, 0, 3, 9, 17, 17, 17].into()),
                values,
                None,
            ))
        } else {
            Arc::new(ListArray::new(
                Arc::new(item),
                OffsetBuffer::new(vec![0_i32, 0, 3, 9, 17, 17, 17].into()),
                values,
                None,
            ))
        };
        let field =
            Field::new("lists", lists.data_type().clone(), false).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]));
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![lists]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let PageEncoding::Planar(page) = &encoded.page_table[0].page_infos[0].encoding else {
            panic!("expected Planar page");
        };
        assert!(matches!(
            page.structure.as_ref().unwrap().codec,
            Some(pb23::structural_plane::Codec::Sparse(_))
        ));
        let codec = page.values.as_ref().unwrap().codec.as_ref().unwrap();
        if constant {
            assert!(matches!(codec, pb23::value_plane::Codec::Constant(_)));
        } else if data_type == DataType::Null {
            assert!(matches!(codec, pb23::value_plane::Codec::None(_)));
        } else if data_type == DataType::FixedSizeBinary(1024)
            || matches!(data_type, DataType::FixedSizeList(..))
        {
            assert!(matches!(codec, pb23::value_plane::Codec::Zipped(_)));
        } else {
            assert!(matches!(codec, pb23::value_plane::Codec::Chunked(_)));
        }
        // Include empty-only, partial and disjoint nonempty selections, and
        // empty lists after the final child has been drained.
        for ranges in [vec![0..1, 4..6], vec![0..6], vec![1..2, 3..5]] {
            let slices = ranges
                .iter()
                .map(|range| batch.slice(range.start as usize, (range.end - range.start) as usize))
                .collect::<Vec<_>>();
            let expected = arrow_select::concat::concat_batches(&batch.schema(), &slices).unwrap();
            let mut decoder =
                StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false)
                    .unwrap();
            load_struct_pages(&mut decoder, &encoded, &ranges).await;
            let mut ordinary =
                StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false)
                    .unwrap();
            load_struct_pages(&mut ordinary, &encoded, &ranges).await;
            let decoded = ordinary
                .drain(expected.num_rows() as u64)
                .unwrap()
                .decode()
                .unwrap();
            assert_eq!(RecordBatch::from(decoded.array.as_struct()), expected);
            let mut start = 0;
            for count in [1, 1, expected.num_rows() - 2] {
                let planned = decoder.decoded_bytes(count as u64).unwrap();
                assert_eq!(decoder.decoded_bytes(count as u64).unwrap(), planned);
                let decoded = decoder.drain(count as u64).unwrap().decode().unwrap();
                assert_eq!(
                    RecordBatch::from(decoded.array.as_struct()),
                    expected.slice(start, count)
                );
                assert!(
                    planned >= decoded.array.get_buffer_memory_size() as u64,
                    "planned {planned} bytes, retained {}",
                    decoded.array.get_buffer_memory_size()
                );
                start += count;
            }
            assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
        }
    }

    #[cfg(feature = "bitpacking")]
    #[rstest::rstest]
    #[case::float32(DataType::Float32)]
    #[case::float64(DataType::Float64)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_alp(
        #[case] data_type: DataType,
        #[values(None, Some("lz4"), Some("zstd"))] compression: Option<&str>,
    ) {
        // General needs at least 4 KiB in ALP's first buffer and must reduce
        // the total payload when compressing chunks separately. 8224 rows
        // give ALP a sample stride of 257, coprime with the 64-value period.
        let rows = if compression.is_some() { 8224 } else { 2048 };
        let values = arrow_cast::cast(
            &Float64Array::from_iter_values((0..rows).map(|i| {
                let value = if compression.is_some() {
                    i % 64
                } else {
                    i % 97
                };
                value as f64 / 1000.0
            })),
            &data_type,
        )
        .unwrap();
        let mut metadata = HashMap::from([
            (crate::constants::ALP_META_KEY.to_string(), "on".to_string()),
            (DICT_DIVISOR_META_KEY.to_string(), u32::MAX.to_string()),
        ]);
        if let Some(compression) = compression {
            metadata.insert(COMPRESSION_META_KEY.to_string(), compression.to_string());
        }
        let item = Field::new("item", data_type, false).with_metadata(metadata);
        let lists = Arc::new(ListArray::new(
            Arc::new(item),
            OffsetBuffer::new((0..=rows).collect::<Vec<_>>().into()),
            values,
            None,
        ));
        let field =
            Field::new("lists", lists.data_type().clone(), false).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]));
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![lists]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let PageEncoding::Planar(page) = &encoded.page_table[0].page_infos[0].encoding else {
            panic!("expected Planar page");
        };
        assert!(matches!(
            page.structure.as_ref().unwrap().codec,
            Some(pb23::structural_plane::Codec::Sparse(_))
        ));
        let Some(pb23::value_plane::Codec::Chunked(values)) =
            page.values.as_ref().unwrap().codec.as_ref()
        else {
            panic!("expected Chunked values");
        };
        let encoding = values.compression.as_ref().unwrap();
        let encoding = if compression.is_some() {
            let Some(pb23::compressive_encoding::Compression::General(wrapper)) =
                &encoding.compression
            else {
                panic!("expected General compression, got {encoding:?}");
            };
            wrapper.values.as_ref().unwrap()
        } else {
            encoding
        };
        assert!(
            matches!(
                encoding.compression,
                Some(pb23::compressive_encoding::Compression::Alp(_))
            ),
            "expected ALP compression, got {encoding:?}"
        );
        let ranges = [1..2, 70..71, 1100..1101];
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &ranges).await;
        let planned = decoder.decoded_bytes(3).unwrap();
        let decoded = decoder.drain(3).unwrap().decode().unwrap();
        let expected = arrow_select::concat::concat_batches(
            &batch.schema(),
            ranges
                .iter()
                .map(|range| batch.slice(range.start as usize, 1))
                .collect::<Vec<_>>()
                .iter(),
        )
        .unwrap();
        assert_eq!(RecordBatch::from(decoded.array.as_struct()), expected);
        // Multiple selections of ALP chunks must size the output reservation
        // from the selected values rather than whole stored chunks.
        assert!(
            planned >= decoded.array.get_buffer_memory_size() as u64,
            "planned {planned} bytes, retained {}",
            decoded.array.get_buffer_memory_size()
        );
    }

    fn assert_retained_dictionary_values(actual: &StructArray, expected: &RecordBatch) {
        let actual_batch = RecordBatch::from(actual);
        assert_eq!(actual_batch.schema(), expected.schema());
        assert_eq!(actual_batch.num_rows(), expected.num_rows());
        let expected = StructArray::from(expected.clone());
        // The writer normalizes null dictionary values into null keys and may
        // merge dictionaries across pages. Compare logical values and schema.
        let compare = make_comparator(actual, &expected, SortOptions::default()).unwrap();
        for row in 0..actual.len() {
            assert_eq!(compare(row, row), std::cmp::Ordering::Equal, "row {row}");
        }
    }

    fn sparse_list_dictionary_values(data: ArrayData, page: usize) -> ArrayData {
        let children = if let DataType::Dictionary(_, value_type) = data.data_type() {
            let nullable = data.child_data()[0].null_count() != 0;
            // Different cardinalities and unused values force cross-page bounds
            // to count dictionary buffers independently of the selected keys.
            let count = 17 + 8 * page;
            let values: ArrayRef = match value_type.as_ref() {
                DataType::Int32 => {
                    Arc::new(Int32Array::from_iter((0..count).map(|i| {
                        (!nullable || i != 0).then_some((page * 100 + i) as i32)
                    })))
                }
                DataType::Boolean => {
                    Arc::new(BooleanArray::from_iter((0..count).map(|i| {
                        (!nullable || i != 0).then_some((i + page).is_multiple_of(2))
                    })))
                }
                _ => arrow_cast::cast(
                    &StringArray::from_iter((0..count).map(|i| {
                        (!nullable || i != 0)
                            .then(|| format!("{page}:{i}").repeat(if i < 4 { i } else { 512 }))
                    })),
                    value_type,
                )
                .unwrap(),
            };
            vec![values.to_data()]
        } else {
            data.child_data()
                .iter()
                .map(|child| sparse_list_dictionary_values(child.clone(), page))
                .collect()
        };
        data.into_builder().child_data(children).build().unwrap()
    }

    async fn check_sparse_list_retained_dictionary(batches: &[RecordBatch], ranges: &[Range<u64>]) {
        let schema = batches[0].schema();
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let mut ordinary =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let mut indices = Vec::new();
        let mut page_start = 0_u32;
        for batch in batches {
            let encoded = encode_batch(
                batch,
                Arc::new(Schema::try_from(schema.as_ref()).unwrap()),
                test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap();
            for column in &encoded.page_table {
                for page in column.page_infos.iter() {
                    let PageEncoding::Planar(page) = &page.encoding else {
                        panic!("expected Planar page");
                    };
                    assert!(matches!(
                        page.structure.as_ref().unwrap().codec,
                        Some(pb23::structural_plane::Codec::Sparse(_))
                    ));
                    assert!(matches!(
                        page.values.as_ref().unwrap().codec.as_ref(),
                        Some(pb23::value_plane::Codec::Chunked(values))
                            if values.dictionary.is_some()
                    ));
                }
            }
            load_struct_pages(&mut ordinary, &encoded, ranges).await;
            load_struct_pages(&mut decoder, &encoded, ranges).await;
            for range in ranges {
                indices.extend(
                    range
                        .clone()
                        .map(|row| page_start + u32::try_from(row).unwrap()),
                );
            }
            page_start += u32::try_from(batch.num_rows()).unwrap();
        }
        // Build the reference from each page once: concatenating one slice per
        // range repeats Boolean dictionary values and can overflow narrow keys.
        let combined =
            StructArray::from(arrow_select::concat::concat_batches(&schema, batches).unwrap());
        let expected =
            arrow_select::take::take(&combined, &arrow_array::UInt32Array::from(indices), None)
                .unwrap();
        let expected = RecordBatch::from(expected.as_struct());
        let decoded = ordinary
            .drain(expected.num_rows() as u64)
            .unwrap()
            .decode()
            .unwrap();
        assert_retained_dictionary_values(decoded.array.as_struct(), &expected);
        let mut start = 0;
        for requested in [1, 2, 7, 33, expected.num_rows() as u64] {
            let remaining = expected.num_rows() as u64 - start;
            if remaining == 0 {
                break;
            }
            let count = requested.min(remaining);
            assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
            assert_eq!(
                decoder
                    .max_rows_to_drain(remaining, u64::MAX)
                    .unwrap()
                    .dictionary_rows,
                None
            );
            let planned = decoder.plan_decoded_bytes(remaining).unwrap();
            assert_eq!(decoder.plan_decoded_bytes(remaining).unwrap(), planned);
            let direct = decoder.decoded_bytes(count).unwrap();
            assert_eq!(decoder.decoded_bytes(count).unwrap(), direct);
            assert_eq!(
                decoder
                    .max_rows_to_drain(remaining, u64::MAX)
                    .unwrap()
                    .dictionary_rows,
                None
            );
            let decoded = decoder.drain(count).unwrap().decode().unwrap();
            assert_retained_dictionary_values(
                decoded.array.as_struct(),
                &expected.slice(start as usize, count as usize),
            );
            let actual = logical_buffer_bytes(&decoded.array.to_data());
            assert!(direct >= actual, "planned {direct} bytes, decoded {actual}");
            let candidate = CANDIDATE_BATCH_SIZES
                .iter()
                .position(|&rows| u64::from(rows) >= count)
                .unwrap();
            assert!(planned[candidate] >= actual);
            assert!(
                decoded.array.get_buffer_memory_size() as u64 <= 2 * direct + 64,
                "retained {} bytes, planned {direct}",
                decoded.array.get_buffer_memory_size()
            );
            start += count;
        }
        assert_eq!(start as usize, expected.num_rows());
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_retained_dictionary(
        #[values(
            DataType::Int32,
            DataType::Boolean,
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Binary,
            DataType::LargeBinary
        )]
        value_type: DataType,
        #[values(DataType::Int8, DataType::UInt64)] key_type: DataType,
        #[values(false, true)] large: bool,
        #[values(false, true)] child_nullable: bool,
        #[values(1, 2)] depth: usize,
        #[values(false, true)] struct_items: bool,
    ) {
        let mut field = list_estimate_field(
            "item",
            DataType::Dictionary(Box::new(key_type), Box::new(value_type)),
            child_nullable,
        );
        for _ in 0..depth {
            if struct_items {
                field = Field::new("item", DataType::Struct(vec![field].into()), true);
            }
            field = Field::new(
                "lists",
                if large {
                    DataType::LargeList(Arc::new(field))
                } else {
                    DataType::List(Arc::new(field))
                },
                child_nullable,
            );
        }
        let field = Field::new("parent", DataType::Struct(vec![field].into()), true).with_metadata(
            HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]),
        );
        let schema = Arc::new(ArrowSchema::new(vec![field.clone()]));
        let batches = (0..2)
            .map(|page| {
                let array = make_array(sparse_list_dictionary_values(
                    list_estimate_array(&field, 64, false).to_data(),
                    page,
                ));
                RecordBatch::try_new(schema.clone(), vec![array]).unwrap()
            })
            .collect::<Vec<_>>();
        check_sparse_list_retained_dictionary(&batches, &[0..3, 5..9, 16..24, 40..57]).await;
    }

    #[rstest::rstest]
    #[case::empty_prefix(false, 0..1)]
    #[case::empty_tail(false, 1..3)]
    #[case::empty_only(false, 2..3)]
    #[case::null_list(true, 0..1)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_retained_dictionary_empty(
        #[case] null_list: bool,
        #[case] range: Range<u64>,
        #[values(
            DataType::Int32,
            DataType::Boolean,
            DataType::Utf8,
            DataType::LargeBinary
        )]
        value_type: DataType,
    ) {
        let field = list_estimate_field(
            "item",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(value_type)),
            false,
        );
        let array = Arc::new(ListArray::new(
            Arc::new(field.clone()),
            OffsetBuffer::new(vec![0_i32, 0, 1, 1].into()),
            list_estimate_array(&field, 1, false),
            null_list.then(|| NullBuffer::from(vec![false, true, true])),
        ));
        let field = Field::new("lists", array.data_type().clone(), null_list).with_metadata(
            HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]),
        );
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        check_sparse_list_retained_dictionary(&[batch], &[range]).await;
    }

    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_retained_dictionary_nested_empty() {
        let field = list_estimate_field(
            "item",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            false,
        );
        let mut offsets = vec![0_i32; 130];
        offsets.push(1);
        let inner = Arc::new(ListArray::new(
            Arc::new(field.clone()),
            OffsetBuffer::new(offsets.into()),
            list_estimate_array(&field, 1, false),
            Some(NullBuffer::from_iter(
                (0..130).map(|i| i == 129 || i % 3 != 0),
            )),
        ));
        let outer = Arc::new(ListArray::new(
            Arc::new(Field::new("item", inner.data_type().clone(), true)),
            OffsetBuffer::new(vec![0_i32, 129, 130].into()),
            inner,
            None,
        ));
        let field =
            Field::new("lists", outer.data_type().clone(), false).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]));
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![outer]).unwrap();
        check_sparse_list_retained_dictionary(&[batch], &[0..1]).await;
    }

    #[tokio::test]
    async fn test_plan_decoded_bytes_sparse_list_retained_dictionary_small_buffers() {
        let dictionary = Arc::new(DictionaryArray::new(
            Int8Array::from(vec![Some(0), None, Some(1)]),
            Arc::new(StringArray::from(vec!["hidden", "real"])),
        ));
        let items = Arc::new(StructArray::new(
            vec![Field::new("value", dictionary.data_type().clone(), true)].into(),
            vec![dictionary],
            Some(NullBuffer::from(vec![false, true, true])),
        ));
        let lists = Arc::new(ListArray::new(
            Arc::new(Field::new("item", items.data_type().clone(), true)),
            OffsetBuffer::new(vec![0_i32, 2, 2, 2, 3].into()),
            items,
            Some(NullBuffer::from(vec![true, false, true, true])),
        ));
        let parent = Arc::new(StructArray::new(
            vec![Field::new("lists", lists.data_type().clone(), true)].into(),
            vec![lists],
            Some(NullBuffer::from(vec![true, true, false, true])),
        ));
        let field =
            Field::new("parent", parent.data_type().clone(), true).with_metadata(HashMap::from([
                (
                    STRUCTURAL_ENCODING_META_KEY.to_string(),
                    STRUCTURAL_ENCODING_SPARSE.to_string(),
                ),
            ]));
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![parent]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..3]).await;
        let estimate = decoder.decoded_bytes(3).unwrap();
        let decoded = decoder.drain(3).unwrap().decode().unwrap();
        assert_retained_dictionary_values(decoded.array.as_struct(), &batch.slice(0, 3));
        assert!(
            estimate >= decoded.array.get_buffer_memory_size() as u64,
            "planned {estimate}, retained {}",
            decoded.array.get_buffer_memory_size()
        );
    }

    #[rstest::rstest]
    #[case::miniblock(TestEncoding::StructuralU32, STRUCTURAL_ENCODING_MINIBLOCK, false)]
    #[case::fullzip(TestEncoding::StructuralU32, STRUCTURAL_ENCODING_FULLZIP, true)]
    #[case::dense_chunked(TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_MINIBLOCK, false)]
    #[case::dense_zipped(TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_FULLZIP, true)]
    #[case::sparse_chunked(TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_SPARSE, false)]
    #[case::sparse_zipped(TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_SPARSE, true)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_struct_variable(
        #[case] encoding: TestEncoding,
        #[case] layout: &str,
        #[case] wide: bool,
        #[values(
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Binary,
            DataType::LargeBinary
        )]
        data_type: DataType,
        #[values(1, 2)] depth: usize,
        #[values(false, true)] child_nullable: bool,
        #[values(false, true)] parent_nulls: bool,
    ) {
        let ranges = [0..3, 5..8, 16..23, 31..48];
        let mut expected = Vec::new();
        let mut decoder = None;
        let page_rows = if wide { 64 } else { 256 };
        for page_index in 0..2 {
            let values = StringArray::from_iter((0..page_rows).map(|i| {
                (!child_nullable || i % 7 != 0).then(|| {
                    if i % 11 == 0 {
                        String::new()
                    } else {
                        format!("{:04x}", page_index * page_rows + i).repeat(if wide {
                            300
                        } else {
                            2
                        })
                    }
                })
            }));
            let mut array = arrow_cast::cast(&values, &data_type).unwrap();
            let mut field = Field::new("value", data_type.clone(), child_nullable);
            if wide {
                field = field.with_metadata(HashMap::from([(
                    COMPRESSION_META_KEY.to_string(),
                    "none".to_string(),
                )]));
            }
            for level in 0..depth {
                let nulls = (parent_nulls && level + 1 == depth)
                    .then(|| NullBuffer::from_iter((0..page_rows).map(|i| i >= 4 && i % 5 != 0)));
                array = Arc::new(StructArray::new(vec![field].into(), vec![array], nulls));
                field = Field::new("parent", array.data_type().clone(), level + 1 == depth);
            }
            field = field.with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                layout.to_string(),
            )]));
            let batch =
                RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
            let encoded = encode_batch(
                &batch,
                Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
                test_encoding_strategy(encoding).as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap();
            let pages = &encoded.page_table[0].page_infos;
            assert_eq!(pages.len(), 1);
            let compression = match &pages[0].encoding {
                PageEncoding::Structural(page) => match page.layout.as_ref().unwrap() {
                    metadata::page_layout::Layout::MiniBlockLayout(page) => {
                        assert!(!wide);
                        assert!(page.dictionary.is_none());
                        page.value_compression.as_ref().unwrap()
                    }
                    metadata::page_layout::Layout::FullZipLayout(page) => {
                        assert!(wide);
                        page.value_compression.as_ref().unwrap()
                    }
                    other => panic!("unexpected page layout: {other:?}"),
                },
                PageEncoding::Planar(page) => {
                    let sparse = matches!(
                        page.structure.as_ref().unwrap().codec,
                        Some(pb23::structural_plane::Codec::Sparse(_))
                    );
                    assert_eq!(
                        sparse,
                        layout == STRUCTURAL_ENCODING_SPARSE && (parent_nulls || child_nullable)
                    );
                    match page.values.as_ref().unwrap().codec.as_ref().unwrap() {
                        pb23::value_plane::Codec::Chunked(page) => {
                            assert!(!wide);
                            assert!(page.dictionary.is_none());
                            page.compression.as_ref().unwrap()
                        }
                        pb23::value_plane::Codec::Zipped(page) => {
                            assert!(wide);
                            page.compression.as_ref().unwrap()
                        }
                        other => panic!("unexpected value codec: {other:?}"),
                    }
                }
                other => panic!("unexpected page encoding: {other:?}"),
            };
            let Some(metadata::compressive_encoding::Compression::Variable(variable)) =
                compression.compression.as_ref()
            else {
                panic!("expected ordinary Variable encoding: {compression:?}");
            };
            if encoding == TestEncoding::StructuralSparse && !wide {
                assert!(!matches!(
                    variable.offsets.as_ref().unwrap().compression,
                    Some(metadata::compressive_encoding::Compression::Flat(_))
                ));
            }
            let decoder = decoder.get_or_insert_with(|| {
                StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false)
                    .unwrap()
            });
            load_struct_pages(decoder, &encoded, &ranges).await;
            expected.extend(ranges.iter().map(|range| {
                batch.slice(range.start as usize, (range.end - range.start) as usize)
            }));
        }
        let expected =
            arrow_select::concat::concat_batches(&expected[0].schema(), &expected).unwrap();
        let mut decoder = decoder.unwrap();
        let mut start = 0;
        for count in [1, 2, 4, 16, 37] {
            let remaining = expected.num_rows() as u64 - start;
            assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let planned = decoder.plan_decoded_bytes(remaining).unwrap();
            assert_eq!(decoder.plan_decoded_bytes(remaining).unwrap(), planned);
            let decoded = decoder.drain(count).unwrap().decode().unwrap();
            assert_eq!(
                RecordBatch::from(decoded.array.as_struct()),
                expected.slice(start as usize, count as usize)
            );
            let candidate = CANDIDATE_BATCH_SIZES
                .iter()
                .position(|&n| u64::from(n) >= count)
                .unwrap();
            let actual = logical_buffer_bytes(&decoded.array.to_data());
            assert!(
                planned[candidate] >= actual,
                "planned {} bytes, decoded {actual}",
                planned[candidate]
            );
            start += count;
        }
        assert_eq!(start as usize, expected.num_rows());
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
    }

    #[tokio::test]
    async fn test_plan_decoded_bytes_struct_independent_nulls() {
        let values =
            StringArray::from_iter((0..64).map(|i| (i % 7 != 0).then(|| format!("value-{i:03}"))));
        let inner = StructArray::new(
            vec![Field::new("value", DataType::Utf8, true)].into(),
            vec![Arc::new(values)],
            Some(NullBuffer::from_iter((0..64).map(|i| i % 3 != 0))),
        );
        let outer = StructArray::new(
            vec![Field::new("inner", inner.data_type().clone(), true)].into(),
            vec![Arc::new(inner)],
            Some(NullBuffer::from_iter((0..64).map(|i| i % 5 != 0))),
        );
        let field =
            Field::new("outer", outer.data_type().clone(), true).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]));
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![Arc::new(outer)],
        )
        .unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(TestEncoding::StructuralSparse).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let PageEncoding::Planar(page) = &encoded.page_table[0].page_infos[0].encoding else {
            panic!("expected a planar page");
        };
        assert!(matches!(
            page.structure.as_ref().unwrap().codec,
            Some(pb23::structural_plane::Codec::Sparse(_))
        ));
        let ranges = [0..3, 5..9, 16..27];
        let selected_rows = ranges.iter().flat_map(Clone::clone).collect::<Vec<_>>();
        let batches = ranges
            .iter()
            .map(|range| batch.slice(range.start as usize, (range.end - range.start) as usize))
            .collect::<Vec<_>>();
        let expected = arrow_select::concat::concat_batches(&batch.schema(), &batches).unwrap();
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &ranges).await;
        let mut start = 0;
        for count in [1, 2, 4, 11] {
            let planned = decoder.plan_decoded_bytes(count).unwrap();
            assert_eq!(decoder.plan_decoded_bytes(count).unwrap(), planned);
            let decoded = decoder.drain(count).unwrap().decode().unwrap();
            let actual = logical_buffer_bytes(&decoded.array.to_data());
            let candidate = CANDIDATE_BATCH_SIZES
                .iter()
                .position(|&n| u64::from(n) >= count)
                .unwrap();
            assert!(planned[candidate] >= actual);
            let output = RecordBatch::from(decoded.array.as_struct());
            assert_eq!(output, expected.slice(start, count as usize));
            let outer = output["outer"].as_struct();
            let inner = outer.column(0).as_struct();
            let values = inner.column(0).as_string::<i32>();
            for (row, &source_row) in selected_rows[start..start + count as usize]
                .iter()
                .enumerate()
            {
                assert_eq!(outer.is_valid(row), source_row % 5 != 0);
                assert_eq!(
                    inner.is_valid(row),
                    source_row % 5 != 0 && source_row % 3 != 0
                );
                assert_eq!(
                    values.is_valid(row),
                    source_row % 5 != 0 && source_row % 3 != 0 && source_row % 7 != 0
                );
            }
            start += count as usize;
        }
        assert_eq!(start, expected.num_rows());
    }

    #[test_log::test(tokio::test)]
    async fn test_ragged_scheduling() {
        // This test covers scheduling when batches straddle page boundaries

        // Create a list with 10k nulls
        let items_builder = Int32Builder::new();
        let mut list_builder = ListBuilder::new(items_builder);
        for _ in 0..10000 {
            list_builder.append_null();
        }
        let list_array = Arc::new(list_builder.finish());
        let int_array = Arc::new(Int32Array::from_iter_values(0..10000));
        let fields = vec![
            Field::new("list", list_array.data_type().clone(), true),
            Field::new("scalar", int_array.data_type().clone(), true),
        ];
        let struct_array = Arc::new(StructArray::new(
            Fields::from(fields),
            vec![list_array, int_array],
            None,
        )) as ArrayRef;
        let struct_arrays = (0..10000)
            // Intentionally skip in some randomish amount to create more ragged scheduling
            .step_by(437)
            .map(|offset| struct_array.slice(offset, 437.min(10000 - offset)))
            .collect::<Vec<_>>();
        check_round_trip_encoding_of_data(struct_arrays, &TestCases::default(), HashMap::new())
            .await;
    }

    /// A null list produces an "invisible" item: a rep/def entry that owns no value in the
    /// leaf page.  The full-zip decoder works out which items own a value from
    /// `max_visible_def`, and adding a second nullable layer *above* the list (the struct
    /// itself) must not move that threshold.  When it does, the decoder hands a value to
    /// every null list and each later value shifts by one.
    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_full_zip_invisible_items_under_nullable_struct(
        #[values(false, true)] variable_width_items: bool,
    ) {
        // struct<x: list<item>> with both layers nullable:
        //   {x: [_, _]} / {x: null} / {x: [_]} / null / {x: [_, _]}
        let (item_type, items): (DataType, ArrayRef) = if variable_width_items {
            (
                DataType::Utf8,
                Arc::new(StringArray::from(vec!["a", "b", "c", "d", "e"])),
            )
        } else {
            (
                DataType::Int32,
                Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            )
        };
        let lists = ListArray::new(
            Arc::new(Field::new("item", item_type, true)),
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 2, 2, 3, 3, 5])),
            items,
            Some(NullBuffer::from(vec![true, false, true, true, true])),
        );
        let fields = Fields::from(vec![Field::new("x", lists.data_type().clone(), true)]);
        let rows = StructArray::new(
            fields,
            vec![Arc::new(lists)],
            Some(NullBuffer::from(vec![true, true, true, false, true])),
        );

        let metadata = HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_FULLZIP.to_string(),
        )]);
        let test_cases = TestCases::default().with_structural_encodings();
        check_round_trip_encoding_of_data(vec![Arc::new(rows)], &test_cases, metadata).await;
    }
    #[rstest::rstest]
    #[case::miniblock(TestEncoding::StructuralU32, STRUCTURAL_ENCODING_MINIBLOCK)]
    #[case::fullzip(TestEncoding::StructuralU32, STRUCTURAL_ENCODING_FULLZIP)]
    #[case::dense(TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_MINIBLOCK)]
    #[case::sparse(TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_SPARSE)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_remaining_lists(
        #[case] encoding: TestEncoding,
        #[case] layout: &str,
        #[values("L", "G", "LL", "LFS", "FSL", "LFSL", "LP", "LFP")] shape: &str,
        #[values(DataType::Utf8, DataType::LargeBinary)] leaf: DataType,
        #[values(false, true)] partial: bool,
    ) {
        let mut field = list_estimate_field(
            "value",
            leaf,
            !shape.contains('P') || layout == STRUCTURAL_ENCODING_SPARSE && shape == "LFP",
        );
        for wrapper in shape.chars().rev() {
            field = match wrapper {
                'L' => list_estimate_field("lists", DataType::List(Arc::new(field)), true),
                'G' => list_estimate_field("lists", DataType::LargeList(Arc::new(field)), true),
                'F' => {
                    list_estimate_field("fixed", DataType::FixedSizeList(Arc::new(field), 3), true)
                }
                'S' => list_estimate_field("structure", DataType::Struct(vec![field].into()), true),
                'P' => {
                    let mut field =
                        list_estimate_field("packed", DataType::Struct(vec![field].into()), true);
                    field
                        .metadata_mut()
                        .insert(PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned());
                    field
                }
                _ => unreachable!(),
            };
        }
        field
            .metadata_mut()
            .insert(STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned());
        let array = list_estimate_array(&field, 49, false).slice(1, 48);
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(encoding).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let schema = Arc::new(ArrowSchema::from(encoded.schema.as_ref()));
        let expected = RecordBatch::try_new(
            schema.clone(),
            vec![arrow_cast::cast(batch.column(0), schema.field(0).data_type()).unwrap()],
        )
        .unwrap();
        let ranges = [0..2, 5..10, 14..20, 31..48];
        let expected = arrow_select::concat::concat_batches(
            &schema,
            ranges
                .iter()
                .map(|range| {
                    expected.slice(range.start as usize, (range.end - range.start) as usize)
                })
                .collect::<Vec<_>>()
                .iter(),
        )
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &ranges).await;
        let mut start = 0;
        for requested in [1, 7, 16, expected.num_rows() as u64] {
            let remaining = expected.num_rows() as u64 - start;
            if remaining == 0 {
                break;
            }
            let rows = if partial {
                requested.min(remaining)
            } else {
                remaining
            };
            assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
            let bound = decoder.decoded_bytes(rows).unwrap();
            assert_eq!(decoder.decoded_bytes(rows).unwrap(), bound);
            assert!(decoder.decoded_bytes(remaining).unwrap() >= bound);
            let decoded = decoder.drain(rows).unwrap().decode().unwrap();
            assert_eq!(
                RecordBatch::from(decoded.array.as_struct()),
                expected.slice(start as usize, rows as usize)
            );
            assert!(bound >= decoded.data_size);
            let retained = decoded.array.get_buffer_memory_size() as u64;
            assert!(bound >= retained, "planned {bound}, retained {retained}");
            start += rows;
        }
        assert_eq!(start as usize, expected.num_rows());
    }

    #[rstest::rstest]
    #[case::plain(TestEncoding::StructuralU32, "none")]
    #[cfg_attr(
        feature = "zstd",
        case::compressed(TestEncoding::StructuralSparse, "zstd")
    )]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_packed_nullable_fsl(
        #[case] encoding: TestEncoding,
        #[case] codec: &str,
    ) {
        let mut fixed = list_estimate_field(
            "fixed",
            DataType::FixedSizeList(
                Arc::new(list_estimate_field("item", DataType::Int32, true)),
                16,
            ),
            false,
        );
        fixed
            .metadata_mut()
            .insert(COMPRESSION_META_KEY.to_owned(), codec.to_owned());
        fixed.metadata_mut().insert(
            crate::constants::AXIS_DELTA_META_KEY.to_owned(),
            "off".to_owned(),
        );
        let mut packed = list_estimate_field("packed", DataType::Struct(vec![fixed].into()), true);
        packed
            .metadata_mut()
            .insert(PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned());
        let mut field = list_estimate_field("lists", DataType::List(Arc::new(packed)), true);
        field.metadata_mut().insert(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_FULLZIP.to_owned(),
        );
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field.clone()])),
            vec![list_estimate_array(&field, 49, false).slice(1, 48)],
        )
        .unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(encoding).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let compression = match &encoded.page_table[0].page_infos[0].encoding {
            PageEncoding::Structural(page) => {
                let metadata::page_layout::Layout::FullZipLayout(page) =
                    page.layout.as_ref().unwrap()
                else {
                    panic!("expected FullZip: {page:?}");
                };
                page.value_compression.as_ref().unwrap()
            }
            PageEncoding::Planar(page) => {
                let pb23::value_plane::Codec::Zipped(page) =
                    page.values.as_ref().unwrap().codec.as_ref().unwrap()
                else {
                    panic!("expected Zipped: {page:?}");
                };
                page.compression.as_ref().unwrap()
            }
            other => panic!("unexpected page: {other:?}"),
        };
        let Some(metadata::compressive_encoding::Compression::VariablePackedStruct(packed)) =
            compression.compression.as_ref()
        else {
            panic!("expected variable packed Struct: {compression:?}");
        };
        let child = packed.fields[0]
            .value
            .as_ref()
            .unwrap()
            .compression
            .as_ref()
            .unwrap();
        if codec == "none" {
            assert!(
                matches!(
                    child,
                    metadata::compressive_encoding::Compression::FixedSizeList(_)
                ),
                "{child:?}"
            );
        } else {
            assert!(
                matches!(
                    child,
                    metadata::compressive_encoding::Compression::General(_)
                ),
                "{child:?}"
            );
        }
        let ranges = [0..2, 5..10, 14..20, 31..48];
        let expected = arrow_select::concat::concat_batches(
            &batch.schema(),
            ranges
                .iter()
                .map(|range| batch.slice(range.start as usize, (range.end - range.start) as usize))
                .collect::<Vec<_>>()
                .iter(),
        )
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(batch.schema().fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &ranges).await;
        let mut start = 0;
        for rows in [1, 7, 22] {
            let bound = decoder.decoded_bytes(rows).unwrap();
            assert_eq!(decoder.decoded_bytes(rows).unwrap(), bound);
            let decoded = decoder.drain(rows).unwrap().decode().unwrap();
            assert_eq!(
                RecordBatch::from(decoded.array.as_struct()),
                expected.slice(start, rows as usize)
            );
            let retained = decoded.array.get_buffer_memory_size() as u64;
            assert!(bound >= retained, "planned {bound}, retained {retained}");
            start += rows as usize;
        }
        assert_eq!(start, expected.num_rows());
    }

    #[derive(Debug)]
    struct EstimateCountingIo {
        inner: BufferScheduler,
        reads: std::sync::atomic::AtomicUsize,
    }

    impl EncodingsIo for EstimateCountingIo {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            priority: u64,
        ) -> futures::future::BoxFuture<'static, lance_core::Result<Vec<bytes::Bytes>>> {
            self.reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.submit_request(ranges, priority)
        }
    }

    #[rstest::rstest]
    #[case::miniblock(TestEncoding::StructuralU32, STRUCTURAL_ENCODING_MINIBLOCK)]
    #[case::fullzip(TestEncoding::StructuralU32, STRUCTURAL_ENCODING_FULLZIP)]
    #[case::dense(TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_MINIBLOCK)]
    #[case::sparse(TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_SPARSE)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_projection(
        #[case] encoding: TestEncoding,
        #[case] layout: &str,
        #[values(
            crate::decoder::ListReadMode::Length,
            crate::decoder::ListReadMode::NonEmpty
        )]
        mode: crate::decoder::ListReadMode,
        #[values(
            DataType::Utf8,
            DataType::LargeBinary,
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::LargeUtf8)),
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Int32, true)), 3)
        )]
        leaf: DataType,
        #[values("none", "fsl", "map", "list")] outer: &str,
    ) {
        fn projected_list_id(field: &lance_core::datatypes::Field) -> Option<FieldId> {
            if matches!(field.data_type(), DataType::List(_)) {
                Some(field.id)
            } else {
                field.children.iter().find_map(projected_list_id)
            }
        }
        let mut field = list_estimate_field(
            "lists",
            DataType::List(Arc::new(list_estimate_field("item", leaf, true))),
            true,
        );
        if outer == "fsl" {
            field = list_estimate_field(
                "fixed",
                DataType::FixedSizeList(
                    Arc::new(list_estimate_field(
                        "structure",
                        DataType::Struct(vec![field].into()),
                        true,
                    )),
                    3,
                ),
                true,
            );
        }
        if outer == "map" {
            field = list_estimate_field(
                "maps",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(
                            vec![
                                list_estimate_field("key", DataType::Int32, false),
                                field.with_name("value"),
                            ]
                            .into(),
                        ),
                        false,
                    )),
                    false,
                ),
                true,
            );
        } else if outer == "list" {
            field = list_estimate_field("outer", DataType::List(Arc::new(field)), true);
        }
        field
            .metadata_mut()
            .insert(STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned());
        let array = list_estimate_array(&field, 49, false).slice(1, 48);
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let encoded = encode_batch(
            &batch,
            Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap()),
            test_encoding_strategy(encoding).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let config = DecoderConfig {
            list_structure: Arc::new(std::collections::BTreeMap::from([(
                projected_list_id(&encoded.schema.fields[0]).unwrap(),
                mode,
            )])),
            ..Default::default()
        };
        let counting = Arc::new(EstimateCountingIo {
            inner: BufferScheduler::new(encoded.data.clone()),
            reads: Default::default(),
        });
        let io: Arc<dyn EncodingsIo> = counting.clone();
        let filter = FilterExpression::no_filter();
        let mut scheduler = DecodeBatchScheduler::try_new(
            &encoded.schema,
            &encoded.top_level_columns,
            &encoded.page_table,
            &Vec::new(),
            encoded.num_rows,
            Arc::new(DecoderPlugins::default()),
            io.clone(),
            Arc::new(LanceCache::with_capacity(1 << 20)),
            &filter,
            &config,
        )
        .await
        .unwrap();
        let schema = Arc::new(ArrowSchema::from(encoded.schema.as_ref()));
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        for message in scheduler
            .schedule_ranges_to_vec(&[0..2, 5..48], &filter, io, None)
            .unwrap()
        {
            for page in message.decoders {
                decoder
                    .accept_page(page.into_structural().0.await.unwrap())
                    .unwrap();
            }
        }
        let expected = arrow_select::concat::concat_batches(
            &batch.schema(),
            &[batch.slice(0, 2), batch.slice(5, 43)],
        )
        .unwrap();
        let mut start = 0;
        for rows in [1, 7, 37] {
            let reads = counting.reads.load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
            let bound = decoder.decoded_bytes(rows).unwrap();
            assert_eq!(decoder.decoded_bytes(rows).unwrap(), bound);
            assert_eq!(
                counting.reads.load(std::sync::atomic::Ordering::Relaxed),
                reads
            );
            let decoded = decoder.drain(rows).unwrap().decode().unwrap();
            assert!(
                bound >= decoded.array.get_buffer_memory_size() as u64,
                "planned {bound}, retained {}",
                decoded.array.get_buffer_memory_size()
            );
            let expected = expected.slice(start, rows as usize);
            let mut actual = decoded.array.as_struct().column(0).clone();
            let mut expected = expected.column(0).clone();
            let mut visible = vec![true; expected.len()];
            if outer == "fsl" {
                for row in 0..expected.len() {
                    assert_eq!(actual.is_null(row), expected.is_null(row));
                }
                let fixed = expected.as_fixed_size_list();
                let structures = fixed.values().as_struct();
                visible = (0..structures.len())
                    .map(|row| fixed.is_valid(row / 3) && structures.is_valid(row))
                    .collect();
                actual = actual
                    .as_fixed_size_list()
                    .values()
                    .as_struct()
                    .column(0)
                    .clone();
                expected = expected
                    .as_fixed_size_list()
                    .values()
                    .as_struct()
                    .column(0)
                    .clone();
            }
            if outer == "map" {
                let actual_map = actual.as_map();
                let expected_map = expected.as_map();
                for row in 0..expected_map.len() {
                    assert_eq!(actual_map.is_null(row), expected_map.is_null(row));
                    assert_eq!(actual_map.value_length(row), expected_map.value_length(row));
                }
                let actual_start = actual_map.value_offsets()[0] as usize;
                let actual_end = actual_map.value_offsets()[actual_map.len()] as usize;
                let expected_start = expected_map.value_offsets()[0] as usize;
                let expected_end = expected_map.value_offsets()[expected_map.len()] as usize;
                actual = actual_map
                    .entries()
                    .column(1)
                    .slice(actual_start, actual_end - actual_start);
                expected = expected_map
                    .entries()
                    .column(1)
                    .slice(expected_start, expected_end - expected_start);
                visible = vec![true; expected.len()];
            }
            let actual = actual.as_list::<i32>();
            let expected = expected.as_list::<i32>();
            assert_eq!(actual.len(), expected.len());
            for (row, is_visible) in visible.into_iter().enumerate() {
                if !is_visible {
                    continue;
                }
                assert_eq!(actual.is_null(row), expected.is_null(row));
                if !actual.is_null(row) {
                    match mode {
                        crate::decoder::ListReadMode::Length => {
                            assert_eq!(actual.value_length(row), expected.value_length(row))
                        }
                        crate::decoder::ListReadMode::NonEmpty => {
                            assert_eq!(actual.value_length(row) > 0, expected.value_length(row) > 0)
                        }
                    }
                }
            }
            start += rows as usize;
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_projection_mixed_pages(
        #[values(TestEncoding::StructuralU32, TestEncoding::StructuralSparse)]
        encoding: TestEncoding,
        #[values(
            crate::decoder::ListReadMode::Length,
            crate::decoder::ListReadMode::NonEmpty
        )]
        mode: crate::decoder::ListReadMode,
    ) {
        let mut packed = list_estimate_field(
            "packed",
            DataType::Struct(vec![list_estimate_field("value", DataType::LargeUtf8, false)].into()),
            true,
        );
        packed
            .metadata_mut()
            .insert(PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned());
        let mut field = list_estimate_field("lists", DataType::List(Arc::new(packed)), true);
        field.metadata_mut().insert(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_FULLZIP.to_owned(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![field.clone()]));
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        let mut batches = Vec::new();
        let mut inputs = Vec::new();
        for all_null in [true, false] {
            let array = if all_null {
                arrow_array::new_null_array(field.data_type(), 8)
            } else {
                list_estimate_array(&field, 8, false)
            };
            let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
            let encoded = encode_batch(
                &batch,
                Arc::new(Schema::try_from(schema.as_ref()).unwrap()),
                test_encoding_strategy(encoding).as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap();
            match &encoded.page_table[0].page_infos[0].encoding {
                PageEncoding::Structural(page) => {
                    assert_eq!(
                        matches!(
                            page.layout.as_ref().unwrap(),
                            metadata::page_layout::Layout::ConstantLayout(_)
                        ),
                        all_null
                    );
                    if !all_null {
                        assert!(matches!(
                            page.layout.as_ref().unwrap(),
                            metadata::page_layout::Layout::FullZipLayout(_)
                        ));
                    }
                }
                PageEncoding::Planar(page) => {
                    assert_eq!(
                        matches!(
                            page.values.as_ref().unwrap().codec,
                            Some(pb23::value_plane::Codec::None(_))
                        ),
                        all_null
                    );
                    if !all_null {
                        assert!(matches!(
                            page.values.as_ref().unwrap().codec,
                            Some(pb23::value_plane::Codec::Zipped(_))
                        ));
                    }
                }
                other => panic!("unexpected page: {other:?}"),
            }
            let config = DecoderConfig {
                list_structure: Arc::new(std::collections::BTreeMap::from([(
                    encoded.schema.fields[0].id,
                    mode,
                )])),
                ..Default::default()
            };
            let input = Arc::new(EstimateCountingIo {
                inner: BufferScheduler::new(encoded.data.clone()),
                reads: Default::default(),
            });
            let io: Arc<dyn EncodingsIo> = input.clone();
            let filter = FilterExpression::no_filter();
            let mut scheduler = DecodeBatchScheduler::try_new(
                &encoded.schema,
                &encoded.top_level_columns,
                &encoded.page_table,
                &Vec::new(),
                encoded.num_rows,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::with_capacity(1 << 20)),
                &filter,
                &config,
            )
            .await
            .unwrap();
            for message in scheduler
                .schedule_ranges_to_vec(&[0..8], &filter, io, None)
                .unwrap()
            {
                for page in message.decoders {
                    decoder
                        .accept_page(page.into_structural().0.await.unwrap())
                        .unwrap();
                }
            }
            inputs.push(input);
            batches.push(batch);
        }
        let expected = arrow_select::concat::concat_batches(&schema, &batches).unwrap();
        let reads = inputs
            .iter()
            .map(|input| input.reads.load(std::sync::atomic::Ordering::Relaxed))
            .collect::<Vec<_>>();
        let mut start = 0;
        for rows in [3, 7, 6] {
            let bound = decoder.decoded_bytes(rows).unwrap();
            assert_eq!(decoder.decoded_bytes(rows).unwrap(), bound);
            let decoded = decoder.drain(rows).unwrap().decode().unwrap();
            assert!(bound >= decoded.array.get_buffer_memory_size() as u64);
            let actual = decoded.array.as_struct().column(0).as_list::<i32>();
            let expected = expected.slice(start, rows as usize);
            let expected = expected.column(0).as_list::<i32>();
            for row in 0..rows as usize {
                assert_eq!(actual.is_null(row), expected.is_null(row));
                if actual.is_valid(row) {
                    match mode {
                        crate::decoder::ListReadMode::Length => {
                            assert_eq!(actual.value_length(row), expected.value_length(row))
                        }
                        crate::decoder::ListReadMode::NonEmpty => {
                            assert_eq!(actual.value_length(row) > 0, expected.value_length(row) > 0)
                        }
                    }
                }
            }
            start += rows as usize;
        }
        assert_eq!(start, expected.num_rows());
        assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
        assert_eq!(
            inputs
                .iter()
                .map(|input| input.reads.load(std::sync::atomic::Ordering::Relaxed))
                .collect::<Vec<_>>(),
            reads
        );
    }

    #[rstest::rstest]
    #[case::list(false, false)]
    #[case::large_list(true, false)]
    #[case::list_map(false, true)]
    #[case::large_list_map(true, true)]
    #[tokio::test]
    async fn test_plan_decoded_bytes_list_blob_descriptors(
        #[case] large: bool,
        #[case] map: bool,
        #[values((TestEncoding::StructuralU32, STRUCTURAL_ENCODING_MINIBLOCK),
            (TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_MINIBLOCK),
            (TestEncoding::StructuralSparse, STRUCTURAL_ENCODING_SPARSE))]
        layout: (TestEncoding, &str),
    ) {
        let kind = Arc::new(arrow_array::UInt8Array::from(vec![
            BlobKind::External as u8;
            12
        ])) as ArrayRef;
        let position = Arc::new(arrow_array::UInt64Array::from(vec![2; 12])) as ArrayRef;
        let size = Arc::new(arrow_array::UInt64Array::from(vec![1_u64 << 40; 12])) as ArrayRef;
        let id = Arc::new(arrow_array::UInt32Array::from(vec![0; 12])) as ArrayRef;
        let uri = Arc::new(StringArray::from_iter_values(
            (0..12).map(|i| format!("s3://bucket/object-{i}")),
        )) as ArrayRef;
        let prepared: ArrayRef = Arc::new(StructArray::new(
            BLOB_V2_PREPARED_FIELDS.clone(),
            vec![
                kind.clone(),
                arrow_array::new_null_array(&DataType::LargeBinary, 12),
                uri.clone(),
                id.clone(),
                size.clone(),
                position.clone(),
            ],
            None,
        ));
        let descriptors: ArrayRef = Arc::new(StructArray::new(
            BLOB_V2_DESC_FIELDS.clone(),
            vec![kind, position, size, id, uri],
            None,
        ));
        let wrap = |mut array: ArrayRef| {
            let mut field =
                Field::new("blob", array.data_type().clone(), true).with_metadata(HashMap::from([
                    (
                        lance_arrow::ARROW_EXT_NAME_KEY.to_owned(),
                        lance_arrow::BLOB_V2_EXT_NAME.to_owned(),
                    ),
                ]));
            if map {
                let entries = StructArray::new(
                    vec![
                        Field::new("key", DataType::Int32, false),
                        field.with_name("value"),
                    ]
                    .into(),
                    vec![
                        Arc::new(Int32Array::from((0..12).collect::<Vec<_>>())),
                        array,
                    ],
                    None,
                );
                array = Arc::new(arrow_array::MapArray::new(
                    Arc::new(Field::new("entries", entries.data_type().clone(), false)),
                    OffsetBuffer::from_lengths([2; 6]),
                    entries,
                    None,
                    false,
                ));
                field = Field::new("map", array.data_type().clone(), true);
            }
            let length = array.len();
            array = if large {
                Arc::new(LargeListArray::new(
                    Arc::new(field),
                    OffsetBuffer::from_lengths([length / 3; 3]),
                    array,
                    Some(NullBuffer::from(vec![true, false, true])),
                ))
            } else {
                Arc::new(ListArray::new(
                    Arc::new(field),
                    OffsetBuffer::from_lengths([length / 3; 3]),
                    array,
                    Some(NullBuffer::from(vec![true, false, true])),
                ))
            };
            array
        };
        let array = wrap(prepared);
        let expected = wrap(descriptors);
        let field = Field::new("lists", array.data_type().clone(), true).with_metadata(
            HashMap::from([(STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.1.to_owned())]),
        );
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let mut schema = Schema::try_from(batch.schema().as_ref()).unwrap();
        schema.fields[0].unload_blobs_recursive();
        let encoded = encode_batch(
            &batch,
            Arc::new(schema),
            test_encoding_strategy(layout.0).as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        let schema = Arc::new(ArrowSchema::from(encoded.schema.as_ref()));
        let expected = RecordBatch::try_new(
            schema.clone(),
            vec![arrow_cast::cast(&expected, schema.field(0).data_type()).unwrap()],
        )
        .unwrap();
        let mut decoder =
            StructuralStructDecoder::new(schema.fields.clone(), true, true, false).unwrap();
        load_struct_pages(&mut decoder, &encoded, &[0..3]).await;
        for row in 0..3 {
            let bound = decoder.decoded_bytes(1).unwrap();
            assert!(
                bound < 1_000_000,
                "descriptor bound must not include external blob payloads"
            );
            assert_eq!(decoder.decoded_bytes(1).unwrap(), bound);
            let decoded = decoder.drain(1).unwrap().decode().unwrap();
            assert!(bound >= decoded.array.get_buffer_memory_size() as u64);
            assert_eq!(
                RecordBatch::from(decoded.array.as_struct()),
                expected.slice(row, 1)
            );
        }
    }
}
