// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Sparse structure composed with independently scheduled value storage.

use super::super::field::{
    EmptyMaterialization, empty_materialization_bytes, fixed_width_decoded_bytes,
};
use super::super::structural_encoder::{
    DensePageEncoding, FixedSizeListFallback, FixedSizeListLayouts, FixedSizeListPage,
    FixedSizeListRequest, PageFinalizer, PrimitiveEncodeAttempt,
};
use super::*;
use crate::compression::{PlanarDecompressionStrategy, VariableWidthOffsets};
use crate::data::VariableWidthBlock;
use crate::decoder::{
    DictionarySizeEstimate, RepeatedDictionarySizeEstimate, RepeatedSizeEstimate,
    VariablePageDecodePlan,
};
use crate::encodings::physical::block::PARALLEL_MIN_BYTES;
use crate::format::{pb23, planar::sparse_values_from_execution};
use arrow_array::{cast::AsArray, new_null_array};
use arrow_buffer::ArrowNativeType;
use arrow_data::transform::MutableArrayData;
use lance_arrow::dictionary::trim_dictionaries;

pub(in crate::encodings::logical::primitive) fn materialize_sparse_values(
    arrays: &[ArrayRef],
    positions: &LeafPositions,
) -> Result<DataBlock> {
    let array = gather_materialized_values(arrays, positions)?;
    Ok(
        DataBlock::from_arrays_with_deferred_bit_width(&[array], positions.len())
            .remove_outer_validity(),
    )
}

fn gather_materialized_values(arrays: &[ArrayRef], positions: &LeafPositions) -> Result<ArrayRef> {
    // A packed struct can hold a dictionary with entries no key addresses, which panics below.
    let data = arrays
        .iter()
        .map(|array| trim_dictionaries(array).to_data())
        .collect::<Vec<_>>();
    let mut selected = MutableArrayData::new(
        data.iter().collect(),
        false,
        usize_from_u64(positions.len(), "materialized values")?,
    );
    for_each_materialized_range(arrays, positions, |array_index, range| {
        Ok(selected.try_extend(array_index, range.start, range.end)?)
    })?;
    Ok(make_array(selected.freeze()))
}

/// Calls `visit` with an array index and a range within that array for each run of
/// materialized slots.
fn for_each_materialized_range(
    arrays: &[ArrayRef],
    positions: &LeafPositions,
    mut visit: impl FnMut(usize, Range<usize>) -> Result<()>,
) -> Result<()> {
    let mut array_index = 0;
    let mut array_start = 0;
    for range in positions.ranges() {
        let mut start = range.start as usize;
        let end = range.end as usize;
        while start < end {
            let array = arrays.get(array_index).ok_or_else(|| {
                Error::invalid_input("Materialized range exceeds the value arrays")
            })?;
            let array_end = array_start + array.len();
            if start >= array_end {
                array_index += 1;
                array_start = array_end;
                continue;
            }
            let take_end = end.min(array_end);
            visit(array_index, start - array_start..take_end - array_start)?;
            start = take_end;
        }
    }
    Ok(())
}

/// Rejects a packed struct that has a null child in a materialized slot.
///
/// Packed structs do not store child validity, so the null would read back as a value.
/// Children of a null struct can be null because sparse pages omit that slot.
fn reject_packed_child_nulls(
    field: &Field,
    arrays: &[ArrayRef],
    positions: &LeafPositions,
) -> Result<()> {
    if !matches!(field.data_type(), DataType::Struct(_)) {
        return Ok(());
    }
    for_each_materialized_range(arrays, positions, |array_index, range| {
        match null_child_path(&arrays[array_index], &range) {
            Some(path) => Err(Error::not_supported_source(
                format!(
                    "Packed struct field '{}' has a null in child '{}', which packed struct encoding does not support",
                    field.name, path
                )
                .into(),
            )),
            None => Ok(()),
        }
    })
}

/// Returns the path of the first descendant of a struct array with a null in `range`.
fn null_child_path(array: &ArrayRef, range: &Range<usize>) -> Option<String> {
    let array = array.as_struct_opt()?;
    array
        .fields()
        .iter()
        .zip(array.columns())
        .find_map(|(field, child)| {
            let has_null = child.data_type() == &DataType::Null
                || child.nulls().is_some_and(|nulls| {
                    nulls.null_count() > 0 && nulls.slice(range.start, range.len()).null_count() > 0
                });
            if has_null {
                return Some(field.name().clone());
            }
            null_child_path(child, range).map(|path| format!("{}.{path}", field.name()))
        })
}

/// Reuse a binary payload when omitted null slots contain no bytes.
fn compact_variable_offsets(
    mut data: crate::data::VariableWidthBlock,
    positions: &LeafPositions,
) -> Result<Option<DataBlock>> {
    let width = usize::from(data.bits_per_offset / 8);
    if ![4, 8].contains(&width) {
        return Ok(None);
    }
    let offsets = data.offsets.as_ref();
    let offset = |index: u64| -> Result<&[u8]> {
        let start = usize_from_u64(index, "variable value index")?
            .checked_mul(width)
            .ok_or_else(|| Error::invalid_input("Variable offset index overflows"))?;
        let end = start
            .checked_add(width)
            .ok_or_else(|| Error::invalid_input("Variable offset end overflows"))?;
        offsets
            .get(start..end)
            .ok_or_else(|| Error::invalid_input("Variable offset is missing"))
    };
    let capacity = usize_from_u64(positions.len(), "selected variable values")?
        .checked_add(1)
        .and_then(|len| len.checked_mul(width))
        .ok_or_else(|| Error::invalid_input("Selected variable offset byte count overflows"))?;
    let mut selected = Vec::with_capacity(capacity);
    selected.extend_from_slice(offset(0)?);
    let mut previous = 0;
    for range in positions.ranges() {
        if offset(previous)? != offset(range.start)? {
            return Ok(None);
        }
        for index in range.clone() {
            selected.extend_from_slice(offset(index + 1)?);
        }
        previous = range.end;
    }
    if offset(previous)? != offset(data.num_values)? {
        return Ok(None);
    }
    data.offsets = LanceBuffer::from(selected);
    data.num_values = positions.len();
    data.block_info = BlockInfo::new();
    let mut data = DataBlock::VariableWidth(data);
    data.compute_stat();
    Ok(Some(data))
}

fn scatter_variable_offsets<T: ArrowNativeType>(
    compact_offsets: &[T],
    num_non_null: usize,
    positions: &LeafPositions,
    slots: usize,
    out_offsets: &mut Vec<T>,
) -> Result<()> {
    if compact_offsets.len() < num_non_null + 1 {
        return Err(Error::invalid_input(
            "Variable-width offset buffer is shorter than decoded value count",
        ));
    }
    let mut output_offset = 0usize;
    let mut value_offset = 0usize;
    let mut current_offset = compact_offsets[0];
    for range in positions.ranges() {
        let start = usize_from_u64(range.start, "restored slot start")?;
        let end = usize_from_u64(range.end, "restored slot end")?;
        if end > slots || start < output_offset {
            return Err(Error::invalid_input(
                "Materialized ranges exceed or overlap leaf slots",
            ));
        }
        let count = end - start;
        if count > num_non_null - value_offset {
            return Err(Error::invalid_input(
                "Materialized range exceeds decoded values",
            ));
        }
        out_offsets.resize(out_offsets.len() + (start - output_offset), current_offset);
        let run_offsets = &compact_offsets[value_offset + 1..value_offset + 1 + count];
        out_offsets.extend_from_slice(run_offsets);
        if let Some(&last) = run_offsets.last() {
            current_offset = last;
        }
        output_offset = end;
        value_offset += count;
    }
    if value_offset != num_non_null {
        return Err(Error::invalid_input(
            "Decoded values exceed materialized ranges",
        ));
    }
    out_offsets.resize(out_offsets.len() + (slots - output_offset), current_offset);
    Ok(())
}

/// Expand compact non-null variable-width offsets across sparse `slots` without copying payload bytes.
fn restore_variable_width_slots(
    var_block: VariableWidthBlock,
    positions: &LeafPositions,
    slots: usize,
) -> Result<DataBlock> {
    let num_non_null = usize_from_u64(var_block.num_values, "decoded variable value count")?;
    let offsets = match var_block.bits_per_offset {
        32 => {
            let required_bytes = (num_non_null + 1)
                .checked_mul(std::mem::size_of::<i32>())
                .ok_or_else(|| Error::invalid_input("Variable offset byte count overflows"))?;
            if var_block.offsets.len() < required_bytes {
                return Err(Error::invalid_input(
                    "Variable-width offsets buffer is shorter than expected",
                ));
            }
            let src = var_block
                .offsets
                .slice_with_length(0, required_bytes)
                .borrow_to_typed_slice::<i32>();
            let mut out = Vec::with_capacity(slots + 1);
            out.push(src[0]);
            scatter_variable_offsets(src.as_ref(), num_non_null, positions, slots, &mut out)?;
            LanceBuffer::reinterpret_vec(out)
        }
        64 => {
            let required_bytes = (num_non_null + 1)
                .checked_mul(std::mem::size_of::<i64>())
                .ok_or_else(|| Error::invalid_input("Variable offset byte count overflows"))?;
            if var_block.offsets.len() < required_bytes {
                return Err(Error::invalid_input(
                    "Variable-width offsets buffer is shorter than expected",
                ));
            }
            let src = var_block
                .offsets
                .slice_with_length(0, required_bytes)
                .borrow_to_typed_slice::<i64>();
            let mut out = Vec::with_capacity(slots + 1);
            out.push(src[0]);
            scatter_variable_offsets(src.as_ref(), num_non_null, positions, slots, &mut out)?;
            LanceBuffer::reinterpret_vec(out)
        }
        other => {
            return Err(Error::invalid_input(format!(
                "Unsupported variable-width offset bit width: {other}"
            )));
        }
    };
    Ok(DataBlock::VariableWidth(VariableWidthBlock {
        data: var_block.data,
        offsets,
        bits_per_offset: var_block.bits_per_offset,
        num_values: slots as u64,
        block_info: BlockInfo::new(),
    }))
}

fn restore_leaf_slots(
    array: &dyn Array,
    positions: &LeafPositions,
    slots: usize,
) -> Result<ArrayRef> {
    let data = array.to_data();
    // The decoder's nested fields can be more permissive than the Arrow
    // schema. Never synthesize child nulls while filling masked parent slots.
    let placeholder = if array.data_type().is_nested() {
        Some(super::super::structure::valid_placeholder(
            arrow_data::ArrayData::new_null(array.data_type(), 1),
        )?)
    } else {
        None
    };
    let mut sources = vec![&data];
    sources.extend(placeholder.iter());
    let mut restored = MutableArrayData::new(sources, placeholder.is_none(), slots);
    let fill = |out: &mut MutableArrayData<'_>, count| -> Result<()> {
        if placeholder.is_some() {
            for _ in 0..count {
                out.try_extend(1, 0, 1)?;
            }
        } else {
            out.try_extend_nulls(count)?;
        }
        Ok(())
    };
    let mut output_offset = 0usize;
    let mut value_offset = 0usize;
    for range in positions.ranges() {
        if range.end > slots as u64 || range.start < output_offset as u64 {
            return Err(Error::invalid_input(
                "Materialized ranges exceed or overlap leaf slots",
            ));
        }
        let start = range.start as usize;
        let end = range.end as usize;
        let count = end - start;
        if count > array.len() - value_offset {
            return Err(Error::invalid_input(
                "Materialized range exceeds decoded values",
            ));
        }
        fill(&mut restored, start - output_offset)?;
        restored.try_extend(0, value_offset, value_offset + count)?;
        output_offset = end;
        value_offset += count;
    }
    if value_offset != array.len() {
        return Err(Error::invalid_input(
            "Decoded values exceed materialized ranges",
        ));
    }
    fill(&mut restored, slots - output_offset)?;
    Ok(make_array(restored.freeze()))
}

// Stream runs without expanding a strided selection into a vector of ranges.
fn positions_as_ranges(positions: &SparsePositionPlan) -> impl Iterator<Item = Range<u64>> + '_ {
    let (start, step, len) = positions.progression().unwrap_or((0, 1, 0));
    let explicit: &[u64] = match positions {
        SparsePositionPlan::Explicit(values) => values,
        _ => &[],
    };
    let runs = if step == 1 { u64::from(len != 0) } else { len };
    (0..runs)
        .map(move |i| {
            let first = start + i * step;
            first..first + if step == 1 { len } else { 1 }
        })
        .chain(
            explicit
                .chunk_by(|a, b| *a + 1 == *b)
                .map(|run| run[0]..run[0] + run.len() as u64),
        )
}

fn valid_ranges(validity: &SparseValiditySet, len: u64) -> impl Iterator<Item = Range<u64>> + '_ {
    let ranges = positions_as_ranges(&validity.positions);
    if validity.meaning == SparseValidityMeaning::ValidPositions {
        return itertools::Either::Left(ranges);
    }
    let mut cursor = 0;
    itertools::Either::Right(
        ranges
            .chain(std::iter::once(len..len))
            .filter_map(move |range| {
                let gap = cursor..range.start;
                cursor = range.end;
                (!gap.is_empty()).then_some(gap)
            }),
    )
}

fn intersect_ranges(
    left: impl Iterator<Item = Range<u64>>,
    right: impl Iterator<Item = Range<u64>>,
) -> impl Iterator<Item = Range<u64>> {
    let mut left = left.peekable();
    let mut right = right.peekable();
    std::iter::from_fn(move || {
        loop {
            let a = left.peek()?;
            let b = right.peek()?;
            let range = a.start.max(b.start)..a.end.min(b.end);
            if a.end < b.end {
                left.next();
            } else {
                right.next();
            }
            if !range.is_empty() {
                return Some(range);
            }
        }
    })
}

// Intersecting strided layers can produce a run every few slots. In that case
// store one bit per slot and one prefix count per block for bounded-cost takes.
#[derive(Debug, PartialEq)]
pub(in crate::encodings::logical::primitive) struct RankedBitmap {
    bits: BooleanBuffer,
    ranks: Vec<u64>,
}

impl RankedBitmap {
    const BLOCK: usize = 1024;

    fn new(bits: BooleanBuffer) -> Self {
        let mut ranks = Vec::with_capacity(bits.len().div_ceil(Self::BLOCK) + 1);
        let mut count = 0;
        ranks.push(count);
        for start in (0..bits.len()).step_by(Self::BLOCK) {
            count += bits
                .slice(start, Self::BLOCK.min(bits.len() - start))
                .count_set_bits() as u64;
            ranks.push(count);
        }
        Self { bits, ranks }
    }

    fn rank(&self, slot: u64) -> u64 {
        let slot = slot as usize;
        let block = slot / Self::BLOCK;
        self.ranks[block]
            + self
                .bits
                .slice(block * Self::BLOCK, slot % Self::BLOCK)
                .count_set_bits() as u64
    }

    fn select(
        self: &Arc<Self>,
        ranges: &[Range<u64>],
        slots: u64,
        label: &str,
    ) -> Result<LeafSelection> {
        if matches!(ranges, [range] if *range == (0..slots)) {
            let positions = LeafPositions::Bitmap(self.clone());
            return Ok(LeafSelection {
                ordinal_ranges: full_ranges(positions.len()),
                positions,
            });
        }
        let len = validate_slice_ranges(ranges, slots, label)?;
        let mut ordinals = Vec::new();
        let mut bits = BooleanBufferBuilder::new(usize_from_u64(len, label)?);
        for range in ranges {
            push_coalesced_range(&mut ordinals, self.rank(range.start)..self.rank(range.end));
            bits.append_buffer(
                &self
                    .bits
                    .slice(range.start as usize, (range.end - range.start) as usize),
            );
        }
        Ok(LeafSelection {
            positions: LeafPositions::Bitmap(Arc::new(Self::new(bits.finish()))),
            ordinal_ranges: ordinals,
        })
    }
}

// The complement of a few nulls can contain millions of values. Retain
// consecutive runs and their starting ordinals instead of expanding the page.
#[derive(Debug, PartialEq)]
pub(in crate::encodings::logical::primitive) enum LeafPositions {
    Set(SparsePositionPlan),
    Runs(Vec<(Range<u64>, u64)>),
    Masked(Vec<MaskedRun>),
    Bitmap(Arc<RankedBitmap>),
}

// Each null in an arithmetic progression masks one leaf or a whole FSL group.
// Keep source coordinates when slicing so a selection may cut through a group.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::encodings::logical::primitive) struct MaskedRun {
    output: Range<u64>,
    source: u64,
    ordinal: u64,
    nulls: SparsePositionPlan,
    width: u64,
}

impl MaskedRun {
    fn rank(&self, slot: u64) -> u64 {
        let group = slot / self.width;
        let masked = self.nulls.rank(group) * self.width
            + if self.nulls.contains(group) {
                slot % self.width
            } else {
                0
            };
        slot - masked
    }

    fn ordinal_at(&self, output: u64) -> u64 {
        self.ordinal
            + (self.rank(self.source + (output - self.output.start)) - self.rank(self.source))
    }

    fn ranges(&self) -> impl Iterator<Item = Range<u64>> + '_ {
        let (start, step, _) = self.nulls.progression().unwrap();
        let end = self.source + (self.output.end - self.output.start);
        let first = self.nulls.rank(self.source / self.width);
        let last = self.nulls.rank(end.div_ceil(self.width));
        let mut cursor = self.source;
        (first..=last).filter_map(move |i| {
            let stop = if i == last {
                end
            } else {
                (start + i * step) * self.width
            };
            let begin = cursor;
            if i != last {
                cursor = stop + self.width;
            }
            (begin < stop).then(|| {
                self.output.start + (begin - self.source)..self.output.start + (stop - self.source)
            })
        })
    }
}

struct LeafSelection {
    positions: LeafPositions,
    ordinal_ranges: Vec<Range<u64>>,
}

impl LeafPositions {
    fn from_stream(
        mut ranges: impl Iterator<Item = Range<u64>>,
        mask: Option<(&SparseValiditySet, u64)>,
        slots: u64,
    ) -> Result<Self> {
        // Stop buffering runs once their index would cost more than one bit per
        // leaf. Keep a few runs even for tiny pages.
        let run_size = if mask.is_some() {
            size_of::<MaskedRun>()
        } else {
            size_of::<(Range<u64>, u64)>()
        };
        let budget = (slots as usize / 8 / run_size).max(4);
        let mut compact = Vec::new();
        while let Some(range) = ranges.next() {
            if compact.len() == budget {
                let all = compact
                    .into_iter()
                    .chain(std::iter::once(range))
                    .chain(ranges);
                let selected = if let Some((validity, groups)) = mask {
                    let width = slots / groups;
                    let visible =
                        valid_ranges(validity, groups).map(move |r| r.start * width..r.end * width);
                    itertools::Either::Left(intersect_ranges(all, visible))
                } else {
                    itertools::Either::Right(all)
                };
                let mut bits = BooleanBufferBuilder::new(usize_from_u64(slots, "leaf slots")?);
                for run in selected {
                    bits.append_n(run.start as usize - bits.len(), false);
                    bits.append_n((run.end - run.start) as usize, true);
                }
                bits.append_n(slots as usize - bits.len(), false);
                return Ok(Self::Bitmap(Arc::new(RankedBitmap::new(bits.finish()))));
            }
            compact.push(range);
        }
        if let Some((validity, groups)) = mask {
            let mut ordinal = 0;
            let runs = compact
                .into_iter()
                .map(|output| {
                    let run = MaskedRun {
                        source: output.start,
                        output,
                        ordinal,
                        nulls: validity.positions.clone(),
                        width: slots / groups,
                    };
                    ordinal = run.ordinal_at(run.output.end);
                    run
                })
                .collect();
            return Ok(Self::Masked(runs));
        }
        Self::from_ranges(compact, slots)
    }

    fn from_ranges(ranges: Vec<Range<u64>>, slots: u64) -> Result<Self> {
        // For fragmented selections, explicit positions can be smaller than
        // the run index and may collapse to a single arithmetic progression.
        let count: u64 = ranges.iter().map(|range| range.end - range.start).sum();
        if ranges.len() <= 1 || count <= ranges.len() as u64 * 3 {
            return Ok(Self::Set(position_segments_to_set(
                ranges,
                slots,
                "materialized leaf",
            )?));
        }
        let mut ordinal = 0;
        let runs = ranges
            .into_iter()
            .map(|range| {
                let start = ordinal;
                ordinal += range.end - range.start;
                (range, start)
            })
            .collect();
        Ok(Self::Runs(runs))
    }

    pub(in crate::encodings::logical::primitive) fn len(&self) -> u64 {
        match self {
            Self::Set(set) => set.len(),
            Self::Bitmap(bitmap) => *bitmap.ranks.last().unwrap(),
            Self::Masked(runs) => runs.last().map_or(0, |run| run.ordinal_at(run.output.end)),
            Self::Runs(runs) => runs
                .last()
                .map_or(0, |(run, ordinal)| ordinal + (run.end - run.start)),
        }
    }

    /// Number of materialized leaf entries strictly before `slot`.
    fn rank(&self, slot: u64) -> u64 {
        match self {
            Self::Set(set) => set.rank(slot),
            Self::Bitmap(bitmap) => bitmap.rank(slot),
            Self::Runs(runs) => {
                let idx = runs.partition_point(|(run, _)| run.end <= slot);
                match runs.get(idx) {
                    Some((run, ordinal)) if slot > run.start => ordinal + (slot - run.start),
                    Some((_, ordinal)) => *ordinal,
                    None => self.len(),
                }
            }
            Self::Masked(runs) => {
                let idx = runs.partition_point(|run| run.output.end <= slot);
                match runs.get(idx) {
                    Some(run) if slot > run.output.start => run.ordinal_at(slot),
                    Some(run) => run.ordinal,
                    None => self.len(),
                }
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn deep_size(&self) -> usize {
        match self {
            Self::Set(set) => set.deep_size(),
            Self::Bitmap(bitmap) => {
                size_of::<RankedBitmap>()
                    + bitmap.bits.inner().capacity()
                    + bitmap.ranks.capacity() * size_of::<u64>()
            }
            Self::Masked(runs) => runs.capacity() * std::mem::size_of::<MaskedRun>(),
            Self::Runs(runs) => runs.capacity() * std::mem::size_of::<(Range<u64>, u64)>(),
        }
    }

    fn contains(&self, slot: u64) -> bool {
        match self {
            Self::Set(set) => set.contains(slot),
            Self::Bitmap(bitmap) => bitmap.bits.value(slot as usize),
            Self::Masked(runs) => runs
                .get(runs.partition_point(|run| run.output.end <= slot))
                .is_some_and(|run| {
                    run.output.contains(&slot)
                        && !run
                            .nulls
                            .contains((run.source + (slot - run.output.start)) / run.width)
                }),
            Self::Runs(runs) => runs
                .get(runs.partition_point(|(run, _)| run.end <= slot))
                .is_some_and(|(run, _)| run.contains(&slot)),
        }
    }

    fn ranges(&self) -> impl Iterator<Item = Range<u64>> + '_ {
        use itertools::Either::{Left, Right};
        match self {
            Self::Set(set) => Left(Left(positions_as_ranges(set))),
            Self::Runs(runs) => Left(Right(runs.iter().map(|(range, _)| range.clone()))),
            Self::Masked(runs) => Right(Left(runs.iter().flat_map(MaskedRun::ranges))),
            Self::Bitmap(bitmap) => Right(Right(
                bitmap
                    .bits
                    .set_slices()
                    .map(|(start, end)| start as u64..end as u64),
            )),
        }
    }

    fn select(&self, ranges: &[Range<u64>], slots: u64, label: &str) -> Result<LeafSelection> {
        let runs = match self {
            Self::Bitmap(bitmap) => return bitmap.select(ranges, slots, label),
            Self::Set(set) => {
                let selected = select_position_set(set, ranges, slots, label)?;
                return Ok(LeafSelection {
                    positions: Self::Set(selected.positions),
                    ordinal_ranges: selected.ordinal_ranges,
                });
            }
            Self::Masked(runs) => {
                validate_slice_ranges(ranges, slots, label)?;
                let mut selected = Vec::new();
                let mut ordinal_ranges = Vec::new();
                let mut output_base = 0;
                let mut ordinal = 0;
                for range in ranges {
                    let first = runs.partition_point(|run| run.output.end <= range.start);
                    for run in runs[first..]
                        .iter()
                        .take_while(|run| run.output.start < range.end)
                    {
                        let start = run.output.start.max(range.start);
                        let end = run.output.end.min(range.end);
                        let stored = run.ordinal_at(start)..run.ordinal_at(end);
                        if stored.is_empty() {
                            continue;
                        }
                        let output = output_base + (start - range.start);
                        selected.push(MaskedRun {
                            output: output..output + (end - start),
                            source: run.source + (start - run.output.start),
                            ordinal,
                            ..run.clone()
                        });
                        ordinal += stored.end - stored.start;
                        push_coalesced_range(&mut ordinal_ranges, stored);
                    }
                    output_base += range.end - range.start;
                }
                return Ok(LeafSelection {
                    positions: Self::Masked(selected),
                    ordinal_ranges,
                });
            }
            Self::Runs(runs) => runs,
        };
        let output_slots = validate_slice_ranges(ranges, slots, label)?;
        let mut output_base = 0;
        let mut selected = Vec::new();
        let mut ordinals = Vec::new();
        for range in ranges {
            let first = runs.partition_point(|(run, _)| run.end <= range.start);
            for (run, ordinal) in &runs[first..] {
                if run.start >= range.end {
                    break;
                }
                let start = run.start.max(range.start);
                let len = run.end.min(range.end) - start;
                let output = output_base + (start - range.start);
                let stored = ordinal + (start - run.start);
                push_coalesced_range(&mut selected, output..output + len);
                push_coalesced_range(&mut ordinals, stored..stored + len);
            }
            output_base += range.end - range.start;
        }
        Ok(LeafSelection {
            positions: Self::from_ranges(selected, output_slots)?,
            ordinal_ranges: ordinals,
        })
    }
}

/// Derive the stored leaf positions without introducing redundant wire metadata.
/// Null ancestors exclude their entire child ranges; Arrow slots are restored
/// only after the requested values have been decoded.
fn materialized_positions(plan: &SparseStructuralPlan, rows: u64) -> Result<LeafPositions> {
    use itertools::Itertools;
    // The validated plan maps monotone boundaries through each layer. Stream
    // intersections so no intermediate domain needs a vector per null slot.
    let mut ranges: Box<dyn Iterator<Item = Range<u64>> + '_> = Box::new(std::iter::once(0..rows));
    let mut mask = None;
    for (index, layer) in plan.layers.iter().enumerate() {
        let (slots, validity) = match layer {
            SparseStructuralLayerPlan::List {
                non_empty_positions,
                counts,
                ..
            } => {
                // Validation guarantees every non-empty position is valid. Empty
                // and null lists both map to zero children, including masked lists.
                let boundary = move |slot| {
                    let ordinal = non_empty_positions.rank(slot);
                    match counts {
                        SparseCountPlan::Empty => 0,
                        SparseCountPlan::Constant { value, .. } => ordinal * value,
                        SparseCountPlan::Explicit { offsets, .. } => offsets[ordinal as usize],
                    }
                };
                ranges = Box::new(
                    ranges
                        .filter_map(move |range| {
                            let child = boundary(range.start)..boundary(range.end);
                            (!child.is_empty()).then_some(child)
                        })
                        .coalesce(|a, b| {
                            if a.end == b.start {
                                Ok(a.start..b.end)
                            } else {
                                Err((a, b))
                            }
                        }),
                );
                continue;
            }
            SparseStructuralLayerPlan::Validity {
                num_slots,
                validity,
            }
            | SparseStructuralLayerPlan::FixedSizeList {
                num_slots,
                validity,
                ..
            } => (*num_slots, validity),
        };
        if index + 1 == plan.layers.len()
            && matches!(layer, SparseStructuralLayerPlan::Validity { .. })
            && mask.is_none()
            && validity.meaning == SparseValidityMeaning::ValidPositions
        {
            let mut peek = ranges.peekable();
            if peek.peek() == Some(&(0..slots)) {
                return Ok(LeafPositions::Set(validity.positions.clone()));
            }
            ranges = Box::new(peek);
        }
        // A single arithmetic complement below the final List has constant
        // child width. Keep it symbolic unless the other masks fragment it.
        if mask.is_none()
            && slots != 0
            && validity.meaning == SparseValidityMeaning::NullPositions
            && matches!(validity.positions, SparsePositionPlan::Arithmetic { .. })
            && !plan.layers[index..]
                .iter()
                .any(|l| matches!(l, SparseStructuralLayerPlan::List { .. }))
        {
            mask = Some((validity, slots));
        } else if !(validity.meaning == SparseValidityMeaning::NullPositions
            && validity.positions.is_empty())
        {
            ranges = Box::new(intersect_ranges(ranges, valid_ranges(validity, slots)));
        }
        if let SparseStructuralLayerPlan::FixedSizeList { dimension, .. } = layer {
            ranges =
                Box::new(ranges.map(move |range| range.start * dimension..range.end * dimension));
        }
    }
    LeafPositions::from_stream(ranges, mask, plan.num_visible_items)
}

pub(in crate::encodings::logical::primitive) fn finalize_sparse_page(
    encoded: EncodedPage,
    plan: &SparseStructuralPlan,
    num_rows: u64,
) -> Result<EncodedPage> {
    let PageEncoding::Structural(layout) = encoded.description else {
        return Err(Error::internal(
            "Sparse value encoder returned unexpected metadata",
        ));
    };
    let mut values = sparse_values_from_execution(*layout)?;
    if let pb23::value_plane::Codec::Chunked(chunks) = &mut values
        && chunks.num_items == plan.num_visible_items
    {
        // Zero denotes chunks addressed directly by terminal slot.
        chunks.num_items = 0;
    }
    let mut buffers = encoded.data;
    let structural = writer::encode_structural_plan(plan)?;
    buffers.extend(structural.buffers);
    Ok(EncodedPage {
        description: PageEncoding::from(pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(pb23::structural_plane::Codec::Sparse(
                    pb23::SparseStructure {
                        layers: structural.layers,
                    },
                )),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(values),
            }),
        }),
        data: buffers,
        row_number: encoded.row_number,
        num_rows,
        column_idx: encoded.column_idx,
    })
}

#[allow(clippy::too_many_arguments)]
pub(in crate::encodings::logical::primitive) fn encode(
    ctx: &PrimitiveEncodeContext,
    arrays: Vec<ArrayRef>,
    pre_encoded: Option<super::super::streaming_dict::PreEncodedPage>,
    plan: SparseStructuralPlan,
    constant: Option<Vec<u8>>,
    row_number: u64,
    num_rows: u64,
    compression: Arc<dyn CompressionStrategy>,
) -> Result<PrimitiveEncodeAttempt> {
    let rows = match plan.layers.first() {
        Some(SparseStructuralLayerPlan::Validity { num_slots, .. })
        | Some(SparseStructuralLayerPlan::List { num_slots, .. })
        | Some(SparseStructuralLayerPlan::FixedSizeList { num_slots, .. }) => *num_slots,
        None => plan.num_visible_items,
    };
    let positions = materialized_positions(&plan, rows)?;
    reject_packed_child_nulls(&ctx.field, &arrays, &positions)?;
    let scalar = if constant.is_some() {
        constant
    } else if positions.is_empty() || !super::super::planar::inline_type(&ctx.field.data_type()) {
        None
    } else {
        let validity =
            BooleanBuffer::from_iter((0..plan.num_visible_items).map(|i| positions.contains(i)));
        PrimitiveStructuralEncoder::find_constant_scalar(&arrays, Some(&validity))?
            .and_then(|scalar| lance_arrow::scalar::try_inline_value(&scalar))
    };
    let data_type = ctx.field.data_type();
    let wide_fixed =
        super::super::planar::fixed_width_bytes(&data_type).is_some_and(|width| width >= 256);
    let is_fsl = matches!(data_type, DataType::FixedSizeList(_, _));
    let build_block = |arrays: &[ArrayRef], num_values| {
        if is_fsl {
            DataBlock::from_arrays_with_deferred_bit_width(arrays, num_values)
        } else {
            DataBlock::from_arrays(arrays, num_values)
        }
    };
    // Avoid materializing wide tensor pages for a probe with too few valid rows.
    let probe_vectors = compression.allows_dictionary()
        && is_fsl
        && positions.len() >= PrimitiveStructuralEncoder::dictionary_min_values();
    let has_omitted_slots = positions.len() < plan.num_visible_items;
    let data = if pre_encoded.is_some()
        || (wide_fixed && !probe_vectors)
        || scalar.is_some()
        || positions.is_empty()
    {
        None
    } else {
        let data = match build_block(&arrays, plan.num_visible_items) {
            data @ DataBlock::AllNull(_) => data,
            other => other.remove_outer_validity(),
        };
        // Probe narrow fixed-width values and encode every candidate from the same
        // rows. Variable-width Indexed storage still needs one key per terminal slot.
        if has_omitted_slots
            && matches!(data, DataBlock::FixedWidth(_) | DataBlock::FixedSizeList(_))
            && PrimitiveStructuralEncoder::is_narrow(&data)
        {
            drop(data);
            let array = gather_materialized_values(&arrays, &positions)?;
            Some(build_block(&[array], positions.len()).remove_outer_validity())
        } else {
            Some(data)
        }
    };

    let dictionary =
        if let Some(super::super::streaming_dict::PreEncodedPage::Dictionary(pre)) = pre_encoded {
            Some((pre.indices, pre.dictionary))
        } else if compression.allows_dictionary()
            && let Some(data) = &data
        {
            PrimitiveStructuralEncoder::try_dictionary_encode(
                data,
                &ctx.field,
                DictionaryEncodingPolicy::Planar,
                positions.len(),
                &mut None,
            )?
        } else {
            None
        };
    let (values, mut buffers) = if positions.is_empty()
        || matches!(ctx.field.data_type(), DataType::Struct(fields) if fields.is_empty())
    {
        (pb23::value_plane::Codec::None(pb23::NoValues {}), vec![])
    } else if let Some(scalar) = scalar {
        (
            pb23::value_plane::Codec::Constant(pb23::ConstantValue {
                scalar: scalar.into(),
            }),
            vec![],
        )
    } else if dictionary.as_ref().is_some_and(|(indices, items)| {
        // Indexed values initialize every index instead of the dictionary items.
        // Keep chunked indices when that would increase materialization work.
        matches!(items, DataBlock::VariableWidth(_))
            && items.data_size() >= 64 * 1024
            && items.data_size() >= indices.data_size()
    }) {
        let (indices, items) =
            dictionary.ok_or_else(|| Error::internal("Missing indexed dictionary"))?;
        super::dictionary::encode(ctx, indices, items, compression.as_ref(), row_number)?
    } else {
        let flat_is_chunked = data.as_ref().is_some_and(|data| {
            (PrimitiveStructuralEncoder::is_narrow(data)
                && !matches!(data, DataBlock::Struct(s) if s.has_variable_width_child()))
                || matches!(data, DataBlock::Dictionary(_))
        });
        let repdef = SerializedRepDefs::empty(vec![DefinitionInterpretation::AllValidItem]);
        let bitpack =
            cfg!(feature = "bitpacking") && compression.default_integer_fsl_bitpacking(&ctx.field);
        let packs_bits = bitpack
            || (cfg!(feature = "bitpacking")
                && compression.allows_fsl_shifted_bitpacking(&ctx.field));
        let list_page = FixedSizeListPage {
            column_idx: ctx.column_idx,
            field: &ctx.field,
            strategy: compression.as_ref(),
            repdef: &repdef,
            row_number,
            num_rows,
            buffer_alignment: ctx.buffer_alignment,
            layouts: FixedSizeListLayouts::Auto { flat_is_chunked },
            is_sparse: true,
        };
        // The wide Auto layout uses compact values whenever it omits slots.
        let allows_chunked = list_page.allows_chunked_candidates(has_omitted_slots);
        let try_leaf_codecs = allows_chunked
            && matches!(&data, Some(DataBlock::FixedSizeList(_)))
            && compression
                .fixed_size_list_miniblock_params(&ctx.field)
                .is_some();
        let (list_page, compact) = if dictionary.is_none() && (packs_bits || try_leaf_codecs) {
            let all_slots;
            let slots = if !allows_chunked {
                None
            } else if let Some(data) = data.as_ref() {
                Some(data)
            } else {
                all_slots = build_block(&arrays, plan.num_visible_items).remove_outer_validity();
                Some(&all_slots)
            };
            let compact = if has_omitted_slots && packs_bits && !allows_chunked {
                Some(materialize_sparse_values(&arrays, &positions)?)
            } else {
                None
            };
            if let Some(slots_ref) = slots
                && let Some(bss_config) =
                    list_page.deferred_bss_config(slots_ref, has_omitted_slots, None)?
            {
                let data_block = match data {
                    Some(data) => data,
                    None => build_block(&arrays, plan.num_visible_items).remove_outer_validity(),
                };
                return Ok(PrimitiveEncodeAttempt::FixedSizeList(Box::new(
                    FixedSizeListRequest {
                        column_idx: ctx.column_idx,
                        field: ctx.field.clone(),
                        compression_strategy: compression,
                        data_block,
                        compact,
                        repdef,
                        leaf_validity: None,
                        row_number,
                        num_rows,
                        buffer_alignment: ctx.buffer_alignment,
                        layouts: FixedSizeListLayouts::Auto { flat_is_chunked },
                        bss_config,
                        fallback: FixedSizeListFallback::Sparse {
                            flat_is_chunked,
                            arrays,
                            positions,
                        },
                        finalizer: PageFinalizer::SparsePlanar { plan, num_rows },
                    },
                )));
            }
            let list_page = list_page.try_encode(slots, compact.as_ref(), None)?;
            (list_page, compact)
        } else {
            (None, None)
        };

        let materialize = |data: Option<DataBlock>,
                           compact: Option<DataBlock>|
         -> Result<DataBlock> {
            let compact = match data {
                Some(DataBlock::VariableWidth(data)) => compact_variable_offsets(data, &positions)?,
                _ => compact,
            };
            if let Some(data) = compact {
                Ok(data)
            } else {
                let array = gather_materialized_values(&arrays, &positions)?;
                Ok(build_block(&[array], positions.len()).remove_outer_validity())
            }
        };
        let encoded = if let Some(list_page) = list_page {
            list_page
        } else if dictionary.is_some() || flat_is_chunked {
            let (data, dictionary) = if let Some((indices, dictionary)) = dictionary {
                (indices, Some(dictionary))
            } else {
                let data =
                    data.ok_or_else(|| Error::internal("Chunked planar values are missing"))?;
                if let DataBlock::Dictionary(dictionary) = data {
                    let (mut indices, values) = dictionary.into_parts();
                    indices.compute_stat();
                    (indices, Some(values))
                } else {
                    (data, None)
                }
            };
            let data = if data.num_values() == positions.len() {
                data
            } else if dictionary.is_some() {
                // Gather only keys, retaining a single page dictionary.
                let mut keys = DataBlockBuilder::with_capacity_estimate(
                    data.data_size() / data.num_values() * positions.len(),
                );
                for range in positions.ranges() {
                    keys.append(&data, range)?;
                }
                let mut keys = keys.finish();
                keys.compute_stat();
                keys
            } else {
                materialize(Some(data), None)?
            };
            match PrimitiveStructuralEncoder::prepare_or_encode_miniblock(
                ctx.column_idx,
                ctx.field.clone(),
                compression,
                data,
                repdef,
                row_number,
                dictionary,
                positions.len(),
                MiniblockChunkSize::U32,
                None,
            )? {
                DensePageEncoding::Encoded(encoded) => encoded,
                DensePageEncoding::MiniBlock(mut request) => {
                    request.finalizer = PageFinalizer::SparsePlanar { plan, num_rows };
                    return Ok(PrimitiveEncodeAttempt::MiniBlock(request));
                }
                _ => {
                    return Err(Error::internal(
                        "Sparse mini-block encoder returned unexpected dense page variant",
                    ));
                }
            }
        } else {
            let data = materialize(data, compact)?;
            if data.data_size() >= PARALLEL_MIN_BYTES as u64 {
                let mut request = PrimitiveStructuralEncoder::prepare_full_zip(
                    ctx.column_idx,
                    &ctx.field,
                    compression.as_ref(),
                    data,
                    repdef,
                    row_number,
                    positions.len(),
                )?;
                request.finalizer = PageFinalizer::SparsePlanar { plan, num_rows };
                return Ok(PrimitiveEncodeAttempt::FullZip(request));
            }
            PrimitiveStructuralEncoder::encode_full_zip(
                ctx.column_idx,
                &ctx.field,
                compression.as_ref(),
                data,
                repdef,
                row_number,
                positions.len(),
            )?
        };
        return Ok(PrimitiveEncodeAttempt::Encoded(finalize_sparse_page(
            encoded, &plan, num_rows,
        )?));
    };
    let structural = writer::encode_structural_plan(&plan)?;
    buffers.extend(structural.buffers);
    Ok(PrimitiveEncodeAttempt::Encoded(EncodedPage {
        description: PageEncoding::from(pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(pb23::structural_plane::Codec::Sparse(
                    pb23::SparseStructure {
                        layers: structural.layers,
                    },
                )),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(values),
            }),
        }),
        data: buffers,
        row_number,
        num_rows,
        column_idx: ctx.column_idx,
    }))
}

#[derive(Debug)]
enum ValueStorage {
    Indexed(super::dictionary::IndexedScheduler),
    Chunked(MiniBlockScheduler),
    Zipped {
        scheduler: FullZipScheduler,
        num_values: u64,
    },
    Constant(ArrayRef),
    None,
}

struct CachedPlanarSparse {
    plan: SparseStructuralPlan,
    positions: LeafPositions,
    values: Option<Arc<dyn CachedPageData>>,
}

impl DeepSizeOf for CachedPlanarSparse {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.positions.deep_size()
            + self
                .plan
                .layers
                .iter()
                .map(|layer| match layer {
                    SparseStructuralLayerPlan::Validity { validity, .. }
                    | SparseStructuralLayerPlan::FixedSizeList { validity, .. } => {
                        validity.deep_size()
                    }
                    SparseStructuralLayerPlan::List {
                        validity,
                        non_empty_positions,
                        counts,
                        ..
                    } => {
                        validity.deep_size() + non_empty_positions.deep_size() + counts.deep_size()
                    }
                })
                .sum::<usize>()
            + self
                .values
                .as_ref()
                .map_or(0, |v| v.deep_size_of_children(context))
            + self.plan.layers.capacity() * std::mem::size_of::<SparseStructuralLayerPlan>()
    }
}
impl CachedPageData for CachedPlanarSparse {
    fn as_arc_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

pub(in crate::encodings::logical::primitive) struct PlanarSparseScheduler {
    structural_projection: Option<super::super::structure::StructuralProjection>,
    layers: Vec<SparseLayerDecompressors>,
    structural_buffers: Vec<Range<u64>>,
    values: ValueStorage,
    allow_chunked_sharding: bool,
    compact_chunk_items: Option<u64>,
    rows: u64,
    row_scale: u64,
    leaf_slots: u64,
    data_type: DataType,
    state: Option<Arc<CachedPlanarSparse>>,
}
impl std::fmt::Debug for PlanarSparseScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanarSparseScheduler")
            .field("rows", &self.rows)
            .field("values", &self.values)
            .finish_non_exhaustive()
    }
}

impl PlanarSparseScheduler {
    pub(in crate::encodings::logical::primitive) fn try_new(
        page: &PageInfo,
        layout: &pb23::PlanarLayout,
        field: &Field,
        decompressors: &dyn DecompressionStrategy,
    ) -> Result<Self> {
        let planar_decompressors = PlanarDecompressionStrategy::with_field(decompressors, field);
        let decompressors = &planar_decompressors;
        super::super::planar::validate_page(page, layout, field, decompressors)?;
        let structure = layout
            .sparse()
            .ok_or_else(|| Error::invalid_input("Planar sparse structure is missing"))?;
        let (rows, row_scale) = structure.row_count_and_scale(page.num_rows)?;
        let mut domain = rows;
        let mut layers = Vec::with_capacity(structure.layers.len());
        for layer in &structure.layers {
            let child = child_domain(layer, domain)?;
            layers.push(layer_decompressors(layer, domain, child)?);
            domain = child;
        }
        let leaf_slots = domain;
        let codec = layout
            .values
            .as_ref()
            .and_then(|v| v.codec.as_ref())
            .ok_or_else(|| Error::invalid_input("Planar value plane is missing"))?;
        let value_buffers = match codec {
            pb23::value_plane::Codec::Indexed(_) => 3,
            pb23::value_plane::Codec::Chunked(v) => 2 + usize::from(v.dictionary.is_some()),
            pb23::value_plane::Codec::Zipped(v) => {
                if matches!(
                    v.addressing,
                    Some(pb23::zipped_values::Addressing::BitsPerOffset(_))
                ) {
                    2
                } else {
                    1
                }
            }
            _ => 0,
        };
        let expected = value_buffers
            + layers
                .iter()
                .map(SparseLayerDecompressors::num_buffers)
                .sum::<usize>();
        if page.buffer_offsets_and_sizes.len() != expected {
            return Err(Error::invalid_input(format!(
                "Planar sparse page has {} buffers, expected {expected}",
                page.buffer_offsets_and_sizes.len()
            )));
        }
        let buffers = &page.buffer_offsets_and_sizes[..value_buffers];
        let mut compact_chunk_items = None;
        let values = match codec {
            pb23::value_plane::Codec::Indexed(v) => {
                ValueStorage::Indexed(super::dictionary::IndexedScheduler::try_new(
                    buffers,
                    page.priority,
                    leaf_slots,
                    v,
                    field,
                    decompressors,
                )?)
            }
            pb23::value_plane::Codec::Chunked(v) => {
                if v.levels.is_some() {
                    return Err(Error::invalid_input(
                        "Sparse chunked values contain dense level metadata",
                    ));
                }
                if v.num_items > 0 {
                    if v.num_items >= leaf_slots {
                        return Err(Error::invalid_input(format!(
                            "Compact chunk count {} must be smaller than {leaf_slots} terminal slots",
                            v.num_items
                        )));
                    }
                    compact_chunk_items = Some(v.num_items);
                }
                // Keep implicit inner MiniBlock sharding disabled so any
                // fallback path loads as a single request without hidden
                // bypass reads; eligibility is gated explicitly by the outer
                // scheduler.
                let scheduler = MiniBlockScheduler::try_new(
                    buffers,
                    page.priority,
                    None,
                    &v.miniblock_layout(
                        vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
                        compact_chunk_items.unwrap_or(leaf_slots),
                    )?,
                    decompressors,
                )?;
                ValueStorage::Chunked(scheduler)
            }
            pb23::value_plane::Codec::Zipped(v) => {
                if v.levels.is_some()
                    || v.num_visible_items != v.num_items
                    || v.compression.is_none()
                {
                    return Err(Error::invalid_input(
                        "Sparse zipped values require one value per item and no dense controls",
                    ));
                }
                match v.addressing {
                    Some(pb23::zipped_values::Addressing::BitsPerValue(bits)) if bits % 8 == 0 => {
                        planar_decompressors.validate_fixed_zip_width(
                            v.compression.as_ref().unwrap(),
                            u64::from(bits),
                        )?;
                        let expected_bytes = u64::from(v.num_items)
                            .checked_mul(u64::from(bits / 8))
                            .ok_or_else(|| Error::invalid_input("Zipped byte count overflows"))?;
                        if buffers[0].1 != expected_bytes {
                            return Err(Error::invalid_input(
                                "Sparse zipped fixed byte count mismatch",
                            ));
                        }
                    }
                    Some(pb23::zipped_values::Addressing::BitsPerOffset(bits))
                        if [8, 16, 32, 64].contains(&bits) =>
                    {
                        let n = u64::from(v.num_items) + 1;
                        if !buffers[1].1.is_multiple_of(n)
                            || ![1, 2, 4, 8].contains(&(buffers[1].1 / n))
                        {
                            return Err(Error::invalid_input(
                                "Sparse zipped offset buffer has invalid length",
                            ));
                        }
                    }
                    _ => return Err(Error::invalid_input("Sparse zipped addressing is invalid")),
                }
                let mut scheduler = FullZipScheduler::try_new(
                    buffers,
                    page.priority,
                    u64::from(v.num_items),
                    &v.full_zip(vec![metadata::RepDefLayer::RepdefAllValidItem as i32], None)?,
                    decompressors,
                )?;
                scheduler.cache_policy =
                    super::super::fullzip_decode::ZippedCachePolicy::RepIndexOnly;
                ValueStorage::Zipped {
                    scheduler,
                    num_values: u64::from(v.num_items),
                }
            }
            pb23::value_plane::Codec::Constant(v) => {
                let data_type = field.data_type();
                let width = if data_type == DataType::Boolean {
                    Some(1)
                } else {
                    data_type.byte_width_opt()
                };
                if v.scalar.is_empty() || v.scalar.len() > 32 || width != Some(v.scalar.len()) {
                    return Err(Error::invalid_input(
                        "Planar scalar length does not match its leaf type",
                    ));
                }
                ValueStorage::Constant(lance_arrow::scalar::decode_scalar_from_inline_value(
                    &data_type, &v.scalar,
                )?)
            }
            pb23::value_plane::Codec::None(_) => ValueStorage::None,
        };
        let structural_buffers = page.buffer_offsets_and_sizes[value_buffers..]
            .iter()
            .map(|&(p, s)| checked_buffer_range(p, s, "planar structure"))
            .collect::<Result<Vec<_>>>()?;
        let allow_chunked_sharding = matches!(values, ValueStorage::Chunked(_))
            && MiniBlockScheduler::can_shard_for(&field.data_type());
        Ok(Self {
            layers,
            structural_projection: None,
            structural_buffers,
            values,
            allow_chunked_sharding,
            compact_chunk_items,
            rows,
            row_scale,
            leaf_slots,
            data_type: field.data_type(),
            state: None,
        })
    }

    pub(in crate::encodings::logical::primitive) fn with_structural_projection(
        mut self,
        projection: Option<super::super::structure::StructuralProjection>,
    ) -> Self {
        if projection.is_some() {
            self.values = ValueStorage::None;
        }
        self.structural_projection = projection;
        self
    }

    pub(in crate::encodings::logical::primitive) fn with_value_tile_cache(
        mut self,
        enabled: bool,
    ) -> Self {
        if enabled && let ValueStorage::Zipped { scheduler, .. } = &mut self.values {
            scheduler.cache_policy =
                super::super::fullzip_decode::ZippedCachePolicy::IndexAndValueTiles;
        }
        self
    }

    fn value_scheduler(&self) -> Option<&dyn StructuralPageScheduler> {
        match &self.values {
            ValueStorage::Indexed(s) => Some(s),
            ValueStorage::Chunked(s) => Some(s),
            ValueStorage::Zipped { scheduler, .. } => Some(scheduler),
            _ => None,
        }
    }
}

impl StructuralPageScheduler for PlanarSparseScheduler {
    fn set_cache(&mut self, cache: &Arc<LanceCache>) {
        match &mut self.values {
            ValueStorage::Indexed(scheduler) => scheduler.set_cache(cache),
            ValueStorage::Zipped { scheduler, .. } => scheduler.set_cache(cache),
            _ => {}
        }
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.structural_buffers.capacity() * std::mem::size_of::<Range<u64>>()
            + self
                .value_scheduler()
                .map_or(0, |s| s.estimated_size_bytes())
    }

    fn init_layout(&self) -> Result<PageInitialization> {
        let mut ranges = self
            .value_scheduler()
            .map(|s| s.init_layout())
            .transpose()?
            .map_or(vec![], |l| l.buffer_ranges);
        ranges.extend(self.structural_buffers.iter().cloned().map(Some));
        Ok(PageInitialization::new(ranges))
    }
    fn init_from_buffers<'a>(
        &'a mut self,
        buffers: PageInitializationBuffers,
        io: &Arc<dyn EncodingsIo>,
    ) -> BoxFuture<'a, Result<Arc<dyn CachedPageData>>> {
        let io = io.clone();
        async move {
            let count = self
                .value_scheduler()
                .map(|s| s.init_layout())
                .transpose()?
                .map_or(0, |l| l.buffer_ranges.len());
            let mut value_buffers = buffers.buffer_slots;
            if value_buffers.len() != count + self.structural_buffers.len() {
                return Err(Error::invalid_input(
                    "Planar initialization buffer count mismatch",
                ));
            }
            let structural = value_buffers.split_off(count);
            if let ValueStorage::Chunked(scheduler) = &self.values {
                let metadata = value_buffers
                    .first()
                    .and_then(Option::as_ref)
                    .ok_or_else(|| Error::invalid_input("Planar chunk metadata is missing"))?;
                if !metadata.len().is_multiple_of(4) {
                    return Err(Error::invalid_input(
                        "Planar chunk metadata length is not divisible by four",
                    ));
                }
                let bytes = metadata
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .try_fold(0_u64, |total, word| {
                        let word = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                        total
                            .checked_add((u64::from(word >> 4) + 1) * MINIBLOCK_ALIGNMENT as u64)
                            .ok_or_else(|| Error::invalid_input("Planar chunk byte sum overflows"))
                    })?;
                if bytes != scheduler.buffers.chunk_data.1 {
                    return Err(Error::invalid_input(
                        "Planar chunk byte sum does not match the value buffer",
                    ));
                }
            }
            if let ValueStorage::Zipped {
                scheduler,
                num_values,
            } = &self.values
                && let Some(index) = value_buffers.first().and_then(Option::as_ref)
            {
                let count = usize_from_u64(num_values + 1, "zipped index count")?;
                let width = index.len() / count;
                if ![1, 2, 4, 8].contains(&width) || !index.len().is_multiple_of(count) {
                    return Err(Error::invalid_input(
                        "Planar zipped index has an invalid length",
                    ));
                }
                let mut previous = 0;
                for (i, bytes) in index.chunks_exact(width).enumerate() {
                    let mut value = [0; 8];
                    value[..width].copy_from_slice(bytes);
                    let offset = u64::from_le_bytes(value);
                    if (i == 0 && offset != 0)
                        || offset < previous
                        || offset > scheduler.data_buf_size
                    {
                        return Err(Error::invalid_input(
                            "Planar zipped byte offsets are unordered or out of bounds",
                        ));
                    }
                    previous = offset;
                }
                if previous != scheduler.data_buf_size {
                    return Err(Error::invalid_input(
                        "Planar zipped final byte offset does not match the value buffer",
                    ));
                }
            }
            let values = match &mut self.values {
                ValueStorage::Indexed(s) => Some(
                    s.init_from_buffers(
                        PageInitializationBuffers {
                            buffer_slots: value_buffers,
                        },
                        &io,
                    )
                    .await?,
                ),
                ValueStorage::Chunked(s) => Some(
                    s.init_from_buffers(
                        PageInitializationBuffers {
                            buffer_slots: value_buffers,
                        },
                        &io,
                    )
                    .await?,
                ),
                ValueStorage::Zipped { scheduler, .. } if scheduler.needs_initialization() => Some(
                    scheduler
                        .init_from_buffers(
                            PageInitializationBuffers {
                                buffer_slots: value_buffers,
                            },
                            &io,
                        )
                        .await?,
                ),
                _ => None,
            };
            let mut structural = PageInitializationBuffers {
                buffer_slots: structural,
            }
            .into_required("planar structure")?
            .into_iter();
            let layers = self
                .layers
                .iter()
                .map(|l| decode_layer(l, &mut structural))
                .collect::<Result<Vec<_>>>()?;
            let plan = SparseStructuralPlan {
                layers,
                num_visible_items: self.leaf_slots,
            };
            plan.validate(self.rows)?;
            let positions = match self.values {
                ValueStorage::Chunked(_) | ValueStorage::Indexed(_)
                    if self.compact_chunk_items.is_none() =>
                {
                    LeafPositions::Set(SparsePositionPlan::all(self.leaf_slots))
                }
                _ => materialized_positions(&plan, self.rows)?,
            };
            if let Some(items) = self.compact_chunk_items
                && positions.len() != items
            {
                return Err(Error::invalid_input(format!(
                    "Sparse chunked value count {items} disagrees with {} materialized positions",
                    positions.len()
                )));
            }
            if let ValueStorage::Zipped { num_values, .. } = self.values
                && positions.len() != num_values
            {
                return Err(Error::invalid_input(
                    "Sparse zipped value count disagrees with structure",
                ));
            }
            if matches!(self.values, ValueStorage::None)
                && self.structural_projection.is_none()
                && !positions.is_empty()
                && !matches!(&self.data_type, DataType::Struct(fields) if fields.is_empty())
            {
                return Err(Error::invalid_input(
                    "No-values plane has materialized leaf values",
                ));
            }
            Ok(Arc::new(CachedPlanarSparse {
                plan,
                positions,
                values,
            }) as Arc<dyn CachedPageData>)
        }
        .boxed()
    }
    fn try_load(&mut self, state: &Arc<dyn CachedPageData>) -> Result<()> {
        let state = state
            .clone()
            .as_arc_any()
            .downcast::<CachedPlanarSparse>()
            .map_err(|_| Error::invalid_input("Unexpected planar sparse cache type"))?;
        if let Some(values) = &state.values {
            match &mut self.values {
                ValueStorage::Indexed(s) => s.try_load(values)?,
                ValueStorage::Chunked(s) => s.try_load(values)?,
                ValueStorage::Zipped { scheduler, .. } => scheduler.try_load(values)?,
                _ => return Err(Error::invalid_input("Unexpected cached planar value state")),
            }
        }
        self.state = Some(state);
        Ok(())
    }
    fn schedule_ranges(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
    ) -> Result<Vec<PageLoadTask>> {
        self.schedule_ranges_with_context(ranges, io, Default::default())
    }

    fn schedule_ranges_with_context(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        context: super::super::PageSchedulingContext<'_>,
    ) -> Result<Vec<PageLoadTask>> {
        let (load_bytes, split_threshold_bytes) =
            super::super::simple_page_load_policy(super::super::cached_cgroup_memory_limit_bytes());
        self.schedule_ranges_with_policy(
            ranges,
            io,
            context,
            load_bytes,
            split_threshold_bytes,
            None,
        )
    }
}

impl PlanarSparseScheduler {
    fn schedule_ranges_with_policy(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        context: super::super::PageSchedulingContext<'_>,
        load_bytes: u64,
        split_threshold_bytes: u64,
        follow_bytes_override: Option<u64>,
    ) -> Result<Vec<PageLoadTask>> {
        let tile_fill_budget = context.tile_fill_budget;
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| Error::internal("Planar sparse page is not initialized"))?
            .clone();
        let num_rows = validate_slice_ranges(
            ranges,
            self.rows
                .checked_mul(self.row_scale)
                .ok_or_else(|| Error::invalid_input("Planar row domain overflows"))?,
            "planar row",
        )?;
        let ranges = ranges
            .iter()
            .map(|r| {
                if !r.start.is_multiple_of(self.row_scale) || !r.end.is_multiple_of(self.row_scale)
                {
                    return Err(Error::invalid_input(
                        "Planar row range is not aligned to fixed-size-list scale",
                    ));
                }
                Ok(r.start / self.row_scale..r.end / self.row_scale)
            })
            .collect::<Result<Vec<_>>>()?;
        let is_full_outer_page =
            ranges.len() == 1 && ranges[0].start == 0 && ranges[0].end == self.rows;
        let ordinal_ranges = if is_full_outer_page {
            full_ranges(state.positions.len())
        } else {
            let selection = slice_sparse_plan(&state.plan, &ranges, self.rows)?;
            state
                .positions
                .select(&selection.leaf_ranges, self.leaf_slots, "planar value")?
                .ordinal_ranges
        };
        if let ValueStorage::Chunked(chunked) = &self.values
            && self.allow_chunked_sharding
            && context.fsl_depth == 0
            && num_rows > self.row_scale
            && !ordinal_ranges.is_empty()
            && chunked.buffers.chunk_data.1 > split_threshold_bytes
        {
            return self.schedule_chunked_shards(
                chunked,
                state,
                ranges,
                ordinal_ranges,
                num_rows / self.row_scale,
                io,
                load_bytes,
                follow_bytes_override
                    .unwrap_or_else(|| chunked.sparse_follow_up_bytes(io, load_bytes)),
            );
        }
        let tasks = if ordinal_ranges.is_empty() {
            vec![]
        } else {
            match &self.values {
                ValueStorage::Zipped { scheduler, .. } => scheduler.schedule_ranges_sparse(
                    &ordinal_ranges,
                    io,
                    tile_fill_budget,
                    !is_full_outer_page,
                )?,
                _ => self
                    .value_scheduler()
                    .map(|s| s.schedule_ranges(&ordinal_ranges, io))
                    .transpose()?
                    .unwrap_or_default(),
            }
        };
        let scalar = match &self.values {
            ValueStorage::Constant(s) => Some(s.clone()),
            _ => None,
        };
        let data_type = self.data_type.clone();
        let has_dictionary_values =
            matches!(&self.values, ValueStorage::Chunked(s) if s.buffers.dictionary.is_some());
        let structural_projection = self.structural_projection.clone();
        let row_scale = self.row_scale;
        let rows = self.rows;
        let has_no_values = matches!(self.values, ValueStorage::None);
        Ok(vec![PageLoadTask {
            num_rows,
            decoder_fut: async move {
                let mut decoders = VecDeque::new();
                for task in tasks {
                    decoders.push_back((task.decoder_fut.await?, task.num_rows));
                }
                Ok(Box::new(PlanarSparseDecoder {
                    has_no_values,
                    structural_projection,
                    ranges: ranges.into(),
                    range_offset: 0,
                    rows,
                    row_scale,
                    num_rows,
                    state,
                    decoders,
                    scalar,
                    data_type,
                    has_dictionary_values,
                }) as Box<dyn StructuralPageDecoder>)
            }
            .boxed(),
        }])
    }
}

fn leaf_slot_before(plan: &SparseStructuralPlan, mut slot: u64) -> Result<u64> {
    for layer in &plan.layers {
        match layer {
            SparseStructuralLayerPlan::Validity { .. } => {}
            SparseStructuralLayerPlan::FixedSizeList { dimension, .. } => {
                slot = slot
                    .checked_mul(*dimension)
                    .ok_or_else(|| Error::invalid_input("Sparse structural leaf slot overflows"))?;
            }
            SparseStructuralLayerPlan::List {
                non_empty_positions,
                counts,
                ..
            } => {
                let ordinal = non_empty_positions.rank(slot);
                slot = match counts {
                    SparseCountPlan::Empty => 0,
                    SparseCountPlan::Constant { value, .. } => {
                        ordinal.checked_mul(*value).ok_or_else(|| {
                            Error::invalid_input("Sparse structural leaf slot overflows")
                        })?
                    }
                    SparseCountPlan::Explicit { offsets, .. } => {
                        let idx = usize_from_u64(ordinal, "sparse count offset index")?;
                        offsets.get(idx).copied().ok_or_else(|| {
                            Error::invalid_input("Sparse structural count offset out of bounds")
                        })?
                    }
                };
            }
        }
    }
    Ok(slot)
}

fn outer_slot_to_ordinal(state: &CachedPlanarSparse, outer_row: u64) -> Result<u64> {
    let leaf_slot = leaf_slot_before(&state.plan, outer_row)?;
    Ok(state.positions.rank(leaf_slot))
}

fn slice_outer_ranges(
    ranges: &[Range<u64>],
    start: (usize, u64),
    end: (usize, u64),
) -> Vec<Range<u64>> {
    let (i0, p0) = start;
    let (i1, p1) = end;
    if i0 == i1 {
        return if p0 < p1 { vec![p0..p1] } else { Vec::new() };
    }
    let mut out = Vec::with_capacity(i1.saturating_sub(i0) + 1);
    if p0 < ranges[i0].end {
        out.push(p0..ranges[i0].end);
    }
    for r in &ranges[i0 + 1..i1] {
        out.push(r.clone());
    }
    if i1 < ranges.len() && p1 > ranges[i1].start {
        out.push(ranges[i1].start..p1);
    }
    out
}

impl PlanarSparseScheduler {
    #[allow(clippy::too_many_arguments)]
    fn schedule_chunked_shards(
        &self,
        chunked: &MiniBlockScheduler,
        state: Arc<CachedPlanarSparse>,
        ranges: Vec<Range<u64>>,
        ordinal_ranges: Vec<Range<u64>>,
        total_outer_rows: u64,
        io: &Arc<dyn EncodingsIo>,
        load_bytes: u64,
        follow_bytes: u64,
    ) -> Result<Vec<PageLoadTask>> {
        let (total_ords, all_instructions) =
            chunked.prepare_sparse_instructions(&ordinal_ranges)?;
        drop(ordinal_ranges);

        let all_instructions = Arc::new(all_instructions);
        let shared_ranges = Arc::new(ranges);
        let mut boundary: Option<(usize, super::super::miniblock_decode::Boundary)> = None;
        let mut issued_first_io = false;
        let has_dictionary_values = chunked.buffers.dictionary.is_some();
        let mut tasks: Vec<PageLoadTask> = Vec::new();

        // Partition `shared_ranges` in a single forward pass using only cursor
        // spans over `shared_ranges` and `all_instructions` (no per-shard range
        // or instruction copies during planning). Keep `load_bytes` active
        // until a shard actually carries values so leading empty/null rows
        // never jump the first value-bearing read up to `follow_bytes`.
        let mut cursor = (0usize, shared_ranges[0].start);
        let mut cursor_ord_start = outer_slot_to_ordinal(&state, cursor.1)?;
        let mut cursor_ord_end = outer_slot_to_ordinal(&state, shared_ranges[0].end)?;
        let mut consumed_ords = 0u64;
        let mut consumed_outer_rows = 0u64;
        let mut ci_idx = 0usize;
        let mut ci_skip = 0u64;
        let mut boundary_chunk: Option<usize> = None;
        let mut target = load_bytes;
        let end_cursor = (shared_ranges.len(), 0u64);

        let advance_range = |idx: &mut usize,
                             pos: &mut u64,
                             ord_start: &mut u64,
                             ord_end: &mut u64|
         -> Result<()> {
            *idx += 1;
            if *idx < shared_ranges.len() {
                *pos = shared_ranges[*idx].start;
                *ord_start = outer_slot_to_ordinal(&state, *pos)?;
                *ord_end = outer_slot_to_ordinal(&state, shared_ranges[*idx].end)?;
            }
            Ok(())
        };

        let mut push_task =
            |span_start: (usize, u64),
             span_end: (usize, u64),
             outer_rows: u64,
             emitted_ords: u64,
             ci_span: Option<super::super::miniblock_decode::SparseInstructionSpan>,
             shares_last: bool|
             -> Result<()> {
                let shard_num_rows = outer_rows
                    .checked_mul(self.row_scale)
                    .ok_or_else(|| Error::invalid_input("Planar row domain overflows"))?;
                let inner_task = match ci_span {
                    None => None,
                    Some(span) => {
                        let first_chunk = span.first_chunk(&all_instructions)?;
                        let last_chunk = span.last_chunk(&all_instructions);
                        let mut shard_boundary = boundary
                            .take()
                            .filter(|(c, _)| *c == first_chunk)
                            .map(|(_, b)| b);
                        let is_first = !issued_first_io;
                        issued_first_io = true;
                        let task = chunked.schedule_sparse_shard_span(
                            emitted_ords,
                            all_instructions.clone(),
                            span,
                            shares_last,
                            io,
                            is_first,
                            &mut shard_boundary,
                        )?;
                        if shares_last {
                            boundary = shard_boundary.map(|b| (last_chunk, b));
                        }
                        Some(task)
                    }
                };
                let shared_ranges = shared_ranges.clone();
                let state = state.clone();
                let structural_projection = self.structural_projection.clone();
                let data_type = self.data_type.clone();
                let row_scale = self.row_scale;
                let rows = self.rows;
                tasks.push(PageLoadTask {
                    num_rows: shard_num_rows,
                    decoder_fut: async move {
                        let mut decoders = VecDeque::new();
                        if let Some(task) = inner_task {
                            decoders.push_back((task.decoder_fut.await?, task.num_rows));
                        }
                        let outer_ranges = slice_outer_ranges(&shared_ranges, span_start, span_end);
                        Ok(Box::new(PlanarSparseDecoder {
                            has_no_values: false,
                            structural_projection,
                            ranges: outer_ranges.into(),
                            range_offset: 0,
                            rows,
                            row_scale,
                            num_rows: shard_num_rows,
                            state,
                            decoders,
                            scalar: None,
                            data_type,
                            has_dictionary_values,
                        }) as Box<dyn StructuralPageDecoder>)
                    }
                    .boxed(),
                });
                Ok(())
            };

        while cursor.0 < shared_ranges.len() {
            let start_ci = (ci_idx, ci_skip);
            let Some(cut_rel_ord) = chunked.next_sparse_cut_ordinal(
                &all_instructions,
                ci_idx,
                ci_skip,
                boundary_chunk,
                target,
            )?
            else {
                let remaining_ords = total_ords.saturating_sub(consumed_ords);
                let remaining_outer_rows = total_outer_rows.saturating_sub(consumed_outer_rows);
                let ci_span = if remaining_ords > 0 {
                    MiniBlockScheduler::advance_sparse_cursor(
                        &all_instructions,
                        &mut ci_idx,
                        &mut ci_skip,
                        remaining_ords,
                    )?;
                    Some(super::super::miniblock_decode::SparseInstructionSpan {
                        start_idx: start_ci.0,
                        start_skip: start_ci.1,
                        end_idx: ci_idx,
                        end_skip: ci_skip,
                    })
                } else {
                    None
                };
                if remaining_outer_rows > 0 {
                    push_task(
                        cursor,
                        end_cursor,
                        remaining_outer_rows,
                        remaining_ords,
                        ci_span,
                        false,
                    )?;
                }
                break;
            };

            // Advance from `cursor` to the largest outer row whose cumulative
            // ordinals stay <= `cut_rel_ord`. If a single value-bearing outer
            // row exceeds `target`, advance past that row so we cut immediately
            // after it rather than emitting an empty shard and widening target.
            let mut next_idx = cursor.0;
            let mut next_pos = cursor.1;
            let mut next_emitted = 0u64;
            let mut shard_outer_rows = 0u64;
            let mut next_ord_start = cursor_ord_start;
            let mut next_ord_end = cursor_ord_end;
            while next_idx < shared_ranges.len() {
                let avail = next_ord_end.saturating_sub(next_ord_start);
                if next_emitted + avail <= cut_rel_ord {
                    next_emitted += avail;
                    shard_outer_rows += shared_ranges[next_idx].end - next_pos;
                    advance_range(
                        &mut next_idx,
                        &mut next_pos,
                        &mut next_ord_start,
                        &mut next_ord_end,
                    )?;
                    continue;
                }
                let goal_ord = next_ord_start + (cut_rel_ord - next_emitted);
                let mut lo = next_pos;
                let mut hi = shared_ranges[next_idx].end;
                while lo < hi {
                    let mid = lo + (hi - lo).div_ceil(2);
                    if outer_slot_to_ordinal(&state, mid)? <= goal_ord {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                // `lo` is the last outer row whose prefix stays <= `goal_ord`;
                // if that prefix carries no values yet, advance across the
                // oversized outer row at `lo` and cut immediately after it.
                let prefix_ords = outer_slot_to_ordinal(&state, lo)?.saturating_sub(next_ord_start);
                if next_emitted + prefix_ords == 0 && lo < shared_ranges[next_idx].end {
                    lo += 1;
                }
                let split_ord = outer_slot_to_ordinal(&state, lo)?;
                next_emitted += split_ord.saturating_sub(next_ord_start);
                shard_outer_rows += lo - next_pos;
                next_ord_start = split_ord;
                next_pos = lo;
                if next_pos == shared_ranges[next_idx].end {
                    advance_range(
                        &mut next_idx,
                        &mut next_pos,
                        &mut next_ord_start,
                        &mut next_ord_end,
                    )?;
                }
                break;
            }

            if next_emitted > 0 {
                MiniBlockScheduler::advance_sparse_cursor(
                    &all_instructions,
                    &mut ci_idx,
                    &mut ci_skip,
                    next_emitted,
                )?;
            }

            // Never emit a middle shard strictly inside the already-shared
            // boundary chunk while the next shard also needs it (which would
            // produce empty `chunk_ranges` with `shares_last = true`).
            if let Some(bc) = boundary_chunk
                && next_emitted > 0
                && {
                    let cur_span = super::super::miniblock_decode::SparseInstructionSpan {
                        start_idx: start_ci.0,
                        start_skip: start_ci.1,
                        end_idx: ci_idx,
                        end_skip: ci_skip,
                    };
                    cur_span.last_chunk(&all_instructions) == bc
                }
                && all_instructions
                    .get(ci_idx)
                    .is_some_and(|ci| ci.chunk_idx == bc)
                && next_idx < shared_ranges.len()
            {
                let extra_end = outer_slot_to_ordinal(&state, next_pos + 1)?;
                let extra = extra_end.saturating_sub(next_ord_start);
                next_pos += 1;
                shard_outer_rows += 1;
                next_ord_start = extra_end;
                if next_pos == shared_ranges[next_idx].end {
                    advance_range(
                        &mut next_idx,
                        &mut next_pos,
                        &mut next_ord_start,
                        &mut next_ord_end,
                    )?;
                }
                if extra > 0 {
                    MiniBlockScheduler::advance_sparse_cursor(
                        &all_instructions,
                        &mut ci_idx,
                        &mut ci_skip,
                        extra,
                    )?;
                    next_emitted += extra;
                }
            }

            let ci_span = if next_emitted > 0 {
                let span = super::super::miniblock_decode::SparseInstructionSpan {
                    start_idx: start_ci.0,
                    start_skip: start_ci.1,
                    end_idx: ci_idx,
                    end_skip: ci_skip,
                };
                let last_chunk = span.last_chunk(&all_instructions);
                let shares_last = all_instructions
                    .get(ci_idx)
                    .is_some_and(|ci| ci.chunk_idx == last_chunk);
                boundary_chunk = shares_last.then_some(last_chunk);
                Some((span, shares_last))
            } else {
                None
            };
            if shard_outer_rows > 0 {
                push_task(
                    cursor,
                    (next_idx, next_pos),
                    shard_outer_rows,
                    next_emitted,
                    ci_span.map(|(s, _)| s),
                    ci_span.is_some_and(|(_, share)| share),
                )?;
            }
            consumed_ords += next_emitted;
            consumed_outer_rows += shard_outer_rows;
            if next_emitted > 0 {
                target = follow_bytes;
            }
            if (next_idx, next_pos) == cursor {
                break;
            }
            cursor = (next_idx, next_pos);
            cursor_ord_start = next_ord_start;
            cursor_ord_end = next_ord_end;
        }
        Ok(tasks)
    }
}

struct PlanarSparseDecoder {
    has_no_values: bool,
    structural_projection: Option<super::super::structure::StructuralProjection>,
    ranges: VecDeque<Range<u64>>,
    range_offset: u64,
    rows: u64,
    row_scale: u64,
    num_rows: u64,
    state: Arc<CachedPlanarSparse>,
    decoders: VecDeque<(Box<dyn StructuralPageDecoder>, u64)>,
    scalar: Option<ArrayRef>,
    data_type: DataType,
    has_dictionary_values: bool,
}
impl std::fmt::Debug for PlanarSparseDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanarSparseDecoder")
            .field("rows", &self.num_rows)
            .finish_non_exhaustive()
    }
}

// An omitted value may be valid at the leaf and masked only by an ancestor.
// Arrow constructs the child before it can apply that ancestor's validity.
fn needs_valid_placeholder(plan: &SparseStructuralPlan) -> bool {
    match plan.layers.last() {
        Some(SparseStructuralLayerPlan::Validity {
            num_slots,
            validity,
        }) => match validity.meaning {
            SparseValidityMeaning::ValidPositions => !validity.positions.is_empty(),
            SparseValidityMeaning::NullPositions => validity.positions.len() < *num_slots,
        },
        _ => false,
    }
}

impl PlanarSparseDecoder {
    fn outer_rows(&self, num_rows: u64) -> Result<u64> {
        if self.row_scale == 0 || !num_rows.is_multiple_of(self.row_scale) {
            return Err(Error::invalid_input(format!(
                "Sparse byte planning requires a positive row scale dividing {num_rows} rows, got {}",
                self.row_scale,
            )));
        }
        Ok(num_rows / self.row_scale)
    }

    fn item_bound(plan: &SparseStructuralPlan, rows: u64) -> u64 {
        plan.layers
            .iter()
            .fold(rows.max(plan.num_visible_items), |count, layer| {
                let (SparseStructuralLayerPlan::Validity { num_slots, .. }
                | SparseStructuralLayerPlan::List { num_slots, .. }
                | SparseStructuralLayerPlan::FixedSizeList { num_slots, .. }) = layer;
                count.max(*num_slots)
            })
    }

    fn selected_structure(&self, num_rows: u64) -> Result<SparseStructuralSelection> {
        let mut remaining = num_rows;
        let mut ranges = Vec::with_capacity(
            self.ranges
                .len()
                .min(usize::try_from(num_rows).unwrap_or(usize::MAX)),
        );
        for (index, range) in self.ranges.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            let start = range.start + if index == 0 { self.range_offset } else { 0 };
            let take = remaining.min(range.end - start);
            ranges.push(start..start + take);
            remaining -= take;
        }
        if remaining != 0 {
            return Err(Error::invalid_input(
                "Sparse byte planning exceeds scheduled rows",
            ));
        }
        slice_sparse_plan(&self.state.plan, &ranges, self.rows)
    }

    fn retained_dictionary_value_type(&self) -> Result<&DataType> {
        let DataType::Dictionary(_, value_type) = &self.data_type else {
            return Err(Error::not_supported(
                "Sparse retained dictionary planning requires Arrow Dictionary output",
            ));
        };
        if matches!(value_type.as_ref(), DataType::FixedSizeList(..))
            || value_type.byte_width_opt().is_none()
                && !matches!(
                    value_type.as_ref(),
                    DataType::Boolean
                        | DataType::Utf8
                        | DataType::Binary
                        | DataType::LargeUtf8
                        | DataType::LargeBinary
                )
        {
            return Err(Error::not_supported(format!(
                "Sparse retained dictionary planning is unavailable for {value_type} values"
            )));
        }
        Ok(value_type)
    }

    fn value_bytes(
        &self,
        num_rows: u64,
        bits_per_value: Option<u64>,
        bound_allocations: bool,
    ) -> Result<RepeatedSizeEstimate> {
        let is_composite = matches!(
            self.data_type,
            DataType::FixedSizeList(..) | DataType::Struct(..)
        );
        if matches!(self.data_type, DataType::Struct(..)) && self.has_dictionary_values {
            return Err(Error::not_supported(
                "Sparse packed Struct dictionary estimates are unavailable",
            ));
        }
        let offset_width = if let Some(bits) = bits_per_value {
            let expected = match self.data_type {
                DataType::Boolean => Some(1),
                DataType::Null => Some(0),
                DataType::FixedSizeList(..) | DataType::Struct(..) => {
                    // The field counts composite child buffers from max_items.
                    // Keep this count in composite slots without scaling children.
                    fixed_width_decoded_bytes(&self.data_type, 0, false)?.map(|_| 0)
                }
                DataType::Dictionary(..) => None,
                _ => self
                    .data_type
                    .byte_width_opt()
                    .and_then(|width| (width as u64).checked_mul(8)),
            };
            if expected != Some(bits) {
                return Err(Error::not_supported(format!(
                    "Repeated byte planning is unavailable for {} with {bits} bits per value",
                    self.data_type,
                )));
            }
            0
        } else {
            match self.data_type {
                DataType::Utf8 | DataType::Binary => 4,
                DataType::LargeUtf8 | DataType::LargeBinary => 8,
                DataType::Struct(_) | DataType::FixedSizeList(..) => 0,
                _ => {
                    return Err(Error::not_supported(
                        "Sparse byte planning requires binary, string or packed Struct values",
                    ));
                }
            }
        };
        let selection = self.selected_structure(num_rows)?;
        let leaf_slots = selection.plan.num_visible_items;
        // Intermediate empty/null lists can outnumber both parent rows and
        // leaf values. Every enclosing field uses this bound for its buffers.
        let max_items = Self::item_bound(&selection.plan, num_rows);
        let overflow = || Error::not_supported("Sparse decoded byte count overflowed u64");
        let fixed_bytes = if let Some(bits) = bits_per_value
            && !is_composite
        {
            // Decode restores omitted null slots. Size the output from the
            // selected structure, including Boolean's rounded final byte.
            let bytes = u64::try_from((u128::from(leaf_slots) * u128::from(bits)).div_ceil(8))
                .map_err(|_| overflow())?;
            Some(bytes)
        } else {
            None
        };
        let selected = self.state.positions.select(
            &selection.leaf_ranges,
            self.state.plan.num_visible_items,
            "planar byte planning",
        )?;
        let materialized = selected.positions.len();
        if let Some(bytes) = fixed_bytes
            && (!bound_allocations
                || materialized < leaf_slots
                || self.scalar.is_some()
                || self.data_type == DataType::Null)
        {
            return Ok(RepeatedSizeEstimate { bytes, max_items });
        }
        // Even an all-null selection needs the leading offset. Nonempty children
        // include their own leading offsets, which conservatively overcounts joins.
        let missing_offsets = if materialized == 0 {
            leaf_slots.checked_add(1).ok_or_else(overflow)?
        } else {
            leaf_slots - materialized
        };
        let mut bytes = if fixed_bytes.is_some() {
            0
        } else if is_composite {
            // Child builders partition capacity between values and validity.
            // Allow another copy of the payload for buffer growth; the field
            // separately counts materialized child buffers and allocation padding.
            match fixed_width_decoded_bytes(&self.data_type, leaf_slots, true)? {
                Some(bytes) => bytes,
                None => empty_materialization_bytes(
                    &self.data_type,
                    leaf_slots,
                    EmptyMaterialization::Null,
                )?,
            }
        } else {
            missing_offsets
                .checked_mul(offset_width)
                .ok_or_else(overflow)?
        };
        let mut remaining = materialized;
        for (decoder, available) in &self.decoders {
            if remaining == 0 {
                break;
            }
            let take = remaining.min(*available);
            let child_bytes = if is_composite || fixed_bytes.is_some() {
                // A partial or disjoint read can retain twice the stored chunk
                // bytes. Zero width requests allocation bounds without requiring
                // a codec payload estimate; schema sizing covers restored values.
                decoder
                    .decoded_repeated_bytes(
                        take,
                        if is_composite {
                            bits_per_value
                        } else {
                            Some(0)
                        },
                    )?
                    .bytes
                    .checked_mul(2)
                    .ok_or_else(overflow)?
            } else {
                let child = decoder.decoded_expanded_bytes(take)?;
                if bound_allocations {
                    // MiniBlock builders reserve twice the stored chunk bytes.
                    // Direct field estimates retain their logical-size contract.
                    child.checked_mul(2).ok_or_else(overflow)?
                } else {
                    child
                }
            };
            bytes = bytes.checked_add(child_bytes).ok_or_else(overflow)?;
            remaining -= take;
        }
        if remaining != 0 {
            return Err(Error::invalid_input(
                "Sparse value decoders ended before the planned leaf values",
            ));
        }
        if let Some(fixed_bytes) = fixed_bytes {
            bytes = bytes.max(fixed_bytes);
        }
        Ok(RepeatedSizeEstimate { bytes, max_items })
    }
}

impl StructuralPageDecoder for PlanarSparseDecoder {
    fn decoded_projection_size(&self, num_rows: u64) -> Result<Option<RepeatedSizeEstimate>> {
        let Some(projection) = &self.structural_projection else {
            return Ok(None);
        };
        if num_rows == 0 {
            return Ok(Some(RepeatedSizeEstimate::default()));
        }
        let rows = self.outer_rows(num_rows)?;
        let selection = self.selected_structure(rows)?;
        let max_items = Self::item_bound(&selection.plan, rows);
        Ok(Some(
            projection.estimate(max_items, selection.plan.layers.len())?,
        ))
    }

    fn num_rows(&self) -> u64 {
        self.num_rows
    }

    fn all_null_size(&self, num_rows: u64) -> Result<Option<RepeatedSizeEstimate>> {
        if self.structural_projection.is_some() || self.scalar.is_some() {
            return Ok(None);
        }
        if num_rows == 0 {
            return Ok(Some(RepeatedSizeEstimate::default()));
        }
        let rows = self.outer_rows(num_rows)?;
        let selection = self.selected_structure(rows)?;
        let selected = self.state.positions.select(
            &selection.leaf_ranges,
            self.state.plan.num_visible_items,
            "planar null byte planning",
        )?;
        if !self.has_no_values && !selected.positions.is_empty() {
            return Ok(None);
        }
        // An empty dictionary cannot back a valid key, even beneath a null parent.
        let placeholder_bytes = if let DataType::Dictionary(_, values) = &self.data_type
            && needs_valid_placeholder(&selection.plan)
        {
            empty_materialization_bytes(values, 1, EmptyMaterialization::Projected)?
        } else {
            0
        };
        Ok(Some(RepeatedSizeEstimate {
            bytes: (selection.plan.layers.len() as u64)
                .checked_mul(64)
                .and_then(|bytes| bytes.checked_add(placeholder_bytes))
                .ok_or_else(|| {
                    Error::not_supported("All-null sparse structural padding overflowed u64")
                })?,
            max_items: Self::item_bound(&selection.plan, rows),
        }))
    }

    fn decoded_dictionary_bytes(&self, num_rows: u64) -> Result<DictionarySizeEstimate> {
        let estimate = self.decoded_repeated_dictionary_size(num_rows)?;
        Ok(DictionarySizeEstimate {
            bytes: estimate.repeated.bytes,
            dictionary_items: estimate.dictionary_items,
        })
    }

    fn decoded_repeated_dictionary_bytes(&self, num_rows: u64) -> Result<RepeatedSizeEstimate> {
        Ok(self.decoded_repeated_dictionary_size(num_rows)?.repeated)
    }

    fn decoded_repeated_dictionary_size(
        &self,
        num_rows: u64,
    ) -> Result<RepeatedDictionarySizeEstimate> {
        if num_rows == 0 {
            return Ok(RepeatedDictionarySizeEstimate::default());
        }
        let value_type = self.retained_dictionary_value_type()?;
        if !self.has_dictionary_values {
            return Err(Error::not_supported(
                "Cannot bound repeated sparse buffers without a retained dictionary",
            ));
        }
        if self.structural_projection.is_some()
            || self.scalar.is_some()
            || self.state.plan.layers.is_empty()
        {
            return Err(Error::not_supported(
                "Repeated sparse dictionary planning requires unprojected dictionary values",
            ));
        }
        let rows = self.outer_rows(num_rows)?;
        let selection = self.selected_structure(rows)?;
        let leaf_slots = selection.plan.num_visible_items;
        let max_items = Self::item_bound(&selection.plan, rows);
        let materialized = self
            .state
            .positions
            .select(
                &selection.leaf_ranges,
                self.state.plan.num_visible_items,
                "planar dictionary keys",
            )?
            .positions
            .len();
        let estimate = if materialized == 0 && needs_valid_placeholder(&selection.plan) {
            DictionarySizeEstimate {
                bytes: empty_materialization_bytes(value_type, 1, EmptyMaterialization::Projected)?,
                dictionary_items: 1,
            }
        } else if materialized == 0 {
            // Empty selections schedule no value tasks and retain no dictionary
            // values. An empty string/binary child still needs its first offset.
            DictionarySizeEstimate {
                bytes: match value_type {
                    DataType::Utf8 | DataType::Binary => 4,
                    DataType::LargeUtf8 | DataType::LargeBinary => 8,
                    _ => 0,
                },
                dictionary_items: 0,
            }
        } else {
            if self.decoders.len() != 1 {
                return Err(Error::not_supported(
                    "Repeated sparse dictionary planning requires one retained dictionary decoder",
                ));
            }
            let (decoder, available) = self.decoders.front().ok_or_else(|| {
                Error::not_supported("Repeated sparse dictionary decoder is missing")
            })?;
            if materialized > *available {
                return Err(Error::invalid_input(format!(
                    "Sparse dictionary byte planning requested {materialized} keys for {num_rows} parent rows but only {available} are scheduled",
                )));
            }
            decoder.decoded_dictionary_bytes(materialized)?
        };
        // Each restored layer may retain a separately rounded bitmap. Reserve
        // offset allocation slack too, including an empty dictionary value child.
        let padding = self.state.plan.layers.iter().try_fold(
            64 * (1 + u64::from(value_type == &DataType::Boolean)),
            |bytes, _| {
                bytes.checked_add(64).ok_or_else(|| {
                    Error::not_supported("Repeated sparse dictionary padding overflowed u64")
                })
            },
        )?;
        // MiniBlock budgets up to eight bytes per stored key. Restored null
        // slots also occupy keys in the Arrow output.
        let bytes = (leaf_slots - materialized)
            .checked_mul(8)
            .and_then(|keys| estimate.bytes.checked_add(keys))
            .and_then(|bytes| bytes.checked_add(padding))
            .ok_or_else(|| {
                Error::not_supported("Repeated sparse dictionary buffers overflowed u64")
            })?;
        Ok(RepeatedDictionarySizeEstimate {
            repeated: RepeatedSizeEstimate { bytes, max_items },
            dictionary_items: estimate.dictionary_items,
        })
    }

    fn decoded_expanded_bytes(&self, num_rows: u64) -> Result<u64> {
        if num_rows == 0 {
            return Ok(0);
        }
        if self.structural_projection.is_some()
            || self.scalar.is_some()
            || self.state.plan.layers.is_empty()
        {
            return Err(Error::not_supported(
                "Sparse byte planning requires loaded structural layers and variable values",
            ));
        }
        Ok(self
            .value_bytes(self.outer_rows(num_rows)?, None, false)?
            .bytes)
    }

    fn decoded_repeated_bytes(
        &self,
        num_rows: u64,
        bits_per_value: Option<u64>,
    ) -> Result<RepeatedSizeEstimate> {
        if num_rows == 0 {
            return Ok(RepeatedSizeEstimate::default());
        }
        if self.structural_projection.is_some()
            || bits_per_value.is_none() && self.scalar.is_some()
            || bits_per_value.is_some() && self.decoders.len() > 1
            || self.state.plan.layers.is_empty()
        {
            return Err(Error::not_supported(
                "Repeated byte planning is unavailable for this sparse layout",
            ));
        }
        // Scheduling and draining use the product of every structural FSL
        // dimension, including dimensions below a List. The selected plan
        // already expands child slots, so do not scale them a second time.
        let rows = self.outer_rows(num_rows)?;
        let mut estimate = self.value_bytes(rows, bits_per_value, true)?;
        // Enclosing fields count logical validity bits. Each nullable layer can
        // also retain a separately rounded Arrow bitmap. Fixed-width values
        // and empty/all-null offsets can allocate rounded buffers too.
        let mut padding = 64_u64;
        for layer in &self.state.plan.layers {
            let (SparseStructuralLayerPlan::Validity {
                num_slots,
                validity,
            }
            | SparseStructuralLayerPlan::List {
                num_slots,
                validity,
                ..
            }
            | SparseStructuralLayerPlan::FixedSizeList {
                num_slots,
                validity,
                ..
            }) = layer;
            let has_nulls = match validity.meaning {
                SparseValidityMeaning::NullPositions => !validity.positions.is_empty(),
                SparseValidityMeaning::ValidPositions => validity.positions.len() != *num_slots,
            };
            if has_nulls {
                padding = padding.checked_add(64).ok_or_else(|| {
                    Error::not_supported("Repeated sparse bitmap padding overflowed u64")
                })?;
            }
        }
        estimate.bytes = estimate
            .bytes
            .checked_add(padding)
            .ok_or_else(|| Error::not_supported("Repeated sparse buffers overflowed u64"))?;
        Ok(estimate)
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn DecodePageTask>> {
        if !num_rows.is_multiple_of(self.row_scale) {
            return Err(Error::invalid_input(
                "Planar drain is not aligned to fixed-size-list scale",
            ));
        }
        let mut remaining = num_rows / self.row_scale;
        let mut ranges = Vec::new();
        while remaining > 0 {
            let r = self
                .ranges
                .front()
                .ok_or_else(|| Error::invalid_input("Planar drain exceeds scheduled rows"))?;
            let start = r.start + self.range_offset;
            let take = remaining.min(r.end - start);
            ranges.push(start..start + take);
            self.range_offset += take;
            remaining -= take;
            if start + take == r.end {
                self.ranges.pop_front();
                self.range_offset = 0;
            }
        }
        let selection = slice_sparse_plan(&self.state.plan, &ranges, self.rows)?;
        let selected = self.state.positions.select(
            &selection.leaf_ranges,
            self.state.plan.num_visible_items,
            "planar drain",
        )?;
        let mut tasks = Vec::new();
        let mut remaining = selected.positions.len();
        while remaining > 0 && !self.decoders.is_empty() {
            let (decoder, available) = self
                .decoders
                .front_mut()
                .ok_or_else(|| Error::internal("Missing planar value decoder"))?;
            let take = remaining.min(*available);
            tasks.push(decoder.drain(take)?);
            *available -= take;
            remaining -= take;
            if *available == 0 {
                self.decoders.pop_front();
            }
        }
        if remaining > 0
            && self.structural_projection.is_none()
            && self.scalar.is_none()
            && !matches!(&self.data_type, DataType::Struct(fields) if fields.is_empty())
        {
            return Err(Error::invalid_input(
                "Planar value decoders ended before the selected leaf values",
            ));
        }
        Ok(Box::new(PlanarSparseTask {
            structural_projection: self.structural_projection.clone(),
            plan: selection.plan,
            positions: selected.positions,
            tasks,
            scalar: self.scalar.clone(),
            data_type: self.data_type.clone(),
        }))
    }
}

#[derive(Debug)]
struct PlanarSparseTask {
    structural_projection: Option<super::super::structure::StructuralProjection>,
    plan: SparseStructuralPlan,
    positions: LeafPositions,
    tasks: Vec<Box<dyn DecodePageTask>>,
    scalar: Option<ArrayRef>,
    data_type: DataType,
}
impl PlanarSparseTask {
    fn decode_checked(self) -> Result<DecodedPage> {
        if let Some(projection) = &self.structural_projection {
            return Ok(DecodedPage {
                data: projection.placeholder_values(self.plan.num_visible_items)?,
                repdef: RepDefUnraveler::new_sparse(self.plan),
            });
        }
        let slots = usize_from_u64(self.plan.num_visible_items, "decoded leaf slots")?;

        let array = if let Some(scalar) = self.scalar {
            // Sparse structure carries validity. Materializing nullable take indices
            // duplicates that work and allocates eight bytes per output slot.
            let bytes = lance_arrow::scalar::try_inline_value(&scalar)
                .ok_or_else(|| Error::invalid_input("Planar constant is not an inline scalar"))?;
            let (data, bits_per_value) = if self.data_type == DataType::Boolean {
                (
                    LanceBuffer::from(vec![
                        if bytes[0] == 0 { 0 } else { u8::MAX };
                        slots.div_ceil(8)
                    ]),
                    1,
                )
            } else {
                let size = slots
                    .checked_mul(bytes.len())
                    .ok_or_else(|| Error::invalid_input("Planar constant output size overflows"))?;
                let mut data = arrow_buffer::MutableBuffer::from_len_zeroed(size);
                if slots > 0 {
                    data.as_slice_mut()[..bytes.len()].copy_from_slice(&bytes);
                    let mut filled = bytes.len();
                    while filled < size {
                        let count = filled.min(size - filled);
                        data.as_slice_mut().copy_within(..count, filled);
                        filled += count;
                    }
                }
                (
                    LanceBuffer::from(arrow_buffer::Buffer::from(data)),
                    bytes.len() as u64 * 8,
                )
            };
            return Ok(DecodedPage {
                data: DataBlock::FixedWidth(FixedWidthDataBlock {
                    data,
                    bits_per_value,
                    num_values: slots as u64,
                    block_info: BlockInfo::new(),
                }),
                repdef: RepDefUnraveler::new_sparse(self.plan),
            });
        } else if self.tasks.is_empty() {
            // Empty dictionary selections must contribute no entries to a cross-page
            // merge. Restore valid masked keys after concatenation in the field decoder.
            if !matches!(self.data_type, DataType::Dictionary(..))
                && needs_valid_placeholder(&self.plan)
            {
                return Ok(DecodedPage {
                    data: super::super::structure::placeholder_values(
                        &self.data_type,
                        self.plan.num_visible_items,
                    )?,
                    repdef: RepDefUnraveler::new_sparse(self.plan),
                });
            }
            new_null_array(&self.data_type, slots)
        } else {
            let mut tasks = self.tasks.into_iter();
            let first = tasks
                .next()
                .ok_or_else(|| Error::internal("Missing planar decode task"))?
                .decode()?
                .data;
            let data = if tasks.len() == 0 {
                first
            } else {
                let mut builder = DataBlockBuilder::with_capacity_estimate(first.data_size());
                builder.append(&first, 0..first.num_values())?;
                for task in tasks {
                    let data = task.decode()?.data;
                    builder.append(&data, 0..data.num_values())?;
                }
                builder.finish()
            };
            if data.num_values() != self.positions.len() {
                return Err(Error::invalid_input("Decoded planar value count mismatch"));
            }
            if self.positions.len() == slots as u64 {
                return Ok(DecodedPage {
                    data,
                    repdef: RepDefUnraveler::new_sparse(self.plan),
                });
            }
            let (data, dictionary) = match data {
                DataBlock::Dictionary(dict)
                    if matches!(self.data_type, DataType::Dictionary(_, _)) =>
                {
                    let (keys, values) = dict.into_parts();
                    (keys, Some(values))
                }
                DataBlock::Dictionary(dict) => (dict.decode()?, None),
                other => (other, None),
            };
            if dictionary.is_some()
                || (!data.is_nullable()
                    && super::super::planar::fixed_width_bytes(&self.data_type).is_some())
            {
                let flat = match data {
                    DataBlock::FixedWidth(flat) => flat,
                    DataBlock::FixedSizeList(fsl) => fsl.try_into_flat().ok_or_else(|| {
                        Error::invalid_input("Planar fixed-size-list values cannot be flattened")
                    })?,
                    _ => {
                        return Err(Error::invalid_input(
                            "Planar fixed-width leaf has non-fixed values",
                        ));
                    }
                };
                let width = usize_from_u64(flat.bits_per_value / 8, "decoded value width")?;
                let size = slots.checked_mul(width).ok_or_else(|| {
                    Error::invalid_input("Planar restored fixed-width byte count overflows")
                })?;
                let source = flat.data.as_ref();
                if !flat.bits_per_value.is_multiple_of(8)
                    || source.len() != self.positions.len() as usize * width
                {
                    return Err(Error::invalid_input(
                        "Planar decoded fixed-width byte count mismatch",
                    ));
                }
                let mut restored = vec![0; size];
                // Arrow may merge dictionaries before applying sparse validity.
                // Reuse a selected key so masked slots cannot add unused entries.
                if dictionary.is_some() && width > 0 {
                    for key in restored.chunks_exact_mut(width) {
                        key.copy_from_slice(&source[..width]);
                    }
                }
                let mut source_offset = 0;
                for range in self.positions.ranges() {
                    let start = usize_from_u64(range.start, "restored slot start")? * width;
                    let end = usize_from_u64(range.end, "restored slot end")? * width;
                    let length = end - start;
                    restored
                        .get_mut(start..end)
                        .ok_or_else(|| {
                            Error::invalid_input("Planar restored range exceeds leaf slots")
                        })?
                        .copy_from_slice(&source[source_offset..source_offset + length]);
                    source_offset += length;
                }
                let flat = FixedWidthDataBlock {
                    data: LanceBuffer::from(restored),
                    bits_per_value: flat.bits_per_value,
                    num_values: slots as u64,
                    block_info: BlockInfo::new(),
                };
                let data = if let Some(dictionary) = dictionary {
                    DataBlock::Dictionary(crate::data::DictionaryDataBlock::from_parts(
                        flat, dictionary,
                    ))
                } else {
                    crate::data::FixedSizeListBlock::from_flat(flat, &self.data_type)
                };
                return Ok(DecodedPage {
                    data,
                    repdef: RepDefUnraveler::new_sparse(self.plan),
                });
            }
            if matches!(
                self.data_type,
                DataType::Binary | DataType::LargeBinary | DataType::Utf8 | DataType::LargeUtf8
            ) && let DataBlock::VariableWidth(var_block) = data
            {
                let data = restore_variable_width_slots(var_block, &self.positions, slots)?;
                return Ok(DecodedPage {
                    data,
                    repdef: RepDefUnraveler::new_sparse(self.plan),
                });
            }
            let array = make_array(data.into_arrow(self.data_type.clone(), true)?);
            restore_leaf_slots(array.as_ref(), &self.positions, slots)?
        };

        let data = DataBlock::from_decoded_array(array);
        let data = match data {
            DataBlock::Nullable(nullable) => *nullable.data,
            other => other,
        };
        Ok(DecodedPage {
            data,
            repdef: RepDefUnraveler::new_sparse(self.plan),
        })
    }

    fn decode_variable_into_checked(
        self,
        out_data: &mut Vec<u8>,
        out_offsets: &mut VariableWidthOffsets,
    ) -> Result<RepDefUnraveler> {
        let slots = usize_from_u64(self.plan.num_visible_items, "decoded leaf slots")?;
        if self.tasks.is_empty() {
            match out_offsets {
                VariableWidthOffsets::U32(offsets) => {
                    let cur = u32::try_from(out_data.len()).map_err(|_| {
                        Error::invalid_input("Variable-width output exceeds 32-bit offset capacity")
                    })?;
                    offsets.resize(offsets.len() + slots, cur);
                }
                VariableWidthOffsets::U64(offsets) => {
                    offsets.resize(offsets.len() + slots, out_data.len() as u64);
                }
            }
            return Ok(RepDefUnraveler::new_sparse(self.plan));
        }

        if self.positions.len() == self.plan.num_visible_items {
            for task in self.tasks {
                task.decode_variable_into(out_data, out_offsets)?;
            }
            return Ok(RepDefUnraveler::new_sparse(self.plan));
        }

        let num_non_null = usize_from_u64(self.positions.len(), "decoded variable value count")?;
        match out_offsets {
            VariableWidthOffsets::U32(offsets) => {
                let start_offset = u32::try_from(out_data.len()).map_err(|_| {
                    Error::invalid_input("Variable-width output exceeds 32-bit offset capacity")
                })?;
                let mut compact = Vec::with_capacity(num_non_null + 1);
                compact.push(start_offset);
                let mut child_offsets = VariableWidthOffsets::U32(compact);
                for task in self.tasks {
                    task.decode_variable_into(out_data, &mut child_offsets)?;
                }
                let VariableWidthOffsets::U32(compact) = child_offsets else {
                    return Err(Error::internal("Unexpected variable offset width change"));
                };
                if compact.len() != num_non_null + 1 {
                    return Err(Error::invalid_input("Decoded planar value count mismatch"));
                }
                scatter_variable_offsets(&compact, num_non_null, &self.positions, slots, offsets)?;
            }
            VariableWidthOffsets::U64(offsets) => {
                let mut compact = Vec::with_capacity(num_non_null + 1);
                compact.push(out_data.len() as u64);
                let mut child_offsets = VariableWidthOffsets::U64(compact);
                for task in self.tasks {
                    task.decode_variable_into(out_data, &mut child_offsets)?;
                }
                let VariableWidthOffsets::U64(compact) = child_offsets else {
                    return Err(Error::internal("Unexpected variable offset width change"));
                };
                if compact.len() != num_non_null + 1 {
                    return Err(Error::invalid_input("Decoded planar value count mismatch"));
                }
                scatter_variable_offsets(&compact, num_non_null, &self.positions, slots, offsets)?;
            }
        }
        Ok(RepDefUnraveler::new_sparse(self.plan))
    }
}

impl DecodePageTask for PlanarSparseTask {
    fn decode(self: Box<Self>) -> Result<DecodedPage> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (*self).decode_checked()))
            .map_err(|_| Error::invalid_input("Malformed planar sparse value payload"))?
    }

    fn variable_decode_plan(&self) -> Option<VariablePageDecodePlan> {
        if self.structural_projection.is_some() || self.scalar.is_some() {
            return None;
        }
        let bits_per_offset = match self.data_type {
            DataType::Binary | DataType::Utf8 => 32,
            DataType::LargeBinary | DataType::LargeUtf8 => 64,
            _ => return None,
        };
        if self.tasks.is_empty() {
            if !self.positions.is_empty() {
                return None;
            }
            return Some(VariablePageDecodePlan {
                num_values: self.plan.num_visible_items,
                decompressed_bytes: 0,
                bits_per_offset,
            });
        }
        let mut child_values = 0u64;
        let mut decompressed_bytes = 0u64;
        for task in &self.tasks {
            let plan = task.variable_decode_plan()?;
            if plan.bits_per_offset != bits_per_offset {
                return None;
            }
            child_values = child_values.checked_add(plan.num_values)?;
            decompressed_bytes = decompressed_bytes.checked_add(plan.decompressed_bytes)?;
        }
        if child_values != self.positions.len() {
            return None;
        }
        Some(VariablePageDecodePlan {
            num_values: self.plan.num_visible_items,
            decompressed_bytes,
            bits_per_offset,
        })
    }

    fn decode_variable_into(
        self: Box<Self>,
        out_data: &mut Vec<u8>,
        out_offsets: &mut VariableWidthOffsets,
    ) -> Result<RepDefUnraveler> {
        (*self).decode_variable_into_checked(out_data, out_offsets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::{CANDIDATE_BATCH_SIZES, LoadedPageShard, StructuralFieldDecoder};
    use crate::encodings::logical::list::StructuralListDecoder;
    use crate::encodings::logical::primitive::StructuralPrimitiveFieldDecoder;
    use crate::testing::{TestEncoding, test_compression_strategy};
    use arrow_array::{
        BooleanArray, DictionaryArray, FixedSizeBinaryArray, FixedSizeListArray, Int8Array,
        Int32Array, StringArray, types::Int8Type,
    };
    use arrow_schema::Field as ArrowField;
    use std::collections::HashMap;
    use std::sync::Mutex;

    #[test]
    fn gathers_a_packed_struct_of_a_dictionary_with_more_entries_than_its_keys_address() {
        let entries = StringArray::from_iter_values((0..130).map(|i| format!("tag-{i}")));
        let tags = DictionaryArray::new(Int8Array::from(vec![0, 1]), Arc::new(entries));
        let field = ArrowField::new("tag", tags.data_type().clone(), true);
        let array: ArrayRef = Arc::new(arrow_array::StructArray::new(
            vec![field].into(),
            vec![Arc::new(tags)],
            None,
        ));

        let all = LeafPositions::Set(SparsePositionPlan::all(2));
        let gathered = gather_materialized_values(std::slice::from_ref(&array), &all).unwrap();
        assert_eq!(gathered.as_ref(), array.as_ref());
    }

    #[derive(Debug)]
    struct RecordingIo {
        data: Bytes,
        requests: Mutex<Vec<Range<u64>>>,
    }
    impl EncodingsIo for RecordingIo {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            _priority: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            self.requests.lock().unwrap().extend(ranges.iter().cloned());
            let result = ranges
                .into_iter()
                .map(|r| self.data.slice(r.start as usize..r.end as usize))
                .collect();
            std::future::ready(Ok(result)).boxed()
        }
    }

    fn flat_plan(array: &ArrayRef) -> SparseStructuralPlan {
        let len = array.len() as u64;
        SparseStructuralPlan {
            layers: vec![SparseStructuralLayerPlan::Validity {
                num_slots: len,
                validity: SparseValiditySet {
                    meaning: SparseValidityMeaning::ValidPositions,
                    positions: SparsePositionPlan::from_positions(
                        (0..len).filter(|&i| array.is_valid(i as usize)).collect(),
                        len,
                        "test nulls",
                    )
                    .unwrap(),
                },
            }],
            num_visible_items: len,
        }
    }

    fn page(
        array: ArrayRef,
        plan: SparseStructuralPlan,
        rows: u64,
    ) -> (PageInfo, Field, Arc<RecordingIo>) {
        let field =
            Field::try_from(&ArrowField::new("values", array.data_type().clone(), true)).unwrap();
        let ctx = PrimitiveEncodeContext {
            column_idx: 0,
            field: Arc::new(field.clone()),
            encoding_metadata: Arc::new(HashMap::new()),
            is_simple_validity: true,
            has_repdef_info: true,
            #[cfg(feature = "bitpacking")]
            buffer_alignment: crate::encoder::MIN_PAGE_BUFFER_ALIGNMENT,
        };
        // Primitive leaf extraction already moved outer validity into the plan.
        let array = make_array(array.to_data().into_builder().nulls(None).build().unwrap());
        let PrimitiveEncodeAttempt::Encoded(encoded) = encode(
            &ctx,
            vec![array],
            None,
            plan,
            None,
            0,
            rows,
            test_compression_strategy(TestEncoding::StructuralSparse, Default::default()),
        )
        .unwrap() else {
            panic!("expected synchronous sparse page in unit test");
        };
        let mut data = Vec::new();
        let buffers = encoded
            .data
            .iter()
            .map(|b| {
                let start = data.len() as u64;
                data.extend_from_slice(b);
                (start, b.len() as u64)
            })
            .collect::<Vec<_>>();
        (
            PageInfo {
                num_rows: rows,
                priority: 0,
                encoding: encoded.description,
                buffer_offsets_and_sizes: buffers.into(),
            },
            field,
            Arc::new(RecordingIo {
                data: Bytes::from(data),
                requests: Mutex::new(vec![]),
            }),
        )
    }

    fn scheduler(page: &PageInfo, field: &Field) -> Result<PlanarSparseScheduler> {
        let PageEncoding::Planar(layout) = &page.encoding else {
            unreachable!()
        };
        PlanarSparseScheduler::try_new(
            page,
            layout,
            field,
            &crate::compression::DefaultDecompressionStrategy::default(),
        )
    }

    async fn initialize(
        scheduler: &mut PlanarSparseScheduler,
        io: &Arc<dyn EncodingsIo>,
    ) -> Result<Arc<dyn CachedPageData>> {
        let layout = scheduler.init_layout()?;
        let buffers = io
            .submit_request(layout.required_ranges().cloned().collect(), 0)
            .await?;
        let state = scheduler
            .init_from_buffers(layout.with_buffers(buffers)?, io)
            .await?;
        scheduler.try_load(&state)?;
        Ok(state)
    }

    async fn read(
        scheduler: &PlanarSparseScheduler,
        io: &Arc<dyn EncodingsIo>,
        range: Range<u64>,
    ) -> Result<DecodedPage> {
        let count = range.end - range.start;
        let mut tasks = scheduler.schedule_ranges(&[range], io)?;
        assert_eq!(tasks.len(), 1);
        let mut decoder = tasks.remove(0).decoder_fut.await?;
        decoder.drain(count)?.decode()
    }

    #[rstest::rstest]
    #[case::fixed(false)]
    #[case::variable(true)]
    #[tokio::test]
    async fn zipped_null_selection_reads_no_values_and_live_selection_reads_one_value(
        #[case] variable: bool,
    ) {
        let raw = (0..16)
            .map(|i| (i % 3 == 0).then(|| vec![i as u8 + b'a'; 1024]))
            .collect::<Vec<_>>();
        let array: ArrayRef = if variable {
            Arc::new(StringArray::from_iter(
                raw.iter()
                    .map(|v| v.as_ref().map(|v| std::str::from_utf8(v).unwrap())),
            ))
        } else {
            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    raw.iter().map(|v| v.as_deref()),
                    1024,
                )
                .unwrap(),
            )
        };
        let (page, field, recorder) = page(array.clone(), flat_plan(&array), 16);
        let io: Arc<dyn EncodingsIo> = recorder.clone();
        let mut cold = scheduler(&page, &field).unwrap();
        let cache = initialize(&mut cold, &io).await.unwrap();
        // Initialization may read structure and the byte index, never value bytes.
        let (value_start, value_size) = page.buffer_offsets_and_sizes[0];
        assert!(
            recorder
                .requests
                .lock()
                .unwrap()
                .iter()
                .all(|r| r.end <= value_start || r.start >= value_start + value_size)
        );
        let mut warm = scheduler(&page, &field).unwrap();
        warm.try_load(&cache).unwrap();
        recorder.requests.lock().unwrap().clear();
        let nulls = read(&warm, &io, 1..3).await.unwrap();
        assert_eq!(nulls.data.num_values(), 2);
        assert!(recorder.requests.lock().unwrap().is_empty());
        if variable {
            let mut tasks = warm.schedule_ranges(&[1..3, 5..6], &io).unwrap();
            let mut decoder = tasks.remove(0).decoder_fut.await.unwrap();
            for count in [3, 2, 1] {
                assert_eq!(
                    decoder.decoded_expanded_bytes(count).unwrap(),
                    (count + 1) * 4
                );
                decoder.drain(1).unwrap().decode().unwrap();
            }
            assert_eq!(decoder.decoded_expanded_bytes(0).unwrap(), 0);
            assert!(matches!(
                decoder.decoded_expanded_bytes(1),
                Err(Error::InvalidInput { .. })
            ));
            assert!(recorder.requests.lock().unwrap().is_empty());

            let mut mixed = StructuralPrimitiveFieldDecoder::new(
                &Arc::new(ArrowField::new("values", DataType::Utf8, true)),
                true,
            );
            for task in warm.schedule_ranges(&[1..5, 7..10], &io).unwrap() {
                mixed
                    .accept_page(LoadedPageShard {
                        decoder: task.decoder_fut.await.unwrap(),
                        path: VecDeque::new(),
                    })
                    .unwrap();
            }
            let expected = arrow_select::take::take(
                array.as_ref(),
                &arrow_array::UInt32Array::from(vec![1, 2, 3, 4, 7, 8, 9]),
                None,
            )
            .unwrap();
            recorder.requests.lock().unwrap().clear();
            let mut start = 0;
            for count in [1, 3, 2, 1] {
                let planned = mixed.plan_decoded_bytes(7 - start).unwrap();
                assert_eq!(mixed.plan_decoded_bytes(7 - start).unwrap(), planned);
                let decoded = mixed.drain(count).unwrap().decode().unwrap();
                assert_eq!(
                    decoded.array.as_ref(),
                    expected.slice(start as usize, count as usize).as_ref()
                );
                let data = decoded.array.to_data();
                let bytes = data.buffers().iter().map(|b| b.len() as u64).sum::<u64>()
                    + data
                        .nulls()
                        .map_or(0, |nulls| nulls.len().div_ceil(8) as u64);
                let candidate = CANDIDATE_BATCH_SIZES
                    .iter()
                    .position(|&n| u64::from(n) >= count)
                    .unwrap();
                assert!(planned[candidate] >= bytes);
                start += count;
            }
            assert_eq!(start, 7);
            assert!(recorder.requests.lock().unwrap().is_empty());
        }
        read(&warm, &io, 3..4).await.unwrap();
        let requested = recorder.requests.lock().unwrap();
        assert_eq!(requested.len(), 1);
        assert!(requested[0].end - requested[0].start <= 1040);
        assert!(requested[0].end - requested[0].start < value_size);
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

    fn retained_dictionary_array(
        value_type: &DataType,
        key_type: &DataType,
        nullable: bool,
        page_index: i32,
    ) -> ArrayRef {
        let values: ArrayRef = match value_type {
            DataType::Int32 => Arc::new(Int32Array::from(vec![
                page_index,
                17 + page_index,
                101 + page_index,
                500 + page_index,
            ])),
            DataType::Boolean => Arc::new(BooleanArray::from(vec![true, false, true, false])),
            _ => arrow_cast::cast(
                &StringArray::from(vec![
                    String::new(),
                    format!("page-{page_index}"),
                    format!("a longer value from page {page_index}"),
                    format!("unused dictionary value from page {page_index}"),
                ]),
                value_type,
            )
            .unwrap(),
        };
        let keys = Int8Array::from_iter(
            (0..24).map(|i| (!nullable || i % 7 != 0).then_some((i % 3) as i8)),
        );
        let dictionary = DictionaryArray::<Int8Type>::try_new(keys, values).unwrap();
        arrow_cast::cast(
            &dictionary,
            &DataType::Dictionary(Box::new(key_type.clone()), Box::new(value_type.clone())),
        )
        .unwrap()
    }

    #[rstest::rstest]
    #[case::int32(DataType::Int32)]
    #[case::boolean(DataType::Boolean)]
    #[case::utf8(DataType::Utf8)]
    #[case::large_utf8(DataType::LargeUtf8)]
    #[case::binary(DataType::Binary)]
    #[case::large_binary(DataType::LargeBinary)]
    #[tokio::test]
    async fn retained_dictionary_planned_field_bytes(
        #[case] value_type: DataType,
        #[values(DataType::Int8, DataType::UInt64)] key_type: DataType,
        #[values(false, true)] nullable: bool,
        #[values(&[16][..], &[1, 5, 10][..])] batch_sizes: &[u64],
    ) {
        let data_type =
            DataType::Dictionary(Box::new(key_type.clone()), Box::new(value_type.clone()));
        let field = Arc::new(ArrowField::new("values", data_type.clone(), nullable));
        let mut ordinary = StructuralPrimitiveFieldDecoder::new(&field, true);
        let mut planned = StructuralPrimitiveFieldDecoder::new(&field, true);
        let mut expected = Vec::new();
        let mut recorders = Vec::new();
        for page_index in 0..2 {
            let array = retained_dictionary_array(&value_type, &key_type, nullable, page_index);
            let (page, stored_field, recorder) = page(array.clone(), flat_plan(&array), 24);
            let PageEncoding::Planar(layout) = &page.encoding else {
                panic!("expected sparse Planar page");
            };
            assert!(matches!(
                layout.structure.as_ref().unwrap().codec,
                Some(pb23::structural_plane::Codec::Sparse(_))
            ));
            assert!(matches!(
                layout.values.as_ref().unwrap().codec.as_ref(),
                Some(pb23::value_plane::Codec::Chunked(values)) if values.dictionary.is_some()
            ));
            let io: Arc<dyn EncodingsIo> = recorder.clone();
            let mut scheduler = scheduler(&page, &stored_field).unwrap();
            initialize(&mut scheduler, &io).await.unwrap();
            let ranges = [0..3, 7..12];
            for decoder in [&mut ordinary, &mut planned] {
                for task in scheduler.schedule_ranges(&ranges, &io).unwrap() {
                    let page_decoder = task.decoder_fut.await.unwrap();
                    // Byte planning must not opt Planar into recovery batch limits.
                    assert_eq!(page_decoder.dictionary_len(), None);
                    decoder
                        .accept_page(LoadedPageShard {
                            decoder: page_decoder,
                            path: VecDeque::new(),
                        })
                        .unwrap();
                }
            }
            expected.extend(ranges.iter().map(|range| {
                array.slice(range.start as usize, (range.end - range.start) as usize)
            }));
            recorder.requests.lock().unwrap().clear();
            recorders.push(recorder);
        }
        let expected_refs = expected
            .iter()
            .map(|array| array.as_ref())
            .collect::<Vec<_>>();
        let expected = arrow_select::concat::concat(&expected_refs).unwrap();
        // Establish that these exact pages already read successfully before planning.
        let decoded = ordinary.drain(16).unwrap().decode().unwrap().array;
        assert_eq!(decoded.data_type(), &data_type);
        assert_eq!(decoded.len(), 16);
        assert_eq!(
            arrow_cast::cast(&decoded, &value_type).unwrap().to_data(),
            arrow_cast::cast(&expected, &value_type).unwrap().to_data()
        );

        let mut start = 0;
        for &count in batch_sizes {
            assert_eq!(planned.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let estimates = planned.plan_decoded_bytes(16 - start).unwrap();
            assert_eq!(planned.plan_decoded_bytes(16 - start).unwrap(), estimates);
            let direct = planned.decoded_bytes(count).unwrap();
            assert_eq!(planned.decoded_bytes(count).unwrap(), direct);
            let decoded = planned.drain(count).unwrap().decode().unwrap().array;
            assert_eq!(decoded.data_type(), &data_type);
            assert_eq!(decoded.len(), count as usize);
            assert_eq!(
                arrow_cast::cast(&decoded, &value_type).unwrap().to_data(),
                arrow_cast::cast(&expected.slice(start as usize, count as usize), &value_type)
                    .unwrap()
                    .to_data()
            );
            let actual = logical_buffer_bytes(&decoded.to_data());
            let candidate = CANDIDATE_BATCH_SIZES
                .iter()
                .position(|&rows| u64::from(rows) >= count)
                .unwrap();
            assert!(direct >= actual, "planned {direct} bytes, decoded {actual}");
            assert!(estimates[candidate] >= actual);
            assert!(
                decoded.get_buffer_memory_size() as u64 <= 2 * direct + 64,
                "retained {} bytes, planned {direct}",
                decoded.get_buffer_memory_size()
            );
            start += count;
        }
        assert_eq!(start, 16);
        assert_eq!(planned.plan_decoded_bytes(0).unwrap(), [0; 8]);
        assert!(
            recorders
                .iter()
                .all(|recorder| recorder.requests.lock().unwrap().is_empty())
        );
    }

    #[tokio::test]
    async fn retained_dictionary_null_selection_and_unselected_page() {
        let data_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int32));
        let field = Arc::new(ArrowField::new("values", data_type.clone(), true));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        let array = retained_dictionary_array(&DataType::Int32, &DataType::Int8, true, 0);
        let nulls: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(
                Int8Array::new_null(3),
                Arc::new(Int32Array::from(vec![0])),
            )
            .unwrap(),
        );
        for (array, ranges) in [(array, vec![0..1, 7..8, 14..15]), (nulls, vec![0..3])] {
            let (page, field, io) = page(array.clone(), flat_plan(&array), array.len() as u64);
            let io: Arc<dyn EncodingsIo> = io;
            let mut scheduler = scheduler(&page, &field).unwrap();
            initialize(&mut scheduler, &io).await.unwrap();
            for task in scheduler.schedule_ranges(&ranges, &io).unwrap() {
                decoder
                    .accept_page(LoadedPageShard {
                        decoder: task.decoder_fut.await.unwrap(),
                        path: VecDeque::new(),
                    })
                    .unwrap();
            }
        }
        let prefix = decoder.decoded_bytes(3).unwrap();
        let mixed = decoder.decoded_bytes(4).unwrap();
        assert_eq!(decoder.decoded_bytes(4).unwrap(), mixed);
        assert_eq!(decoder.decoded_bytes(3).unwrap(), prefix);
        let decoded = decoder.drain(3).unwrap().decode().unwrap().array;
        assert_eq!(decoded.data_type(), &data_type);
        assert_eq!(decoded.null_count(), 3);
        assert!(prefix >= logical_buffer_bytes(&decoded.to_data()));
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
        let null_bound = decoder.decoded_bytes(3).unwrap();
        assert_eq!(decoder.decoded_bytes(3).unwrap(), null_bound);
        let decoded = decoder.drain(3).unwrap().decode().unwrap().array;
        assert!(null_bound >= decoded.get_buffer_memory_size() as u64);
        assert_eq!(decoded.data_type(), &data_type);
        assert_eq!(decoded.null_count(), 3);
    }

    #[rstest::rstest]
    #[case::masked_by_parent(true)]
    #[case::null_leaf(false)]
    #[tokio::test]
    async fn empty_dictionary_selection_respects_leaf_validity(#[case] valid_leaf: bool) {
        let array: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(
                Int8Array::from(vec![
                    valid_leaf.then_some(0),
                    valid_leaf.then_some(1),
                    Some(1),
                    Some(0),
                ]),
                Arc::new(StringArray::from(vec!["a", "b"])),
            )
            .unwrap(),
        );
        let mut plan = flat_plan(&array);
        plan.layers.insert(
            0,
            SparseStructuralLayerPlan::FixedSizeList {
                num_slots: 2,
                dimension: 2,
                validity: SparseValiditySet {
                    meaning: SparseValidityMeaning::NullPositions,
                    positions: SparsePositionPlan::range(0, 1),
                },
            },
        );
        let (page, field, recorder) = page(array.clone(), plan, 4);
        let io: Arc<dyn EncodingsIo> = recorder.clone();
        let mut reader = scheduler(&page, &field).unwrap();
        initialize(&mut reader, &io).await.unwrap();
        recorder.requests.lock().unwrap().clear();
        let decoder = reader
            .schedule_ranges(&[0..2], &io)
            .unwrap()
            .remove(0)
            .decoder_fut
            .await
            .unwrap();
        let estimate = decoder.decoded_dictionary_bytes(2).unwrap();
        assert_eq!(estimate.dictionary_items, u64::from(valid_leaf));
        let empty = decoder.all_null_size(2).unwrap().unwrap();
        let field = Arc::new(ArrowField::new("values", array.data_type().clone(), true));
        let mut field_decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        field_decoder
            .accept_page(LoadedPageShard {
                decoder,
                path: VecDeque::new(),
            })
            .unwrap();
        let data = field_decoder
            .drain(2)
            .unwrap()
            .decode()
            .unwrap()
            .array
            .to_data();
        data.validate_full().unwrap();
        assert_eq!(data.child_data()[0].len(), usize::from(valid_leaf));
        assert_eq!(data.null_count(), if valid_leaf { 0 } else { 2 });
        assert!(estimate.bytes >= logical_buffer_bytes(&data));
        if valid_leaf {
            assert!(empty.bytes >= 2 * 64 + 8);
        }
        assert!(recorder.requests.lock().unwrap().is_empty());
    }

    #[rstest::rstest]
    #[case::at_capacity([64, 64], false, false, false)]
    #[case::omitted_keys_at_capacity([65, 65], false, true, false)]
    #[case::over_capacity([64, 65], false, false, true)]
    #[case::unused_values([100, 100], true, false, false)]
    #[case::oversized_dictionary([129, 129], true, false, false)]
    #[tokio::test]
    async fn retained_dictionary_key_capacity(
        #[case] dictionary_lengths: [usize; 2],
        #[case] only_two_used: bool,
        #[case] omit_key: bool,
        #[case] expect_error: bool,
        #[values(false, true)] repeated: bool,
    ) {
        let data_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int32));
        let field = Arc::new(ArrowField::new("values", data_type.clone(), omit_key));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        let mut expected = Vec::new();
        for (page_index, dictionary_len) in dictionary_lengths.into_iter().enumerate() {
            let used = if only_two_used { 2 } else { dictionary_len };
            let values = (0..dictionary_len)
                .map(|i| (page_index * 1000 + i) as i32)
                .collect::<Vec<_>>();
            // Both pages together use exactly 128 keys. Masking a key must not
            // introduce either page's unused entry zero during concatenation.
            let first = usize::from(omit_key);
            let keys = Int8Array::new(
                (first..used)
                    .cycle()
                    .take(2 * used)
                    .map(|i| i as i8)
                    .collect::<Vec<_>>()
                    .into(),
                omit_key.then(|| {
                    arrow_buffer::NullBuffer::from_iter((0..2 * used).map(|i| i != 2 * (used - 1)))
                }),
            );
            expected.extend(keys.iter().map(|key| key.map(|i| values[i as usize])));
            let array: ArrayRef = Arc::new(
                DictionaryArray::<Int8Type>::try_new(keys, Arc::new(Int32Array::from(values)))
                    .unwrap(),
            );
            let mut plan = flat_plan(&array);
            let rows = if repeated {
                plan.layers.insert(
                    0,
                    list_decoder(used as u64, 2, data_type.clone())
                        .state
                        .plan
                        .layers[0]
                        .clone(),
                );
                used as u64
            } else {
                array.len() as u64
            };
            let (page, field, io) = page(array.clone(), plan, rows);
            let io: Arc<dyn EncodingsIo> = io;
            let mut scheduler = scheduler(&page, &field).unwrap();
            initialize(&mut scheduler, &io).await.unwrap();
            for task in scheduler.schedule_ranges(&[0..rows], &io).unwrap() {
                let page_decoder = task.decoder_fut.await.unwrap();
                assert_eq!(page_decoder.dictionary_len(), None);
                let items = if repeated {
                    page_decoder
                        .decoded_repeated_dictionary_size(1)
                        .unwrap()
                        .dictionary_items
                } else {
                    page_decoder
                        .decoded_dictionary_bytes(1)
                        .unwrap()
                        .dictionary_items
                };
                assert_eq!(items, dictionary_len as u64);
                decoder
                    .accept_page(LoadedPageShard {
                        decoder: page_decoder,
                        path: VecDeque::new(),
                    })
                    .unwrap();
            }
        }
        let mut decoder: Box<dyn StructuralFieldDecoder> = if repeated {
            Box::new(StructuralListDecoder::new(
                Box::new(decoder),
                DataType::List(field),
            ))
        } else {
            Box::new(decoder)
        };
        let values_per_row = if repeated { 2 } else { 1 };
        let total = (expected.len() / values_per_row) as u64;
        let limits = decoder.max_rows_to_drain(total, u64::MAX).unwrap();
        assert_eq!(limits.rows, total);
        assert_eq!(limits.dictionary_rows, None);
        let first = decoder.decoded_bytes(1).unwrap();
        let decoded = decoder.drain(1).unwrap().decode().unwrap().array;
        assert!(first >= logical_buffer_bytes(&decoded.to_data()));
        let estimate = decoder.decoded_bytes(total - 1).unwrap();
        assert_eq!(decoder.decoded_bytes(total - 1).unwrap(), estimate);
        assert_eq!(
            decoder
                .max_rows_to_drain(total - 1, u64::MAX)
                .unwrap()
                .dictionary_rows,
            None
        );
        let result = decoder.drain(total - 1).unwrap().decode();
        if expect_error {
            let error = result.err().unwrap();
            assert!(matches!(error, Error::NotSupported { .. }));
            assert!(
                error
                    .to_string()
                    .contains("could not merge the dictionaries"),
                "{error}"
            );
        } else {
            let decoded = result.unwrap().array;
            let values = if repeated {
                decoded.as_list::<i32>().values()
            } else {
                &decoded
            };
            assert_eq!(values.data_type(), &data_type);
            assert_eq!(
                arrow_cast::cast(values, &DataType::Int32)
                    .unwrap()
                    .to_data(),
                Int32Array::from(expected[values_per_row..].to_vec()).to_data()
            );
            assert!(estimate >= logical_buffer_bytes(&decoded.to_data()));
        }
    }

    fn indexed_page() -> (PageInfo, Field, Arc<RecordingIo>) {
        let array: ArrayRef =
            Arc::new(StringArray::from_iter((0..1000).map(|i| {
                (i % 11 != 0).then(|| format!("{:03}{}", i % 100, "x".repeat(1024)))
            })));
        let result = page(array.clone(), flat_plan(&array), 1000);
        let PageEncoding::Planar(layout) = &result.0.encoding else {
            panic!("expected planar page");
        };
        assert!(matches!(
            layout.values.as_ref().unwrap().codec,
            Some(pb23::value_plane::Codec::Indexed(_))
        ));
        result
    }

    #[rstest::rstest]
    #[case::utf8(DataType::Utf8)]
    #[case::large_utf8(DataType::LargeUtf8)]
    #[case::binary(DataType::Binary)]
    #[case::large_binary(DataType::LargeBinary)]
    #[tokio::test]
    async fn indexed_planned_field_bytes(
        #[case] data_type: DataType,
        #[values(false, true)] nullable: bool,
        #[values(&[16][..], &[1, 10, 5][..])] batch_sizes: &[u64],
    ) {
        let mut decoder = StructuralPrimitiveFieldDecoder::new(
            &Arc::new(ArrowField::new("values", data_type.clone(), nullable)),
            true,
        );
        let mut expected_values = Vec::new();
        let mut recorders = Vec::new();
        for max_length in [2048, 4096] {
            let values = (0..100)
                .map(|i| match i {
                    0 => String::new(),
                    1 => "a".into(),
                    _ => format!(
                        "{i:03}{}",
                        "x".repeat(if i % 3 == 0 { max_length - 3 } else { 1021 })
                    ),
                })
                .collect::<Vec<_>>();
            let raw = (0..1000)
                .map(|i| (!nullable || i % 11 != 0).then(|| values[i % 100].clone()))
                .collect::<Vec<_>>();
            let array = arrow_cast::cast(&StringArray::from(raw.clone()), &data_type).unwrap();
            let (page, field, recorder) = page(array.clone(), flat_plan(&array), 1000);
            let PageEncoding::Planar(layout) = &page.encoding else {
                panic!("expected planar page");
            };
            assert!(matches!(
                layout.values.as_ref().unwrap().codec,
                Some(pb23::value_plane::Codec::Indexed(_))
            ));
            let io: Arc<dyn EncodingsIo> = recorder.clone();
            let mut scheduler = scheduler(&page, &field).unwrap();
            initialize(&mut scheduler, &io).await.unwrap();
            let ranges = [0..5, 21..24];
            for task in scheduler.schedule_ranges(&ranges, &io).unwrap() {
                decoder
                    .accept_page(LoadedPageShard {
                        decoder: task.decoder_fut.await.unwrap(),
                        path: VecDeque::new(),
                    })
                    .unwrap();
            }
            expected_values.extend(
                ranges
                    .into_iter()
                    .flat_map(|range| raw[range.start as usize..range.end as usize].to_vec()),
            );
            recorder.requests.lock().unwrap().clear();
            recorders.push(recorder);
        }

        let offset_width = if matches!(data_type, DataType::Utf8 | DataType::Binary) {
            4
        } else {
            8
        };
        let mut start = 0;
        for &count in batch_sizes {
            assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let planned = decoder.plan_decoded_bytes(16 - start).unwrap();
            assert_eq!(decoder.plan_decoded_bytes(16 - start).unwrap(), planned);
            assert_eq!(
                planned,
                CANDIDATE_BATCH_SIZES.map(|candidate| {
                    let rows = u64::from(candidate).min(16 - start);
                    let first = rows.min(8_u64.saturating_sub(start));
                    let second = rows - first;
                    let offsets = [first, second]
                        .into_iter()
                        .filter(|&n| n > 0)
                        .map(|n| (n + 1) * offset_width)
                        .sum::<u64>();
                    first * 2048 + second * 4096 + offsets + u64::from(nullable) * rows.div_ceil(8)
                })
            );
            let decoded = decoder.drain(count).unwrap().decode().unwrap();
            let end = start + count;
            let expected = arrow_cast::cast(
                &StringArray::from(expected_values[start as usize..end as usize].to_vec()),
                &data_type,
            )
            .unwrap();
            assert_eq!(decoded.array.as_ref(), expected.as_ref());
            let data = decoded.array.to_data();
            let actual_bytes = data
                .buffers()
                .iter()
                .map(|buffer| buffer.len() as u64)
                .sum::<u64>()
                + data
                    .nulls()
                    .map_or(0, |nulls| nulls.len().div_ceil(8) as u64);
            let candidate = CANDIDATE_BATCH_SIZES
                .iter()
                .position(|&n| u64::from(n) >= count)
                .unwrap();
            assert!(planned[candidate] >= actual_bytes);
            start = end;
        }
        assert_eq!(start, 16);
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
        assert!(
            recorders
                .iter()
                .all(|recorder| recorder.requests.lock().unwrap().is_empty())
        );
    }

    #[rstest::rstest]
    #[case::cached(1 << 20)]
    #[case::disabled(0)]
    #[tokio::test]
    async fn indexed_item_io_and_cache_reuse(#[case] capacity: usize) {
        let (page, field, recorder) = indexed_page();
        let io: Arc<dyn EncodingsIo> = recorder.clone();
        let item_cache = Arc::new(LanceCache::with_capacity(capacity));
        let mut cold = scheduler(&page, &field).unwrap();
        cold.set_cache(&item_cache);
        let state = initialize(&mut cold, &io).await.unwrap();
        let (start, size) = page.buffer_offsets_and_sizes[1];
        assert!(
            recorder
                .requests
                .lock()
                .unwrap()
                .iter()
                .all(|range| { range.end <= start || range.start >= start + size })
        );

        let mut warm = scheduler(&page, &field).unwrap();
        warm.set_cache(&item_cache);
        warm.try_load(&state).unwrap();
        recorder.requests.lock().unwrap().clear();
        // Distinct rows share one dictionary item. The selected index domain
        // must be remapped before decoding, and the payload is fetched once.
        let mut tasks = warm.schedule_ranges(&[1..2, 101..102], &io).unwrap();
        assert_eq!(tasks.len(), 1);
        let mut decoder = tasks.remove(0).decoder_fut.await.unwrap();
        for _ in 0..2 {
            let decoded = decoder.drain(1).unwrap().decode().unwrap();
            let actual = make_array(decoded.data.into_arrow(DataType::Utf8, true).unwrap());
            let expected = StringArray::from(vec![format!("001{}", "x".repeat(1024))]);
            assert_eq!(actual.to_data(), expected.to_data());
        }
        let first_reads = recorder.requests.lock().unwrap().clone();
        assert_eq!(first_reads.len(), 1);
        assert!(first_reads[0].start >= start && first_reads[0].end <= start + size);
        assert!(first_reads[0].end - first_reads[0].start <= 1040);
        assert!(first_reads[0].end - first_reads[0].start < size);

        recorder.requests.lock().unwrap().clear();
        let decoded = read(&warm, &io, 201..202).await.unwrap();
        let actual = make_array(decoded.data.into_arrow(DataType::Utf8, true).unwrap());
        let expected = StringArray::from(vec![format!("001{}", "x".repeat(1024))]);
        assert_eq!(actual.to_data(), expected.to_data());
        if capacity == 0 {
            assert_eq!(*recorder.requests.lock().unwrap(), first_reads);
        } else {
            assert!(recorder.requests.lock().unwrap().is_empty());
        }
        recorder.requests.lock().unwrap().clear();
        let decoded = read(&warm, &io, 20..21).await.unwrap();
        let actual = make_array(decoded.data.into_arrow(DataType::Utf8, true).unwrap());
        let expected = StringArray::from(vec![format!("020{}", "x".repeat(1024))]);
        assert_eq!(actual.to_data(), expected.to_data());
        let new_reads = recorder.requests.lock().unwrap().clone();
        assert_eq!(new_reads.len(), 1);
        assert_ne!(new_reads, first_reads);
        assert!(new_reads[0].end - new_reads[0].start <= 1040);
    }

    #[rstest::rstest]
    #[case::index("index", "Dictionary index exceeds item count")]
    #[case::first_offset("first", "offsets are out of bounds")]
    #[case::decreasing_offset("decreasing", "offsets are out of bounds")]
    #[case::oversized_offset("oversized", "offsets are out of bounds")]
    #[case::final_offset("final", "final offset does not match payload size")]
    #[case::offset_length("length", "offset buffer has an invalid length")]
    #[tokio::test]
    async fn indexed_corrupt_addressing_is_rejected(#[case] mutation: &str, #[case] message: &str) {
        let (mut page, field, mut recorder) = indexed_page();
        let PageEncoding::Planar(layout) = &mut page.encoding else {
            unreachable!();
        };
        let Some(pb23::value_plane::Codec::Indexed(indexed)) =
            &mut layout.values.as_mut().unwrap().codec
        else {
            unreachable!();
        };
        let num_items = indexed.items.as_ref().unwrap().num_items;
        let mut buffers = page.buffer_offsets_and_sizes.to_vec();
        if mutation == "index" {
            indexed.indices = Some(crate::format::EncodingUtils::constant(Some(
                Bytes::copy_from_slice(&num_items.to_le_bytes()),
            )));
            buffers[0].1 = 0;
        } else if mutation == "length" {
            buffers[2].1 -= 1;
        } else {
            let (start, size) = buffers[2];
            let width = (size / (u64::from(num_items) + 1)) as usize;
            let (position, value) = match mutation {
                "first" => (0, 1),
                "decreasing" => (2, 0),
                "oversized" => (num_items, buffers[1].1 + 1),
                "final" => (num_items, buffers[1].1 - 1),
                _ => unreachable!(),
            };
            let offset = start as usize + position as usize * width;
            let mut data = recorder.data.to_vec();
            data[offset..offset + width].copy_from_slice(&value.to_le_bytes()[..width]);
            Arc::get_mut(&mut recorder).unwrap().data = Bytes::from(data);
        }
        page.buffer_offsets_and_sizes = buffers.into();
        let io: Arc<dyn EncodingsIo> = recorder;
        let error = match scheduler(&page, &field) {
            Ok(mut scheduler) => initialize(&mut scheduler, &io).await.err().unwrap(),
            Err(error) => error,
        };
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[rstest::rstest]
    #[case::constant(false)]
    #[case::none(true)]
    #[tokio::test]
    async fn zero_payload_values_and_cached_structure(#[case] all_null: bool) {
        let array: ArrayRef = Arc::new(Int32Array::from_iter(
            (0..16).map(|i| (!all_null && i % 3 == 0).then_some(42)),
        ));
        let (page, field, recorder) = page(array.clone(), flat_plan(&array), 16);
        assert!(page.buffer_offsets_and_sizes.is_empty());
        let io: Arc<dyn EncodingsIo> = recorder.clone();
        let mut s = scheduler(&page, &field).unwrap();
        initialize(&mut s, &io).await.unwrap();
        recorder.requests.lock().unwrap().clear();
        read(&s, &io, 0..16).await.unwrap();
        assert!(recorder.requests.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn compact_chunks_schedule_materialized_ordinals() {
        let array: ArrayRef = Arc::new(Int32Array::from(vec![
            None,
            Some(11),
            None,
            None,
            Some(44),
            None,
            Some(66),
            None,
        ]));
        let (mut page, field, recorder) = page(array.clone(), flat_plan(&array), 8);
        let io: Arc<dyn EncodingsIo> = recorder.clone();
        let mut reader = scheduler(&page, &field).unwrap();
        initialize(&mut reader, &io).await.unwrap();
        recorder.requests.lock().unwrap().clear();
        assert_eq!(read(&reader, &io, 2..4).await.unwrap().data.num_values(), 2);
        assert!(recorder.requests.lock().unwrap().is_empty());

        let mut decoder = StructuralPrimitiveFieldDecoder::new(
            &Arc::new(ArrowField::new("values", DataType::Int32, true)),
            true,
        );
        for task in reader.schedule_ranges(&[2..5, 6..8], &io).unwrap() {
            decoder
                .accept_page(LoadedPageShard {
                    decoder: task.decoder_fut.await.unwrap(),
                    path: VecDeque::new(),
                })
                .unwrap();
        }
        for expected in [vec![None, None, Some(44)], vec![Some(66), None]] {
            let decoded = decoder
                .drain(expected.len() as u64)
                .unwrap()
                .decode()
                .unwrap();
            assert_eq!(
                decoded.array.to_data(),
                Int32Array::from(expected).to_data()
            );
        }

        let PageEncoding::Planar(layout) = &mut page.encoding else {
            unreachable!()
        };
        let Some(pb23::value_plane::Codec::Chunked(chunks)) =
            layout.values.as_mut().unwrap().codec.as_mut()
        else {
            panic!("expected chunked values")
        };
        assert_eq!(chunks.num_items, 3);
        chunks.num_items = 4;
        let mut reader = scheduler(&page, &field).unwrap();
        let error = initialize(&mut reader, &io).await.err().unwrap();
        assert!(
            error
                .to_string()
                .contains("disagrees with 3 materialized positions")
        );
    }

    #[tokio::test]
    async fn compact_chunk_projection_budgets_restored_list_slots() {
        let array: ArrayRef = Arc::new(Int32Array::from_iter(
            (0..768).map(|i| (i % 256 == 1).then_some(i)),
        ));
        let mut plan = flat_plan(&array);
        plan.layers.insert(
            0,
            list_decoder(3, 256, DataType::Int32).state.plan.layers[0].clone(),
        );
        let (page, field, recorder) = page(array, plan, 3);
        let io: Arc<dyn EncodingsIo> = recorder.clone();
        let mut reader = scheduler(&page, &field)
            .unwrap()
            .with_structural_projection(Some(
                crate::encodings::logical::primitive::structure::StructuralProjection {
                    mode: crate::decoder::ListReadMode::Length,
                    data_type: DataType::Int32,
                },
            ));
        assert_eq!(reader.compact_chunk_items, Some(3));
        initialize(&mut reader, &io).await.unwrap();
        let (start, size) = page.buffer_offsets_and_sizes[1];
        let mut decoder = reader
            .schedule_ranges(&[0..1, 2..3], &io)
            .unwrap()
            .remove(0)
            .decoder_fut
            .await
            .unwrap();
        for rows in [2, 1] {
            let estimate = decoder.decoded_projection_size(rows).unwrap().unwrap();
            assert_eq!(estimate.max_items, rows * 256);
            assert!(estimate.bytes >= rows * 256 * 4 + 2 * 64);
            let decoded = decoder.drain(1).unwrap().decode().unwrap();
            assert_eq!(decoded.data.num_values(), 256);
        }
        assert!(
            recorder
                .requests
                .lock()
                .unwrap()
                .iter()
                .all(|range| range.end <= start || range.start >= start + size)
        );
    }

    #[tokio::test]
    async fn empty_list_selection_does_not_fetch_chunked_values() {
        let array: ArrayRef = Arc::new(Int32Array::from_iter_values(0..64));
        let mut plan = flat_plan(&array);
        plan.layers.insert(
            0,
            SparseStructuralLayerPlan::List {
                num_slots: 128,
                num_child_slots: 64,
                non_empty_positions: SparsePositionPlan::Range { start: 127, len: 1 },
                counts: SparseCountPlan::Constant { value: 64, len: 1 },
                validity: SparseValiditySet {
                    meaning: SparseValidityMeaning::NullPositions,
                    positions: SparsePositionPlan::Empty,
                },
            },
        );
        let (page, field, recorder) = page(array, plan, 128);
        let io: Arc<dyn EncodingsIo> = recorder.clone();
        let mut s = scheduler(&page, &field).unwrap();
        initialize(&mut s, &io).await.unwrap();
        recorder.requests.lock().unwrap().clear();
        let decoded = read(&s, &io, 0..127).await.unwrap();
        assert_eq!(decoded.data.num_values(), 0);
        assert!(recorder.requests.lock().unwrap().is_empty());
        read(&s, &io, 127..128).await.unwrap();
        assert!(!recorder.requests.lock().unwrap().is_empty());

        // A full-page schedule must keep all child values for the last drain.
        let mut tasks = s.schedule_ranges(&[0..128], &io).unwrap();
        let mut decoder = tasks.remove(0).decoder_fut.await.unwrap();
        let empty = decoder.drain(127).unwrap().decode().unwrap();
        assert_eq!(empty.data.num_values(), 0);
        let last = decoder.drain(1).unwrap().decode().unwrap();
        assert_eq!(last.data.num_values(), 64);
    }

    #[test]
    fn malformed_envelopes_fail_before_io() {
        let array: ArrayRef = Arc::new(Int32Array::from_iter(
            (0..16).map(|i| (i % 3 == 0).then_some(i)),
        ));
        let (mut page, field, _) = page(array.clone(), flat_plan(&array), 16);
        let PageEncoding::Planar(original) = page.encoding.clone() else {
            unreachable!()
        };
        for mutation in 0..9 {
            let mut layout = original.clone();
            match mutation {
                7 | 8 => {
                    let Some(pb23::value_plane::Codec::Chunked(v)) =
                        layout.values.as_mut().unwrap().codec.as_mut()
                    else {
                        unreachable!()
                    };
                    v.num_items = if mutation == 7 { 16 } else { 17 };
                }
                0 => layout.structure = None,
                1 => layout.values = None,
                2 => {
                    let Some(pb23::value_plane::Codec::Chunked(v)) =
                        layout.values.as_mut().unwrap().codec.as_mut()
                    else {
                        unreachable!()
                    };
                    v.compression = None;
                }
                3 => {
                    let Some(pb23::value_plane::Codec::Chunked(v)) =
                        layout.values.as_mut().unwrap().codec.as_mut()
                    else {
                        unreachable!()
                    };
                    v.num_buffers += 1;
                }
                4 => {
                    let Some(pb23::structural_plane::Codec::Sparse(s)) =
                        layout.structure.as_mut().unwrap().codec.as_mut()
                    else {
                        unreachable!()
                    };
                    s.layers[0].layer = None;
                }
                5 => {
                    layout.values.as_mut().unwrap().codec =
                        Some(pb23::value_plane::Codec::Constant(pb23::ConstantValue {
                            scalar: vec![0].into(),
                        }));
                }
                6 => {
                    let Some(pb23::structural_plane::Codec::Sparse(s)) =
                        layout.structure.as_mut().unwrap().codec.as_mut()
                    else {
                        unreachable!()
                    };
                    s.layers[0].layer = Some(pb23::sparse_structural_layer::Layer::FixedSizeList(
                        pb23::SparseFixedSizeListLayer {
                            dimension: 0,
                            validity: None,
                        },
                    ));
                }
                _ => unreachable!(),
            }
            page.encoding = PageEncoding::Planar(layout);
            assert!(
                matches!(scheduler(&page, &field), Err(Error::InvalidInput { .. })),
                "mutation {mutation}"
            );
        }
        page.encoding = PageEncoding::Planar(original);
        page.buffer_offsets_and_sizes = vec![(u64::MAX, 1), (0, 0)].into();
        assert!(scheduler(&page, &field).is_err());
    }
    #[test]
    fn materialized_leaf_ranges_remain_symbolic() {
        let len = 1_u64 << 40;
        let positions = SparsePositionPlan::Arithmetic {
            start: 2,
            step: 3,
            len,
        };
        let plan = SparseStructuralPlan {
            layers: vec![SparseStructuralLayerPlan::Validity {
                num_slots: 3 * len,
                validity: SparseValiditySet {
                    meaning: SparseValidityMeaning::ValidPositions,
                    positions: positions.clone(),
                },
            }],
            num_visible_items: 3 * len,
        };
        assert_eq!(
            materialized_positions(&plan, 3 * len).unwrap(),
            LeafPositions::Set(positions.clone())
        );
        assert_eq!(
            positions_as_ranges(&positions).take(2).collect::<Vec<_>>(),
            [2..3, 5..6]
        );
    }

    fn positions_with_null_groups(
        rows: u64,
        dimension: u64,
        positions: SparsePositionPlan,
    ) -> LeafPositions {
        let slots = rows * dimension;
        let validity = SparseValiditySet {
            meaning: SparseValidityMeaning::NullPositions,
            positions,
        };
        let layers = if dimension == 1 {
            vec![SparseStructuralLayerPlan::Validity {
                num_slots: rows,
                validity,
            }]
        } else {
            vec![
                SparseStructuralLayerPlan::FixedSizeList {
                    num_slots: rows,
                    dimension,
                    validity,
                },
                SparseStructuralLayerPlan::Validity {
                    num_slots: slots,
                    validity: SparseValiditySet {
                        meaning: SparseValidityMeaning::NullPositions,
                        positions: SparsePositionPlan::Empty,
                    },
                },
            ]
        };
        materialized_positions(
            &SparseStructuralPlan {
                layers,
                num_visible_items: slots,
            },
            rows,
        )
        .unwrap()
    }

    #[rstest::rstest]
    #[case::leaf(1)]
    #[case::ancestor(2)]
    fn arithmetic_nulls_preserve_compact_ordinals(#[case] dimension: u64) {
        let rows = 30_000_000;
        let slots = rows * dimension;
        let positions = positions_with_null_groups(
            rows,
            dimension,
            SparsePositionPlan::Arithmetic {
                start: 1,
                step: 3,
                len: rows / 3,
            },
        );
        assert!(
            positions.deep_size() < 1024,
            "retained {} bytes",
            positions.deep_size()
        );
        let full = positions.select(&[0..slots], slots, "full").unwrap();
        assert_eq!(full.ordinal_ranges, [0..slots / 3 * 2]);
        assert!(full.positions.deep_size() < 1024);
        assert_eq!(
            full.positions.ranges().take(2).collect::<Vec<_>>(),
            [0..dimension, 2 * dimension..4 * dimension]
        );
        let hole = (rows - 2) * dimension;
        let selected = positions
            .select(&[hole - 1..hole + dimension + 1], slots, "partial")
            .unwrap();
        let before = slots / 3 * 2 - dimension;
        assert_eq!(selected.ordinal_ranges, [before - 1..before + 1]);
        assert_eq!(
            selected.positions.ranges().collect::<Vec<_>>(),
            [0..1, dimension + 1..dimension + 2]
        );
        assert!(
            positions
                .select(&[hole..hole + 1], slots, "null")
                .unwrap()
                .ordinal_ranges
                .is_empty()
        );
    }

    #[rstest::rstest]
    #[case::null_leaf(SparseValidityMeaning::NullPositions)]
    #[case::valid_leaf(SparseValidityMeaning::ValidPositions)]
    fn compound_arithmetic_rank(#[case] meaning: SparseValidityMeaning) {
        let rows = 120_000;
        let slots = rows * 2;
        let plan = SparseStructuralPlan {
            layers: vec![
                SparseStructuralLayerPlan::FixedSizeList {
                    num_slots: rows,
                    dimension: 2,
                    validity: SparseValiditySet {
                        meaning: SparseValidityMeaning::NullPositions,
                        positions: SparsePositionPlan::Arithmetic {
                            start: 1,
                            step: 3,
                            len: rows / 3,
                        },
                    },
                },
                SparseStructuralLayerPlan::Validity {
                    num_slots: slots,
                    validity: SparseValiditySet {
                        meaning,
                        positions: SparsePositionPlan::Arithmetic {
                            start: 1,
                            step: 3,
                            len: slots / 3,
                        },
                    },
                },
            ],
            num_visible_items: slots,
        };
        let positions = materialized_positions(&plan, rows).unwrap();
        assert_eq!(positions.len(), slots / 3);
        assert!(
            positions.deep_size() <= slots as usize / 6,
            "retained {} bytes",
            positions.deep_size()
        );
        let full = positions.select(&[0..slots], slots, "full").unwrap();
        assert_eq!(full.ordinal_ranges, [0..slots / 3]);
        assert!(full.positions.deep_size() <= slots as usize / 6);
        let selected = positions
            .select(&[6..12, slots - 6..slots], slots, "take")
            .unwrap();
        assert_eq!(selected.ordinal_ranges, [2..4, slots / 3 - 2..slots / 3]);
        let expected = if meaning == SparseValidityMeaning::NullPositions {
            [0, 5, 6, 11]
        } else {
            [1, 4, 7, 10]
        };
        assert_eq!(
            selected.positions.ranges().flatten().collect::<Vec<_>>(),
            expected
        );
        assert!(selected.positions.deep_size() < 1024);
    }

    #[test]
    fn compound_arithmetic_list_boundaries() {
        let rows = 300_000;
        // Only the first List in every third FSL has children. Filtering its
        // masked siblings must not fragment the contiguous child domain.
        let non_empty = SparsePositionPlan::Arithmetic {
            start: 0,
            step: 6,
            len: rows / 3,
        };
        let plan = SparseStructuralPlan {
            layers: vec![
                SparseStructuralLayerPlan::FixedSizeList {
                    num_slots: rows,
                    dimension: 2,
                    validity: SparseValiditySet {
                        meaning: SparseValidityMeaning::NullPositions,
                        positions: SparsePositionPlan::Arithmetic {
                            start: 1,
                            step: 3,
                            len: rows / 3,
                        },
                    },
                },
                SparseStructuralLayerPlan::List {
                    num_slots: rows * 2,
                    num_child_slots: rows,
                    non_empty_positions: non_empty.clone(),
                    counts: SparseCountPlan::constant(3, rows / 3),
                    validity: SparseValiditySet {
                        meaning: SparseValidityMeaning::ValidPositions,
                        positions: non_empty,
                    },
                },
                SparseStructuralLayerPlan::Validity {
                    num_slots: rows,
                    validity: SparseValiditySet {
                        meaning: SparseValidityMeaning::NullPositions,
                        positions: SparsePositionPlan::Arithmetic {
                            start: 1,
                            step: 3,
                            len: rows / 3,
                        },
                    },
                },
            ],
            num_visible_items: rows,
        };
        plan.validate(rows).unwrap();
        let positions = materialized_positions(&plan, rows).unwrap();
        assert_eq!(positions.len(), 200_000);
        assert!(positions.deep_size() < 1024);
        let projection = slice_sparse_plan(&plan, &[rows - 3..rows - 2], rows).unwrap();
        let selected = positions
            .select(&projection.leaf_ranges, rows, "last list")
            .unwrap();
        assert_eq!(selected.ordinal_ranges, [199_998..200_000]);
        assert_eq!(
            selected.positions.ranges().collect::<Vec<_>>(),
            [0..1, 2..3]
        );
    }

    #[test]
    fn arithmetic_nulls_intersect_ancestor_ranges() {
        let plan = SparseStructuralPlan {
            layers: vec![
                SparseStructuralLayerPlan::FixedSizeList {
                    num_slots: 6,
                    dimension: 2,
                    validity: SparseValiditySet {
                        meaning: SparseValidityMeaning::NullPositions,
                        positions: SparsePositionPlan::range(2, 1),
                    },
                },
                SparseStructuralLayerPlan::Validity {
                    num_slots: 12,
                    validity: SparseValiditySet {
                        meaning: SparseValidityMeaning::NullPositions,
                        positions: SparsePositionPlan::Arithmetic {
                            start: 1,
                            step: 3,
                            len: 4,
                        },
                    },
                },
            ],
            num_visible_items: 12,
        };
        let positions = materialized_positions(&plan, 6).unwrap();
        let expected = [0, 2, 3, 6, 8, 9, 11];
        assert_eq!(positions.ranges().flatten().collect::<Vec<_>>(), expected);
        assert_eq!(
            (0..12)
                .filter(|&i| positions.contains(i))
                .collect::<Vec<_>>(),
            expected
        );
        let selected = positions.select(&[1..7, 9..12], 12, "partial").unwrap();
        assert_eq!(selected.ordinal_ranges, [1..4, 5..7]);
        assert_eq!(
            selected.positions.ranges().flatten().collect::<Vec<_>>(),
            [1, 2, 5, 6, 8]
        );
    }

    #[rstest::rstest]
    #[case::leaf(1)]
    #[case::ancestor(3)]
    fn sparse_null_runs_preserve_ordinals(#[case] dimension: u64) {
        let rows = 10_000_000;
        let slots = rows * dimension;
        let hole = slots / 2;
        let positions =
            positions_with_null_groups(rows, dimension, SparsePositionPlan::range(rows / 2, 1));
        assert_eq!(positions.len(), slots - dimension);
        assert!(positions.deep_size() < 1024);
        let selected = positions
            .select(
                &[hole - 1..hole + dimension + 1, slots - 1..slots],
                slots,
                "test",
            )
            .unwrap();
        assert_eq!(
            selected.ordinal_ranges,
            [hole - 1..hole + 1, slots - dimension - 1..slots - dimension]
        );
        assert_eq!(
            selected.positions.ranges().collect::<Vec<_>>(),
            [0..1, dimension + 1..dimension + 3]
        );
    }

    fn null_decoder(rows: u64, data_type: DataType) -> PlanarSparseDecoder {
        PlanarSparseDecoder {
            has_no_values: false,
            structural_projection: None,
            ranges: VecDeque::from([0..rows]),
            range_offset: 0,
            rows,
            row_scale: 1,
            num_rows: rows,
            state: Arc::new(CachedPlanarSparse {
                plan: SparseStructuralPlan {
                    layers: vec![SparseStructuralLayerPlan::Validity {
                        num_slots: rows,
                        validity: SparseValiditySet {
                            meaning: SparseValidityMeaning::ValidPositions,
                            positions: SparsePositionPlan::empty(),
                        },
                    }],
                    num_visible_items: rows,
                },
                positions: LeafPositions::Set(SparsePositionPlan::empty()),
                values: None,
            }),
            decoders: VecDeque::new(),
            scalar: None,
            data_type,
            has_dictionary_values: false,
        }
    }

    #[rstest::rstest]
    #[case::utf8(DataType::Utf8, 4)]
    #[case::large_utf8(DataType::LargeUtf8, 8)]
    fn null_byte_planning_limits(#[case] data_type: DataType, #[case] width: u64) {
        let rows = u64::MAX / width - 1;
        let decoder = null_decoder(u64::MAX, data_type);
        assert_eq!(decoder.decoded_expanded_bytes(0).unwrap(), 0);
        assert_eq!(
            decoder.decoded_expanded_bytes(rows).unwrap(),
            (rows + 1) * width
        );
        for count in [rows + 1, u64::MAX] {
            assert!(matches!(
                decoder.decoded_expanded_bytes(count),
                Err(Error::NotSupported { .. })
            ));
        }
        assert_eq!(decoder.range_offset, 0);
        assert_eq!(decoder.ranges.front(), Some(&(0..u64::MAX)));
    }

    #[derive(Debug)]
    struct EstimatedChild(Option<u64>);

    impl StructuralPageDecoder for EstimatedChild {
        fn num_rows(&self) -> u64 {
            1
        }

        fn drain(&mut self, _num_rows: u64) -> Result<Box<dyn DecodePageTask>> {
            panic!("byte planning must not drain a child");
        }

        fn decoded_expanded_bytes(&self, num_rows: u64) -> Result<u64> {
            assert_eq!(num_rows, 1);
            self.0
                .ok_or_else(|| Error::not_supported("Unknown child byte count"))
        }

        fn dictionary_len(&self) -> Option<u64> {
            Some(4)
        }

        fn decoded_bytes(&self, num_rows: u64) -> Result<u64> {
            self.decoded_expanded_bytes(num_rows)
        }

        fn decoded_repeated_bytes(
            &self,
            num_rows: u64,
            bits_per_value: Option<u64>,
        ) -> Result<RepeatedSizeEstimate> {
            assert_eq!(bits_per_value, Some(0));
            Ok(RepeatedSizeEstimate {
                bytes: self.decoded_bytes(num_rows)?,
                // Sparse parent counts must not inherit whole-chunk counts.
                max_items: u64::MAX,
            })
        }
    }

    #[rstest::rstest]
    #[case::known(Some(32))]
    #[case::overflow(Some(u64::MAX))]
    #[case::unknown(None)]
    fn retained_dictionary_byte_planning_limits(#[case] bytes: Option<u64>) {
        let data_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int32));
        let mut decoder = null_decoder(1, data_type);
        decoder.has_dictionary_values = true;
        Arc::get_mut(&mut decoder.state).unwrap().positions =
            LeafPositions::Set(SparsePositionPlan::all(1));
        decoder
            .decoders
            .push_back((Box::new(EstimatedChild(bytes)), 1));
        assert_eq!(
            decoder.decoded_dictionary_bytes(0).unwrap(),
            DictionarySizeEstimate::default()
        );
        for _ in 0..2 {
            let result = decoder.decoded_dictionary_bytes(1);
            if bytes == Some(32) {
                let estimate = result.unwrap();
                assert!(estimate.bytes >= 32);
                assert_eq!(estimate.dictionary_items, 4);
            } else {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::NotSupported { .. }));
                assert!(error.to_string().contains(if bytes.is_some() {
                    "overflowed u64"
                } else {
                    "Unknown child byte count"
                }));
            }
        }
        let error = decoder.decoded_dictionary_bytes(2).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("exceeds scheduled rows"));
        assert_eq!(decoder.range_offset, 0);
        assert_eq!(decoder.ranges.front(), Some(&(0..1)));
        assert_eq!(decoder.decoders[0].1, 1);
        for children in [0, 2] {
            decoder.decoders = (0..children)
                .map(|_| {
                    (
                        Box::new(EstimatedChild(Some(32))) as Box<dyn StructuralPageDecoder>,
                        1,
                    )
                })
                .collect();
            let error = decoder.decoded_dictionary_bytes(1).unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }));
            assert!(
                error
                    .to_string()
                    .contains("one retained dictionary decoder")
            );
        }
    }

    #[rstest::rstest]
    #[case::null(DataType::Null)]
    #[case::view(DataType::Utf8View)]
    #[case::list(DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))))]
    #[case::fsl(DataType::FixedSizeList(
        Arc::new(ArrowField::new("item", DataType::Int32, true)),
        2
    ))]
    #[case::struct_type(DataType::Struct(vec![ArrowField::new("item", DataType::Int32, true)].into()))]
    #[case::dictionary(DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int32)))]
    fn retained_dictionary_unsupported_values(#[case] value_type: DataType) {
        let decoder = null_decoder(
            1,
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(value_type.clone())),
        );
        assert_eq!(
            decoder.decoded_dictionary_bytes(0).unwrap(),
            DictionarySizeEstimate::default()
        );
        let error = decoder.decoded_dictionary_bytes(1).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains(&format!("unavailable for {value_type} values"))
        );
        let error = decoder.decoded_repeated_dictionary_size(1).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains(&format!("unavailable for {value_type} values"))
        );
    }

    #[rstest::rstest]
    #[case::known(Some(12), Some(16), Some(28))]
    #[case::overflow(Some(u64::MAX), Some(1), None)]
    #[case::unknown(Some(12), None, None)]
    fn byte_planning_combines_children(
        #[case] first: Option<u64>,
        #[case] second: Option<u64>,
        #[case] expected: Option<u64>,
    ) {
        let mut decoder = null_decoder(2, DataType::Utf8);
        Arc::get_mut(&mut decoder.state).unwrap().positions =
            LeafPositions::Set(SparsePositionPlan::all(2));
        decoder.decoders = [first, second]
            .into_iter()
            .map(|bytes| {
                (
                    Box::new(EstimatedChild(bytes)) as Box<dyn StructuralPageDecoder>,
                    1,
                )
            })
            .collect();
        for _ in 0..2 {
            let result = decoder.decoded_expanded_bytes(2);
            if let Some(expected) = expected {
                assert_eq!(result.unwrap(), expected);
            } else {
                assert!(matches!(result, Err(Error::NotSupported { .. })));
            }
        }
        assert_eq!(decoder.range_offset, 0);
        assert_eq!(decoder.decoders.len(), 2);
        assert!(matches!(
            decoder.decoded_expanded_bytes(3),
            Err(Error::InvalidInput { .. })
        ));
        decoder.decoders.pop_back();
        assert!(matches!(
            decoder.decoded_expanded_bytes(2),
            Err(Error::InvalidInput { .. })
        ));
    }

    enum UnsupportedLayout {
        EmptyLayers,
        Projection,
        List,
        FixedSizeList,
        ScaledRows,
        Type,
        Scalar,
    }

    fn list_decoder(rows: u64, items_per_list: u64, data_type: DataType) -> PlanarSparseDecoder {
        let child_slots = rows.checked_mul(items_per_list).unwrap();
        let mut decoder = null_decoder(child_slots, data_type);
        decoder.ranges = VecDeque::from([0..rows]);
        decoder.rows = rows;
        decoder.num_rows = rows;
        Arc::get_mut(&mut decoder.state)
            .unwrap()
            .plan
            .layers
            .insert(
                0,
                SparseStructuralLayerPlan::List {
                    num_slots: rows,
                    num_child_slots: child_slots,
                    non_empty_positions: SparsePositionPlan::all(rows),
                    counts: SparseCountPlan::Constant {
                        value: items_per_list,
                        len: rows,
                    },
                    validity: SparseValiditySet {
                        meaning: SparseValidityMeaning::NullPositions,
                        positions: SparsePositionPlan::empty(),
                    },
                },
            );
        decoder
    }

    fn list_fsl_decoder(
        rows: u64,
        items_per_list: u64,
        dimension: u64,
        data_type: DataType,
    ) -> PlanarSparseDecoder {
        let mut decoder = list_decoder(rows, items_per_list, data_type);
        let fsl_slots = rows.checked_mul(items_per_list).unwrap();
        let leaf_slots = fsl_slots.checked_mul(dimension).unwrap();
        let state = Arc::get_mut(&mut decoder.state).unwrap();
        state.plan.layers.insert(
            1,
            SparseStructuralLayerPlan::FixedSizeList {
                num_slots: fsl_slots,
                dimension,
                validity: SparseValiditySet {
                    meaning: SparseValidityMeaning::NullPositions,
                    positions: SparsePositionPlan::empty(),
                },
            },
        );
        let SparseStructuralLayerPlan::Validity { num_slots, .. } =
            state.plan.layers.last_mut().unwrap()
        else {
            unreachable!()
        };
        *num_slots = leaf_slots;
        state.plan.num_visible_items = leaf_slots;
        decoder.row_scale = dimension;
        decoder.num_rows = rows.checked_mul(dimension).unwrap();
        decoder
    }

    #[rstest::rstest]
    fn repeated_structural_fsl_row_mapping(#[values(1, 3)] dimension: u64) {
        let mut decoder = list_fsl_decoder(4, 2, dimension, DataType::Int32);
        decoder.ranges = VecDeque::from([0..2, 3..4]);
        decoder.num_rows = 3 * dimension;
        for remaining in [3, 2, 1] {
            let ranges = decoder.ranges.clone();
            let offset = decoder.range_offset;
            for _ in 0..2 {
                let estimate = decoder
                    .decoded_repeated_bytes(remaining * dimension, Some(32))
                    .unwrap();
                assert_eq!(estimate.max_items, remaining * 2 * dimension);
                assert_eq!(estimate.bytes, remaining * 2 * dimension * 4 + 128);
            }
            assert_eq!(decoder.ranges, ranges);
            assert_eq!(decoder.range_offset, offset);
            drop(decoder.drain(dimension).unwrap());
        }
        assert_eq!(
            decoder.decoded_repeated_bytes(0, Some(32)).unwrap(),
            RepeatedSizeEstimate::default()
        );
        let error = decoder
            .decoded_repeated_bytes(dimension, Some(32))
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("exceeds scheduled rows"));
    }

    #[rstest::rstest]
    #[case::zero(0, 1)]
    #[case::unaligned(3, 1)]
    fn repeated_structural_fsl_invalid_scale(#[case] scale: u64, #[case] rows: u64) {
        let mut decoder = list_fsl_decoder(2, 2, 3, DataType::Int32);
        decoder.row_scale = scale;
        let error = decoder.decoded_repeated_bytes(rows, Some(32)).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("positive row scale dividing"));
        assert_eq!(decoder.range_offset, 0);
        assert_eq!(decoder.ranges.front(), Some(&(0..2)));
    }

    #[rstest::rstest]
    #[case::variable(DataType::Utf8, None, false)]
    #[case::physical_dictionary(DataType::Int32, Some(32), true)]
    fn repeated_structural_fsl_variable_and_dictionary_values(
        #[case] data_type: DataType,
        #[case] bits: Option<u64>,
        #[case] has_dictionary: bool,
        #[values(1, 3)] dimension: u64,
    ) {
        let mut decoder = list_fsl_decoder(1, 2, dimension, data_type);
        decoder.has_dictionary_values = has_dictionary;
        // Cardinality used for estimates must not introduce recovery row limits.
        assert_eq!(decoder.dictionary_len(), None);
        assert_eq!(
            decoder.decoded_repeated_bytes(0, bits).unwrap(),
            RepeatedSizeEstimate::default()
        );
        let estimate = decoder.decoded_repeated_bytes(dimension, bits).unwrap();
        assert_eq!(estimate.max_items, 2 * dimension);
        assert!(estimate.bytes >= 4 * (2 * dimension + u64::from(bits.is_none())));
        assert_eq!(
            decoder.decoded_repeated_bytes(dimension, bits).unwrap(),
            estimate
        );
        assert_eq!(decoder.range_offset, 0);
        assert_eq!(decoder.ranges.front(), Some(&(0..1)));
    }

    #[rstest::rstest]
    #[case::boolean_7(DataType::Boolean, 1, 7, Some(1))]
    #[case::boolean_8(DataType::Boolean, 1, 8, Some(1))]
    #[case::boolean_9(DataType::Boolean, 1, 9, Some(2))]
    #[case::null(DataType::Null, 0, 9, Some(0))]
    #[case::odd_width(DataType::FixedSizeBinary(3), 24, 9, Some(27))]
    #[case::wide_product(DataType::Int64, 64, u64::MAX / 8 - 128, Some((u64::MAX / 8 - 128) * 8))]
    #[case::value_overflow(DataType::Int64, 64, u64::MAX, None)]
    #[case::padding_overflow(DataType::Int64, 64, u64::MAX / 8, None)]
    #[case::fsl(
        DataType::FixedSizeList(Arc::new(ArrowField::new("item", DataType::Int16, true)), 3),
        0,
        9,
        Some(60)
    )]
    #[case::fsl_overflow(
        DataType::FixedSizeList(Arc::new(ArrowField::new("item", DataType::Int32, true)), 2),
        0,
        u64::MAX,
        None
    )]
    fn repeated_fixed_width_byte_planning_limits(
        #[case] data_type: DataType,
        #[case] bits: u64,
        #[case] items: u64,
        #[case] bytes: Option<u64>,
        #[values(false, true)] structural_fsl: bool,
    ) {
        let decoder = if structural_fsl {
            list_fsl_decoder(1, items, 1, data_type)
        } else {
            list_decoder(1, items, data_type)
        };
        assert_eq!(
            decoder.decoded_repeated_bytes(0, Some(bits)).unwrap(),
            RepeatedSizeEstimate::default()
        );
        for _ in 0..2 {
            let result = decoder.decoded_repeated_bytes(1, Some(bits));
            if let Some(bytes) = bytes {
                let estimate = result.unwrap();
                assert_eq!(estimate.max_items, items);
                assert_eq!(estimate.bytes, bytes + 128);
            } else {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::NotSupported { .. }));
                assert!(error.to_string().contains("overflowed u64"));
            }
        }
        let error = decoder.decoded_repeated_bytes(2, Some(bits)).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("exceeds scheduled rows"));
        assert_eq!(decoder.range_offset, 0);
        assert_eq!(decoder.ranges.front(), Some(&(0..1)));
    }

    #[rstest::rstest]
    #[case::variable_fsl(
        DataType::FixedSizeList(Arc::new(ArrowField::new("item", DataType::Utf8, true)), 2),
        0
    )]
    #[case::fsl_width(
        DataType::FixedSizeList(Arc::new(ArrowField::new("item", DataType::Int32, true)), 2),
        64
    )]
    #[case::dictionary(
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int32)),
        8
    )]
    #[case::string(DataType::Utf8, 32)]
    #[case::view(DataType::Utf8View, 128)]
    #[case::packed(DataType::Struct(vec![ArrowField::new("value", DataType::Int32, false)].into()), 32)]
    #[case::boolean_width(DataType::Boolean, 8)]
    #[case::null_width(DataType::Null, 8)]
    #[case::int_width(DataType::Int32, 16)]
    fn repeated_fixed_width_declines_unsupported_types(
        #[case] data_type: DataType,
        #[case] bits: u64,
        #[values(None, Some(1), Some(3))] dimension: Option<u64>,
    ) {
        let decoder = if let Some(dimension) = dimension {
            list_fsl_decoder(1, 1, dimension, data_type)
        } else {
            list_decoder(1, 1, data_type)
        };
        assert_eq!(
            decoder.decoded_repeated_bytes(0, Some(bits)).unwrap(),
            RepeatedSizeEstimate::default()
        );
        let error = decoder
            .decoded_repeated_bytes(dimension.unwrap_or(1), Some(bits))
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains("Repeated byte planning is unavailable")
        );
    }

    #[rstest::rstest]
    #[case::empty(UnsupportedLayout::EmptyLayers)]
    #[case::projection(UnsupportedLayout::Projection)]
    #[case::fsl_before_list(UnsupportedLayout::FixedSizeList)]
    fn repeated_fixed_width_layout_requirements(
        #[case] layout: UnsupportedLayout,
        #[values(false, true)] is_fsl: bool,
    ) {
        let data_type = if is_fsl {
            DataType::FixedSizeList(Arc::new(ArrowField::new("item", DataType::Int32, true)), 2)
        } else {
            DataType::Int32
        };
        let mut decoder = list_decoder(1, 1, data_type);
        match layout {
            UnsupportedLayout::EmptyLayers => Arc::get_mut(&mut decoder.state)
                .unwrap()
                .plan
                .layers
                .clear(),
            UnsupportedLayout::Projection => {
                decoder.structural_projection = Some(
                    crate::encodings::logical::primitive::structure::StructuralProjection {
                        mode: crate::decoder::ListReadMode::Length,
                        data_type: DataType::Int32,
                    },
                )
            }
            UnsupportedLayout::FixedSizeList => Arc::get_mut(&mut decoder.state)
                .unwrap()
                .plan
                .layers
                .insert(
                    0,
                    SparseStructuralLayerPlan::FixedSizeList {
                        num_slots: 1,
                        dimension: 1,
                        validity: SparseValiditySet {
                            meaning: SparseValidityMeaning::NullPositions,
                            positions: SparsePositionPlan::empty(),
                        },
                    },
                ),
            _ => unreachable!(),
        }
        let result = decoder.decoded_repeated_bytes(1, Some(if is_fsl { 0 } else { 32 }));
        if matches!(layout, UnsupportedLayout::FixedSizeList) {
            let estimate = result.unwrap();
            assert_eq!(estimate.max_items, 1);
            assert!(estimate.bytes >= 4);
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }));
            assert!(
                error
                    .to_string()
                    .contains("Repeated byte planning is unavailable")
            );
        }
    }

    #[test]
    fn repeated_fixed_width_declines_multiple_value_decoders() {
        let mut decoder = list_decoder(1, 2, DataType::Int32);
        decoder.decoders = (0..2)
            .map(|_| {
                (
                    Box::new(EstimatedChild(None)) as Box<dyn StructuralPageDecoder>,
                    1,
                )
            })
            .collect();
        let error = decoder.decoded_repeated_bytes(1, Some(32)).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains("Repeated byte planning is unavailable")
        );
    }

    #[rstest::rstest]
    #[case::known(Some(16), Some(165))]
    #[case::double_overflow(Some(u64::MAX / 2 + 1), None)]
    #[case::sum_overflow(Some(u64::MAX / 2), None)]
    #[case::unknown(None, None)]
    fn repeated_fsl_child_allocation_bounds(
        #[case] child_bytes: Option<u64>,
        #[case] expected: Option<u64>,
        #[values(false, true)] has_dictionary: bool,
    ) {
        let mut decoder = list_decoder(
            1,
            1,
            DataType::FixedSizeList(Arc::new(ArrowField::new("item", DataType::Int8, true)), 3),
        );
        decoder.has_dictionary_values = has_dictionary;
        assert_eq!(decoder.dictionary_len(), None);
        assert_eq!(
            decoder.decoded_repeated_bytes(0, Some(0)).unwrap(),
            RepeatedSizeEstimate::default()
        );
        Arc::get_mut(&mut decoder.state).unwrap().positions =
            LeafPositions::Set(SparsePositionPlan::all(1));
        decoder
            .decoders
            .push_back((Box::new(EstimatedChild(child_bytes)), 1));
        for _ in 0..2 {
            let result = decoder.decoded_repeated_bytes(1, Some(0));
            if let Some(expected) = expected {
                let estimate = result.unwrap();
                assert_eq!(estimate.bytes, expected);
                assert_eq!(estimate.max_items, 1);
            } else {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::NotSupported { .. }));
                assert!(
                    error.to_string().contains("overflowed u64")
                        || error.to_string().contains("Unknown child")
                );
            }
        }
        assert_eq!(decoder.range_offset, 0);
        assert_eq!(decoder.decoders.front().unwrap().1, 1);
        decoder.decoders.clear();
        let error = decoder.decoded_repeated_bytes(1, Some(0)).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("ended before the planned leaf values")
        );
    }

    #[rstest::rstest]
    #[case::known(Some(32))]
    #[case::overflow(Some(u64::MAX))]
    #[case::padding_overflow(Some(u64::MAX - 128))]
    #[case::unknown(None)]
    fn repeated_dictionary_byte_planning_limits(#[case] bytes: Option<u64>) {
        let data_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        let mut decoder = list_decoder(2, 1, data_type);
        decoder.has_dictionary_values = true;
        Arc::get_mut(&mut decoder.state).unwrap().positions =
            LeafPositions::Set(SparsePositionPlan::all(2));
        decoder
            .decoders
            .push_back((Box::new(EstimatedChild(bytes)), 1));
        assert_eq!(
            decoder.decoded_repeated_dictionary_size(0).unwrap(),
            RepeatedDictionarySizeEstimate::default()
        );
        for _ in 0..2 {
            let result = decoder.decoded_repeated_dictionary_size(1);
            if bytes == Some(32) {
                let estimate = result.unwrap();
                assert_eq!(estimate.dictionary_items, 4);
                assert_eq!(estimate.repeated.max_items, 1);
                assert!(estimate.repeated.bytes >= 32);
            } else {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::NotSupported { .. }));
                assert!(error.to_string().contains(if bytes.is_some() {
                    "overflowed u64"
                } else {
                    "Unknown child byte count"
                }));
            }
        }
        let error = decoder.decoded_repeated_dictionary_size(2).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("requested 2 keys for 2 parent rows but only 1 are scheduled")
        );
        let error = decoder.decoded_repeated_dictionary_size(3).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("exceeds scheduled rows"));
        assert_eq!(decoder.range_offset, 0);
        assert_eq!(decoder.ranges.front(), Some(&(0..2)));
        assert_eq!(decoder.decoders[0].1, 1);
        assert_eq!(decoder.dictionary_len(), None);
        for children in [0, 2] {
            decoder.decoders = (0..children)
                .map(|_| {
                    (
                        Box::new(EstimatedChild(Some(32))) as Box<dyn StructuralPageDecoder>,
                        1,
                    )
                })
                .collect();
            let error = decoder.decoded_repeated_dictionary_size(1).unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }));
            assert!(
                error
                    .to_string()
                    .contains("one retained dictionary decoder")
            );
        }
    }

    #[rstest::rstest]
    #[case::projection(UnsupportedLayout::Projection)]
    #[case::fixed_size_list(UnsupportedLayout::FixedSizeList)]
    #[case::scaled_rows(UnsupportedLayout::ScaledRows)]
    #[case::scalar(UnsupportedLayout::Scalar)]
    #[case::no_list(UnsupportedLayout::EmptyLayers)]
    fn repeated_dictionary_layout_requirements(#[case] layout: UnsupportedLayout) {
        let data_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        let mut decoder = list_decoder(2, 1, data_type);
        decoder.has_dictionary_values = true;
        Arc::get_mut(&mut decoder.state).unwrap().positions =
            LeafPositions::Set(SparsePositionPlan::all(2));
        decoder
            .decoders
            .push_back((Box::new(EstimatedChild(Some(32))), 2));
        match layout {
            UnsupportedLayout::Projection => {
                decoder.structural_projection = Some(
                    crate::encodings::logical::primitive::structure::StructuralProjection {
                        mode: crate::decoder::ListReadMode::Length,
                        data_type: DataType::Utf8,
                    },
                )
            }
            UnsupportedLayout::FixedSizeList => {
                Arc::get_mut(&mut decoder.state).unwrap().plan.layers[1] =
                    SparseStructuralLayerPlan::FixedSizeList {
                        num_slots: 2,
                        dimension: 1,
                        validity: SparseValiditySet {
                            meaning: SparseValidityMeaning::NullPositions,
                            positions: SparsePositionPlan::empty(),
                        },
                    }
            }
            UnsupportedLayout::ScaledRows => decoder.row_scale = 2,
            UnsupportedLayout::Scalar => {
                decoder.scalar = Some(Arc::new(StringArray::from(vec!["value"])))
            }
            UnsupportedLayout::EmptyLayers => {
                Arc::get_mut(&mut decoder.state)
                    .unwrap()
                    .plan
                    .layers
                    .remove(0);
            }
            _ => unreachable!(),
        };
        if matches!(
            layout,
            UnsupportedLayout::FixedSizeList | UnsupportedLayout::EmptyLayers
        ) {
            let estimate = decoder.decoded_repeated_dictionary_size(1).unwrap();
            assert_eq!(estimate.dictionary_items, 4);
            assert_eq!(estimate.repeated.max_items, 1);
            assert!(estimate.repeated.bytes >= 32);
            assert_eq!(
                decoder.decoded_dictionary_bytes(1).unwrap().bytes,
                estimate.repeated.bytes
            );
        } else {
            let error = decoder.decoded_repeated_dictionary_size(1).unwrap_err();
            if matches!(layout, UnsupportedLayout::ScaledRows) {
                assert!(matches!(error, Error::InvalidInput { .. }));
                assert!(error.to_string().contains("positive row scale dividing"));
            } else {
                assert!(matches!(error, Error::NotSupported { .. }));
                assert!(error.to_string().contains("unprojected dictionary values"));
            }
        }
        assert_eq!(decoder.range_offset, 0);
        assert_eq!(decoder.ranges.front(), Some(&(0..2)));
    }

    #[rstest::rstest]
    fn repeated_dictionary_requires_retained_values(#[values(0, 1)] items: u64) {
        let data_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        let decoder = list_decoder(1, items, data_type);
        let error = decoder.decoded_repeated_dictionary_size(1).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("without a retained dictionary"));
    }

    #[rstest::rstest]
    #[case::utf8(DataType::Utf8, 4)]
    #[case::large_utf8(DataType::LargeUtf8, 8)]
    fn repeated_null_byte_planning_limits(#[case] data_type: DataType, #[case] width: u64) {
        let items = (u64::MAX - 128) / width - 1;
        let decoder = list_decoder(1, items, data_type.clone());
        assert_eq!(
            decoder.decoded_repeated_bytes(0, None).unwrap(),
            RepeatedSizeEstimate::default()
        );
        assert_eq!(
            decoder.decoded_repeated_bytes(1, None).unwrap(),
            RepeatedSizeEstimate {
                bytes: (items + 1) * width + 128,
                max_items: items,
            }
        );
        for items in [u64::MAX / width - 1, u64::MAX] {
            let decoder = list_decoder(1, items, data_type.clone());
            let error = decoder.decoded_repeated_bytes(1, None).unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }));
            assert!(error.to_string().contains("overflowed u64"));
        }
    }

    #[rstest::rstest]
    #[case::known(Some(12), Some(16), Some(192))]
    #[case::overflow(Some(u64::MAX), Some(1), None)]
    #[case::padding_overflow(Some(u64::MAX - 64), Some(0), None)]
    #[case::unknown(Some(12), None, None)]
    fn repeated_byte_planning_combines_children(
        #[case] first: Option<u64>,
        #[case] second: Option<u64>,
        #[case] expected: Option<u64>,
    ) {
        let mut decoder = list_decoder(2, 2, DataType::Utf8);
        Arc::get_mut(&mut decoder.state).unwrap().positions = LeafPositions::Set(
            SparsePositionPlan::from_positions(vec![0, 2], 4, "test values").unwrap(),
        );
        decoder.decoders = [first, second]
            .into_iter()
            .map(|bytes| {
                (
                    Box::new(EstimatedChild(bytes)) as Box<dyn StructuralPageDecoder>,
                    1,
                )
            })
            .collect();
        for _ in 0..2 {
            let result = decoder.decoded_repeated_bytes(2, None);
            if let Some(bytes) = expected {
                assert_eq!(
                    result.unwrap(),
                    RepeatedSizeEstimate {
                        bytes,
                        max_items: 4
                    }
                );
            } else {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::NotSupported { .. }));
                assert!(
                    error.to_string().contains("overflowed u64")
                        || error.to_string().contains("Unknown child")
                );
            }
        }
        // A later unsupported child must not affect the selected prefix.
        if first == Some(12) {
            assert_eq!(decoder.decoded_repeated_bytes(1, None).unwrap().bytes, 156);
        }
        assert_eq!(decoder.range_offset, 0);
        assert_eq!(decoder.decoders.len(), 2);
        let error = decoder.decoded_repeated_bytes(3, None).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("exceeds scheduled rows"));
        decoder.decoders.clear();
        let error = decoder.decoded_repeated_bytes(1, None).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("ended before the planned leaf values")
        );
    }

    #[rstest::rstest]
    #[case::variable(None, false, 1, false, false, false)]
    #[case::dictionary(None, true, 1, false, false, false)]
    #[case::int32(Some(32), false, 1, false, false, false)]
    #[case::boolean(Some(1), false, 1, false, false, false)]
    #[case::fsl(Some(0), false, 1, false, false, false)]
    #[case::structural_fsl_int32(Some(32), false, 5, false, false, false)]
    #[case::structural_fsl_boolean(Some(1), false, 5, false, false, false)]
    #[case::expanded_fsl_dictionary(Some(0), false, 1, true, false, false)]
    #[case::packed_struct(Some(0), false, 1, false, true, false)]
    #[case::adaptive_packed_struct(Some(0), false, 1, false, true, true)]
    #[tokio::test]
    async fn repeated_byte_planning_preserves_io_and_cursors(
        #[case] bits_per_value: Option<u64>,
        #[case] retained: bool,
        #[case] dimension: u64,
        #[case] has_fsl_dictionary: bool,
        #[case] is_packed: bool,
        #[case] adaptive: bool,
    ) {
        let array: ArrayRef =
            Arc::new(StringArray::from_iter((0..1000).map(|i| {
                (i % 11 != 0).then(|| format!("{:03}{}", i % 100, "x".repeat(1024)))
            })));
        let array: ArrayRef = match bits_per_value {
            Some(0) if is_packed => {
                let child: ArrayRef = if adaptive {
                    Arc::new(FixedSizeListArray::new(
                        Arc::new(ArrowField::new("item", DataType::Int32, true)),
                        3,
                        Arc::new(Int32Array::from_iter(
                            (0..3000).map(|i| (i % 7 != 0).then_some(i)),
                        )),
                        None,
                    ))
                } else {
                    Arc::new(Int32Array::from_iter_values(0..1000))
                };
                Arc::new(arrow_array::StructArray::new(
                    vec![ArrowField::new("value", child.data_type().clone(), false)].into(),
                    vec![child],
                    Some(arrow_buffer::NullBuffer::from_iter(
                        (0..1000).map(|i| i % 11 != 0),
                    )),
                ))
            }
            Some(0) => Arc::new(FixedSizeListArray::new(
                Arc::new(ArrowField::new("item", DataType::Int32, true)),
                3,
                Arc::new(Int32Array::from_iter((0..3000).map(|i| {
                    (i % 7 != 0).then_some(if has_fsl_dictionary { i % 6 } else { i })
                }))),
                Some(arrow_buffer::NullBuffer::from_iter(
                    (0..1000).map(|i| i % 11 != 0),
                )),
            )),
            Some(32) => Arc::new(Int32Array::from_iter(
                (0..1000).map(|i| (i % 11 != 0).then_some(i)),
            )),
            Some(1) => Arc::new(BooleanArray::from_iter(
                (0..1000).map(|i| (i % 11 != 0).then_some(i % 3 == 0)),
            )),
            _ => array,
        };
        let array = if retained {
            arrow_cast::cast(
                &array,
                &DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            )
            .unwrap()
        } else {
            array
        };
        let data_type = array.data_type().clone();
        let mut plan = flat_plan(&array);
        let structural = if dimension == 1 {
            list_decoder(10, 100, data_type.clone())
        } else {
            list_fsl_decoder(10, 100 / dimension, dimension, data_type.clone())
        };
        let prefix = if dimension == 1 { 1 } else { 2 };
        plan.layers
            .splice(0..0, structural.state.plan.layers[..prefix].iter().cloned());
        let (page, field, recorder) = page(array, plan, 10 * dimension);
        let PageEncoding::Planar(layout) = &page.encoding else {
            panic!("expected Planar");
        };
        if is_packed {
            let compression = match layout.values.as_ref().unwrap().codec.as_ref().unwrap() {
                pb23::value_plane::Codec::Chunked(values) => {
                    assert!(values.dictionary.is_none());
                    values.compression.as_ref().unwrap()
                }
                pb23::value_plane::Codec::Zipped(values) => {
                    assert!(values.levels.is_none());
                    values.compression.as_ref().unwrap()
                }
                other => panic!("expected packed Chunked or Zipped values: {other:?}"),
            };
            assert!(matches!(
                (adaptive, &compression.compression),
                (
                    false,
                    Some(metadata::compressive_encoding::Compression::PackedStruct(_))
                ) | (
                    true,
                    Some(metadata::compressive_encoding::Compression::VariablePackedStruct(_))
                )
            ));
        } else {
            assert!(matches!(
                (
                    bits_per_value,
                    retained,
                    layout.values.as_ref().unwrap().codec.as_ref()
                ),
                (None, false, Some(pb23::value_plane::Codec::Indexed(_)))
                    | (None, true, Some(pb23::value_plane::Codec::Chunked(_)))
                    | (Some(_), false, Some(pb23::value_plane::Codec::Chunked(_)))
            ));
        }
        if bits_per_value == Some(0) && !is_packed {
            let Some(pb23::value_plane::Codec::Chunked(values)) =
                layout.values.as_ref().unwrap().codec.as_ref()
            else {
                panic!("expected chunked FSL values");
            };
            assert_eq!(values.dictionary.is_some(), has_fsl_dictionary);
        }
        let io: Arc<dyn EncodingsIo> = recorder.clone();
        let mut scheduler = scheduler(&page, &field).unwrap();
        initialize(&mut scheduler, &io).await.unwrap();
        let ranges = [dimension..4 * dimension, 7 * dimension..10 * dimension];
        let mut decoder = scheduler
            .schedule_ranges(&ranges, &io)
            .unwrap()
            .remove(0)
            .decoder_fut
            .await
            .unwrap();
        let mut ordinary = scheduler
            .schedule_ranges(&ranges, &io)
            .unwrap()
            .remove(0)
            .decoder_fut
            .await
            .unwrap();
        recorder.requests.lock().unwrap().clear();
        if dimension > 1 {
            let error = decoder
                .decoded_repeated_bytes(1, bits_per_value)
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("positive row scale dividing"));
            assert_eq!(
                decoder.decoded_repeated_bytes(0, bits_per_value).unwrap(),
                RepeatedSizeEstimate::default()
            );
        }
        for count in [1, 3, 2] {
            let rows = count * dimension;
            let estimate = if retained {
                assert_eq!(decoder.dictionary_len(), None);
                let estimate = decoder.decoded_repeated_dictionary_size(count).unwrap();
                assert_eq!(
                    decoder.decoded_repeated_dictionary_size(count).unwrap(),
                    estimate
                );
                assert_eq!(
                    decoder.decoded_repeated_dictionary_bytes(count).unwrap(),
                    estimate.repeated
                );
                estimate.repeated
            } else {
                let estimate = decoder
                    .decoded_repeated_bytes(rows, bits_per_value)
                    .unwrap();
                assert_eq!(
                    decoder
                        .decoded_repeated_bytes(rows, bits_per_value)
                        .unwrap(),
                    estimate
                );
                estimate
            };
            assert_eq!(estimate.max_items, count * 100);
            let actual = decoder
                .drain(rows)
                .unwrap()
                .decode()
                .unwrap()
                .data
                .into_arrow(data_type.clone(), true)
                .unwrap();
            let expected = ordinary
                .drain(rows)
                .unwrap()
                .decode()
                .unwrap()
                .data
                .into_arrow(data_type.clone(), true)
                .unwrap();
            assert_eq!(actual, expected);
            let materialized = if bits_per_value == Some(0) {
                // The field supplies this part of the Some(0) contract.
                fixed_width_decoded_bytes(&data_type, estimate.max_items, true)
                    .unwrap()
                    .unwrap()
            } else {
                0
            };
            assert!(estimate.bytes + materialized >= logical_buffer_bytes(&actual));
            assert!(recorder.requests.lock().unwrap().is_empty());
        }
        let error = if retained {
            decoder.decoded_repeated_dictionary_size(1).unwrap_err()
        } else {
            decoder
                .decoded_repeated_bytes(dimension, bits_per_value)
                .unwrap_err()
        };
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("exceeds scheduled rows"));
    }

    #[rstest::rstest]
    #[case::empty_layers(UnsupportedLayout::EmptyLayers)]
    #[case::projection(UnsupportedLayout::Projection)]
    #[case::list(UnsupportedLayout::List)]
    #[case::fixed_size_list(UnsupportedLayout::FixedSizeList)]
    #[case::scaled_rows(UnsupportedLayout::ScaledRows)]
    #[case::unsupported_type(UnsupportedLayout::Type)]
    #[case::scalar(UnsupportedLayout::Scalar)]
    fn byte_planning_layout_requirements(
        #[case] layout: UnsupportedLayout,
        #[values(false, true)] retained: bool,
    ) {
        let data_type = if retained {
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8))
        } else {
            DataType::Utf8
        };
        let mut decoder = null_decoder(2, data_type);
        if retained {
            decoder.has_dictionary_values = true;
            Arc::get_mut(&mut decoder.state).unwrap().positions =
                LeafPositions::Set(SparsePositionPlan::all(2));
            decoder
                .decoders
                .push_back((Box::new(EstimatedChild(Some(32))), 2));
        }
        let expected_message = if retained && matches!(&layout, UnsupportedLayout::Type) {
            "requires Arrow Dictionary output"
        } else if retained {
            "unprojected dictionary values"
        } else if matches!(&layout, UnsupportedLayout::Type) {
            "requires binary, string or packed Struct values"
        } else {
            "requires loaded structural layers and variable values"
        };
        let validity = SparseValiditySet {
            meaning: SparseValidityMeaning::NullPositions,
            positions: SparsePositionPlan::empty(),
        };
        match layout {
            UnsupportedLayout::EmptyLayers => {
                Arc::get_mut(&mut decoder.state)
                    .unwrap()
                    .plan
                    .layers
                    .clear();
            }
            UnsupportedLayout::Projection => {
                decoder.structural_projection = Some(
                    crate::encodings::logical::primitive::structure::StructuralProjection {
                        mode: crate::decoder::ListReadMode::Length,
                        data_type: DataType::Utf8,
                    },
                );
            }
            UnsupportedLayout::List => {
                Arc::get_mut(&mut decoder.state).unwrap().plan.layers[0] =
                    SparseStructuralLayerPlan::List {
                        num_slots: 2,
                        num_child_slots: 2,
                        non_empty_positions: SparsePositionPlan::all(2),
                        counts: SparseCountPlan::Constant { value: 1, len: 2 },
                        validity,
                    }
            }
            UnsupportedLayout::FixedSizeList => {
                Arc::get_mut(&mut decoder.state).unwrap().plan.layers[0] =
                    SparseStructuralLayerPlan::FixedSizeList {
                        num_slots: 2,
                        dimension: 1,
                        validity,
                    }
            }
            UnsupportedLayout::ScaledRows => decoder.row_scale = 2,
            UnsupportedLayout::Type => decoder.data_type = DataType::Int32,
            UnsupportedLayout::Scalar => {
                decoder.scalar = Some(Arc::new(StringArray::from(vec!["value"])))
            }
        }
        assert_eq!(decoder.decoded_expanded_bytes(0).unwrap(), 0);
        assert_eq!(
            decoder.decoded_dictionary_bytes(0).unwrap(),
            DictionarySizeEstimate::default()
        );
        let result = if retained {
            decoder
                .decoded_dictionary_bytes(1)
                .map(|estimate| estimate.bytes)
        } else {
            decoder.decoded_expanded_bytes(1)
        };
        if matches!(
            layout,
            UnsupportedLayout::List | UnsupportedLayout::FixedSizeList
        ) {
            let bytes = result.unwrap();
            assert!(bytes >= if retained { 32 } else { 8 });
            let repeated = if retained {
                decoder.decoded_repeated_dictionary_bytes(1).unwrap()
            } else {
                decoder.decoded_repeated_bytes(1, None).unwrap()
            };
            assert!(repeated.bytes >= bytes);
            assert_eq!(repeated.max_items, 1);
        } else {
            let error = result.unwrap_err();
            if matches!(layout, UnsupportedLayout::ScaledRows) {
                assert!(matches!(error, Error::InvalidInput { .. }));
                assert!(error.to_string().contains("positive row scale dividing"));
            } else {
                assert!(matches!(error, Error::NotSupported { .. }));
                assert!(error.to_string().contains(expected_message), "{error}");
            }
        }
        // The variable-value API must still reject fixed-width and retained types.
        if matches!(layout, UnsupportedLayout::Type)
            || retained
                && matches!(
                    layout,
                    UnsupportedLayout::List | UnsupportedLayout::FixedSizeList
                )
        {
            let error = decoder.decoded_repeated_bytes(1, None).unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }));
            assert!(
                error
                    .to_string()
                    .contains("requires binary, string or packed Struct values")
            );
        }
        assert_eq!(decoder.range_offset, 0);
        assert_eq!(decoder.ranges.front(), Some(&(0..2)));
    }

    #[tokio::test]
    async fn corrupt_chunk_metadata_is_rejected_during_initialization() {
        let array: ArrayRef = Arc::new(Int32Array::from_iter_values(0..64));
        let (page, field, mut recorder) = page(array.clone(), flat_plan(&array), 64);
        let mut data = recorder.data.to_vec();
        data[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        Arc::get_mut(&mut recorder).unwrap().data = Bytes::from(data);
        let io: Arc<dyn EncodingsIo> = recorder;
        let mut s = scheduler(&page, &field).unwrap();
        let error = initialize(&mut s, &io).await.err().unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("byte sum"));
    }

    #[rstest::rstest]
    #[case::binary_32bit(false)]
    #[case::large_binary_64bit(true)]
    #[tokio::test]
    async fn variable_decode_into_bridges_sparse_zipped_null_and_indexed_pages(
        #[case] large: bool,
    ) {
        let to_array = |items: Vec<Option<Vec<u8>>>| -> ArrayRef {
            if large {
                Arc::new(arrow_array::LargeBinaryArray::from_opt_vec(
                    items
                        .iter()
                        .map(|v| v.as_deref())
                        .collect::<Vec<Option<&[u8]>>>(),
                ))
            } else {
                Arc::new(arrow_array::BinaryArray::from_opt_vec(
                    items
                        .iter()
                        .map(|v| v.as_deref())
                        .collect::<Vec<Option<&[u8]>>>(),
                ))
            }
        };

        // Page 1: Sparse/Zipped (distinct >1 KiB payloads + an empty payload + nulls).
        let p1_items: Vec<Option<Vec<u8>>> = (0..12)
            .map(|i| match i % 4 {
                0 => Some(vec![b'a' + i as u8; 2048]),
                1 if i == 1 => Some(Vec::new()),
                1 => Some(vec![b'k' + i as u8; 2048]),
                _ => None,
            })
            .collect();
        // Page 2: All-null sparse page (Codec::None).
        let p2_items: Vec<Option<Vec<u8>>> = vec![None; 6];
        // Page 3: Sparse/Indexed (~100 KiB dictionary of repeated >1 KiB payloads).
        let p3_items: Vec<Option<Vec<u8>>> = (0..512)
            .map(|i| {
                (i % 7 != 0).then(|| format!("{:03}{}", i % 100, "x".repeat(1024)).into_bytes())
            })
            .collect();

        let expected_pages = [to_array(p1_items), to_array(p2_items), to_array(p3_items)];
        let mut page_tasks = Vec::new();
        for (idx, expected) in expected_pages.iter().enumerate() {
            let len = expected.len() as u64;
            let (p_info, field, recorder) = page(expected.clone(), flat_plan(expected), len);
            let PageEncoding::Planar(layout) = &p_info.encoding else {
                unreachable!()
            };
            match (idx, layout.values.as_ref().unwrap().codec.as_ref().unwrap()) {
                (0, pb23::value_plane::Codec::Zipped(_))
                | (1, pb23::value_plane::Codec::None(_))
                | (2, pb23::value_plane::Codec::Indexed(_)) => {}
                (idx, other) => panic!("unexpected codec on page {idx}: {other:?}"),
            }
            let io: Arc<dyn EncodingsIo> = recorder;
            let mut s = scheduler(&p_info, &field).unwrap();
            initialize(&mut s, &io).await.unwrap();

            // Verify single-page decode (`restore_variable_width_slots`) matches.
            let single = read(&s, &io, 0..len).await.unwrap();
            let mut single_repdef =
                crate::repdef::CompositeRepDefUnraveler::new(vec![single.repdef]);
            let validity = single_repdef.unravel_validity(len as usize).unwrap();
            let single_arr = make_array(
                single
                    .data
                    .into_arrow(expected.data_type().clone(), true)
                    .unwrap()
                    .into_builder()
                    .nulls(validity)
                    .build()
                    .unwrap(),
            );
            assert_eq!(&single_arr, expected);

            // Schedule again for multi-page `decode_variable_into` bridging.
            let mut scheduled = s.schedule_ranges(&[0..len], &io).unwrap();
            let mut dec = scheduled.remove(0).decoder_fut.await.unwrap();
            let bound = dec.decoded_expanded_bytes(len).unwrap();
            assert_eq!(dec.decoded_expanded_bytes(len).unwrap(), bound);
            let payload_bytes = expected
                .to_data()
                .buffers()
                .iter()
                .map(|buffer| buffer.len() as u64)
                .sum::<u64>();
            assert!(
                bound >= payload_bytes,
                "page {idx}: {bound} < {payload_bytes}"
            );
            if idx == 1 {
                assert_eq!(bound, (len + 1) * if large { 8 } else { 4 });
            }
            let task = dec.drain(len).unwrap();
            assert!(task.variable_decode_plan().is_some());
            page_tasks.push(task);
        }

        let total_rows: u64 = page_tasks
            .iter()
            .map(|t| t.variable_decode_plan().unwrap().num_values)
            .sum();
        let total_bytes: u64 = page_tasks
            .iter()
            .map(|t| t.variable_decode_plan().unwrap().decompressed_bytes)
            .sum();
        let mut out_data = Vec::with_capacity(total_bytes as usize);
        let mut out_offsets = if large {
            VariableWidthOffsets::U64(vec![0])
        } else {
            VariableWidthOffsets::U32(vec![0])
        };
        let mut unravelers = Vec::new();
        for task in page_tasks {
            unravelers.push(
                task.decode_variable_into(&mut out_data, &mut out_offsets)
                    .unwrap(),
            );
        }
        assert_eq!(out_data.len() as u64, total_bytes);
        let offsets_buf = match out_offsets {
            VariableWidthOffsets::U32(v) => {
                assert_eq!(v.len() as u64, total_rows + 1);
                LanceBuffer::reinterpret_vec(v)
            }
            VariableWidthOffsets::U64(v) => {
                assert_eq!(v.len() as u64, total_rows + 1);
                LanceBuffer::reinterpret_vec(v)
            }
        };
        let bridged_block = DataBlock::VariableWidth(VariableWidthBlock {
            data: LanceBuffer::from(out_data),
            offsets: offsets_buf,
            bits_per_offset: if large { 64 } else { 32 },
            num_values: total_rows,
            block_info: BlockInfo::new(),
        });
        let mut repdef = crate::repdef::CompositeRepDefUnraveler::new(unravelers);
        let validity = repdef.unravel_validity(total_rows as usize).unwrap();
        let actual = make_array(
            bridged_block
                .into_arrow(expected_pages[0].data_type().clone(), true)
                .unwrap()
                .into_builder()
                .nulls(validity)
                .build()
                .unwrap(),
        );
        let refs: Vec<&dyn Array> = expected_pages.iter().map(|a| a.as_ref()).collect();
        let expected_concat = arrow_select::concat::concat(&refs).unwrap();
        assert_eq!(&actual, &expected_concat);
    }

    #[test]
    fn test_leaf_positions_rank_matches_select() {
        let slots = 64u64;
        let cases = [
            // Set (all / arithmetic / explicit)
            LeafPositions::Set(SparsePositionPlan::all(slots)),
            LeafPositions::Set(
                position_segments_to_set(vec![2..6, 10..20, 40..55], slots, "test").unwrap(),
            ),
            // Runs
            LeafPositions::from_ranges(vec![0..10, 12..25, 28..40, 45..52, 55..63], slots).unwrap(),
            // Masked
            LeafPositions::Masked(vec![MaskedRun {
                output: 0..32,
                source: 0,
                ordinal: 0,
                nulls: SparsePositionPlan::Explicit(vec![1, 4, 7]),
                width: 4,
            }]),
            // Bitmap
            {
                let mut bits = arrow_buffer::BooleanBufferBuilder::new(slots as usize);
                for i in 0..slots {
                    bits.append(i % 3 != 0 && i % 7 != 1);
                }
                LeafPositions::Bitmap(Arc::new(RankedBitmap::new(bits.finish())))
            },
        ];
        for positions in &cases {
            for end in 0..=slots {
                let expected = if end == 0 {
                    0
                } else {
                    positions
                        .select(&[0..end], slots, "rank check")
                        .unwrap()
                        .positions
                        .len()
                };
                assert_eq!(
                    positions.rank(end),
                    expected,
                    "mismatch at end={end} for {positions:?}"
                );
            }
        }
    }

    type BypassCalls = Arc<Mutex<Vec<(Vec<Range<u64>>, bool)>>>;
    #[derive(Debug)]
    struct BypassIo(Bytes, BypassCalls, bool);
    impl BypassIo {
        fn pair(data: Bytes) -> (Arc<dyn EncodingsIo>, BypassCalls) {
            let calls = Arc::new(Mutex::new(Vec::new()));
            (Arc::new(Self(data, calls.clone(), false)), calls)
        }
    }
    impl EncodingsIo for BypassIo {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            _priority: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            self.1.lock().unwrap().push((ranges.clone(), self.2));
            let result = ranges
                .into_iter()
                .map(|r| self.0.slice(r.start as usize..r.end as usize))
                .collect();
            std::future::ready(Ok(result)).boxed()
        }
        fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
            Some(Arc::new(Self(self.0.clone(), self.1.clone(), true)))
        }
    }

    fn build_chunked_sparse_page(
        values: Vec<i64>,
        plan: SparseStructuralPlan,
        num_rows: u64,
    ) -> (PageInfo, Bytes) {
        use arrow_array::Int64Array;
        let non_null_field =
            Arc::new(Field::try_from(&ArrowField::new("v", DataType::Int64, false)).unwrap());
        let strategy =
            test_compression_strategy(TestEncoding::StructuralSparse, Default::default());
        let count = values.len() as u64;
        let mut block = DataBlock::from_array(Int64Array::from(values));
        block.compute_stat();
        let super::super::structural_encoder::DensePageEncoding::Encoded(encoded) =
            PrimitiveStructuralEncoder::prepare_or_encode_miniblock(
                0,
                non_null_field,
                strategy,
                block,
                crate::repdef::SerializedRepDefs::empty(vec![
                    crate::repdef::DefinitionInterpretation::AllValidItem,
                ]),
                0,
                None,
                count,
                super::super::structural_encoder::MiniblockChunkSize::U32,
                None,
            )
            .unwrap()
        else {
            panic!("expected synchronous miniblock page");
        };
        let page = finalize_sparse_page(encoded, &plan, num_rows).unwrap();
        let mut blob = Vec::new();
        let buf_meta: Vec<(u64, u64)> = page
            .data
            .iter()
            .map(|b| {
                let start = blob.len() as u64;
                blob.extend_from_slice(b);
                (start, b.len() as u64)
            })
            .collect();
        (
            PageInfo {
                num_rows,
                priority: 0,
                encoding: page.description,
                buffer_offsets_and_sizes: buf_meta.into(),
            },
            Bytes::from(blob),
        )
    }

    fn assert_disjoint_fetches(calls: &[(Vec<Range<u64>>, bool)]) {
        let mut seen: Vec<Range<u64>> = calls.iter().flat_map(|(r, _)| r.iter().cloned()).collect();
        seen.sort_by_key(|r| (r.start, r.end));
        for pair in seen.windows(2) {
            assert!(pair[0].end <= pair[1].start, "overlap: {pair:?}");
        }
    }

    #[tokio::test]
    async fn test_chunked_sparse_planar_streaming_shards() {
        use arrow_array::Int64Array;
        let n = 4096usize;
        let vals: Vec<i64> = (0..n)
            .filter(|i| i % 7 != 0)
            .map(|i| i as i64 * 13 - 5)
            .collect();
        let plan = SparseStructuralPlan {
            layers: vec![SparseStructuralLayerPlan::Validity {
                num_slots: n as u64,
                validity: SparseValiditySet {
                    meaning: SparseValidityMeaning::NullPositions,
                    positions: SparsePositionPlan::Explicit(
                        (0..n as u64).filter(|i| i % 7 == 0).collect(),
                    ),
                },
            }],
            num_visible_items: n as u64,
        };
        let (page_info, raw_bytes) = build_chunked_sparse_page(vals, plan, n as u64);
        let arrow_field = Arc::new(ArrowField::new("v", DataType::Int64, true));
        let (init_io, _) = BypassIo::pair(raw_bytes.clone());
        let mut sched =
            scheduler(&page_info, &Field::try_from(arrow_field.as_ref()).unwrap()).unwrap();
        let _cached = initialize(&mut sched, &init_io).await.unwrap();
        let ValueStorage::Chunked(chunked) = &sched.values else {
            panic!("expected ValueStorage::Chunked");
        };
        let num_chunks = chunked.num_chunks_for_test();
        assert!(sched.allow_chunked_sharding && num_chunks >= 2);
        // Inner MiniBlock sharding must remain disabled so fallback paths
        // never emit hidden bypass reads inside a single outer PageLoadTask.
        assert!(!chunked.allow_sharding);

        let chunk_bytes = chunked.buffers.chunk_data.1;
        let target = (chunk_bytes / num_chunks as u64).max(1);
        let full = vec![0..n as u64];
        let ords = full_ranges(sched.state.as_ref().unwrap().positions.len());

        // Exercise the production `schedule_ranges_with_policy` threshold with
        // `fsl_depth > 0` (eligible to split!) and verify 1 task, 0 bypass reads.
        let (io_fsl, fsl_calls) = BypassIo::pair(raw_bytes.clone());
        let fsl_ctx = super::super::PageSchedulingContext {
            fsl_depth: 1,
            ..Default::default()
        };
        let fsl_tasks = sched
            .schedule_ranges_with_policy(&full, &io_fsl, fsl_ctx, target, 1, Some(target))
            .unwrap();
        assert_eq!(fsl_tasks.len(), 1);
        let _ = fsl_tasks
            .into_iter()
            .next()
            .unwrap()
            .decoder_fut
            .await
            .unwrap();
        assert!(
            fsl_calls.lock().unwrap().iter().all(|(_, bypass)| !*bypass),
            "fsl_depth fallback must not emit bypass reads"
        );
        let (io_inner, inner_calls) = BypassIo::pair(raw_bytes.clone());
        let inner_tasks = chunked
            .schedule_ranges_with_policy(&ords, &io_inner, 0, target, target)
            .unwrap();
        assert_eq!(inner_tasks.len(), 1);
        let _ = inner_tasks
            .into_iter()
            .next()
            .unwrap()
            .decoder_fut
            .await
            .unwrap();
        assert!(
            inner_calls
                .lock()
                .unwrap()
                .iter()
                .all(|(_, bypass)| !*bypass),
            "inner Chunked MiniBlock must stay unsharded with zero bypass reads"
        );

        let (io, calls) = BypassIo::pair(raw_bytes.clone());
        let tasks = sched
            .schedule_ranges_with_policy(&full, &io, Default::default(), target, 1, Some(target))
            .unwrap();
        assert!(tasks.len() >= 2);
        let mut parts = Vec::new();
        for task in tasks {
            let dec = task.decoder_fut.await.unwrap();
            let rows = dec.num_rows();
            let mut field_dec =
                super::super::field::StructuralPrimitiveFieldDecoder::new(&arrow_field, true);
            field_dec
                .accept_page(crate::decoder::LoadedPageShard {
                    decoder: dec,
                    path: std::collections::VecDeque::new(),
                })
                .unwrap();
            parts.push(field_dec.drain(rows).unwrap().decode().unwrap().array);
        }
        let recorded = calls.lock().unwrap().clone();
        assert!(!recorded[0].1 && recorded.iter().skip(1).all(|(_, b)| *b));
        assert_disjoint_fetches(&recorded);
        let expected =
            Int64Array::from_iter((0..n).map(|i| (i % 7 != 0).then_some(i as i64 * 13 - 5)));
        let actual =
            arrow_select::concat::concat(&parts.iter().map(|a| a.as_ref()).collect::<Vec<_>>())
                .unwrap();
        assert_eq!(actual.to_data(), expected.to_data());

        let (early_io, early_calls) = BypassIo::pair(raw_bytes);
        let mut early = sched
            .schedule_ranges_with_policy(
                &full,
                &early_io,
                Default::default(),
                target,
                1,
                Some(target),
            )
            .unwrap()
            .into_iter();
        let _ = early.next().unwrap().decoder_fut.await.unwrap();
        drop(early);
        let early_bytes: u64 = early_calls
            .lock()
            .unwrap()
            .iter()
            .flat_map(|(r, _)| r.iter())
            .map(|r| r.end - r.start)
            .sum();
        assert!(early_bytes < chunk_bytes);
    }

    #[tokio::test]
    async fn test_chunked_sparse_planar_list_boundary_sharing() {
        use arrow_array::{Int64Array, ListArray};
        use arrow_buffer::{NullBuffer, OffsetBuffer};
        let lengths = [
            0usize, 0, 150, 300, 1900, 0, 275, 425, 0, 1200, 200, 350, 0, 0,
        ];
        let valid = [
            false, true, true, true, true, false, true, true, true, true, true, true, true, false,
        ];
        let total_items: usize = lengths.iter().sum();
        let vals: Vec<i64> = (0..total_items as i64).map(|i| i * 31 - 17).collect();
        let item_field = Arc::new(ArrowField::new("item", DataType::Int64, false));
        let list_arr = ListArray::new(
            item_field.clone(),
            OffsetBuffer::from_lengths(lengths),
            Arc::new(Int64Array::from(vals.clone())),
            Some(NullBuffer::from_iter(valid)),
        );
        let counts: Vec<u64> = lengths
            .iter()
            .copied()
            .filter(|&l| l > 0)
            .map(|l| l as u64)
            .collect();
        let mut offsets = vec![0u64];
        for &c in &counts {
            offsets.push(offsets.last().unwrap() + c);
        }
        let n_rows = lengths.len() as u64;
        let plan = SparseStructuralPlan {
            layers: vec![
                SparseStructuralLayerPlan::List {
                    num_slots: n_rows,
                    num_child_slots: total_items as u64,
                    non_empty_positions: SparsePositionPlan::Explicit(
                        lengths
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &l)| (l > 0).then_some(i as u64))
                            .collect(),
                    ),
                    counts: SparseCountPlan::Explicit {
                        counts: counts.into(),
                        offsets: offsets.into(),
                    },
                    validity: SparseValiditySet {
                        meaning: SparseValidityMeaning::NullPositions,
                        positions: SparsePositionPlan::Explicit(
                            valid
                                .iter()
                                .enumerate()
                                .filter_map(|(i, &ok)| (!ok).then_some(i as u64))
                                .collect(),
                        ),
                    },
                },
                SparseStructuralLayerPlan::Validity {
                    num_slots: total_items as u64,
                    validity: SparseValiditySet {
                        meaning: SparseValidityMeaning::NullPositions,
                        positions: SparsePositionPlan::Empty,
                    },
                },
            ],
            num_visible_items: total_items as u64,
        };
        let (page_info, raw_bytes) = build_chunked_sparse_page(vals, plan, n_rows);
        let (init_io, _) = BypassIo::pair(raw_bytes.clone());
        let mut sched =
            scheduler(&page_info, &Field::try_from(item_field.as_ref()).unwrap()).unwrap();
        let _cached = initialize(&mut sched, &init_io).await.unwrap();
        let ValueStorage::Chunked(chunked) = &sched.values else {
            panic!("expected ValueStorage::Chunked");
        };
        let num_chunks = chunked.num_chunks_for_test();
        assert!(num_chunks >= 2);
        let target = (chunked.buffers.chunk_data.1 / num_chunks as u64).max(1);
        for (ranges, req_target, req_follow) in [
            (vec![0..n_rows], target, target),
            (vec![0..4, 6..11, 12..14], target, target),
            (vec![0..n_rows], 1, 1),
        ] {
            let (io, calls) = BypassIo::pair(raw_bytes.clone());
            let tasks = sched
                .schedule_ranges_with_policy(
                    &ranges,
                    &io,
                    Default::default(),
                    req_target,
                    1,
                    Some(req_follow),
                )
                .unwrap();
            assert!(tasks.len() >= 2);
            let mut parts = Vec::new();
            for task in tasks {
                let dec = task.decoder_fut.await.unwrap();
                let rows = dec.num_rows();
                let mut list_dec = crate::encodings::logical::list::StructuralListDecoder::new(
                    Box::new(super::super::field::StructuralPrimitiveFieldDecoder::new(
                        &item_field,
                        true,
                    )),
                    list_arr.data_type().clone(),
                );
                list_dec
                    .accept_page(crate::decoder::LoadedPageShard {
                        decoder: dec,
                        path: std::collections::VecDeque::new(),
                    })
                    .unwrap();
                parts.push(list_dec.drain(rows).unwrap().decode().unwrap().array);
            }
            assert_disjoint_fetches(&calls.lock().unwrap());
            let exp_parts: Vec<ArrayRef> = ranges
                .iter()
                .map(|r| {
                    Arc::new(list_arr.slice(r.start as usize, (r.end - r.start) as usize))
                        as ArrayRef
                })
                .collect();
            let expected = arrow_select::concat::concat(
                &exp_parts.iter().map(|a| a.as_ref()).collect::<Vec<_>>(),
            )
            .unwrap();
            let actual =
                arrow_select::concat::concat(&parts.iter().map(|a| a.as_ref()).collect::<Vec<_>>())
                    .unwrap();
            assert_eq!(actual.to_data(), expected.to_data());
        }

        // Regression: leading empty list + first value-bearing row exceeding
        // `load_bytes` must cut immediately after that row using `load_bytes`,
        // not widen shard 0 to `follow_bytes`.
        let (lead_io, lead_calls) = BypassIo::pair(raw_bytes);
        let wide_follow = chunked.buffers.chunk_data.1;
        let lead_tasks = sched
            .schedule_ranges_with_policy(
                &[0..n_rows],
                &lead_io,
                Default::default(),
                target,
                1,
                Some(wide_follow),
            )
            .unwrap();
        assert!(
            lead_tasks.len() >= 2,
            "expected leading empty + oversized row to cut before follow_bytes"
        );
        let first_rows = lead_tasks[0].num_rows;
        assert!(
            first_rows < n_rows,
            "first shard must stop before trailing rows"
        );
        let _ = lead_tasks
            .into_iter()
            .next()
            .unwrap()
            .decoder_fut
            .await
            .unwrap();
        let lead_bytes: u64 = lead_calls
            .lock()
            .unwrap()
            .iter()
            .flat_map(|(r, _)| r.iter())
            .map(|r| r.end - r.start)
            .sum();
        assert!(
            lead_bytes < wide_follow,
            "first value-bearing shard read {lead_bytes} bytes, expected < {wide_follow}"
        );
    }

    #[tokio::test]
    async fn test_chunked_sparse_planar_oversized_chunks_singletons() {
        use arrow_array::Int64Array;
        // Construct a multi-chunk page where every chunk is oversized relative
        // to both `load_bytes` and `follow_bytes`, then select every other item
        // as individual singleton outer ranges (R3 P1 adversarial pattern).
        let n = 16_384usize;
        let vals: Vec<i64> = (0..n as i64).map(|i| i * 17 + 3).collect();
        let plan = SparseStructuralPlan {
            layers: vec![SparseStructuralLayerPlan::Validity {
                num_slots: n as u64,
                validity: SparseValiditySet {
                    meaning: SparseValidityMeaning::NullPositions,
                    positions: SparsePositionPlan::Empty,
                },
            }],
            num_visible_items: n as u64,
        };
        let (page_info, raw_bytes) = build_chunked_sparse_page(vals.clone(), plan, n as u64);
        let arrow_field = Arc::new(ArrowField::new("v", DataType::Int64, true));
        let (init_io, _) = BypassIo::pair(raw_bytes.clone());
        let mut sched =
            scheduler(&page_info, &Field::try_from(arrow_field.as_ref()).unwrap()).unwrap();
        let _cached = initialize(&mut sched, &init_io).await.unwrap();
        let ValueStorage::Chunked(chunked) = &sched.values else {
            panic!("expected ValueStorage::Chunked");
        };
        let num_chunks = chunked.num_chunks_for_test();
        assert!(num_chunks >= 4, "expected >= 4 chunks, got {num_chunks}");

        // Every-other-item singleton ranges (8,192 ranges across >= 4 chunks).
        let ranges: Vec<Range<u64>> = (0..n as u64).step_by(2).map(|i| i..i + 1).collect();
        // Set both first and follow-up byte targets strictly below every chunk.
        let (io, calls) = BypassIo::pair(raw_bytes);
        let tasks = sched
            .schedule_ranges_with_policy(&ranges, &io, Default::default(), 1, 1, Some(1))
            .unwrap();
        assert_eq!(
            tasks.len(),
            num_chunks,
            "oversized chunks must emit at most one shard per chunk, got {} for {num_chunks} chunks",
            tasks.len()
        );

        let mut parts = Vec::with_capacity(tasks.len());
        for task in tasks {
            let dec = task.decoder_fut.await.unwrap();
            let rows = dec.num_rows();
            let mut field_dec =
                super::super::field::StructuralPrimitiveFieldDecoder::new(&arrow_field, true);
            field_dec
                .accept_page(crate::decoder::LoadedPageShard {
                    decoder: dec,
                    path: std::collections::VecDeque::new(),
                })
                .unwrap();
            parts.push(field_dec.drain(rows).unwrap().decode().unwrap().array);
        }
        let recorded = calls.lock().unwrap().clone();
        assert!(!recorded[0].1 && recorded.iter().skip(1).all(|(_, b)| *b));
        assert_disjoint_fetches(&recorded);

        let expected = Int64Array::from_iter((0..n).step_by(2).map(|i| vals[i]));
        let actual =
            arrow_select::concat::concat(&parts.iter().map(|a| a.as_ref()).collect::<Vec<_>>())
                .unwrap();
        assert_eq!(actual.to_data(), expected.to_data());
    }
}
