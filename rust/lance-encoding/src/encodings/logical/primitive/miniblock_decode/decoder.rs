// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use arrow_buffer::ScalarBuffer;
use lance_core::Result;
use lance_core::error::Error;

use super::super::LoadedChunk;
use super::super::structure::StructuralProjection;
use super::repdef_cursor::ChunkRepDefCursor;
use super::{ChunkDrainInstructions, ChunkInstructions, DecodeMiniBlockTask};
use crate::buffer::LanceBuffer;
use crate::compression::{BlockDecompressor, MiniBlockDecompressor};
use crate::data::DataBlock;
use crate::decoder::{DecodePageTask, StructuralPageDecoder};
use crate::repdef::{DefinitionInterpretation, max_visible_level};

/// Decodes mini-block formatted data.  See [`PrimitiveStructuralEncoder`] for more
/// details on the different layouts.
///
/// [`PrimitiveStructuralEncoder`]: crate::encodings::logical::primitive::PrimitiveStructuralEncoder
#[derive(Debug)]
pub(super) struct MiniBlockDecoder {
    pub(super) structural_projection: Option<StructuralProjection>,
    pub(super) rep_decompressor: Option<Arc<dyn BlockDecompressor>>,
    pub(super) def_decompressor: Option<Arc<dyn BlockDecompressor>>,
    pub(super) value_decompressor: Arc<dyn MiniBlockDecompressor>,
    pub(super) def_meaning: Arc<[DefinitionInterpretation]>,
    pub(super) loaded_chunks: VecDeque<LoadedChunk>,
    pub(super) instructions: VecDeque<ChunkInstructions>,
    pub(super) offset_in_current_chunk: u64,
    pub(super) num_rows: u64,
    pub(super) num_buffers: u64,
    pub(super) dictionary: Option<Arc<DataBlock>>,
    // A loaded dictionary is immutable; scan its offsets at most once per decoder.
    pub(super) dictionary_max_value_size: OnceLock<Option<u64>>,
    pub(super) has_large_chunk: bool,
}

#[derive(Clone, Copy)]
enum RepeatedValueLayout {
    Plain(Option<u64>),
    RetainedDictionary,
}

impl MiniBlockDecoder {
    fn repeated_bytes(
        &self,
        num_rows: u64,
        value_layout: RepeatedValueLayout,
    ) -> Result<crate::decoder::RepeatedSizeEstimate> {
        let mut estimate = crate::decoder::RepeatedSizeEstimate::default();
        if num_rows == 0 {
            return Ok(estimate);
        }
        // Sparse structure maps parent rows before delegating fixed-width
        // allocation bounds to a value plane with one stored item per row.
        let is_flat_fixed_width = matches!(value_layout, RepeatedValueLayout::Plain(_))
            && self.rep_decompressor.is_none()
            && self.def_decompressor.is_none()
            && self.def_meaning.as_ref() == [DefinitionInterpretation::AllValidItem];
        if self.structural_projection.is_some()
            || !is_flat_fixed_width
                && !self
                    .def_meaning
                    .iter()
                    .any(DefinitionInterpretation::is_list)
        {
            return Err(Error::not_supported(
                "Repeated MiniBlock planning requires ordinary list values or a row-preserving fixed-width value plane without structural projection",
            ));
        }
        if matches!(value_layout, RepeatedValueLayout::RetainedDictionary)
            && !self
                .dictionary
                .as_ref()
                .is_some_and(|dictionary| Self::has_materialized_dictionary_buffers(dictionary))
        {
            return Err(Error::not_supported(format!(
                "Cannot bound materialized retained dictionary buffers for {num_rows} parent rows"
            )));
        }
        // Both output forms retain the loaded dictionary while decoding.
        // Count it once per page, independently of the number of selections.
        estimate.bytes = self
            .dictionary
            .as_ref()
            .map_or(0, |values| values.data_size());
        if matches!(value_layout, RepeatedValueLayout::Plain(Some(0)))
            && let Some(dictionary) = &self.dictionary
        {
            // Byte-aligned FSL leaves gather into exactly sized buffers. Packed
            // bits use a fallback builder whose reservations can exceed the
            // materialized sizes supplied by the field decoder.
            let mut values = dictionary.as_ref();
            loop {
                values = match values {
                    DataBlock::FixedSizeList(list) if list.dimension > 0 => &list.child,
                    DataBlock::Nullable(nullable) => &nullable.data,
                    DataBlock::FixedWidth(values)
                        if values.bits_per_value > 0 && values.bits_per_value.is_multiple_of(8) =>
                    {
                        break;
                    }
                    DataBlock::AllNull(_) => break,
                    _ => {
                        return Err(Error::not_supported(
                            "Repeated FSL dictionary planning requires byte-aligned or all-null scalar values",
                        ));
                    }
                };
            }
            // Cross-page FSL concatenation can round the scalar values buffer
            // even when all fields are non-nullable. The field covers bitmaps.
            estimate.bytes = estimate.bytes.checked_add(64).ok_or_else(|| {
                Error::not_supported("Repeated FSL dictionary allocation padding overflowed u64")
            })?;
        }
        // Field composition counts logical validity bits. Each nullable layer
        // can also retain Arrow's 64-byte bitmap allocation rounding, including
        // FSL and ancestors outside a field decoder's own schema subtree.
        // Retained dictionaries already account for key validity in the field.
        let skip_leaf = usize::from(matches!(
            value_layout,
            RepeatedValueLayout::RetainedDictionary
        ));
        for _ in self
            .def_meaning
            .iter()
            .skip(skip_leaf)
            .filter(|layer| !layer.is_all_valid())
        {
            estimate.bytes = estimate.bytes.checked_add(64).ok_or_else(|| {
                Error::not_supported("Repeated validity bitmap padding overflowed u64")
            })?;
        }
        if matches!(value_layout, RepeatedValueLayout::Plain(Some(1))) {
            estimate.bytes = estimate.bytes.checked_add(64).ok_or_else(|| {
                Error::not_supported("Repeated Boolean bitmap padding overflowed u64")
            })?;
        }
        // Scheduling already used the repetition index to locate these chunks.
        // A whole chunk bounds all of its disjoint selections, including
        // continuations with no row starts.
        let mut previous_chunk = None;
        self.visit_planned_chunks(num_rows, |_, chunk| {
            if previous_chunk.replace(chunk.chunk_idx) == Some(chunk.chunk_idx) {
                return Ok(());
            }
            let sections = DecodeMiniBlockTask::split_miniblock_chunk(
                &chunk.data,
                self.rep_decompressor.is_some(),
                self.def_decompressor.is_some(),
                self.num_buffers,
                self.has_large_chunk,
            )?;
            let num_levels = if is_flat_fixed_width {
                chunk.items_in_chunk
            } else {
                DecodeMiniBlockTask::resolve_num_levels(
                    self.rep_decompressor.as_deref(),
                    sections.rep.as_ref(),
                    self.def_decompressor.as_deref(),
                    sections.def.as_ref(),
                    sections.num_levels,
                )?
            };
            let bytes = match value_layout {
                RepeatedValueLayout::RetainedDictionary => {
                    // Null placeholders can outnumber stored keys. Structural
                    // levels bound every key slot restored during decode.
                    num_levels.checked_mul(8)
                }
                RepeatedValueLayout::Plain(bits_per_value) => {
                    if let Some(dictionary) = &self.dictionary {
                        // A zero width lets the FSL field count materialized
                        // children and validity from its schema and max_items.
                        // The page still retains the dictionary and indices.
                        let expanded = if bits_per_value == Some(0) {
                            0
                        } else {
                            // Levels cover output offsets for empty selections.
                            self.expanded_dictionary_bytes(dictionary, num_levels)?
                        };
                        chunk
                            .items_in_chunk
                            .checked_mul(8)
                            .and_then(|indices| expanded.checked_add(indices))
                    } else {
                        match bits_per_value {
                            Some(bits) => u64::try_from(
                                (u128::from(chunk.items_in_chunk) * u128::from(bits)).div_ceil(8),
                            )
                            .ok(),
                            None => self.value_decompressor.decoded_bytes_from_range(
                                &sections.value_buffers,
                                chunk.items_in_chunk,
                                0..chunk.items_in_chunk,
                            ),
                        }
                    }
                }
            }
            .ok_or_else(|| {
                Error::not_supported("Repeated value bytes are unavailable or overflowed u64")
            })?;
            // Allow for geometric growth of decoded values and offsets.
            estimate.bytes = self
                .value_decompressor
                .stored_chunk_allocation_overhead(chunk.items_in_chunk)
                .and_then(|extra| bytes.checked_add(extra))
                .and_then(|bytes| bytes.checked_mul(2))
                .and_then(|bytes| {
                    (chunk.data.len() as u64)
                        .checked_mul(2)
                        .and_then(|stored| bytes.checked_add(stored))
                })
                .and_then(|bytes| estimate.bytes.checked_add(bytes))
                .ok_or_else(|| Error::not_supported("Repeated MiniBlock bytes overflowed u64"))?;
            // Empty/null lists contribute levels even when there are no leaf items.
            estimate.max_items = estimate.max_items.checked_add(num_levels).ok_or_else(|| {
                Error::not_supported("Repeated MiniBlock level count overflowed u64")
            })?;
            Ok(())
        })?;
        Ok(estimate)
    }

    fn has_materialized_dictionary_buffers(dictionary: &DataBlock) -> bool {
        match dictionary {
            DataBlock::FixedWidth(_) | DataBlock::VariableWidth(_) => true,
            DataBlock::Nullable(nullable) => {
                Self::has_materialized_dictionary_buffers(&nullable.data)
            }
            DataBlock::FixedSizeList(list) => {
                Self::has_materialized_dictionary_buffers(&list.child)
            }
            _ => false,
        }
    }

    fn expanded_dictionary_bytes(&self, dictionary: &DataBlock, num_values: u64) -> Result<u64> {
        let bytes = match dictionary {
            DataBlock::FixedWidth(values) => {
                // Two u64 factors fit in u128, including when only the rounded
                // byte count fits in u64.
                let bits = u128::from(num_values) * u128::from(values.bits_per_value);
                u64::try_from(bits.div_ceil(8)).ok()
            }
            DataBlock::VariableWidth(values) => {
                let max_value_size = self
                    .dictionary_max_value_size
                    .get_or_init(|| values.max_value_length())
                    .ok_or_else(|| {
                        Error::not_supported(
                            "Cannot bound expanded dictionary bytes from its offsets",
                        )
                    })?;
                let offset_bytes = num_values
                    .checked_add(1)
                    .and_then(|count| count.checked_mul(u64::from(values.bits_per_offset / 8)));
                num_values
                    .checked_mul(max_value_size)
                    .and_then(|values| values.checked_add(offset_bytes?))
            }
            _ => {
                return Err(Error::not_supported(
                    "Expanded dictionary byte planning requires fixed-width or variable-width values",
                ));
            }
        };
        bytes.ok_or_else(|| {
            Error::not_supported(format!(
                "Expanded dictionary byte count overflowed u64 for {num_values} values",
            ))
        })
    }

    pub(super) fn visit_planned_chunks(
        &self,
        num_rows: u64,
        mut visit: impl FnMut(ChunkDrainInstructions, &LoadedChunk) -> Result<()>,
    ) -> Result<()> {
        let mut rows_desired = num_rows;
        let mut need_preamble = false;
        let mut skip_in_chunk = self.offset_in_current_chunk;
        let mut instruction_idx = 0;
        let mut chunks = self.loaded_chunks.iter().peekable();
        while rows_desired > 0 || need_preamble {
            let instruction = self.instructions.get(instruction_idx).ok_or_else(|| {
                Error::not_supported(
                    "decoded_bytes: drain instructions do not cover the requested rows",
                )
            })?;
            let (drain_inst, consumed) = instruction.drain_from_instruction(
                &mut rows_desired,
                &mut need_preamble,
                &mut skip_in_chunk,
            );
            if consumed {
                instruction_idx += 1;
            }
            let chunk_idx = drain_inst.chunk_instructions.chunk_idx;
            // Instructions and loaded chunks are ordered. Keep the current
            // chunk for repeated selections instead of searching from the front.
            while chunks
                .peek()
                .is_some_and(|chunk| chunk.chunk_idx < chunk_idx)
            {
                chunks.next();
            }
            let chunk = chunks
                .peek()
                .filter(|chunk| chunk.chunk_idx == chunk_idx)
                .ok_or_else(|| {
                    Error::not_supported("decoded_bytes: chunk not loaded for miniblock decoder")
                })?;
            visit(drain_inst, chunk)?;
        }
        Ok(())
    }
}

/// See [`MiniBlockScheduler`] for more details on the scheduling and decoding
/// process for miniblock encoded data.
impl StructuralPageDecoder for MiniBlockDecoder {
    fn decoded_projection_size(
        &self,
        num_rows: u64,
    ) -> Result<Option<crate::decoder::RepeatedSizeEstimate>> {
        let Some(projection) = &self.structural_projection else {
            return Ok(None);
        };
        let mut estimate = crate::decoder::RepeatedSizeEstimate::default();
        if num_rows == 0 {
            return Ok(Some(estimate));
        }
        self.visit_planned_chunks(num_rows, |_, chunk| {
            let sections = DecodeMiniBlockTask::split_miniblock_chunk(
                &chunk.data,
                self.rep_decompressor.is_some(),
                self.def_decompressor.is_some(),
                self.num_buffers,
                self.has_large_chunk,
            )?;
            let levels = DecodeMiniBlockTask::resolve_num_levels(
                self.rep_decompressor.as_deref(),
                sections.rep.as_ref(),
                self.def_decompressor.as_deref(),
                sections.def.as_ref(),
                sections.num_levels,
            )?;
            estimate.max_items = estimate
                .max_items
                .checked_add(levels.max(chunk.items_in_chunk))
                .ok_or_else(|| {
                    Error::not_supported("Projected MiniBlock item count overflowed u64")
                })?;
            Ok(())
        })?;
        Ok(Some(
            projection.estimate(estimate.max_items, self.def_meaning.len())?,
        ))
    }

    fn dictionary_len(&self) -> Option<u64> {
        self.dictionary
            .as_ref()
            .map(|dictionary| dictionary.num_values())
    }

    fn decoded_expanded_bytes(&self, num_rows: u64) -> Result<u64> {
        let Some(dictionary) = &self.dictionary else {
            return self.decoded_bytes(num_rows);
        };
        if num_rows == 0 {
            return Ok(0);
        }
        if self.structural_projection.is_some()
            || self
                .def_meaning
                .iter()
                .any(DefinitionInterpretation::is_list)
        {
            return Err(Error::not_supported(
                "Expanded dictionary byte planning is unavailable for list reads",
            ));
        }
        self.expanded_dictionary_bytes(dictionary, num_rows)
    }

    fn decoded_repeated_bytes(
        &self,
        num_rows: u64,
        bits_per_value: Option<u64>,
    ) -> Result<crate::decoder::RepeatedSizeEstimate> {
        self.repeated_bytes(num_rows, RepeatedValueLayout::Plain(bits_per_value))
    }

    fn decoded_repeated_dictionary_bytes(
        &self,
        num_rows: u64,
    ) -> Result<crate::decoder::RepeatedSizeEstimate> {
        self.repeated_bytes(num_rows, RepeatedValueLayout::RetainedDictionary)
    }

    fn decoded_bytes(&self, num_rows: u64) -> Result<u64> {
        if self.structural_projection.is_some() {
            return Err(Error::not_supported(
                "Byte planning is unavailable for structural list reads",
            ));
        }
        if num_rows == 0 {
            return Ok(0);
        }
        if let Some(dictionary) = &self.dictionary {
            // data_size() only bounds layouts whose Arrow buffers already exist.
            // All-null values, including nested list children, allocate on decode.
            if !Self::has_materialized_dictionary_buffers(dictionary) {
                return Err(Error::not_supported(format!(
                    "Cannot bound materialized dictionary buffers for {num_rows} rows"
                )));
            }
            // Decoded dictionary indices are at most 64 bits wide and the shared
            // dictionary block is counted once per drained batch.
            let index_bytes = num_rows.checked_mul(8).ok_or_else(|| {
                Error::not_supported(
                    "decoded_bytes: dictionary index byte count overflowed u64".to_string(),
                )
            })?;
            return dictionary
                .data_size()
                .checked_add(index_bytes)
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes: dictionary byte count overflowed u64".to_string(),
                    )
                });
        }

        struct DecodedChunkPlanState {
            chunk_idx: usize,
            value_buffers: Vec<LanceBuffer>,
            rep: Option<ScalarBuffer<u16>>,
            def: Option<ScalarBuffer<u16>>,
            cursor: ChunkRepDefCursor,
        }

        let max_rep = self
            .def_meaning
            .iter()
            .filter(|level| level.is_list())
            .count() as u16;
        let max_visible_level = max_visible_level(&self.def_meaning);
        let mut current_chunk: Option<DecodedChunkPlanState> = None;
        let mut total_bytes = 0u64;

        self.visit_planned_chunks(num_rows, |drain_inst, chunk| {
            let first_selection = current_chunk
                .as_ref()
                .is_none_or(|state| state.chunk_idx != chunk.chunk_idx);
            let state = if first_selection {
                let sections = DecodeMiniBlockTask::split_miniblock_chunk(
                    &chunk.data,
                    self.rep_decompressor.is_some(),
                    self.def_decompressor.is_some(),
                    self.num_buffers,
                    self.has_large_chunk,
                )?;
                let num_levels = DecodeMiniBlockTask::resolve_num_levels(
                    self.rep_decompressor.as_deref(),
                    sections.rep.as_ref(),
                    self.def_decompressor.as_deref(),
                    sections.def.as_ref(),
                    sections.num_levels,
                )?;
                let rep = sections
                    .rep
                    .map(|rep| {
                        let decompressor = self.rep_decompressor.as_ref().ok_or_else(|| {
                            Error::internal("miniblock repetition decompressor is missing")
                        })?;
                        DecodeMiniBlockTask::decode_levels(decompressor.as_ref(), rep, num_levels)
                    })
                    .transpose()?;
                let def = sections
                    .def
                    .map(|def| {
                        let decompressor = self.def_decompressor.as_ref().ok_or_else(|| {
                            Error::internal("miniblock definition decompressor is missing")
                        })?;
                        DecodeMiniBlockTask::decode_levels(decompressor.as_ref(), def, num_levels)
                    })
                    .transpose()?;
                current_chunk.insert(DecodedChunkPlanState {
                    chunk_idx: chunk.chunk_idx,
                    value_buffers: sections.value_buffers,
                    rep,
                    def,
                    cursor: ChunkRepDefCursor::new(
                        max_rep,
                        max_visible_level,
                        chunk.items_in_chunk,
                    ),
                })
            } else {
                current_chunk.as_mut().ok_or_else(|| {
                    Error::internal("miniblock decoded chunk state missing for repeated selection")
                })?
            };

            let row_range_start = drain_inst
                .rows_to_skip
                .checked_add(drain_inst.chunk_instructions.rows_to_skip)
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes: miniblock row range start overflowed u64".to_string(),
                    )
                })?;
            let row_range_end = row_range_start
                .checked_add(drain_inst.rows_to_take)
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes: miniblock row range end overflowed u64".to_string(),
                    )
                })?;
            let (item_range, _) = state.cursor.map_range(
                row_range_start..row_range_end,
                state.rep.as_deref(),
                state.def.as_deref(),
                drain_inst.preamble_action,
            )?;
            if item_range.end > chunk.items_in_chunk {
                return Err(Error::corrupt_file_named(
                    "miniblock",
                    format!(
                        "decoded byte planning selected items {:?} from a chunk with {} items",
                        item_range, chunk.items_in_chunk
                    ),
                ));
            }
            let item_count = item_range
                .end
                .checked_sub(item_range.start)
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "miniblock",
                        format!(
                            "decoded byte planning selected a reversed item range {item_range:?}"
                        ),
                    )
                })?;
            let chunk_bytes = self
                .value_decompressor
                .decoded_bytes_from_range(&state.value_buffers, chunk.items_in_chunk, item_range)
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes is not implemented for this value decompressor".to_string(),
                    )
                })?;
            // Charge the stored input once, but count selected values and
            // offset allocations for every range.
            let stored_bytes = if first_selection {
                chunk.data.len() as u64
            } else {
                0
            };
            let allocation_bytes = self
                .value_decompressor
                .stored_chunk_allocation_overhead(item_count)
                .and_then(|extra| stored_bytes.checked_add(extra))
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes: miniblock allocation bound overflowed u64".to_string(),
                    )
                })?;
            total_bytes = total_bytes
                .checked_add(chunk_bytes.max(allocation_bytes))
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes: miniblock decoded byte count overflowed u64".to_string(),
                    )
                })?;
            Ok(())
        })?;

        Ok(total_bytes)
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn DecodePageTask>> {
        let mut items_desired = num_rows;
        let mut need_preamble = false;
        let mut skip_in_chunk = self.offset_in_current_chunk;
        let mut drain_instructions =
            Vec::with_capacity(self.instructions.len().min(num_rows as usize));
        let mut chunks = Vec::new();
        while items_desired > 0 || need_preamble {
            let (instructions, consumed) = self
                .instructions
                .front()
                .unwrap()
                .drain_from_instruction(&mut items_desired, &mut need_preamble, &mut skip_in_chunk);

            while self.loaded_chunks.front().unwrap().chunk_idx
                != instructions.chunk_instructions.chunk_idx
            {
                self.loaded_chunks.pop_front();
            }
            if consumed {
                self.instructions.pop_front();
            }
            // Ordered ranges share the queued chunk until its last use.
            // Move it into the final task so cancellation releases the input.
            let chunk_needed_again = !consumed
                || self.instructions.front().is_some_and(|next| {
                    next.chunk_idx == instructions.chunk_instructions.chunk_idx
                });
            if !chunk_needed_again {
                chunks.push(self.loaded_chunks.pop_front().unwrap());
            } else if items_desired == 0 && !need_preamble {
                // Only a chunk split across batches needs another reference.
                chunks.push(self.loaded_chunks.front().unwrap().clone());
            }
            drain_instructions.push(instructions);
        }
        // We can throw away need_preamble here because it must be false.  If it were true it would mean
        // we were still in the middle of loading rows.  We do need to latch skip_in_chunk though.
        self.offset_in_current_chunk = skip_in_chunk;

        let max_visible_level = max_visible_level(&self.def_meaning);

        Ok(Box::new(DecodeMiniBlockTask {
            structural_projection: self.structural_projection.clone(),
            chunks,
            instructions: drain_instructions,
            def_decompressor: self.def_decompressor.clone(),
            rep_decompressor: self.rep_decompressor.clone(),
            value_decompressor: self.value_decompressor.clone(),
            dictionary_data: self.dictionary.clone(),
            def_meaning: self.def_meaning.clone(),
            num_buffers: self.num_buffers,
            max_visible_level,
            has_large_chunk: self.has_large_chunk,
            variable_plan: std::sync::OnceLock::new(),
        }))
    }

    fn num_rows(&self) -> u64 {
        self.num_rows
    }
}
