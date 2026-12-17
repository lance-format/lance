// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shifted bitpacking leaves for planar fixed-size lists.

use arrow_buffer::BooleanBuffer;
use lance_core::{Error, Result};

use super::FixedSizeListValues;
use super::bitpacking::{ZippedListLeaf, ZippedListPlan};
use crate::buffer::LanceBuffer;
use crate::encodings::physical::bitpacking::ELEMS_PER_CHUNK;
use crate::encodings::physical::shifted_bitpacking::{ShiftedBitpacking, ShiftedWord};

impl FixedSizeListValues<'_> {
    /// Selects shifted bitpacking from the OR of every valid leaf item.
    ///
    /// Items masked by the list validity or `row_validity` are skipped, so a
    /// caller only needs to clear them once a window is selected. The scan stops
    /// as soon as no window would be selected.
    pub(crate) fn shifted_bitpacking(
        &self,
        row_validity: Option<&BooleanBuffer>,
    ) -> Result<Option<ShiftedBitpacking>> {
        let masks = if self.is_normalized {
            Vec::new()
        } else {
            self.bitpacking_masks(row_validity)?
        };
        let valid_bits = match self.leaf.bits_per_value {
            16 => scan_valid_bits::<u16>(&self.leaf.data, &masks),
            32 => scan_valid_bits::<u32>(&self.leaf.data, &masks),
            64 => scan_valid_bits::<u64>(&self.leaf.data, &masks),
            _ => None,
        };
        Ok(valid_bits.and_then(|bits| ShiftedBitpacking::select(self.leaf.bits_per_value, bits)))
    }

    pub(crate) fn shifted_zipped_plan(
        &self,
        codec: ShiftedBitpacking,
    ) -> Result<Option<ZippedListPlan>> {
        let row_bytes = codec
            .packed_bytes(self.shape.dimension())?
            .checked_add(self.shape.row_validity_bytes()?)
            .ok_or_else(|| Error::invalid_input("Shifted FSL row byte width overflows"))?;
        if row_bytes > u64::from(u32::MAX / 8) {
            return Ok(None);
        }
        Ok(Some(ZippedListPlan {
            row_bytes,
            encoding: self.encoding(codec.encoding()),
            leaf: ZippedListLeaf::Shifted(codec),
        }))
    }

    pub(super) fn pack_shifted_zipped(
        &self,
        plan: &ZippedListPlan,
        codec: &ShiftedBitpacking,
    ) -> Result<LanceBuffer> {
        match codec.bits_per_value() {
            16 => self.pack_shifted_rows::<u16>(plan, codec),
            32 => self.pack_shifted_rows::<u32>(plan, codec),
            64 => self.pack_shifted_rows::<u64>(plan, codec),
            bits => Err(Error::internal(format!(
                "Shifted bitpacking width {bits} was not validated"
            ))),
        }
    }

    fn pack_shifted_rows<T: ShiftedWord>(
        &self,
        plan: &ZippedListPlan,
        codec: &ShiftedBitpacking,
    ) -> Result<LanceBuffer> {
        let values = self.leaf.data.borrow_to_typed_slice::<T>();
        let mut output = Vec::with_capacity((self.num_rows * plan.row_bytes) as usize);
        for (row_index, row) in values
            .chunks_exact(self.shape.dimension() as usize)
            .enumerate()
        {
            self.append_row_validity(row_index, &mut output);
            codec.pack(row, &mut output)?;
        }
        debug_assert_eq!(output.len() as u64, self.num_rows * plan.row_bytes);
        Ok(LanceBuffer::from(output))
    }
}

/// Returns the OR of the words not hidden by `masks`, or `None` once its
/// lowest bit is set, since such a page has no trailing zero bits to discard.
///
/// Each mask covers `items_per_bit` consecutive words per validity bit.
fn scan_valid_bits<T: ShiftedWord>(
    data: &LanceBuffer,
    masks: &[(usize, BooleanBuffer)],
) -> Option<u64> {
    let words = data.borrow_to_typed_slice::<T>();
    let mut valid_bits = T::zero();
    if masks.is_empty() {
        // Most floating-point pages set the lowest mantissa bit within a few
        // words. Check once per segment so the reduction stays vectorizable.
        for segment in words.chunks(ELEMS_PER_CHUNK as usize) {
            valid_bits = segment.iter().fold(valid_bits, |bits, &word| bits | word);
            if valid_bits & T::one() == T::one() {
                return None;
            }
        }
    } else {
        for (index, &word) in words.iter().enumerate() {
            let is_valid = masks
                .iter()
                .all(|(items_per_bit, validity)| validity.value(index / items_per_bit));
            if is_valid {
                valid_bits = valid_bits | word;
                if valid_bits & T::one() == T::one() {
                    return None;
                }
            }
        }
    }
    Some(valid_bits.widen() as u64)
}
