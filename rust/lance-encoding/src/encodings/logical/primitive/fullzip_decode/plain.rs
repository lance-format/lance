// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Random access to flat, uncompressed variable-length FullZip frames.

use std::ops::Range;

use arrow_array::builder::BinaryViewBuilder;
use arrow_buffer::Buffer;
use bytes::Bytes;
use lance_core::{Error, Result};

use super::{FullZipScheduler, VariableFullZipDecoder};
use crate::{
    decoder::{PageEncoding, PageInfo},
    format::metadata::{
        RepDefLayer, compressive_encoding::Compression, full_zip_layout::Details,
        page_layout::Layout,
    },
};

/// Plain FullZip buffers borrowed from an immutable file. Offsets are relative
/// to the page payload, even when the file is larger than 4 GiB.
#[derive(Debug)]
#[doc(hidden)]
pub struct PlainFullZipPage {
    data: Buffer,
    index: Bytes,
    width: usize,
    length_bits: u8,
    nullable: bool,
}

fn corrupt() -> Error {
    Error::corrupt_file_named("plain full-zip", "invalid frame bounds or length")
}

fn file_slice(file: &Bytes, (start, size): (u64, u64)) -> Result<Bytes> {
    let end = start
        .checked_add(size)
        .filter(|&n| n <= file.len() as u64)
        .ok_or_else(corrupt)?;
    Ok(file.slice(start as usize..end as usize))
}

impl PlainFullZipPage {
    /// Return None for layouts requiring the ordinary decoder. Only flat items
    /// with a row index and raw bytes can be addressed independently.
    pub fn try_new(page: &PageInfo, file: &Bytes) -> Result<Option<Self>> {
        let PageEncoding::Structural(encoding) = &page.encoding else {
            return Ok(None);
        };
        let Some(Layout::FullZipLayout(layout)) = &encoding.layout else {
            return Ok(None);
        };
        let Some(Details::BitsPerOffset(bits @ (32 | 64))) = layout.details else {
            return Ok(None);
        };
        let Some(Compression::Variable(variable)) = layout
            .value_compression
            .as_ref()
            .and_then(|v| v.compression.as_ref())
        else {
            return Ok(None);
        };
        let [data, index] = page.buffer_offsets_and_sizes.as_ref() else {
            return Ok(None);
        };
        if layout.bits_rep != 0
            || u64::from(layout.num_items) != page.num_rows
            || layout.num_visible_items != layout.num_items
            || data.1 >= u64::from(u32::MAX)
            || !matches!(variable.offsets.as_deref().and_then(|v| v.compression.as_ref()), Some(Compression::Flat(flat)) if matches!(flat.bits_per_value, 32 | 64))
        {
            return Ok(None);
        }
        let nullable = match (layout.bits_def, layout.layers.as_slice()) {
            (0, [layer]) if *layer == RepDefLayer::RepdefAllValidItem as i32 => false,
            (1, [layer]) if *layer == RepDefLayer::RepdefNullableItem as i32 => true,
            _ => return Ok(None),
        };
        let entries = page.num_rows + 1;
        let width = index.1 / entries;
        if !matches!(width, 1 | 2 | 4 | 8) || index.1 % entries != 0 {
            return Err(corrupt());
        }
        let page = Self {
            data: file_slice(file, *data)?.into(),
            index: file_slice(file, *index)?,
            width: width as usize,
            length_bits: bits as u8,
            nullable,
        };
        if page.offset(0)? != 0 || page.offset(entries as usize - 1)? != page.data.len() as u64 {
            return Err(corrupt());
        }
        Ok(Some(page))
    }

    fn offset(&self, row: usize) -> Result<u64> {
        let start = row.checked_mul(self.width).ok_or_else(corrupt)?;
        let bytes = self
            .index
            .get(start..)
            .and_then(|b| b.get(..self.width))
            .ok_or_else(corrupt)?;
        FullZipScheduler::unpack_rep_offset(bytes, self.width as u64, "row")
    }

    /// Append the selected item without exposing unselected rows through the
    /// Arrow buffers. Only a view of the payload is retained for long strings.
    pub fn append_bytes(&self, row: usize, builder: &mut BinaryViewBuilder) -> Result<()> {
        let Some(range) = self.value_range(row)? else {
            builder.append_null();
            return Ok(());
        };
        let len = range.end - range.start;
        if len <= 12 {
            // Inline values need no backing block.
            let value = &self.data[range.start as usize..range.end as usize];
            builder.append_value(value);
        } else {
            let buffer = self
                .data
                .slice_with_length(range.start as usize, len as usize);
            let block = builder.append_block(buffer);
            builder
                .try_append_view(block, 0, len)
                .map_err(|_| corrupt())?;
        }
        Ok(())
    }

    fn value_range(&self, row: usize) -> Result<Option<Range<u32>>> {
        let range = FullZipScheduler::checked_rep_byte_range(
            self.offset(row)?,
            self.offset(row.checked_add(1).ok_or_else(corrupt)?)?,
            0,
            self.data.len() as u64,
        )?;
        let mut frame = &self.data[range.start as usize..range.end as usize];
        if self.nullable {
            match frame {
                [1] => return Ok(None),
                [0, value @ ..] => frame = value,
                _ => return Err(corrupt()),
            }
        }
        let prefix = usize::from(self.length_bits) / 8;
        let valid = |bytes: &[u8]| {
            bytes.len() >= prefix
                && VariableFullZipDecoder::parse_length(bytes, self.length_bits)
                    .is_ok_and(|n| n == (bytes.len() - prefix) as u64)
        };
        // Older all-valid writers could emit a zero control byte. Only
        // accept it if the length matches the complete indexed frame.
        if !valid(frame) {
            if self.nullable || frame.first() != Some(&0) || !valid(&frame[1..]) {
                return Err(corrupt());
            }
            frame = &frame[1..];
        }
        let end = range.end as u32;
        Ok(Some(end - (frame.len() - prefix) as u32..end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(data: Vec<u8>, offsets: &'static [u8]) -> PlainFullZipPage {
        PlainFullZipPage {
            data: data.into(),
            index: Bytes::from_static(offsets),
            width: 1,
            length_bits: 32,
            nullable: false,
        }
    }

    #[test]
    fn large_offsets_and_nullable_inline_values() {
        let mut bytes = vec![1, 0];
        bytes.extend(0u64.to_le_bytes());
        bytes.push(0);
        let text = "こんにちは";
        bytes.extend((text.len() as u64).to_le_bytes());
        bytes.extend(text.as_bytes());
        let mut page = page(bytes, &[0, 1, 10, 34]);
        page.length_bits = 64;
        page.nullable = true;
        let mut builder = BinaryViewBuilder::new();
        for row in [2, 0, 1] {
            page.append_bytes(row, &mut builder).unwrap();
        }
        let result = builder.finish().to_string_view().unwrap();
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            [Some(text), None, Some("")]
        );
        assert_eq!(result.value(0).as_ptr(), page.data[19..].as_ptr());
        assert_eq!(result.data_buffers().len(), 1);
    }

    #[test]
    fn byte_views_do_not_validate_unrequested_suffixes() {
        let mut data = vec![16, 0, 0, 0];
        data.extend_from_slice(b"valid prefix...");
        data.push(255);
        let page = page(data, &[0, 20]);
        let mut builder = BinaryViewBuilder::new();
        page.append_bytes(0, &mut builder).unwrap();
        let bytes = builder.finish();
        assert_eq!(std::str::from_utf8(&bytes.value(0)[..5]), Ok("valid"));
        assert!(bytes.to_string_view().is_err());
    }

    #[test]
    fn rejects_bad_indices_and_lengths_without_panicking() {
        for (page, row) in [
            (page(vec![1, 0, 0, 0, 97], &[0, 5, 3]), 1),
            (page(vec![1, 0, 0, 0, 97], &[0, 6]), 0),
            (page(vec![1, 0, 0], &[0, 3]), 0),
            (page(vec![2, 0, 0, 0, 97], &[0, 5]), 0),
            (page(vec![0; 4], &[0, 4]), usize::MAX),
        ] {
            assert!(
                page.append_bytes(row, &mut BinaryViewBuilder::new())
                    .is_err()
            );
        }
        assert!(file_slice(&Bytes::new(), (u64::MAX, 1)).is_err());
    }
}
