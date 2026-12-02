// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Sparse reads of top-level primitive values. Admit a value from its checked physical
//! range before allocating its payload. Other encodings request normal table materialization.

use std::{borrow::Cow, ops::Range, sync::Arc};

use arrow::{array::ArrayData, buffer::Buffer};
use arrow_array::{ArrayRef, make_array, new_null_array};
use arrow_schema::DataType;
use bytes::Bytes;
use lance_core::{Error, Result};
use lance_encoding::{
    EncodingsIo,
    decoder::{PageEncoding, PageInfo},
    format::metadata::{
        ConstantLayout, FullZipLayout, RepDefLayer, compressive_encoding::Compression,
        full_zip_layout::Details, page_layout::Layout,
    },
};
use lance_file::{reader::CachedFileMetadata, versions};

fn corrupt(reason: &str) -> Error {
    Error::corrupt_file_named("FTS document column", reason)
}

fn width(ty: &DataType) -> Option<usize> {
    match ty {
        DataType::Boolean => Some(1),
        DataType::FixedSizeBinary(n) => usize::try_from(*n).ok(),
        _ => ty.primitive_width(),
    }
}

fn offset_width(ty: &DataType) -> Option<usize> {
    match ty {
        DataType::Utf8 | DataType::Binary => Some(4),
        DataType::LargeUtf8 | DataType::LargeBinary => Some(8),
        _ => None,
    }
}

fn unsigned(bytes: &[u8]) -> u64 {
    let mut raw = [0; 8];
    raw[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(raw)
}

fn extent(buffer: (u64, u64), start: u64, len: u64, file_size: u64) -> Result<Range<u64>> {
    let (base, size) = buffer;
    if base.checked_add(size).is_none_or(|end| end > file_size)
        || start.checked_add(len).is_none_or(|end| end > size)
    {
        return Err(corrupt("value extent outside its physical buffer"));
    }
    Ok(base + start..base + start + len)
}

fn indexed_extent(
    buffer: (u64, u64),
    row: u64,
    stride: u64,
    len: u64,
    file_size: u64,
) -> Result<Range<u64>> {
    extent(
        buffer,
        row.checked_mul(stride)
            .ok_or_else(|| corrupt("row offset overflow"))?,
        len,
        file_size,
    )
}

#[derive(Clone)]
pub struct CoveringPoints {
    metadata: Arc<CachedFileMetadata>,
    io: Arc<dyn EncodingsIo>,
}

impl CoveringPoints {
    pub(super) fn new(metadata: Arc<CachedFileMetadata>, io: Arc<dyn EncodingsIo>) -> Self {
        Self { metadata, io }
    }

    pub fn schema(&self) -> &lance_core::datatypes::Schema {
        &self.metadata.file_schema
    }

    pub fn column_index(&self, name: &str) -> Result<Option<u32>> {
        let projection = versions::reader_projection_from_column_names(
            self.metadata.version(),
            self.schema(),
            &[name],
        )?;
        Ok(match projection.column_indices.as_slice() {
            [index] => Some(*index),
            _ => None,
        })
    }

    async fn get(&self, range: Range<u64>) -> Result<Bytes> {
        let len = range.end - range.start;
        let bytes = self.io.submit_single(range, 0).await?;
        if bytes.len() as u64 != len {
            return Err(corrupt("short point read"));
        }
        Ok(bytes)
    }

    /// The caller reserves a fixed per-point control/Arrow allowance before entry.
    /// `admit` is invoked before fetching or copying any variable-size input. At most
    /// one scalar is read. All external I/O consists of a single checked range per request.
    pub async fn read(
        &self,
        col: u32,
        mut row: u64,
        ty: &DataType,
        admit: impl Fn(usize) -> Result<()>,
    ) -> Result<Option<ArrayRef>> {
        let column = self
            .metadata
            .column_infos
            .get(col as usize)
            .ok_or_else(|| corrupt("missing column"))?;
        for page in column.page_infos.iter() {
            if row >= page.num_rows {
                row -= page.num_rows;
                continue;
            }
            let layout = match &page.encoding {
                PageEncoding::Structural(layout) => Cow::Borrowed(layout.as_ref()),
                PageEncoding::Planar(layout) if layout.sparse().is_none() => {
                    Cow::Owned(layout.dense_execution_layout()?)
                }
                _ => return Ok(None),
            };
            return match layout.layout.as_ref() {
                Some(Layout::FullZipLayout(layout)) => {
                    self.zipped(page, layout, row, ty, admit).await
                }
                Some(Layout::ConstantLayout(layout)) => {
                    self.constant(page, layout, row, ty, admit).await
                }
                _ => Ok(None),
            };
        }
        Ok(None)
    }

    async fn zipped(
        &self,
        page: &PageInfo,
        layout: &FullZipLayout,
        row: u64,
        ty: &DataType,
        admit: impl Fn(usize) -> Result<()>,
    ) -> Result<Option<ArrayRef>> {
        let nullable = match layout.layers.as_slice() {
            [l] if *l == RepDefLayer::RepdefNullableItem as i32 && layout.bits_def == 1 => true,
            [l] if *l == RepDefLayer::RepdefAllValidItem as i32 && layout.bits_def == 0 => false,
            _ => return Ok(None),
        };
        if layout.bits_rep != 0
            || u64::from(layout.num_items) != page.num_rows
            || u64::from(layout.num_visible_items) != page.num_rows
        {
            return Ok(None);
        }
        let ctrl = usize::from(nullable);
        let file_size = self.metadata.file_size();
        let buffers = page.buffer_offsets_and_sizes.as_ref();
        let codec = layout
            .value_compression
            .as_ref()
            .and_then(|c| c.compression.as_ref());
        let (range, prefix) = match (&layout.details, codec, buffers) {
            (Some(Details::BitsPerValue(bits)), Some(Compression::Flat(flat)), [data])
                if flat.data.is_none()
                    && flat.bits_per_value == u64::from(*bits)
                    && width(ty).is_some_and(|w| w as u64 * 8 == u64::from(*bits)) =>
            {
                let stride = u64::from(*bits / 8) + ctrl as u64;
                // Some older NIL writers inserted a zero control byte per row.
                // Let the ordinary reader handle that layout.
                if !nullable && page.num_rows.checked_mul(stride + 1) == Some(data.1) {
                    return Ok(None);
                }
                if page.num_rows.checked_mul(stride) != Some(data.1) {
                    return Err(corrupt("invalid fixed-width page size"));
                }
                (indexed_extent(*data, row, stride, stride, file_size)?, 0)
            }
            (
                Some(Details::BitsPerOffset(bits)),
                Some(Compression::Variable(var)),
                [data, index],
            ) if var.values.is_none()
                && offset_width(ty).is_some()
                && matches!(*bits, 32 | 64)
                && matches!(var.offsets.as_ref().and_then(|o| o.compression.as_ref()),
                        Some(Compression::Flat(flat)) if flat.data.is_none() && flat.bits_per_value == u64::from(*bits)) =>
            {
                let count = page
                    .num_rows
                    .checked_add(1)
                    .ok_or_else(|| corrupt("row count overflow"))?;
                let stride = index.1 / count;
                if index.1 % count != 0 || !matches!(stride, 1 | 2 | 4 | 8) {
                    return Err(corrupt("invalid offset index"));
                }
                let pair = self
                    .get(indexed_extent(*index, row, stride, stride * 2, file_size)?)
                    .await?;
                let (a, b) = pair.split_at(stride as usize);
                let start = unsigned(a);
                let len = unsigned(b)
                    .checked_sub(start)
                    .ok_or_else(|| corrupt("descending point offsets"))?;
                (extent(*data, start, len, file_size)?, (*bits / 8) as usize)
            }
            _ => return Ok(None),
        };
        let n = usize::try_from(range.end - range.start)
            .map_err(|_| corrupt("point exceeds address space"))?;
        admit(n.max(width(ty).unwrap_or(0)))?;
        let raw = self.get(range).await?;
        if nullable {
            match raw.first() {
                Some(1) if prefix == 0 || raw.len() == 1 => return Ok(Some(new_null_array(ty, 1))),
                Some(0) => {}
                _ => return Err(corrupt("invalid scalar definition level")),
            }
        }
        let data = raw
            .get(ctrl..)
            .ok_or_else(|| corrupt("truncated control word"))?;
        if prefix == 0 {
            return Ok(Some(lance_arrow::scalar::decode_scalar_from_inline_value(
                ty, data,
            )?));
        }
        let len = data
            .get(..prefix)
            .ok_or_else(|| corrupt("truncated length prefix"))?;
        let value = &data[prefix..];
        if unsigned(len) != value.len() as u64 {
            if !nullable
                && data.first() == Some(&0)
                && data
                    .get(1..=prefix)
                    .is_some_and(|len| unsigned(len) == (value.len() - 1) as u64)
            {
                return Ok(None);
            }
            return Err(corrupt("length prefix disagrees with row offsets"));
        }
        let offsets = if offset_width(ty) == Some(4) {
            let len = i32::try_from(value.len()).map_err(|_| corrupt("32-bit offset overflow"))?;
            Buffer::from_vec(vec![0_i32, len])
        } else {
            Buffer::from_vec(vec![0_i64, value.len() as i64])
        };
        let array = ArrayData::builder(ty.clone())
            .len(1)
            .add_buffer(offsets)
            .add_buffer(Buffer::from_slice_ref(value))
            .build()?;
        Ok(Some(make_array(array)))
    }

    async fn constant(
        &self,
        page: &PageInfo,
        layout: &ConstantLayout,
        row: u64,
        ty: &DataType,
        admit: impl Fn(usize) -> Result<()>,
    ) -> Result<Option<ArrayRef>> {
        if layout.rep_compression.is_some()
            || layout.def_compression.is_some()
            || layout.num_rep_values != 0
            || layout.num_def_values != 0
        {
            return Ok(None);
        }
        let file_size = self.metadata.file_size();
        let buffers = page.buffer_offsets_and_sizes.as_ref();
        let inline = layout.inline_value.as_ref();
        match layout.layers.as_slice() {
            [l] if *l == RepDefLayer::RepdefAllValidItem as i32 => {}
            [l] if *l == RepDefLayer::RepdefNullableItem as i32 => {
                if buffers.is_empty() && inline.is_none() {
                    admit(width(ty).unwrap_or(0))?;
                    return Ok(Some(new_null_array(ty, 1)));
                }
                let defs = match (inline.is_some(), buffers) {
                    (true, [rep, defs]) | (false, [_, rep, defs]) if rep.1 == 0 => *defs,
                    _ => return Ok(None),
                };
                if page.num_rows.checked_mul(2) != Some(defs.1) {
                    return Err(corrupt("invalid constant definition levels"));
                }
                let level = self
                    .get(indexed_extent(defs, row, 2, 2, file_size)?)
                    .await?;
                match unsigned(&level) {
                    0 => {}
                    1 => {
                        admit(width(ty).unwrap_or(0))?;
                        return Ok(Some(new_null_array(ty, 1)));
                    }
                    _ => return Err(corrupt("invalid constant definition level")),
                }
            }
            _ => return Ok(None),
        }
        if let Some(value) = inline {
            if width(ty) != Some(value.len()) {
                return Err(corrupt("inline scalar width mismatch"));
            }
            admit(value.len())?;
            return Ok(Some(lance_arrow::scalar::decode_scalar_from_inline_value(
                ty, value,
            )?));
        }
        let buffer = *buffers
            .first()
            .ok_or_else(|| corrupt("missing constant scalar"))?;
        let range = extent(buffer, 0, buffer.1, file_size)?;
        let size =
            usize::try_from(buffer.1).map_err(|_| corrupt("constant exceeds address space"))?;
        admit(size.max(width(ty).unwrap_or(0)))?;
        let bytes = self.get(range).await?;
        let expected_buffers = if offset_width(ty).is_some() { 2 } else { 1 };
        if bytes.get(..4).map(unsigned) != Some(expected_buffers) {
            return Err(corrupt("constant scalar buffer count mismatch"));
        }
        Ok(Some(lance_arrow::scalar::decode_scalar_from_value_buffer(
            ty, &bytes,
        )?))
    }
}
