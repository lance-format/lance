// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance_encoding::format::metadata::{
    RepDefLayer, compressive_encoding::Compression, page_layout::Layout,
};

// Ranges are checked against this one completed read. A missing byte always
// makes the proof unavailable; this helper has no Reader or scheduler to use.
struct Tail<'a> {
    bytes: &'a Bytes,
    start: u64,
}

impl Tail<'_> {
    fn range(&self, start: u64, len: u64) -> Option<Bytes> {
        let offset = usize::try_from(start.checked_sub(self.start)?).ok()?;
        let end = offset.checked_add(usize::try_from(len).ok()?)?;
        (end <= self.bytes.len()).then(|| self.bytes.slice(offset..end))
    }
}

impl FileReader {
    /// Check an all-valid raw UTF-8 column using only a naturally captured file suffix.
    /// `Some(true)` certifies that the validated byte lengths of all `rows` values fit
    /// `limit`. `Some(false)` identifies a pair of in-bounds offsets spanning more
    /// than `limit` bytes and may return before examining the remaining values.
    /// `None` indicates insufficient evidence, including an unavailable range,
    /// unsupported encoding or invalid boundary encountered before a conclusion.
    /// The check concerns stored byte lengths and assumes ordinary UTF-8 decoding
    /// for text validation.
    pub fn utf8_width_from_tail(
        bytes: &Bytes,
        file_len: u64,
        field_id: i32,
        column: u32,
        rows: usize,
        limit: usize,
    ) -> Option<bool> {
        if rows == 0 || rows > bytes.len() / 4 {
            return None;
        }
        let tail = Tail {
            bytes,
            start: file_len.checked_sub(bytes.len() as u64)?,
        };
        let footer = Self::decode_footer(bytes).ok()?;
        Self::validate_footer(&footer, file_len).ok()?;
        if !matches!((footer.major_version, footer.minor_version), (2, 1 | 2)) {
            return None;
        }
        let global = tail.range(
            footer.global_buff_offsets_start,
            u64::from(footer.num_global_buffers).checked_mul(16)?,
        )?;
        let descriptors = Self::do_decode_gbo_table(&global, &footer).ok()?;
        let schema = descriptors.first()?;
        let (file_rows, schema) =
            Self::decode_schema(tail.range(schema.position, schema.size)?).ok()?;
        let field = schema.field_by_id(field_id)?;
        if super::structural::field_id_to_column_index(&schema).get(&u32::try_from(field_id).ok()?)
            != Some(&column)
        {
            return None;
        }
        if file_rows != rows as u64
            || field.data_type() != arrow_schema::DataType::Utf8
            || field.is_blob()
        {
            return None;
        }
        let cmo = tail.range(
            footer.column_meta_offsets_start,
            footer
                .global_buff_offsets_start
                .checked_sub(footer.column_meta_offsets_start)?,
        )?;
        let columns = Self::decode_cmo_table(cmo, &footer).ok()?;
        let &(start, len) = columns.get(column as usize)?;
        let meta = pbfile::ColumnMetadata::decode(tail.range(start, len)?).ok()?;
        if !meta.buffer_offsets.is_empty() || !meta.buffer_sizes.is_empty() {
            return None;
        }
        let info = match footer.minor_version {
            1 => versions::v2_1::decode_observed_column(column, &meta),
            2 => versions::v2_2::decode_observed_column(column, &meta),
            _ => return None,
        }
        .ok()?;
        let mut count = 0_usize;
        for page in info.page_infos.iter() {
            let PageEncoding::Structural(encoding) = &page.encoding else {
                return None;
            };
            let Some(Layout::MiniBlockLayout(layout)) = &encoding.layout else {
                return None;
            };
            let Some(Compression::Variable(variable)) =
                layout.value_compression.as_ref()?.compression.as_ref()
            else {
                return None;
            };
            let Some(Compression::Flat(offsets)) = variable.offsets.as_ref()?.compression.as_ref()
            else {
                return None;
            };
            if layout.rep_compression.is_some()
                || layout.def_compression.is_some()
                || layout.dictionary.is_some()
                || layout.num_buffers != 1
                || layout.num_items != page.num_rows
                || layout.repetition_index_depth != 0
                || layout.layers != [RepDefLayer::RepdefAllValidItem as i32]
                || offsets.bits_per_value != 32
                || offsets.data.is_some()
                || variable.values.is_some()
            {
                return None;
            }
            let &[(mi, mn), (di, dn)] = page.buffer_offsets_and_sizes.as_ref() else {
                return None;
            };
            if di.checked_add(dn)? > footer.column_meta_start
                || mi.checked_add(mn)? > footer.column_meta_start
            {
                return None;
            }
            let index = tail.range(mi, mn)?;
            let data = tail.range(di, dn)?;
            let page_rows = usize::try_from(page.num_rows).ok()?;
            count = count.checked_add(page_rows)?;
            if count > rows {
                return None;
            }
            match check_offsets(&index, &data, page_rows, layout.has_large_chunk, limit) {
                Some(true) => {}
                other => return other,
            }
        }
        (count == rows).then_some(true)
    }
}

// Flat32 stores all offsets relative to the start of its single value buffer.
// Decode the supported subset of the MiniBlock grammar in-place. Never retain
// the underlying suffix or construct a value array.
fn check_offsets(
    index: &[u8],
    data: &[u8],
    rows: usize,
    large: bool,
    limit: usize,
) -> Option<bool> {
    let word_size = if large { 4 } else { 2 };
    if index.is_empty() || !index.len().is_multiple_of(word_size) {
        return None;
    }
    let le = |bytes: &[u8]| match bytes {
        [a, b] => Some(u16::from_le_bytes([*a, *b]) as usize),
        [a, b, c, d] => Some(u32::from_le_bytes([*a, *b, *c, *d]) as usize),
        _ => None,
    };
    let mut remaining = rows;
    let mut chunks = data;
    let mut words = index.chunks_exact(word_size).peekable();
    while let Some(word) = words.next() {
        let word = le(word)?;
        let log = word & 15;
        let num_values = if words.peek().is_some() {
            if log == 0 {
                return None;
            }
            1usize << log
        } else {
            if log != 0 && 1usize << log != remaining {
                return None;
            }
            remaining
        };
        if num_values == 0 {
            return None;
        }
        remaining = remaining.checked_sub(num_values)?;
        let chunk_bytes = ((word >> 4) + 1).checked_mul(8)?;
        let (chunk, rest) = chunks.split_at_checked(chunk_bytes)?;
        chunks = rest;
        let payload_len = le(chunk.get(2..2 + word_size)?)?;
        let payload = chunk.get(8..8usize.checked_add(payload_len)?)?;
        let offset_len = num_values.checked_add(1)?.checked_mul(4)?;
        let (offsets, _) = payload.get(..offset_len)?.as_chunks::<4>();
        let (first, offsets) = offsets.split_first()?;
        let mut prev = u32::from_le_bytes(*first) as usize;
        if prev != offset_len {
            return None;
        }
        for bytes in offsets {
            let next = u32::from_le_bytes(*bytes) as usize;
            if next > payload.len() {
                return None;
            }
            if next.checked_sub(prev)? > limit {
                return Some(false);
            }
            prev = next;
        }
        if payload.len() - prev >= 8 {
            return None;
        }
    }
    (remaining == 0 && chunks.is_empty()).then_some(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[rstest::rstest]
    #[tokio::test]
    async fn observed_width_agrees_with_decoded_strings(
        #[values(ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_2)]
        version: ConcreteFileVersion,
        #[values("miniblock", "fullzip")] layout: &str,
    ) {
        use crate::{
            testing::{FsFixture, test_cache, write_lance_file},
            writer::FileWriterOptions,
        };
        use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, StringArray};
        use arrow_schema::{DataType, Field as ArrowField};
        use futures::TryStreamExt;
        use lance_encoding::constants::{COMPRESSION_META_KEY, STRUCTURAL_ENCODING_META_KEY};
        use lance_io::{
            scheduler::{ScanScheduler, SchedulerConfig},
            utils::CachedFileSize,
        };
        use std::{collections::HashMap, sync::OnceLock};

        let fs = FsFixture::default();
        let limits = [12_usize, 13];
        let field = ArrowField::new("text", DataType::Utf8, false).with_metadata(HashMap::from([
            (STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned()),
            (COMPRESSION_META_KEY.to_owned(), "none".to_owned()),
        ]));
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let mut values: Vec<String> = (0..2000).map(|i| format!("row-{i:08}")).collect();
        // All ordinary values fit exactly at 12 bytes. Only the final value
        // exceeds that bound, in a different chunk from the first row.
        values.last_mut().unwrap().push('x');
        let strings = StringArray::from_iter_values(&values);
        let input =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(strings) as ArrayRef]).unwrap();
        let written = write_lance_file(
            RecordBatchIterator::new([Ok(input)], schema),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;
        let (field_id, column) = written.field_id_mapping[0];

        let seen = Arc::new(OnceLock::new());
        let observed = seen.clone();
        let scheduler = ScanScheduler::new_with_file_tail_observer(
            fs.object_store.clone(),
            SchedulerConfig::default_for_testing(),
            Arc::new(move |_, len, bytes| {
                observed.get_or_init(|| (len, bytes.clone()));
            }),
        );
        let file = scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap()
            .with_metadata_read_size(64 * 1024)
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let (file_len, tail) = seen.get().expect("ordinary file open must read its footer");
        let batches: Vec<_> = reader
            .read_stream(
                ReadBatchParams::RangeFull,
                256,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let decoded: Vec<&str> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
                    .iter()
                    .flatten()
            })
            .collect();
        assert_eq!(decoded, values);
        let check = |bytes: &Bytes, limit| {
            FileReader::utf8_width_from_tail(
                bytes,
                *file_len,
                field_id as i32,
                column,
                decoded.len(),
                limit,
            )
        };
        for limit in limits {
            let expected =
                (layout == "miniblock").then(|| decoded.iter().all(|value| value.len() <= limit));
            assert_eq!(check(tail, limit), expected);
        }
        if layout == "miniblock" {
            // Keep the real footer and column metadata, but remove one byte
            // required to verify the first page.
            let page = &reader.metadata().column_infos[column as usize].page_infos[0];
            let first_buffer = page
                .buffer_offsets_and_sizes
                .iter()
                .map(|(start, _)| *start)
                .min()
                .unwrap();
            let captured_start = *file_len - tail.len() as u64;
            let incomplete = tail.slice((first_buffer - captured_start + 1) as usize..);
            assert_eq!(check(&incomplete, 13), None);
        }
    }

    #[test]
    fn complete_raw_offsets_are_required() {
        // One small final chunk, two rows of twelve bytes each.
        let mut data = vec![0; 48];
        data[2..4].copy_from_slice(&36_u16.to_le_bytes());
        for (i, offset) in [12_u32, 24, 36].into_iter().enumerate() {
            data[8 + 4 * i..12 + 4 * i].copy_from_slice(&offset.to_le_bytes());
        }
        let index = 0x51_u16.to_le_bytes();
        assert_eq!(check_offsets(&index, &data, 2, false, 12), Some(true));
        assert_eq!(check_offsets(&index, &data[..40], 2, false, 12), None);
        assert_eq!(check_offsets(&[], &data, 2, false, 12), None);
        data[12] = 25;
        assert_eq!(check_offsets(&index, &data, 2, false, 12), Some(false));
        data[12] = 11;
        assert_eq!(check_offsets(&index, &data, 2, false, 12), None);
    }
}
