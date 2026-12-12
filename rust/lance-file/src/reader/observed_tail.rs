// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance_core::datatypes::FieldId;
use lance_encoding::encodings::logical::primitive::MiniBlockScheduler;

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
        field_id: FieldId,
        column: u32,
        rows: usize,
        limit: usize,
    ) -> Option<bool> {
        if !field_id.is_schema() || rows == 0 || rows > bytes.len() / 4 {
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
        let version = match footer.minor_version {
            1 => ConcreteFileVersion::V2_1,
            2 => ConcreteFileVersion::V2_2,
            _ => return None,
        };
        let (file_rows, schema) =
            Self::decode_schema(tail.range(schema.position, schema.size)?, version).ok()?;
        let field = schema.field_by_id(field_id)?;
        if super::structural::field_id_to_column_index(&schema).get(&field_id) != Some(&column) {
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
            match MiniBlockScheduler::binary_widths_from_buffers(page, index, data, limit) {
                Some(true) => {}
                other => return other,
            }
        }
        (count == rows).then_some(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[rstest::rstest]
    #[case::short("miniblock", false, 2)]
    #[case::one_long("miniblock", true, 2)]
    #[case::unsupported("fullzip", false, 2)]
    #[case::row_lineage("miniblock", false, -3)]
    #[tokio::test]
    async fn observed_width_agrees_with_decoded_strings(
        #[values(ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_2)]
        version: ConcreteFileVersion,
        #[case] layout: &str,
        #[case] has_long_value: bool,
        #[case] field_id: i32,
    ) {
        use crate::{
            testing::{FsFixture, test_cache},
            writer::FileWriterOptions,
        };
        use arrow_array::{Int32Array, Int64Array, RecordBatch, StringArray};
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
        let field_name = if field_id < 0 {
            lance_core::ROW_ID
        } else {
            "text"
        };
        let field =
            ArrowField::new(field_name, DataType::Utf8, false).with_metadata(HashMap::from([
                (STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned()),
                (COMPRESSION_META_KEY.to_owned(), "none".to_owned()),
            ]));
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("bucket", DataType::Int32, false),
            field,
        ]));
        let mut values: Vec<String> = (0..2000).map(|i| format!("row-{i:08}")).collect();
        if has_long_value {
            values.last_mut().unwrap().push('x');
        }
        let input = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(0..2000)),
                Arc::new(Int32Array::from_iter_values((0..2000).map(|id| id % 100))),
                Arc::new(StringArray::from_iter_values(&values)),
            ],
        )
        .unwrap();
        let writer = fs.object_store.create(&fs.tmp_path).await.unwrap();
        let mut file_schema = Schema::try_from(schema.as_ref()).unwrap();
        file_schema.fields[2].id = FieldId::from(field_id);
        let mut writer =
            versions::create_writer(version, writer, file_schema, FileWriterOptions::default())
                .unwrap();
        // Other data precedes this projection, so the reader captures a real
        // suffix even when all three projected columns are very compact.
        writer
            .add_global_buffer(Bytes::from(vec![0; 64 * 1024]))
            .await
            .unwrap();
        writer.write_batch(&input).await.unwrap();
        let (field_id, column) = writer.field_id_to_column_indices()[2];
        writer.finish().await.unwrap();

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
        assert_eq!(tail.len(), 64 * 1024);
        assert!(*file_len > tail.len() as u64);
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
                    .column(2)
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
                field_id,
                column,
                decoded.len(),
                limit,
            )
        };
        // A consumer can group the whole three-column take only with a positive
        // width certificate. Partial and unsupported observations keep rank order.
        let group_take = check(tail, 12) == Some(true);
        assert_eq!(
            group_take,
            field_id.is_schema() && layout == "miniblock" && !has_long_value
        );
        for limit in limits {
            let expected = (field_id.is_schema() && layout == "miniblock")
                .then(|| decoded.iter().all(|value| value.len() <= limit));
            assert_eq!(check(tail, limit), expected);
        }
        if layout == "miniblock" {
            // Keep the real footer and column metadata, but remove one byte
            // required to verify the first page.
            let page = &reader.metadata().column_infos[column as usize].page_infos[0];
            assert!(
                page.buffer_offsets_and_sizes[0].1 > 4,
                "expected multiple mini-block chunks"
            );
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
}
