// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Sparse dictionary indices are initialized once; item payloads are read on demand.

use super::*;
use crate::compression::{
    BlockDecompressor, VariableWidthOffsets, create_fixed_width_block_decompressor,
    field_metadata_params,
};
use crate::data::DictionaryDataBlock;
use crate::decoder::VariablePageDecodePlan;
use crate::encodings::physical::checked_fixed_values;
use crate::encodings::physical::sequence::{BlockCost, select_block_codec};
use lance_core::cache::WeakLanceCache;
use lance_core::utils::tokio::spawn_cpu;
use std::sync::{OnceLock, Weak};

pub(in crate::encodings::logical::primitive) fn validate(
    layout: &pb23::IndexedValues,
    field: &Field,
    decompressors: &dyn DecompressionStrategy,
) -> Result<usize> {
    if !matches!(
        field.data_type(),
        DataType::Binary | DataType::LargeBinary | DataType::Utf8 | DataType::LargeUtf8
    ) {
        return Err(Error::invalid_input(
            "Indexed sparse values require a binary or string leaf",
        ));
    }
    let indices = layout
        .indices
        .as_ref()
        .ok_or_else(|| Error::invalid_input("Indexed values are missing index compression"))?;
    create_fixed_width_block_decompressor(indices, 32)?;
    let items = layout
        .items
        .as_ref()
        .ok_or_else(|| Error::invalid_input("Indexed values are missing dictionary items"))?;
    if items.num_items == 0
        || items.num_items != items.num_visible_items
        || items.levels.is_some()
        || !matches!(
            items.addressing,
            Some(pb23::zipped_values::Addressing::BitsPerOffset(32 | 64))
        )
    {
        return Err(Error::invalid_input(
            "Indexed dictionary item count or addressing is invalid",
        ));
    }
    let compression = items
        .compression
        .as_ref()
        .ok_or_else(|| Error::invalid_input("Indexed dictionary item compression is missing"))?;
    decompressors.create_variable_per_value_decompressor(compression)?;
    Ok(3)
}

pub(super) fn encode(
    ctx: &PrimitiveEncodeContext,
    indices: DataBlock,
    items: DataBlock,
    compression: &dyn CompressionStrategy,
    row_number: u64,
) -> Result<(pb23::value_plane::Codec, Vec<LanceBuffer>)> {
    let DataBlock::FixedWidth(indices) = indices else {
        return Err(Error::internal("Dictionary indices must be fixed-width"));
    };
    let count = usize_from_u64(indices.num_values, "Dictionary index count")?;
    let codec = select_block_codec(
        &indices,
        &[0..count],
        &field_metadata_params(&ctx.field),
        BlockCost::default(),
        false,
    )?;
    let (index_buffer, indices) = codec.compress(indices)?;
    let index_buffer = index_buffer.unwrap_or_else(|| LanceBuffer::from(Vec::new()));
    let num_items = items.num_values();
    let field = PrimitiveStructuralEncoder::build_dict_values_compressor_field(&ctx.field)?;
    let encoded = PrimitiveStructuralEncoder::encode_full_zip(
        ctx.column_idx,
        &field,
        compression,
        items,
        SerializedRepDefs::new(None, None, vec![DefinitionInterpretation::AllValidItem]),
        row_number,
        num_items,
    )?;
    let PageEncoding::Structural(layout) = encoded.description else {
        return Err(Error::internal(
            "Dictionary item encoder returned non-structural metadata",
        ));
    };
    let planar = crate::format::planar::from_dense_execution(*layout)?;
    let Some(pb23::ValuePlane {
        codec: Some(pb23::value_plane::Codec::Zipped(mut items)),
    }) = planar.values
    else {
        return Err(Error::internal(
            "Dictionary item encoder returned non-zipped values",
        ));
    };
    items.levels = None;
    let mut buffers = vec![index_buffer];
    buffers.extend(encoded.data);
    Ok((
        pb23::value_plane::Codec::Indexed(pb23::IndexedValues {
            indices: Some(indices),
            items: Some(items),
        }),
        buffers,
    ))
}

struct CachedDictionary {
    indices: Arc<[u32]>,
    items: Arc<dyn CachedPageData>,
}
impl DeepSizeOf for CachedDictionary {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.indices.len() * 4 + self.items.deep_size_of_children(context)
    }
}
impl CachedPageData for CachedDictionary {
    fn as_arc_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

pub(super) struct IndexedScheduler {
    indices: Arc<dyn BlockDecompressor>,
    index_range: Range<u64>,
    slots: u64,
    num_items: u64,
    items: FullZipScheduler,
    state: Option<Weak<CachedDictionary>>,
    cache: Option<(WeakLanceCache, Option<usize>)>,
}
impl std::fmt::Debug for IndexedScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndexedScheduler")
            .field("slots", &self.slots)
            .finish_non_exhaustive()
    }
}
impl IndexedScheduler {
    pub(super) fn try_new(
        buffers: &[(u64, u64)],
        priority: u64,
        slots: u64,
        layout: &pb23::IndexedValues,
        field: &Field,
        decompressors: &dyn DecompressionStrategy,
    ) -> Result<Self> {
        if buffers.len() != validate(layout, field, decompressors)? {
            return Err(Error::invalid_input(
                "Indexed dictionary buffer count mismatch",
            ));
        }
        let index_encoding = layout
            .indices
            .as_ref()
            .ok_or_else(|| Error::invalid_input("Missing dictionary indices"))?;
        crate::compression::validate_fixed_width_block_sequence(index_encoding, 32, slots)?;
        let item_layout = layout
            .items
            .as_ref()
            .ok_or_else(|| Error::invalid_input("Missing dictionary items"))?;
        if create_fixed_width_block_decompressor(index_encoding, 32)?.requires_payload()
            != (buffers[0].1 > 0)
        {
            return Err(Error::invalid_input(
                "Dictionary index payload does not match its codec",
            ));
        }
        let count = u64::from(item_layout.num_items) + 1;
        if !buffers[2].1.is_multiple_of(count) || ![1, 2, 4, 8].contains(&(buffers[2].1 / count)) {
            return Err(Error::invalid_input(
                "Dictionary item offset buffer has an invalid length",
            ));
        }
        let mut items = FullZipScheduler::try_new(
            &buffers[1..],
            priority,
            u64::from(item_layout.num_items),
            &item_layout.full_zip(vec![metadata::RepDefLayer::RepdefAllValidItem as i32], None)?,
            decompressors,
        )?;
        items.cache_policy = super::super::fullzip_decode::ZippedCachePolicy::RepIndexOnly;
        Ok(Self {
            indices: Arc::from(create_fixed_width_block_decompressor(index_encoding, 32)?),
            index_range: checked_buffer_range(buffers[0].0, buffers[0].1, "dictionary indices")?,
            slots,
            num_items: u64::from(item_layout.num_items),
            items,
            state: None,
            cache: None,
        })
    }
}
impl StructuralPageScheduler for IndexedScheduler {
    fn set_cache(&mut self, cache: &Arc<LanceCache>) {
        let cap = cache.capacity_bytes();
        self.cache = (cap != Some(0)).then(|| (WeakLanceCache::from(cache.as_ref()), cap));
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + std::mem::size_of_val(self.indices.as_ref())
            + self.items.estimated_size_bytes()
    }

    fn init_layout(&self) -> Result<PageInitialization> {
        let mut ranges = vec![
            self.indices
                .requires_payload()
                .then(|| self.index_range.clone()),
        ];
        ranges.extend(self.items.init_layout()?.buffer_ranges);
        Ok(PageInitialization::new(ranges))
    }
    fn init_from_buffers<'a>(
        &'a mut self,
        buffers: PageInitializationBuffers,
        io: &Arc<dyn EncodingsIo>,
    ) -> BoxFuture<'a, Result<Arc<dyn CachedPageData>>> {
        let io = io.clone();
        let decode_reservation = io.decode_reservation();
        async move {
            let mut buffers = buffers.buffer_slots.into_iter();
            let payload = buffers
                .next()
                .ok_or_else(|| Error::invalid_input("Missing dictionary index slot"))?;
            let decoder = self.indices.clone();
            let slots = self.slots;
            let num_items = self.num_items;
            let indices = spawn_cpu(move || -> Result<Arc<[u32]>> {
                let _decode_reservation = decode_reservation;
                let data = decoder.decompress(
                    payload.map(|bytes| LanceBuffer::from_bytes(bytes, 4)),
                    slots,
                )?;
                let DataBlock::FixedWidth(data) = data else {
                    return Err(Error::invalid_input(
                        "Dictionary indices are not fixed width",
                    ));
                };
                let indices: Arc<[u32]> =
                    Arc::from(checked_fixed_values::<u32>(&data, "Dictionary indices")?.as_ref());
                if indices.iter().any(|&index| u64::from(index) >= num_items) {
                    return Err(Error::invalid_input("Dictionary index exceeds item count"));
                }
                Ok(indices)
            })
            .await?;
            let item_buffers = buffers.collect::<Vec<_>>();
            // Validate the addressing table before passing it to the shared engine.
            let offsets = item_buffers
                .first()
                .and_then(Option::as_ref)
                .ok_or_else(|| Error::invalid_input("Missing dictionary item offsets"))?;
            let count = usize_from_u64(self.num_items + 1, "Dictionary offset count")?;
            let width = offsets.len() / count;
            if ![1, 2, 4, 8].contains(&width) || !offsets.len().is_multiple_of(count) {
                return Err(Error::invalid_input(
                    "Dictionary offset buffer has an invalid length",
                ));
            }
            let mut previous = 0;
            for (i, bytes) in offsets.chunks_exact(width).enumerate() {
                let mut scalar = [0; 8];
                scalar[..width].copy_from_slice(bytes);
                let value = u64::from_le_bytes(scalar);
                if (i == 0 && value != 0) || value < previous || value > self.items.data_buf_size {
                    return Err(Error::invalid_input(
                        "Dictionary item offsets are out of bounds",
                    ));
                }
                previous = value;
            }
            if previous != self.items.data_buf_size {
                return Err(Error::invalid_input(
                    "Dictionary final offset does not match payload size",
                ));
            }
            let items = self
                .items
                .init_from_buffers(
                    PageInitializationBuffers {
                        buffer_slots: item_buffers,
                    },
                    &io,
                )
                .await?;
            Ok(Arc::new(CachedDictionary { indices, items }) as Arc<dyn CachedPageData>)
        }
        .boxed()
    }
    fn try_load(&mut self, state: &Arc<dyn CachedPageData>) -> Result<()> {
        let state = state
            .clone()
            .as_arc_any()
            .downcast::<CachedDictionary>()
            .map_err(|_| Error::invalid_input("Invalid indexed dictionary cache"))?;
        self.items.try_load(&state.items)?;
        self.state = Some(Arc::downgrade(&state));
        Ok(())
    }
    fn schedule_ranges(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
    ) -> Result<Vec<PageLoadTask>> {
        let state = self
            .state
            .as_ref()
            .and_then(Weak::upgrade)
            .ok_or_else(|| Error::internal("Dictionary is not initialized"))?;
        let count = validate_slice_ranges(ranges, self.slots, "dictionary slots")?;
        if count == 0 {
            return Ok(vec![]);
        }
        let (indices, item_ranges) = if ranges == [0..self.slots] {
            // A full-page scan already uses the original dictionary domain.
            // Keep its indices and read items contiguously without remapping.
            (state.indices.clone(), vec![0..self.num_items])
        } else {
            let mut indices = Vec::with_capacity(usize_from_u64(count, "dictionary selection")?);
            for range in ranges {
                indices.extend_from_slice(&state.indices[range.start as usize..range.end as usize]);
            }
            let mut selected = indices.clone();
            selected.sort_unstable();
            selected.dedup();
            let item_ranges = selected
                .iter()
                .map(|&index| u64::from(index)..u64::from(index) + 1)
                .collect::<Vec<_>>();
            for index in &mut indices {
                *index = selected
                    .binary_search(index)
                    .map_err(|_| Error::internal("Dictionary selection lost an index"))?
                    as u32;
            }
            (Arc::from(indices), item_ranges)
        };
        // Reuse zipped range coalescing; duplicate requested items are loaded once.
        let cached_io;
        let item_io = if ranges != [0..self.slots] {
            if let Some((cache, capacity_bytes)) = &self.cache {
                cached_io = Arc::new(DictionaryItemsIo {
                    inner: io.clone(),
                    cache: cache.clone(),
                    capacity_bytes: *capacity_bytes,
                }) as Arc<dyn EncodingsIo>;
                &cached_io
            } else {
                io
            }
        } else {
            io
        };
        let decode_reservation = item_io.decode_reservation();
        let tasks = self.items.schedule_ranges(&item_ranges, item_io)?;
        Ok(vec![PageLoadTask {
            num_rows: count,
            decoder_fut: async move {
                let mut decoders = Vec::with_capacity(tasks.len());
                for task in tasks {
                    decoders.push((task.decoder_fut.await?, task.num_rows));
                }
                let items = spawn_cpu(move || -> Result<DataBlock> {
                    let _decode_reservation = decode_reservation;
                    let mut decoders = decoders.into_iter();
                    let Some((mut first_decoder, first_count)) = decoders.next() else {
                        return Ok(DataBlock::AllNull(crate::data::AllNullDataBlock {
                            num_values: 0,
                        }));
                    };
                    let first = first_decoder.drain(first_count)?.decode()?.data;
                    if decoders.len() == 0 {
                        return Ok(first);
                    }
                    let estimated_bytes =
                        first.data_size().saturating_mul(decoders.len() as u64 + 1);
                    let mut builder = DataBlockBuilder::with_capacity_estimate(estimated_bytes);
                    builder.append(&first, 0..first.num_values())?;
                    for (mut decoder, count) in decoders {
                        let data = decoder.drain(count)?.decode()?.data;
                        builder.append(&data, 0..data.num_values())?;
                    }
                    Ok(builder.finish())
                })
                .await?;
                Ok(Box::new(IndexedDecoder {
                    indices,
                    offset: 0,
                    items: items.into_shared_dictionary(),
                    max_value_length: OnceLock::new(),
                }) as Box<dyn StructuralPageDecoder>)
            }
            .boxed(),
        }])
    }
}

#[derive(Debug)]
struct IndexedDecoder {
    indices: Arc<[u32]>,
    offset: usize,
    items: Arc<DataBlock>,
    max_value_length: OnceLock<Option<u64>>,
}
impl StructuralPageDecoder for IndexedDecoder {
    fn num_rows(&self) -> u64 {
        self.indices.len() as u64
    }

    fn decoded_expanded_bytes(&self, count: u64) -> Result<u64> {
        if count > (self.indices.len() - self.offset) as u64 {
            return Err(Error::invalid_input(
                "Dictionary byte planning exceeds selected rows",
            ));
        }
        if count == 0 {
            return Ok(0);
        }
        let DataBlock::VariableWidth(items) = self.items.as_ref() else {
            return Err(Error::not_supported(
                "Indexed dictionary byte planning requires variable-width values",
            ));
        };
        // The loaded dictionary is immutable, including after a partial drain.
        let max_length = self
            .max_value_length
            .get_or_init(|| items.max_value_length())
            .ok_or_else(|| Error::not_supported("Cannot bound indexed dictionary value lengths"))?;
        let offsets = count
            .checked_add(1)
            .and_then(|n| n.checked_mul(u64::from(items.bits_per_offset / 8)));
        count
            .checked_mul(max_length)
            .and_then(|bytes| bytes.checked_add(offsets?))
            .ok_or_else(|| Error::not_supported("Indexed dictionary byte count overflowed u64"))
    }

    fn drain(&mut self, count: u64) -> Result<Box<dyn DecodePageTask>> {
        let end = self
            .offset
            .checked_add(usize_from_u64(count, "Dictionary drain")?)
            .filter(|&end| end <= self.indices.len())
            .ok_or_else(|| Error::invalid_input("Dictionary drain exceeds selected rows"))?;
        let range = self.offset..end;
        self.offset = end;
        Ok(Box::new(IndexedTask {
            indices: self.indices.clone(),
            range,
            items: self.items.clone(),
        }))
    }
}
#[derive(Debug)]
struct IndexedTask {
    indices: Arc<[u32]>,
    range: Range<usize>,
    items: Arc<DataBlock>,
}
impl IndexedTask {
    fn selected_indices(&self) -> &[u32] {
        &self.indices[self.range.clone()]
    }
}
impl DecodePageTask for IndexedTask {
    fn decode(self: Box<Self>) -> Result<DecodedPage> {
        let selected = self.selected_indices();
        let count = selected.len() as u64;
        let indices = LanceBuffer::reinterpret_vec(selected.to_vec());
        Ok(DecodedPage {
            data: DataBlock::Dictionary(DictionaryDataBlock::from_parts(
                FixedWidthDataBlock {
                    data: indices,
                    bits_per_value: 32,
                    num_values: count,
                    block_info: BlockInfo::new(),
                },
                self.items.as_ref().clone(),
            )),
            repdef: RepDefUnraveler::new(
                None,
                None,
                Arc::new([DefinitionInterpretation::AllValidItem]),
                count,
            ),
        })
    }

    fn variable_decode_plan(&self) -> Option<VariablePageDecodePlan> {
        let DataBlock::VariableWidth(dictionary) = self.items.as_ref() else {
            return None;
        };
        let selected = self.selected_indices();
        let decompressed_bytes = dictionary.selected_data_len(selected)?;
        Some(VariablePageDecodePlan {
            num_values: selected.len() as u64,
            decompressed_bytes,
            bits_per_offset: dictionary.bits_per_offset,
        })
    }

    fn decode_variable_into(
        self: Box<Self>,
        out_data: &mut Vec<u8>,
        out_offsets: &mut VariableWidthOffsets,
    ) -> Result<RepDefUnraveler> {
        let DataBlock::VariableWidth(dictionary) = self.items.as_ref() else {
            return Err(Error::internal(
                "Cannot bridge non-variable-width indexed dictionary values",
            ));
        };
        let selected = self.selected_indices();
        dictionary.append_selected_variable(selected, out_data, out_offsets)?;
        Ok(RepDefUnraveler::new(
            None,
            None,
            Arc::new([DefinitionInterpretation::AllValidItem]),
            selected.len() as u64,
        ))
    }
}

// Item bytes share the reader's capacity and eviction policy. Keys are physical
// ranges within its file namespace, so entries can be reused across selections.
#[derive(Debug)]
struct DictionaryItemsIo {
    inner: Arc<dyn EncodingsIo>,
    cache: WeakLanceCache,
    capacity_bytes: Option<usize>,
}

struct DictionaryItemBytes(Bytes);

impl DeepSizeOf for DictionaryItemBytes {
    fn deep_size_of_children(&self, _: &mut Context) -> usize {
        self.0.len()
    }
}

struct DictionaryItemKey(Range<u64>);

impl CacheKey for DictionaryItemKey {
    type ValueType = DictionaryItemBytes;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("{}:{}", self.0.start, self.0.end).into()
    }

    fn type_name() -> &'static str {
        "IndexedDictionaryItemBytes"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.encoding.indexed-dictionary-item", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.0.start);
        builder.write_u64(self.0.end);
    }
}

impl EncodingsIo for DictionaryItemsIo {
    fn has_payload_read_budget(&self) -> bool {
        self.inner.has_payload_read_budget()
    }

    fn supports_whole_page_reads(&self) -> bool {
        self.inner.supports_whole_page_reads()
    }

    fn max_iop_size(&self) -> Option<u64> {
        self.inner.max_iop_size()
    }

    fn decode_reservation(&self) -> Option<Arc<dyn Send + Sync>> {
        self.inner.decode_reservation()
    }

    fn with_decode_budget(&self, bytes: u64) -> Result<Option<Arc<dyn EncodingsIo>>> {
        Ok(self.inner.with_decode_budget(bytes)?.map(|inner| {
            Arc::new(Self {
                inner,
                cache: self.cache.clone(),
                capacity_bytes: self.capacity_bytes,
            }) as Arc<dyn EncodingsIo>
        }))
    }

    fn scoped_io_stats(&self) -> Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>> {
        self.inner.scoped_io_stats()
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        let cache = self.cache.clone();
        let capacity_bytes = self.capacity_bytes;
        let io = self.inner.clone();
        // Cache lookup is asynchronous, but reads must start during scheduling.
        // Waiting for a decoder to poll this future serializes sibling pages.
        lance_core::utils::tokio::spawn(async move {
            let mut output = vec![None; ranges.len()];
            let mut misses = Vec::new();
            for (position, range) in ranges.into_iter().enumerate() {
                let key = DictionaryItemKey(range);
                if let Some(value) = cache.get_with_key(&key).await {
                    output[position] = Some(value.0.clone());
                } else {
                    misses.push((position, key));
                }
            }
            if !misses.is_empty() {
                let ranges = misses.iter().map(|(_, key)| key.0.clone()).collect();
                let loaded = io.submit_request(ranges, priority).await?;
                if loaded.len() != misses.len() {
                    return Err(Error::internal("Dictionary item read count mismatch"));
                }
                for ((position, key), bytes) in misses.into_iter().zip(loaded) {
                    // Coalesced reads may share a much larger allocation. Cache
                    // an owned item so its accounted size matches retained memory.
                    if !io.has_payload_read_budget()
                        && capacity_bytes.is_none_or(|capacity| bytes.len() < capacity)
                    {
                        let value = Arc::new(DictionaryItemBytes(Bytes::copy_from_slice(&bytes)));
                        cache.insert_with_key(&key, value).await;
                    }
                    output[position] = Some(bytes);
                }
            }
            output
                .into_iter()
                .map(|bytes| bytes.ok_or_else(|| Error::internal("Missing dictionary item read")))
                .collect()
        })
        .map(|result| result.map_err(Error::from).and_then(|result| result))
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::StringArray;

    #[rstest::rstest]
    #[case::utf8(DataType::Utf8, 4)]
    #[case::large_utf8(DataType::LargeUtf8, 8)]
    fn expanded_bytes_do_not_consume_indices(#[case] data_type: DataType, #[case] width: u64) {
        let array =
            arrow_cast::cast(&StringArray::from(vec!["", "abc", "longest"]), &data_type).unwrap();
        let mut decoder = IndexedDecoder {
            indices: Arc::from([2, 0, 1, 2]),
            offset: 0,
            items: Arc::new(DataBlock::from_decoded_array(array)),
            max_value_length: OnceLock::new(),
        };
        assert_eq!(decoder.decoded_expanded_bytes(0).unwrap(), 0);
        assert!(decoder.max_value_length.get().is_none());
        for _ in 0..2 {
            assert_eq!(decoder.decoded_expanded_bytes(1).unwrap(), 7 + 2 * width);
            assert_eq!(
                decoder.decoded_expanded_bytes(4).unwrap(),
                4 * 7 + 5 * width
            );
        }
        assert_eq!(decoder.max_value_length.get(), Some(&Some(7)));
        assert!(matches!(
            decoder.decoded_bytes(1),
            Err(Error::NotSupported { .. })
        ));
        for expected in [["longest", ""], ["abc", "longest"]] {
            assert_eq!(
                decoder.decoded_expanded_bytes(2).unwrap(),
                2 * 7 + 3 * width
            );
            let decoded = decoder.drain(2).unwrap().decode().unwrap();
            let actual = make_array(decoded.data.into_arrow(data_type.clone(), true).unwrap());
            let expected =
                arrow_cast::cast(&StringArray::from(expected.to_vec()), &data_type).unwrap();
            assert_eq!(actual.as_ref(), expected.as_ref());
        }
        assert_eq!(decoder.decoded_expanded_bytes(0).unwrap(), 0);
        for rows in [1, u64::MAX] {
            assert!(matches!(
                decoder.decoded_expanded_bytes(rows),
                Err(Error::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn expanded_bytes_decline_invalid_dictionary_offsets() {
        let mut items = DataBlock::from_decoded_array(Arc::new(StringArray::from(vec!["value"])));
        let DataBlock::VariableWidth(values) = &mut items else {
            unreachable!()
        };
        values.offsets = LanceBuffer::reinterpret_vec(vec![0_u32, 6]);
        let decoder = IndexedDecoder {
            indices: Arc::from([0]),
            offset: 0,
            items: Arc::new(items),
            max_value_length: OnceLock::new(),
        };
        for _ in 0..2 {
            assert!(matches!(
                decoder.decoded_expanded_bytes(1),
                Err(Error::NotSupported { .. })
            ));
        }
        assert_eq!(decoder.max_value_length.get(), Some(&None));
        let unsupported = IndexedDecoder {
            items: Arc::new(DataBlock::AllNull(crate::data::AllNullDataBlock {
                num_values: 1,
            })),
            ..decoder
        };
        assert!(matches!(
            unsupported.decoded_expanded_bytes(1),
            Err(Error::NotSupported { .. })
        ));
    }

    #[test]
    fn dictionary_items_io_forwards_payload_and_decode_budget_capabilities() {
        #[derive(Debug)]
        struct AdmittedIo(Arc<()>);

        impl EncodingsIo for AdmittedIo {
            fn has_payload_read_budget(&self) -> bool {
                true
            }

            fn decode_reservation(&self) -> Option<Arc<dyn Send + Sync>> {
                Some(self.0.clone())
            }

            fn with_decode_budget(&self, _bytes: u64) -> Result<Option<Arc<dyn EncodingsIo>>> {
                Ok(Some(Arc::new(Self(self.0.clone()))))
            }

            fn submit_request(
                &self,
                _: Vec<Range<u64>>,
                _: u64,
            ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
                unreachable!()
            }
        }

        let lease = Arc::new(());
        let weak = Arc::downgrade(&lease);
        let cache = LanceCache::with_capacity(1024);
        let items_io: Arc<dyn EncodingsIo> = Arc::new(DictionaryItemsIo {
            inner: Arc::new(AdmittedIo(lease)),
            cache: WeakLanceCache::from(&cache),
            capacity_bytes: Some(1024),
        });
        let ctx = crate::decoder::SchedulerContext::new(items_io, Arc::new(LanceCache::no_cache()));
        assert!(ctx.io().has_payload_read_budget());
        let held = ctx.io().decode_reservation().expect("decode reservation");
        let rebudgeted = ctx
            .io()
            .with_decode_budget(128)
            .unwrap()
            .expect("with_decode_budget");
        assert!(rebudgeted.has_payload_read_budget());
        drop((rebudgeted, ctx));
        assert!(weak.upgrade().is_some());
        drop(held);
        assert!(weak.upgrade().is_none());
    }
}
