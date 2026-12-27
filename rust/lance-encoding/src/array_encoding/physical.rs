// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_schema::DataType;
use lance_arrow::DataTypeExt;

use crate::{
    array_encoding::{
        physical::{
            basic::BasicPageScheduler, binary::BinaryPageScheduler, bitmap::DenseBitmapScheduler,
            dictionary::DictionaryPageScheduler, fixed_size_list::FixedListScheduler,
            fsst::FsstPageScheduler, packed_struct::PackedStructPageScheduler,
            value::ValuePageScheduler,
        },
        v20_budget::{V20BudgetConfig, V20CodecMemoryPool, V20PageCacheHandles},
    },
    buffer::LanceBuffer,
    decoder::{PageBuffers, PageScheduler},
    encodings::physical::{
        block::{CompressionConfig, CompressionScheme},
        fsst::{ParsedFsstDecompressor, parse_fsst_symbol_table},
    },
    format::pb::{self, PackedStruct},
};

pub mod basic;
pub mod binary;
pub mod bitmap;
#[cfg(feature = "bitpacking")]
pub mod bitpack;
pub mod block;
pub mod dictionary;
pub mod fixed_size_binary;
pub mod fixed_size_list;
pub mod fsst;
pub mod packed_struct;
pub mod value;

// Translate a protobuf buffer description into a position in the file.  This could be a page
// buffer, a column buffer, or a file buffer.
fn get_buffer(buffer_desc: &pb::Buffer, buffers: &PageBuffers) -> (u64, u64) {
    let index = buffer_desc.buffer_index as usize;

    match pb::buffer::BufferType::try_from(buffer_desc.buffer_type).unwrap() {
        pb::buffer::BufferType::Page => buffers.positions_and_sizes[index],
        pb::buffer::BufferType::Column => buffers.column_buffers.positions_and_sizes[index],
        pb::buffer::BufferType::File => {
            buffers.column_buffers.file_buffers.positions_and_sizes[index]
        }
    }
}

/// Convert a protobuf buffer encoding into a physical page scheduler
#[cfg(test)]
fn get_buffer_decoder(encoding: &pb::Flat, buffers: &PageBuffers) -> Box<dyn PageScheduler> {
    let mut ignored = V20PageCacheHandles::default();
    get_buffer_decoder_with_budget(encoding, buffers, None, None, &mut ignored)
}

fn get_buffer_decoder_with_budget(
    encoding: &pb::Flat,
    buffers: &PageBuffers,
    v20_budget: Option<V20BudgetConfig>,
    codec_pool: Option<&Arc<V20CodecMemoryPool>>,
    page_caches: &mut V20PageCacheHandles,
) -> Box<dyn PageScheduler> {
    let (buffer_offset, buffer_size) = get_buffer(encoding.buffer.as_ref().unwrap(), buffers);
    let compression_config: CompressionConfig = match encoding.compression.as_ref() {
        None => CompressionConfig::new(CompressionScheme::None, None),
        Some(compression) => CompressionConfig::new(
            compression.scheme.as_str().parse().unwrap(),
            compression.level,
        ),
    };
    match encoding.bits_per_value {
        1 => Box::new(DenseBitmapScheduler::new(buffer_offset)),
        bits_per_value => {
            if bits_per_value % 8 != 0 {
                todo!(
                    "bits_per_value ({}) that is not a multiple of 8",
                    bits_per_value
                );
            }
            let scheduler = ValuePageScheduler::new(
                bits_per_value / 8,
                buffer_offset,
                buffer_size,
                compression_config,
            )
            .with_v20_budget(v20_budget, codec_pool.cloned());
            if let Some(handle) = scheduler.lz4_cache_handle() {
                page_caches.lz4.push(handle);
            }
            if let Some(handle) = scheduler.zstd_cursor_handle() {
                page_caches.zstd.push(handle);
            }
            Box::new(scheduler)
        }
    }
}

#[cfg(feature = "bitpacking")]
fn get_bitpacked_buffer_decoder(
    encoding: &pb::Bitpacked,
    buffers: &PageBuffers,
) -> Box<dyn PageScheduler> {
    let (buffer_offset, _buffer_size) = get_buffer(encoding.buffer.as_ref().unwrap(), buffers);

    Box::new(bitpack::BitpackedScheduler::new(
        encoding.compressed_bits_per_value,
        encoding.uncompressed_bits_per_value,
        buffer_offset,
        encoding.signed,
    ))
}

#[cfg(feature = "bitpacking")]
fn get_bitpacked_for_non_neg_buffer_decoder(
    encoding: &pb::BitpackedForNonNeg,
    buffers: &PageBuffers,
) -> Box<dyn PageScheduler> {
    let (buffer_offset, _buffer_size) = get_buffer(encoding.buffer.as_ref().unwrap(), buffers);

    Box::new(bitpack::BitpackedForNonNegScheduler::new(
        encoding.compressed_bits_per_value,
        encoding.uncompressed_bits_per_value,
        buffer_offset,
    ))
}

fn decoder_from_packed_struct(
    packed_struct: &PackedStruct,
    buffers: &PageBuffers,
    data_type: &DataType,
    v20_budget: Option<V20BudgetConfig>,
    codec_pool: Option<&Arc<V20CodecMemoryPool>>,
    page_caches: &mut V20PageCacheHandles,
) -> Box<dyn PageScheduler> {
    let inner_encodings = &packed_struct.inner;
    let fields = match data_type {
        DataType::Struct(fields) => Some(fields),
        _ => None,
    }
    .unwrap();

    let inner_datatypes = fields
        .iter()
        .map(|field| field.data_type())
        .collect::<Vec<_>>();

    // A projection can ask for only some children, but every packed row holds
    // all stored children, so the requested ones cannot be found by width alone.
    let layout_mismatch = !packed_children_match(fields, inner_encodings);
    let num_inner = if layout_mismatch { 0 } else { fields.len() };
    let mut inner_schedulers = Vec::with_capacity(num_inner);
    for i in 0..num_inner {
        let inner_encoding = &inner_encodings[i];
        let inner_datatype = inner_datatypes[i];
        let inner_scheduler = decoder_from_array_encoding_boxed_with_caches(
            inner_encoding,
            buffers,
            inner_datatype,
            v20_budget,
            codec_pool,
            page_caches,
        );
        inner_schedulers.push(inner_scheduler);
    }

    let packed_buffer = packed_struct.buffer.as_ref().unwrap();
    let (buffer_offset, _) = get_buffer(packed_buffer, buffers);

    Box::new(
        PackedStructPageScheduler::new(inner_schedulers, data_type.clone(), buffer_offset)
            .with_layout_mismatch(layout_mismatch),
    )
}

/// Whether `fields` are exactly the children stored in a packed struct page,
/// including the children of nested structs.
fn packed_children_match(fields: &arrow_schema::Fields, inner: &[pb::ArrayEncoding]) -> bool {
    fields.len() == inner.len()
        && fields
            .iter()
            .zip(inner)
            .all(|(field, encoding)| match field.data_type() {
                DataType::Struct(children) => matches!(
                    &encoding.array_encoding,
                    Some(pb::array_encoding::ArrayEncoding::PackedStruct(packed))
                        if packed_children_match(children, &packed.inner)
                ),
                _ => true,
            })
}

/// Static lower bound on retained memory (in bytes) when an encoding is scheduled
/// eagerly across its full page (e.g. a V2.0 `Dictionary` page whose
/// `DictionaryPageScheduler` always materializes all `num_dictionary_items` values
/// up front). Computed solely from protobuf metadata and `PageBuffers` (zero I/O).
///
/// Returns `(retained_bytes_lower_bound, has_dictionary, fixed_byte_width)` and appends
/// any compressed `(CompressionScheme, buffer_offset, buffer_size)` descriptors into
/// `compressed_buffers` so explicit-pool admission can peek their tiny headers (4 B LZ4 /
/// 8–26 B Zstd) before scheduling payload I/O.
fn inspect_other_encoding(
    encoding: &pb::ArrayEncoding,
    buffers: &PageBuffers,
    compressed_buffers: &mut Vec<(CompressionScheme, u64, u64)>,
) -> (u64, bool, Option<u64>) {
    match encoding.array_encoding.as_ref().unwrap() {
        pb::array_encoding::ArrayEncoding::Flat(flat) => {
            let (offset, size) = get_buffer(flat.buffer.as_ref().unwrap(), buffers);
            if let Some(compression) = flat.compression.as_ref()
                && let Ok(scheme) = compression.scheme.as_str().parse::<CompressionScheme>()
                && matches!(scheme, CompressionScheme::Lz4 | CompressionScheme::Zstd)
                && size > 0
            {
                compressed_buffers.push((scheme, offset, size));
            }
            (size, false, None)
        }
        pb::array_encoding::ArrayEncoding::Bitpacked(bitpacked) => {
            let (_, size) = get_buffer(bitpacked.buffer.as_ref().unwrap(), buffers);
            (size, false, None)
        }
        pb::array_encoding::ArrayEncoding::BitpackedForNonNeg(bitpacked) => {
            let (_, size) = get_buffer(bitpacked.buffer.as_ref().unwrap(), buffers);
            (size, false, None)
        }
        pb::array_encoding::ArrayEncoding::Nullable(basic) => {
            match basic.nullability.as_ref().unwrap() {
                pb::nullable::Nullability::NoNulls(no_nulls) => inspect_other_encoding(
                    no_nulls.values.as_ref().unwrap(),
                    buffers,
                    compressed_buffers,
                ),
                pb::nullable::Nullability::SomeNulls(some_nulls) => {
                    let (val_bytes, val_dict, val_fsb) = inspect_other_encoding(
                        some_nulls.values.as_ref().unwrap(),
                        buffers,
                        compressed_buffers,
                    );
                    let (null_bytes, null_dict, _) = inspect_other_encoding(
                        some_nulls.validity.as_ref().unwrap(),
                        buffers,
                        compressed_buffers,
                    );
                    (
                        val_bytes.saturating_add(null_bytes),
                        val_dict || null_dict,
                        val_fsb,
                    )
                }
                pb::nullable::Nullability::AllNulls(_) => (0, false, None),
            }
        }
        pb::array_encoding::ArrayEncoding::FixedSizeList(fsl) => {
            let (bytes, has_dict, _) =
                inspect_other_encoding(fsl.items.as_ref().unwrap(), buffers, compressed_buffers);
            (bytes, has_dict, None)
        }
        pb::array_encoding::ArrayEncoding::List(list) => {
            let (bytes, has_dict, _) =
                inspect_other_encoding(list.offsets.as_ref().unwrap(), buffers, compressed_buffers);
            (bytes, has_dict, None)
        }
        pb::array_encoding::ArrayEncoding::Binary(binary) => {
            let (idx_bytes, idx_dict, _) = inspect_other_encoding(
                binary.indices.as_ref().unwrap(),
                buffers,
                compressed_buffers,
            );
            let (val_bytes, val_dict, _) =
                inspect_other_encoding(binary.bytes.as_ref().unwrap(), buffers, compressed_buffers);
            (
                idx_bytes.saturating_add(val_bytes),
                idx_dict || val_dict,
                None,
            )
        }
        pb::array_encoding::ArrayEncoding::Fsst(fsst) => {
            let (inner_bytes, has_dict, _) =
                inspect_other_encoding(fsst.binary.as_ref().unwrap(), buffers, compressed_buffers);
            // FSST symbol expansion is bounded by 8 bytes per input byte.
            (
                inner_bytes
                    .saturating_mul(8)
                    .saturating_add(fsst.symbol_table.len() as u64),
                has_dict,
                None,
            )
        }
        pb::array_encoding::ArrayEncoding::Dictionary(dict) => {
            let (idx_bytes, _, _) =
                inspect_other_encoding(dict.indices.as_ref().unwrap(), buffers, compressed_buffers);
            let (item_bytes, _, _) =
                inspect_other_encoding(dict.items.as_ref().unwrap(), buffers, compressed_buffers);
            (idx_bytes.saturating_add(item_bytes), true, None)
        }
        pb::array_encoding::ArrayEncoding::FixedSizeBinary(fsb) => {
            let (bytes, has_dict, _) =
                inspect_other_encoding(fsb.bytes.as_ref().unwrap(), buffers, compressed_buffers);
            (bytes, has_dict, Some(fsb.byte_width as u64))
        }
        pb::array_encoding::ArrayEncoding::PackedStruct(ps) => {
            let (_, packed_size) = get_buffer(ps.buffer.as_ref().unwrap(), buffers);
            let mut inner_sum = 0u64;
            let mut has_dict = false;
            for inner in &ps.inner {
                let (b, d, _) = inspect_other_encoding(inner, buffers, compressed_buffers);
                inner_sum = inner_sum.saturating_add(b);
                has_dict |= d;
            }
            (packed_size.max(inner_sum), has_dict, None)
        }
        _ => (0, false, None),
    }
}

/// Crate-private scheduler handle preserving concrete `BinaryPageScheduler` (and FSST
/// wrapping `BinaryPageScheduler`) so V2.0 admission can defer payload reads without
/// modifying the public `PageScheduler` trait.
#[derive(Debug)]
pub enum V20PhysicalScheduler {
    Binary(Arc<BinaryPageScheduler>),
    FsstBinary {
        binary: Arc<BinaryPageScheduler>,
        decompressor: Arc<ParsedFsstDecompressor>,
    },
    Other {
        scheduler: Arc<dyn PageScheduler>,
        page_caches: V20PageCacheHandles,
        retained_bytes_lower_bound: u64,
        compressed_buffers: Vec<(CompressionScheme, u64, u64)>,
        has_dictionary: bool,
        fixed_byte_width: Option<u64>,
    },
}

impl V20PhysicalScheduler {
    pub(crate) fn schedule_ranges(
        &self,
        ranges: &[std::ops::Range<u64>],
        scheduler: &Arc<dyn crate::EncodingsIo>,
        top_level_row: u64,
    ) -> futures::future::BoxFuture<
        'static,
        lance_core::Result<Box<dyn crate::decoder::PrimitivePageDecoder>>,
    > {
        use futures::FutureExt;
        match self {
            Self::Binary(b) => b.schedule_ranges(ranges, scheduler, top_level_row),
            Self::FsstBinary {
                binary,
                decompressor,
            } => {
                let inner_fut = binary.schedule_ranges(ranges, scheduler, top_level_row);
                let decompressor = decompressor.clone();
                async move {
                    let inner = inner_fut.await?;
                    Ok(
                        Box::new(crate::array_encoding::physical::fsst::FsstPageDecoder::new(
                            inner,
                            decompressor,
                        )) as Box<dyn crate::decoder::PrimitivePageDecoder>,
                    )
                }
                .boxed()
            }
            Self::Other { scheduler: o, .. } => o.schedule_ranges(ranges, scheduler, top_level_row),
        }
    }
}

/// Convert a protobuf array encoding into a crate-private V2.0 physical scheduler handle,
/// propagating `v20_budget` and `codec_pool` to compressed `ValuePageScheduler`s.
pub fn decoder_from_array_encoding_with_budget(
    encoding: &pb::ArrayEncoding,
    buffers: &PageBuffers,
    data_type: &DataType,
    v20_budget: Option<V20BudgetConfig>,
    codec_pool: Option<&Arc<V20CodecMemoryPool>>,
) -> V20PhysicalScheduler {
    match encoding.array_encoding.as_ref().unwrap() {
        pb::array_encoding::ArrayEncoding::Binary(binary) => {
            let indices_encoding = binary.indices.as_ref().unwrap();
            let bytes_encoding = binary.bytes.as_ref().unwrap();
            let mut page_caches = V20PageCacheHandles::default();

            let indices_scheduler = decoder_from_array_encoding_boxed_with_caches(
                indices_encoding,
                buffers,
                data_type,
                v20_budget,
                codec_pool,
                &mut page_caches,
            );
            let bytes_scheduler = decoder_from_array_encoding_boxed_with_caches(
                bytes_encoding,
                buffers,
                data_type,
                v20_budget,
                codec_pool,
                &mut page_caches,
            );

            let offset_type = match data_type {
                DataType::LargeBinary | DataType::LargeUtf8 => DataType::Int64,
                _ => DataType::Int32,
            };

            V20PhysicalScheduler::Binary(Arc::new(
                BinaryPageScheduler::new(
                    indices_scheduler.into(),
                    bytes_scheduler.into(),
                    offset_type,
                    binary.null_adjustment,
                )
                .with_page_caches(page_caches),
            ))
        }
        pb::array_encoding::ArrayEncoding::Fsst(fsst) => {
            let inner = decoder_from_array_encoding_with_budget(
                fsst.binary.as_ref().unwrap(),
                buffers,
                data_type,
                v20_budget,
                codec_pool,
            );
            match inner {
                V20PhysicalScheduler::Binary(binary) => V20PhysicalScheduler::FsstBinary {
                    binary,
                    decompressor: Arc::new(parse_fsst_symbol_table(fsst.symbol_table.as_ref())),
                },
                _ => {
                    let mut page_caches = V20PageCacheHandles::default();
                    let mut compressed_buffers = Vec::new();
                    let (retained_bytes_lower_bound, has_dictionary, fixed_byte_width) =
                        inspect_other_encoding(encoding, buffers, &mut compressed_buffers);
                    let scheduler = Arc::from(decoder_from_array_encoding_boxed_with_caches(
                        encoding,
                        buffers,
                        data_type,
                        v20_budget,
                        codec_pool,
                        &mut page_caches,
                    ));
                    V20PhysicalScheduler::Other {
                        scheduler,
                        page_caches,
                        retained_bytes_lower_bound,
                        compressed_buffers,
                        has_dictionary,
                        fixed_byte_width,
                    }
                }
            }
        }
        _ => {
            let mut page_caches = V20PageCacheHandles::default();
            let mut compressed_buffers = Vec::new();
            let (retained_bytes_lower_bound, has_dictionary, fixed_byte_width) =
                inspect_other_encoding(encoding, buffers, &mut compressed_buffers);
            let scheduler = Arc::from(decoder_from_array_encoding_boxed_with_caches(
                encoding,
                buffers,
                data_type,
                v20_budget,
                codec_pool,
                &mut page_caches,
            ));
            V20PhysicalScheduler::Other {
                scheduler,
                page_caches,
                retained_bytes_lower_bound,
                compressed_buffers,
                has_dictionary,
                fixed_byte_width,
            }
        }
    }
}

/// Convert a protobuf array encoding into a physical page scheduler
#[allow(dead_code)]
pub fn decoder_from_array_encoding(
    encoding: &pb::ArrayEncoding,
    buffers: &PageBuffers,
    data_type: &DataType,
) -> Box<dyn PageScheduler> {
    let mut ignored = V20PageCacheHandles::default();
    decoder_from_array_encoding_boxed_with_caches(
        encoding,
        buffers,
        data_type,
        None,
        None,
        &mut ignored,
    )
}

fn decoder_from_array_encoding_boxed_with_caches(
    encoding: &pb::ArrayEncoding,
    buffers: &PageBuffers,
    data_type: &DataType,
    v20_budget: Option<V20BudgetConfig>,
    codec_pool: Option<&Arc<V20CodecMemoryPool>>,
    page_caches: &mut V20PageCacheHandles,
) -> Box<dyn PageScheduler> {
    match encoding.array_encoding.as_ref().unwrap() {
        pb::array_encoding::ArrayEncoding::Nullable(basic) => {
            match basic.nullability.as_ref().unwrap() {
                pb::nullable::Nullability::NoNulls(no_nulls) => {
                    Box::new(BasicPageScheduler::new_non_nullable(
                        decoder_from_array_encoding_boxed_with_caches(
                            no_nulls.values.as_ref().unwrap(),
                            buffers,
                            data_type,
                            v20_budget,
                            codec_pool,
                            page_caches,
                        ),
                    ))
                }
                pb::nullable::Nullability::SomeNulls(some_nulls) => {
                    Box::new(BasicPageScheduler::new_nullable(
                        decoder_from_array_encoding_boxed_with_caches(
                            some_nulls.validity.as_ref().unwrap(),
                            buffers,
                            data_type,
                            v20_budget,
                            codec_pool,
                            page_caches,
                        ),
                        decoder_from_array_encoding_boxed_with_caches(
                            some_nulls.values.as_ref().unwrap(),
                            buffers,
                            data_type,
                            v20_budget,
                            codec_pool,
                            page_caches,
                        ),
                    ))
                }
                pb::nullable::Nullability::AllNulls(_) => {
                    Box::new(BasicPageScheduler::new_all_null())
                }
            }
        }
        #[cfg(feature = "bitpacking")]
        pb::array_encoding::ArrayEncoding::Bitpacked(bitpacked) => {
            get_bitpacked_buffer_decoder(bitpacked, buffers)
        }
        #[cfg(not(feature = "bitpacking"))]
        pb::array_encoding::ArrayEncoding::Bitpacked(_) => {
            panic!("Runtime built without bitpacking support")
        }
        pb::array_encoding::ArrayEncoding::Flat(flat) => {
            get_buffer_decoder_with_budget(flat, buffers, v20_budget, codec_pool, page_caches)
        }
        pb::array_encoding::ArrayEncoding::FixedSizeList(fixed_size_list) => {
            let item_encoding = fixed_size_list.items.as_ref().unwrap();
            let item_scheduler = decoder_from_array_encoding_boxed_with_caches(
                item_encoding,
                buffers,
                data_type,
                v20_budget,
                codec_pool,
                page_caches,
            );
            Box::new(FixedListScheduler::new(
                item_scheduler,
                fixed_size_list.dimension,
            ))
        }
        // This is a column containing the list offsets.  This wrapper is superfluous at the moment
        // since we know it is a list based on the schema.  In the future there may be different ways
        // of storing the list offsets.
        pb::array_encoding::ArrayEncoding::List(list) => {
            decoder_from_array_encoding_boxed_with_caches(
                list.offsets.as_ref().unwrap(),
                buffers,
                data_type,
                v20_budget,
                codec_pool,
                page_caches,
            )
        }
        pb::array_encoding::ArrayEncoding::Binary(binary) => {
            let indices_encoding = binary.indices.as_ref().unwrap();
            let bytes_encoding = binary.bytes.as_ref().unwrap();

            let indices_scheduler = decoder_from_array_encoding_boxed_with_caches(
                indices_encoding,
                buffers,
                data_type,
                v20_budget,
                codec_pool,
                page_caches,
            );
            let bytes_scheduler = decoder_from_array_encoding_boxed_with_caches(
                bytes_encoding,
                buffers,
                data_type,
                v20_budget,
                codec_pool,
                page_caches,
            );

            let offset_type = match data_type {
                DataType::LargeBinary | DataType::LargeUtf8 => DataType::Int64,
                _ => DataType::Int32,
            };

            Box::new(BinaryPageScheduler::new(
                indices_scheduler.into(),
                bytes_scheduler.into(),
                offset_type,
                binary.null_adjustment,
            ))
        }
        pb::array_encoding::ArrayEncoding::Fsst(fsst) => {
            let inner = decoder_from_array_encoding_boxed_with_caches(
                fsst.binary.as_ref().unwrap(),
                buffers,
                data_type,
                v20_budget,
                codec_pool,
                page_caches,
            );

            Box::new(FsstPageScheduler::new(
                inner,
                LanceBuffer::from_bytes(fsst.symbol_table.clone(), 1),
            ))
        }
        pb::array_encoding::ArrayEncoding::Dictionary(dictionary) => {
            let indices_encoding = dictionary.indices.as_ref().unwrap();
            let items_encoding = dictionary.items.as_ref().unwrap();
            let num_dictionary_items = dictionary.num_dictionary_items;

            let value_type = if let DataType::Dictionary(_, value_type) = data_type {
                value_type
            } else {
                data_type
            };

            let indices_scheduler = decoder_from_array_encoding_boxed_with_caches(
                indices_encoding,
                buffers,
                data_type,
                v20_budget,
                codec_pool,
                page_caches,
            );

            let items_scheduler = decoder_from_array_encoding_boxed_with_caches(
                items_encoding,
                buffers,
                value_type,
                v20_budget,
                codec_pool,
                page_caches,
            );

            let should_decode_dict = !data_type.is_dictionary();

            Box::new(DictionaryPageScheduler::new(
                indices_scheduler.into(),
                items_scheduler.into(),
                num_dictionary_items,
                should_decode_dict,
            ))
        }
        pb::array_encoding::ArrayEncoding::FixedSizeBinary(fixed_size_binary) => {
            let bytes_encoding = fixed_size_binary.bytes.as_ref().unwrap();
            let bytes_scheduler = decoder_from_array_encoding_boxed_with_caches(
                bytes_encoding,
                buffers,
                data_type,
                v20_budget,
                codec_pool,
                page_caches,
            );
            let bytes_per_offset = match data_type {
                DataType::LargeBinary | DataType::LargeUtf8 => 8,
                DataType::Binary | DataType::Utf8 => 4,
                _ => panic!("FixedSizeBinary only supports binary and utf8 types"),
            };

            Box::new(fixed_size_binary::FixedSizeBinaryPageScheduler::new(
                bytes_scheduler,
                fixed_size_binary.byte_width,
                bytes_per_offset,
            ))
        }
        pb::array_encoding::ArrayEncoding::PackedStruct(packed_struct) => {
            decoder_from_packed_struct(
                packed_struct,
                buffers,
                data_type,
                v20_budget,
                codec_pool,
                page_caches,
            )
        }
        #[cfg(feature = "bitpacking")]
        pb::array_encoding::ArrayEncoding::BitpackedForNonNeg(bitpacked) => {
            get_bitpacked_for_non_neg_buffer_decoder(bitpacked, buffers)
        }
        #[cfg(not(feature = "bitpacking"))]
        pb::array_encoding::ArrayEncoding::BitpackedForNonNeg(_) => {
            panic!("Runtime built without bitpacking support")
        }
        pb::array_encoding::ArrayEncoding::Struct(_) => unreachable!(),
        // 2.1 only
        _ => unreachable!("Unsupported array encoding: {:?}", encoding),
    }
}

#[cfg(test)]
mod tests {
    use crate::array_encoding::physical::get_buffer_decoder;
    use crate::decoder::{ColumnBuffers, FileBuffers, PageBuffers};
    use crate::format::pb;

    #[test]
    fn test_get_buffer_decoder_for_compressed_buffer() {
        let page_scheduler = get_buffer_decoder(
            &pb::Flat {
                buffer: Some(pb::Buffer {
                    buffer_index: 0,
                    buffer_type: pb::buffer::BufferType::File as i32,
                }),
                bits_per_value: 8,
                compression: Some(pb::Compression {
                    scheme: "zstd".to_string(),
                    level: Some(0),
                }),
            },
            &PageBuffers {
                column_buffers: ColumnBuffers {
                    file_buffers: FileBuffers {
                        positions_and_sizes: &[(0, 100)],
                    },
                    positions_and_sizes: &[],
                },
                positions_and_sizes: &[],
            },
        );
        assert_eq!(
            format!("{:?}", page_scheduler).as_str(),
            "ValuePageScheduler { bytes_per_value: 1, buffer_offset: 0, buffer_size: 100, compression_config: CompressionConfig { scheme: Zstd, level: Some(0) } }"
        );
    }
}
