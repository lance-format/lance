// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Explicit stable wire boundaries. No serialization round trip is used to
//! translate metadata, and a current-only codec cannot be emitted as stable.

use super::{metadata, pb21};
use lance_core::{Error, Result};

macro_rules! message {
    ($old:path, $new:path, direct: [$($direct:ident),*], optional: [$($optional:ident),*], boxed: [$($boxed:ident),*], repeated: [$($repeated:ident),*]) => {
        impl TryFrom<$old> for $new {
            type Error = Error;
            fn try_from(value: $old) -> Result<Self> {
                Ok(Self {
                    $($direct: value.$direct,)*
                    $($optional: value.$optional.map(TryInto::try_into).transpose()?,)*
                    $($boxed: value.$boxed.map(|v| (*v).try_into().map(Box::new)).transpose()?,)*
                    $($repeated: value.$repeated.into_iter().map(TryInto::try_into).collect::<Result<_>>()?,)*
                })
            }
        }
        impl TryFrom<$new> for $old {
            type Error = Error;
            fn try_from(value: $new) -> Result<Self> {
                Ok(Self {
                    $($direct: value.$direct,)*
                    $($optional: value.$optional.map(TryInto::try_into).transpose()?,)*
                    $($boxed: value.$boxed.map(|v| (*v).try_into().map(Box::new)).transpose()?,)*
                    $($repeated: value.$repeated.into_iter().map(TryInto::try_into).collect::<Result<_>>()?,)*
                })
            }
        }
    };
}

macro_rules! scalar_variants {
    ($old:path, $new:path, [$($variant:ident),*]) => {
        impl TryFrom<$old> for $new {
            type Error = Error;
            fn try_from(value: $old) -> Result<Self> {
                use $old as Old;
                Ok(match value { $(Old::$variant(v) => Self::$variant(v),)* })
            }
        }
        impl TryFrom<$new> for $old {
            type Error = Error;
            fn try_from(value: $new) -> Result<Self> {
                use $new as New;
                Ok(match value { $(New::$variant(v) => Self::$variant(v),)* })
            }
        }
    };
}

macro_rules! variants {
    ($old:path, $new:path, [$($variant:ident),*] $(, unboxed: [$($unboxed:ident),*])? $(, unsupported: [$($unsupported:ident),*])?) => {
        impl TryFrom<$old> for $new {
            type Error = Error;
            fn try_from(value: $old) -> Result<Self> {
                use $old as Old;
                match value {
                    $(Old::$variant(v) => Ok(Self::$variant(v.try_into()?)),)*
                    $($(Old::$unboxed(v) => Ok(Self::$unboxed((*v).try_into()?)),)*)?
                }
            }
        }
        impl TryFrom<$new> for $old {
            type Error = Error;
            fn try_from(value: $new) -> Result<Self> {
                use $new as New;
                match value {
                    $(New::$variant(v) => Ok(Self::$variant(v.try_into()?)),)*
                    $($(New::$unboxed(v) => Ok(Self::$unboxed(Box::new(v.try_into()?))),)*)?
                    $($(New::$unsupported(_) => Err(Error::invalid_input(concat!(stringify!($unsupported), " is not part of the stable encoding grammar"))),)*)?
                }
            }
        }
    };
}

// Recursive protobuf variants carry boxes; convert their contents explicitly.
macro_rules! boxed {
    ($old:path, $new:path) => {
        impl TryFrom<Box<$old>> for Box<$new> {
            type Error = Error;
            fn try_from(value: Box<$old>) -> Result<Self> {
                (*value).try_into().map(Box::new)
            }
        }
        impl TryFrom<Box<$new>> for Box<$old> {
            type Error = Error;
            fn try_from(value: Box<$new>) -> Result<Self> {
                (*value).try_into().map(Box::new)
            }
        }
    };
}
message!(
    pb21::BufferCompression,
    metadata::BufferCompression,
    direct: [scheme, level],
    optional: [],
    boxed: [],
    repeated: []
);
impl TryFrom<pb21::Flat> for metadata::Flat {
    type Error = Error;
    fn try_from(value: pb21::Flat) -> Result<Self> {
        if value.data.is_some() {
            return Err(Error::invalid_input(
                "Stable Flat encoding cannot contain leaf buffer compression",
            ));
        }
        Ok(Self {
            bits_per_value: value.bits_per_value,
        })
    }
}
impl TryFrom<metadata::Flat> for pb21::Flat {
    type Error = Error;
    fn try_from(value: metadata::Flat) -> Result<Self> {
        Ok(Self {
            bits_per_value: value.bits_per_value,
            data: None,
        })
    }
}
impl TryFrom<pb21::Variable> for metadata::Variable {
    type Error = Error;
    fn try_from(value: pb21::Variable) -> Result<Self> {
        if value.values.is_some() {
            return Err(Error::invalid_input(
                "Stable Variable encoding cannot contain leaf buffer compression",
            ));
        }
        Ok(Self {
            offsets: value
                .offsets
                .map(|v| (*v).try_into().map(Box::new))
                .transpose()?,
        })
    }
}
impl TryFrom<metadata::Variable> for pb21::Variable {
    type Error = Error;
    fn try_from(value: metadata::Variable) -> Result<Self> {
        Ok(Self {
            offsets: value
                .offsets
                .map(|v| (*v).try_into().map(Box::new))
                .transpose()?,
            values: None,
        })
    }
}
message!(
    pb21::Constant,
    metadata::Constant,
    direct: [value],
    optional: [],
    boxed: [],
    repeated: []
);
// Stable descriptors are normalized before the decoder validates its inputs.
// Only a plain Flat child supplies a width, including an explicit packed width of zero.
fn flat_width(values: Option<&pb21::CompressiveEncoding>) -> Option<u64> {
    match values.and_then(|v| v.compression.as_ref()) {
        Some(pb21::compressive_encoding::Compression::Flat(flat)) if flat.data.is_none() => {
            Some(flat.bits_per_value)
        }
        _ => None,
    }
}

fn flat_values(bits_per_value: u64) -> Box<pb21::CompressiveEncoding> {
    Box::new(pb21::CompressiveEncoding {
        compression: Some(pb21::compressive_encoding::Compression::Flat(pb21::Flat {
            bits_per_value,
            data: None,
        })),
    })
}

impl TryFrom<pb21::OutOfLineBitpacking> for metadata::OutOfLineBitpacking {
    type Error = Error;
    fn try_from(value: pb21::OutOfLineBitpacking) -> Result<Self> {
        Ok(Self {
            uncompressed_bits_per_value: value.uncompressed_bits_per_value,
            compressed_bits_per_value: flat_width(value.values.as_deref()),
        })
    }
}

impl TryFrom<metadata::OutOfLineBitpacking> for pb21::OutOfLineBitpacking {
    type Error = Error;
    fn try_from(value: metadata::OutOfLineBitpacking) -> Result<Self> {
        Ok(Self {
            uncompressed_bits_per_value: value.uncompressed_bits_per_value,
            values: value.compressed_bits_per_value.map(flat_values),
        })
    }
}
impl TryFrom<pb21::InlineBitpacking> for metadata::InlineBitpacking {
    type Error = Error;
    fn try_from(value: pb21::InlineBitpacking) -> Result<Self> {
        if value.values.is_some() {
            return Err(Error::invalid_input(
                "Stable InlineBitpacking cannot contain leaf buffer compression",
            ));
        }
        Ok(Self {
            uncompressed_bits_per_value: value.uncompressed_bits_per_value,
        })
    }
}
impl TryFrom<metadata::InlineBitpacking> for pb21::InlineBitpacking {
    type Error = Error;
    fn try_from(value: metadata::InlineBitpacking) -> Result<Self> {
        Ok(Self {
            uncompressed_bits_per_value: value.uncompressed_bits_per_value,
            values: None,
        })
    }
}
message!(
    pb21::Fsst,
    metadata::Fsst,
    direct: [symbol_table],
    optional: [],
    boxed: [values],
    repeated: []
);
message!(
    pb21::Dictionary,
    metadata::Dictionary,
    direct: [num_dictionary_items],
    optional: [],
    boxed: [indices, items],
    repeated: []
);
message!(
    pb21::Rle,
    metadata::Rle,
    direct: [],
    optional: [],
    boxed: [values, run_lengths],
    repeated: []
);
message!(
    pb21::FixedSizeList,
    metadata::FixedSizeList,
    direct: [items_per_value, has_validity],
    optional: [],
    boxed: [values],
    repeated: []
);
message!(
    pb21::PackedStruct,
    metadata::PackedStruct,
    direct: [bits_per_value],
    optional: [],
    boxed: [values],
    repeated: []
);
message!(
    pb21::VariablePackedStruct,
    metadata::VariablePackedStruct,
    direct: [],
    optional: [],
    boxed: [],
    repeated: [fields]
);
message!(
    pb21::General,
    metadata::General,
    direct: [],
    optional: [compression],
    boxed: [values],
    repeated: []
);
/// Stable 2.1 and 2.2 files split only 32- and 64-bit values. The shared
/// decoder also accepts the 16-bit width of the Lance 2.3 grammar.
fn is_stable_split_width(bits_per_value: u64) -> bool {
    matches!(bits_per_value, 32 | 64)
}

impl TryFrom<pb21::ByteStreamSplit> for metadata::ByteStreamSplit {
    type Error = Error;
    fn try_from(value: pb21::ByteStreamSplit) -> Result<Self> {
        Ok(Self {
            // A missing or non-stable width becomes zero, which the decoder rejects.
            bits_per_value: flat_width(value.values.as_deref())
                .filter(|&bits| is_stable_split_width(bits))
                .unwrap_or_default(),
        })
    }
}

impl TryFrom<metadata::ByteStreamSplit> for pb21::ByteStreamSplit {
    type Error = Error;
    fn try_from(value: metadata::ByteStreamSplit) -> Result<Self> {
        if !is_stable_split_width(value.bits_per_value) {
            return Err(Error::invalid_input(format!(
                "{}-bit ByteStreamSplit is not part of the stable encoding grammar",
                value.bits_per_value
            )));
        }
        Ok(Self {
            values: Some(flat_values(value.bits_per_value)),
        })
    }
}
message!(
    pb21::CompressiveEncoding,
    metadata::CompressiveEncoding,
    direct: [],
    optional: [compression],
    boxed: [],
    repeated: []
);
impl TryFrom<pb21::MiniBlockLayout> for metadata::MiniBlockLayout {
    type Error = Error;
    fn try_from(value: pb21::MiniBlockLayout) -> Result<Self> {
        Ok(Self {
            rep_compression: value.rep_compression.map(TryInto::try_into).transpose()?,
            def_compression: value.def_compression.map(TryInto::try_into).transpose()?,
            value_compression: value.value_compression.map(TryInto::try_into).transpose()?,
            dictionary: value.dictionary.map(TryInto::try_into).transpose()?,
            num_dictionary_items: value.num_dictionary_items,
            layers: value.layers,
            num_buffers: value.num_buffers,
            repetition_index_depth: value.repetition_index_depth,
            repetition_index: None,
            num_items: value.num_items,
            has_large_chunk: value.has_large_chunk,
        })
    }
}

impl TryFrom<metadata::MiniBlockLayout> for pb21::MiniBlockLayout {
    type Error = Error;

    fn try_from(value: metadata::MiniBlockLayout) -> Result<Self> {
        if value.repetition_index.is_some() {
            return Err(Error::invalid_input(
                "Packed mini-block repetition indices are not part of the stable encoding grammar",
            ));
        }
        Ok(Self {
            rep_compression: value.rep_compression.map(TryInto::try_into).transpose()?,
            def_compression: value.def_compression.map(TryInto::try_into).transpose()?,
            value_compression: value.value_compression.map(TryInto::try_into).transpose()?,
            dictionary: value.dictionary.map(TryInto::try_into).transpose()?,
            num_dictionary_items: value.num_dictionary_items,
            layers: value.layers,
            num_buffers: value.num_buffers,
            repetition_index_depth: value.repetition_index_depth,
            num_items: value.num_items,
            has_large_chunk: value.has_large_chunk,
        })
    }
}
message!(
    pb21::FullZipLayout,
    metadata::FullZipLayout,
    direct: [bits_rep, bits_def, num_items, num_visible_items, layers],
    optional: [details, value_compression],
    boxed: [],
    repeated: []
);
message!(
    pb21::ConstantLayout,
    metadata::ConstantLayout,
    direct: [layers, inline_value, num_rep_values, num_def_values],
    optional: [rep_compression, def_compression],
    boxed: [],
    repeated: []
);
message!(
    pb21::BlobLayout,
    metadata::BlobLayout,
    direct: [layers],
    optional: [],
    boxed: [inner_layout],
    repeated: []
);
message!(
    pb21::PageLayout,
    metadata::PageLayout,
    direct: [],
    optional: [layout],
    boxed: [],
    repeated: []
);
message!(
    pb21::variable_packed_struct::FieldEncoding,
    metadata::variable_packed_struct::FieldEncoding,
    direct: [],
    optional: [value, layout],
    boxed: [],
    repeated: []
);
boxed!(pb21::Variable, metadata::Variable);
boxed!(pb21::OutOfLineBitpacking, metadata::OutOfLineBitpacking);
boxed!(pb21::Fsst, metadata::Fsst);
boxed!(pb21::Dictionary, metadata::Dictionary);
boxed!(pb21::Rle, metadata::Rle);
boxed!(pb21::FixedSizeList, metadata::FixedSizeList);
boxed!(pb21::PackedStruct, metadata::PackedStruct);
boxed!(pb21::General, metadata::General);
boxed!(pb21::ByteStreamSplit, metadata::ByteStreamSplit);
boxed!(pb21::BlobLayout, metadata::BlobLayout);
variants!(
    pb21::compressive_encoding::Compression,
    metadata::compressive_encoding::Compression,
    [Flat, Variable, Constant, InlineBitpacking, Fsst, Dictionary,
     Rle, General, FixedSizeList, PackedStruct, VariablePackedStruct],
    unboxed: [OutOfLineBitpacking, ByteStreamSplit],
    unsupported: [Range, MonotonicDelta, AxisDelta, Alp, Pcodec, IntegerBitpacking,
                  ShiftedBitpacking]
);
variants!(
    pb21::page_layout::Layout,
    metadata::page_layout::Layout,
    [MiniBlockLayout, FullZipLayout, ConstantLayout, BlobLayout]
);
scalar_variants!(
    pb21::full_zip_layout::Details,
    metadata::full_zip_layout::Details,
    [BitsPerValue, BitsPerOffset]
);
scalar_variants!(
    pb21::variable_packed_struct::field_encoding::Layout,
    metadata::variable_packed_struct::field_encoding::Layout,
    [BitsPerValue, BitsPerLength]
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::EncodingUtils;
    use prost::Message;

    // Stable descriptors carry the packed or split width in values.flat.bits_per_value.
    #[rstest::rstest]
    #[case::split32(&[0x4a, 6, 0x0a, 4, 0x0a, 2, 8, 32], EncodingUtils::byte_stream_split(32))]
    #[case::split64(&[0x4a, 6, 0x0a, 4, 0x0a, 2, 8, 64], EncodingUtils::byte_stream_split(64))]
    #[case::packed(&[0x22, 8, 8, 32, 0x1a, 4, 0x0a, 2, 8, 7], EncodingUtils::out_of_line_bitpacking(32, 7))]
    #[case::zero_packed_width(&[0x22, 6, 8, 64, 0x1a, 2, 0x0a, 0], EncodingUtils::out_of_line_bitpacking(64, 0))]
    fn stable_width_descriptors_round_trip(
        #[case] wire: &[u8],
        #[case] expected: metadata::CompressiveEncoding,
    ) {
        let stable = pb21::CompressiveEncoding::decode(wire).unwrap();
        assert_eq!(
            metadata::CompressiveEncoding::try_from(stable).unwrap(),
            expected
        );
        assert_eq!(
            pb21::CompressiveEncoding::try_from(expected)
                .unwrap()
                .encode_to_vec(),
            wire
        );
    }

    #[cfg(feature = "bitpacking")]
    #[rstest::rstest]
    #[case::missing_values(&[0x4a, 0], "ByteStreamSplit")]
    #[case::split16(&[0x4a, 6, 0x0a, 4, 0x0a, 2, 8, 16], "ByteStreamSplit")]
    #[case::split8(&[0x4a, 6, 0x0a, 4, 0x0a, 2, 8, 8], "ByteStreamSplit")]
    #[case::constant_values(&[0x22, 6, 8, 32, 0x1a, 2, 0x1a, 0], "OutOfLineBitpacking")]
    #[case::compressed_flat(&[0x4a, 8, 0x0a, 6, 0x0a, 4, 8, 32, 0x12, 0], "ByteStreamSplit")]
    fn stable_width_descriptors_are_checked_by_the_decoder(
        #[case] wire: &[u8],
        #[case] codec: &str,
    ) {
        use crate::compression::{DecompressionStrategy, DefaultDecompressionStrategy};

        let stable = pb21::CompressiveEncoding::decode(wire).unwrap();
        let encoding = metadata::CompressiveEncoding::try_from(stable).unwrap();
        let strategy = DefaultDecompressionStrategy::default();
        let error = match encoding.compression {
            Some(metadata::compressive_encoding::Compression::ByteStreamSplit(_)) => strategy
                .create_miniblock_decompressor(&encoding, &strategy)
                .unwrap_err(),
            Some(metadata::compressive_encoding::Compression::OutOfLineBitpacking(_)) => {
                strategy.create_block_decompressor(&encoding).unwrap_err()
            }
            other => panic!("unexpected descriptor {other:?}"),
        };
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(codec), "{error}");
    }

    #[rstest::rstest]
    #[case::split16(EncodingUtils::byte_stream_split(16), "16-bit ByteStreamSplit")]
    #[case::shifted(
        EncodingUtils::fsl(4, false, EncodingUtils::shifted_bitpacking(32, 16, 16)),
        "ShiftedBitpacking is not part of the stable encoding grammar"
    )]
    fn stable_writers_reject_current_only_descriptors(
        #[case] encoding: metadata::CompressiveEncoding,
        #[case] message: &str,
    ) {
        let error = pb21::CompressiveEncoding::try_from(encoding).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[cfg(feature = "bitpacking")]
    #[test]
    fn stable_block_checks_packed_width_bounds_when_reading_the_payload() {
        use crate::buffer::LanceBuffer;
        use crate::compression::{DecompressionStrategy, DefaultDecompressionStrategy};

        let wire = &[0x22, 8, 8, 32, 0x1a, 4, 0x0a, 2, 8, 33][..];
        let encoding = pb21::CompressiveEncoding::decode(wire)
            .unwrap()
            .try_into()
            .unwrap();
        let decoder = DefaultDecompressionStrategy::default()
            .create_block_decompressor(&encoding)
            .unwrap();
        let error = decoder
            .decompress(Some(LanceBuffer::empty()), 0)
            .unwrap_err();
        assert!(error.to_string().contains("width 33"), "{error}");
    }

    #[rstest::rstest]
    #[case::flat(pb21::compressive_encoding::Compression::Flat(pb21::Flat {
        bits_per_value: 32,
        data: Some(pb21::BufferCompression::default()),
    }))]
    #[case::variable(pb21::compressive_encoding::Compression::Variable(Box::new(
        pb21::Variable {
            offsets: Some(Box::new(pb21::CompressiveEncoding {
                compression: Some(pb21::compressive_encoding::Compression::Flat(pb21::Flat {
                    bits_per_value: 32,
                    data: None,
                })),
            })),
            values: Some(pb21::BufferCompression::default()),
        }
    )))]
    #[case::inline_bitpacking(pb21::compressive_encoding::Compression::InlineBitpacking(
        pb21::InlineBitpacking {
            uncompressed_bits_per_value: 32,
            values: Some(pb21::BufferCompression::default()),
        }
    ))]
    fn stable_conversion_rejects_leaf_buffer_compression(
        #[case] compression: pb21::compressive_encoding::Compression,
    ) {
        let encoding = pb21::CompressiveEncoding {
            compression: Some(compression),
        };
        let error = metadata::CompressiveEncoding::try_from(encoding).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("leaf buffer compression"),
            "{error}"
        );
    }
}
