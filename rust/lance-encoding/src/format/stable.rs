// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Explicit stable wire boundaries. No serialization round trip is used to
//! translate metadata, and a current-only codec cannot be emitted as stable.

use super::{metadata, pb21};
use lance_core::{Error, Result};

macro_rules! message {
    (@convert $from:path, $to:path, direct: [$($direct:ident),*], optional: [$($optional:ident),*], boxed: [$($boxed:ident),*], repeated: [$($repeated:ident),*]) => {
        impl TryFrom<$from> for $to {
            type Error = Error;
            fn try_from(value: $from) -> Result<Self> {
                Ok(Self {
                    $($direct: value.$direct,)*
                    $($optional: value.$optional.map(TryInto::try_into).transpose()?,)*
                    $($boxed: value.$boxed.map(|v| (*v).try_into().map(Box::new)).transpose()?,)*
                    $($repeated: value.$repeated.into_iter().map(TryInto::try_into).collect::<Result<_>>()?,)*
                })
            }
        }
    };
    ($old:path, $new:path, $($fields:tt)*) => {
        message!(@convert $old, $new, $($fields)*);
        message!(@convert $new, $old, $($fields)*);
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
    ($old:path, $new:path, [$($variant:ident),*] $(, unsupported: [$($unsupported:ident),*])?) => {
        impl TryFrom<$old> for $new {
            type Error = Error;
            fn try_from(value: $old) -> Result<Self> {
                use $old as Old;
                match value { $(Old::$variant(v) => Ok(Self::$variant(v.try_into()?)),)* }
            }
        }
        impl TryFrom<$new> for $old {
            type Error = Error;
            fn try_from(value: $new) -> Result<Self> {
                use $new as New;
                match value {
                    $(New::$variant(v) => Ok(Self::$variant(v.try_into()?)),)*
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
message!(
    pb21::Flat,
    metadata::Flat,
    direct: [bits_per_value],
    optional: [data],
    boxed: [],
    repeated: []
);
message!(
    pb21::Variable,
    metadata::Variable,
    direct: [],
    optional: [values],
    boxed: [offsets],
    repeated: []
);
message!(
    pb21::Constant,
    metadata::Constant,
    direct: [value],
    optional: [],
    boxed: [],
    repeated: []
);
// The stable wire grammar stores these widths as a plain Flat child.
fn flat_width(values: Option<&pb21::CompressiveEncoding>, codec: &str) -> Result<u64> {
    match values.and_then(|v| v.compression.as_ref()) {
        Some(pb21::compressive_encoding::Compression::Flat(flat)) if flat.data.is_none() => {
            Ok(flat.bits_per_value)
        }
        _ => Err(Error::invalid_input(format!(
            "{codec} values must be Flat with no buffer compression"
        ))),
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

impl TryFrom<Box<pb21::OutOfLineBitpacking>> for metadata::OutOfLineBitpacking {
    type Error = Error;
    fn try_from(value: Box<pb21::OutOfLineBitpacking>) -> Result<Self> {
        Ok(Self {
            uncompressed_bits_per_value: value.uncompressed_bits_per_value,
            compressed_bits_per_value: flat_width(value.values.as_deref(), "OutOfLineBitpacking")?,
        })
    }
}

impl TryFrom<metadata::OutOfLineBitpacking> for Box<pb21::OutOfLineBitpacking> {
    type Error = Error;
    fn try_from(value: metadata::OutOfLineBitpacking) -> Result<Self> {
        Ok(Box::new(pb21::OutOfLineBitpacking {
            uncompressed_bits_per_value: value.uncompressed_bits_per_value,
            values: Some(flat_values(value.compressed_bits_per_value)),
        }))
    }
}
message!(
    pb21::InlineBitpacking,
    metadata::InlineBitpacking,
    direct: [uncompressed_bits_per_value],
    optional: [values],
    boxed: [],
    repeated: []
);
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
impl TryFrom<Box<pb21::ByteStreamSplit>> for metadata::ByteStreamSplit {
    type Error = Error;
    fn try_from(value: Box<pb21::ByteStreamSplit>) -> Result<Self> {
        Ok(Self {
            bits_per_value: flat_width(value.values.as_deref(), "ByteStreamSplit")?,
        })
    }
}

impl TryFrom<metadata::ByteStreamSplit> for Box<pb21::ByteStreamSplit> {
    type Error = Error;
    fn try_from(value: metadata::ByteStreamSplit) -> Result<Self> {
        Ok(Box::new(pb21::ByteStreamSplit {
            values: Some(flat_values(value.bits_per_value)),
        }))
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
message!(
    pb21::MiniBlockLayout,
    metadata::MiniBlockLayout,
    direct: [num_dictionary_items, layers, num_buffers, repetition_index_depth, num_items, has_large_chunk],
    optional: [rep_compression, def_compression, value_compression, dictionary],
    boxed: [],
    repeated: []
);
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
boxed!(pb21::Fsst, metadata::Fsst);
boxed!(pb21::Dictionary, metadata::Dictionary);
boxed!(pb21::Rle, metadata::Rle);
boxed!(pb21::FixedSizeList, metadata::FixedSizeList);
boxed!(pb21::PackedStruct, metadata::PackedStruct);
boxed!(pb21::General, metadata::General);
boxed!(pb21::BlobLayout, metadata::BlobLayout);
variants!(
    pb21::compressive_encoding::Compression,
    metadata::compressive_encoding::Compression,
    [Flat, Variable, Constant, OutOfLineBitpacking, InlineBitpacking, Fsst, Dictionary,
     Rle, ByteStreamSplit, General, FixedSizeList, PackedStruct, VariablePackedStruct],
    unsupported: [Range, MonotonicDelta, AxisDelta, Alp, Pcodec, IntegerBitpacking]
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

    #[rstest::rstest]
    #[case::missing_values(&[0x4a, 0], "ByteStreamSplit")]
    #[case::constant_values(&[0x22, 6, 8, 32, 0x1a, 2, 0x1a, 0], "OutOfLineBitpacking")]
    #[case::compressed_flat(&[0x4a, 8, 0x0a, 6, 0x0a, 4, 8, 32, 0x12, 0], "ByteStreamSplit")]
    fn stable_width_descriptors_require_plain_flat(#[case] wire: &[u8], #[case] codec: &str) {
        let stable = pb21::CompressiveEncoding::decode(wire).unwrap();
        let error = metadata::CompressiveEncoding::try_from(stable).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains(&format!("{codec} values must be Flat"))
        );
    }
}
