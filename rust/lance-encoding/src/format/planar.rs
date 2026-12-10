// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Translate planar wire metadata to and from shared engine descriptions.
//! These conversions do not use a stable-format protobuf.

use lance_core::{Error, Result};

use super::{metadata, pb23};

fn missing(label: &str) -> Error {
    Error::invalid_input(format!("Planar page is missing {label}"))
}

impl pb23::OutOfLineBitpacking {
    pub(crate) fn packed_width(&self) -> Result<u64> {
        self.compressed_bits_per_value
            .ok_or_else(|| Error::invalid_input("OutOfLineBitpacking is missing its packed width"))
    }
}

impl pb23::ChunkedDictionary {
    /// Return the shared dictionary's item encoding after validating its descriptor.
    pub fn encoding(&self) -> Result<&pb23::CompressiveEncoding> {
        if self.num_items == 0 {
            return Err(Error::invalid_input(
                "Chunked dictionary must contain at least one item",
            ));
        }
        self.compression
            .as_ref()
            .ok_or_else(|| missing("chunked dictionary compression"))
    }
}

impl pb23::ChunkedValues {
    pub(crate) fn miniblock_layout(
        &self,
        layers: Vec<i32>,
        num_items: u64,
    ) -> Result<metadata::MiniBlockLayout> {
        let levels = self.levels.as_ref();
        Ok(metadata::MiniBlockLayout {
            rep_compression: levels.and_then(|l| l.repetition.clone()),
            def_compression: levels.and_then(|l| l.definition.clone()),
            repetition_index_depth: levels.map_or(0, |l| l.repetition_index_depth),
            repetition_index: levels
                .and_then(|l| l.repetition_index.clone())
                .map(Box::new),
            value_compression: Some(
                self.compression
                    .as_ref()
                    .ok_or_else(|| missing("chunked value compression"))?
                    .clone(),
            ),
            dictionary: self
                .dictionary
                .as_ref()
                .map(|d| d.encoding().cloned())
                .transpose()?,
            num_dictionary_items: self.dictionary.as_ref().map_or(0, |d| d.num_items),
            num_buffers: self.num_buffers,
            num_items,
            layers,
            has_large_chunk: true,
        })
    }
}

impl pb23::PlanarLayout {
    /// Return the sparse structure, if this page uses slot-domain mappings.
    pub fn sparse(&self) -> Option<&pb23::SparseStructure> {
        match self.structure.as_ref()?.codec.as_ref()? {
            pb23::structural_plane::Codec::Sparse(sparse) => Some(sparse),
            _ => None,
        }
    }

    /// Build the execution description for dense mini-block, zipped, or constant values.
    /// Sparse structure is scheduled independently of its value engine.
    pub fn dense_execution_layout(&self) -> Result<metadata::PageLayout> {
        use metadata::page_layout::Layout;
        use pb23::{structural_plane::Codec as Structure, value_plane::Codec as Values};
        let structure = self
            .structure
            .as_ref()
            .and_then(|s| s.codec.as_ref())
            .ok_or_else(|| missing("structure"))?;
        let Structure::Dense(dense) = structure else {
            return Err(Error::invalid_input("Expected dense planar structure"));
        };
        if dense.layers.is_empty()
            || dense
                .layers
                .iter()
                .any(|&layer| metadata::RepDefLayer::try_from(layer).is_err() || layer == 0)
        {
            return Err(Error::invalid_input(
                "Planar dense layers are empty or invalid",
            ));
        }
        let values = self
            .values
            .as_ref()
            .and_then(|v| v.codec.as_ref())
            .ok_or_else(|| missing("values"))?;
        let layout = match values {
            Values::Chunked(values) => {
                let levels = values
                    .levels
                    .as_ref()
                    .ok_or_else(|| missing("dense chunk levels"))?;
                if levels.repetition_index.is_some() {
                    let list_depth = dense
                        .layers
                        .iter()
                        .filter(|&&layer| {
                            super::EncodingUtils::try_repdef_layer_to_def_interp(layer)
                                .is_ok_and(|layer| layer.is_list())
                        })
                        .count();
                    let depth = levels.repetition_index_depth;
                    if levels.repetition.is_none()
                        || depth == 0
                        || depth > u32::from(u16::MAX)
                        || depth as usize > list_depth
                    {
                        return Err(Error::corrupt_file_named(
                            "miniblock repetition index",
                            format!(
                                "packed index requires a repetition stream and a valid index depth, got depth={depth} for {list_depth} list layers"
                            ),
                        ));
                    }
                }
                Layout::MiniBlockLayout(
                    values.miniblock_layout(dense.layers.clone(), values.num_items)?,
                )
            }
            Values::Zipped(values) => {
                let levels = values
                    .levels
                    .as_ref()
                    .ok_or_else(|| missing("dense zip levels"))?;
                Layout::FullZipLayout(values.full_zip(dense.layers.clone(), Some(levels))?)
            }
            Values::Constant(value) => {
                if value.scalar.is_empty() || value.scalar.len() > 32 {
                    return Err(Error::invalid_input(
                        "Planar constant scalar must contain 1..=32 bytes",
                    ));
                }
                if dense
                    .layers
                    .iter()
                    .any(|&layer| layer != metadata::RepDefLayer::RepdefAllValidItem as i32)
                {
                    return Err(Error::invalid_input(
                        "Dense constant requires trivial all-valid structure",
                    ));
                }
                Layout::ConstantLayout(metadata::ConstantLayout {
                    inline_value: Some(value.scalar.clone()),
                    layers: dense.layers.clone(),
                    ..Default::default()
                })
            }
            Values::Indexed(_) => {
                return Err(Error::invalid_input(
                    "Indexed values require sparse structure",
                ));
            }
            Values::None(_) => {
                if dense.layers.as_slice() != [metadata::RepDefLayer::RepdefNullableItem as i32] {
                    return Err(Error::invalid_input(
                        "Dense no-values requires a single null leaf layer",
                    ));
                }
                Layout::ConstantLayout(metadata::ConstantLayout {
                    layers: dense.layers.clone(),
                    ..Default::default()
                })
            }
        };
        Ok(metadata::PageLayout {
            layout: Some(layout),
        })
    }
}

impl pb23::ZippedValues {
    /// Whether buffer 1 contains offsets into the zipped value stream.
    /// Variable-width values always carry offsets, including sparse values.
    /// Fixed-width values need offsets only for dense repetition levels.
    pub fn has_repetition_index(&self) -> bool {
        matches!(
            self.addressing,
            Some(pb23::zipped_values::Addressing::BitsPerOffset(_))
        ) || self
            .levels
            .as_ref()
            .is_some_and(|levels| levels.bits_repetition > 0)
    }

    /// Build a zipped execution description, with optional dense controls.
    pub(crate) fn full_zip(
        &self,
        layers: Vec<i32>,
        levels: Option<&pb23::DenseZipLevels>,
    ) -> Result<metadata::FullZipLayout> {
        let details = match self
            .addressing
            .as_ref()
            .ok_or_else(|| missing("zipped addressing"))?
        {
            pb23::zipped_values::Addressing::BitsPerValue(bits) => {
                metadata::full_zip_layout::Details::BitsPerValue(*bits)
            }
            pb23::zipped_values::Addressing::BitsPerOffset(bits) => {
                metadata::full_zip_layout::Details::BitsPerOffset(*bits)
            }
        };
        Ok(metadata::FullZipLayout {
            bits_rep: levels.map_or(0, |l| l.bits_repetition),
            bits_def: levels.map_or(0, |l| l.bits_definition),
            details: Some(details),
            num_items: self
                .num_items
                .try_into()
                .map_err(|_| Error::invalid_input("Zipped item count exceeds u32"))?,
            num_visible_items: self
                .num_visible_items
                .try_into()
                .map_err(|_| Error::invalid_input("Zipped leaf count exceeds u32"))?,
            value_compression: self.compression.clone(),
            layers,
        })
    }
}

/// Extract a value plane written with no rep/def levels for a sparse page.
pub(crate) fn sparse_values_from_execution(
    layout: metadata::PageLayout,
) -> Result<pb23::value_plane::Codec> {
    use pb23::value_plane::Codec;
    match from_dense_execution(layout)?
        .values
        .and_then(|values| values.codec)
    {
        Some(Codec::Chunked(mut values)) => {
            values.levels = None;
            values.num_items = 0;
            Ok(Codec::Chunked(values))
        }
        Some(Codec::Zipped(mut values)) => {
            values.levels = None;
            Ok(Codec::Zipped(values))
        }
        _ => Err(Error::internal(
            "Sparse value encoder must produce chunked or zipped values",
        )),
    }
}

/// Translate a newly encoded dense page without changing its physical buffers.
pub(crate) fn from_dense_execution(layout: metadata::PageLayout) -> Result<pb23::PlanarLayout> {
    use metadata::page_layout::Layout;
    use pb23::value_plane::Codec;
    let (layers, values) = match layout.layout.ok_or_else(|| missing("dense layout"))? {
        Layout::MiniBlockLayout(m) => (
            m.layers,
            Codec::Chunked(pb23::ChunkedValues {
                compression: m.value_compression,
                levels: Some(pb23::DenseChunkLevels {
                    repetition: m.rep_compression,
                    definition: m.def_compression,
                    repetition_index_depth: m.repetition_index_depth,
                    repetition_index: m.repetition_index.map(|encoding| *encoding),
                }),
                dictionary: match (m.dictionary, m.num_dictionary_items) {
                    (None, 0) => None,
                    (Some(compression), num_items @ 1..) => Some(pb23::ChunkedDictionary {
                        compression: Some(compression),
                        num_items,
                    }),
                    _ => {
                        return Err(Error::invalid_input(
                            "Planar dictionary count does not match its encoding",
                        ));
                    }
                },
                num_buffers: m.num_buffers,
                num_items: m.num_items,
            }),
        ),
        Layout::FullZipLayout(m) => (
            m.layers,
            Codec::Zipped(pb23::ZippedValues {
                compression: m.value_compression,
                levels: Some(pb23::DenseZipLevels {
                    bits_repetition: m.bits_rep,
                    bits_definition: m.bits_def,
                }),
                addressing: m.details.map(|d| match d {
                    metadata::full_zip_layout::Details::BitsPerValue(v) => {
                        pb23::zipped_values::Addressing::BitsPerValue(v)
                    }
                    metadata::full_zip_layout::Details::BitsPerOffset(v) => {
                        pb23::zipped_values::Addressing::BitsPerOffset(v)
                    }
                }),
                num_items: u64::from(m.num_items),
                num_visible_items: u64::from(m.num_visible_items),
            }),
        ),
        Layout::ConstantLayout(m) => {
            let value = match m.inline_value {
                Some(scalar) => Codec::Constant(pb23::ConstantValue { scalar }),
                None => Codec::None(pb23::NoValues {}),
            };
            (m.layers, value)
        }
        _ => {
            return Err(Error::invalid_input(
                "Only dense value engines can produce dense planar metadata",
            ));
        }
    };
    Ok(pb23::PlanarLayout {
        structure: Some(pb23::StructuralPlane {
            codec: Some(pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                layers,
            })),
        }),
        values: Some(pb23::ValuePlane {
            codec: Some(values),
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::EncodingUtils;

    #[rstest::rstest]
    #[case::zero_items(Some(EncodingUtils::flat(32, None)), 0, "at least one item")]
    #[case::missing_compression(None, 1, "missing chunked dictionary compression")]
    fn incomplete_chunked_dictionary_is_rejected(
        #[case] compression: Option<pb23::CompressiveEncoding>,
        #[case] num_items: u64,
        #[case] message: &str,
    ) {
        let chunked = pb23::ChunkedValues {
            compression: Some(EncodingUtils::flat(8, None)),
            dictionary: Some(pb23::ChunkedDictionary {
                compression,
                num_items,
            }),
            ..Default::default()
        };
        let error = chunked.miniblock_layout(vec![], 1).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }
}
