// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The 2.3 writer chooses structure independently from value storage.

use std::collections::HashMap;

use super::fullzip_decode::has_padded_fixed_control_words;
use super::structural_encoder::{
    ComplexNullEncoding, ConstantPrimitiveEncoding, DensePageEncoding, DictionaryEncodingPolicy,
    MiniblockChunkSize, PageFinalizer, PrimitiveEncodeAttempt, PrimitiveEncodeContext,
    PrimitivePageData, PrimitivePageEncodingBehavior, PrimitivePageStructure, PrimitivePlanContext,
};
use super::*;
use crate::compression::{CompressionStrategy, PlanarDecompressionStrategy};
use crate::constants::{
    COMPRESSION_META_KEY, PCODEC_COMPRESSION, STRUCTURAL_ENCODING_FULLZIP,
    STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_SPARSE,
};
use crate::decoder::{PageEncoding, PageInfo};
use crate::encodings::physical::fixed_size_list::validate_fixed_size_list_type;
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::integer_bitpacking::validate_leaf_type;
use crate::format::planar::from_dense_execution;
use crate::repdef::{ControlWordParser, NormalizedStructuralPlan};
use arrow_array::{Array, ArrayRef, cast::AsArray};
use lance_arrow::DataTypeExt;
use lance_core::datatypes::Field;

pub(super) fn inline_type(data_type: &DataType) -> bool {
    *data_type == DataType::Boolean
        || data_type.byte_width_opt().is_some_and(|w| w <= 32)
            && !matches!(
                data_type,
                DataType::FixedSizeList(_, _) | DataType::Struct(_)
            )
}

pub(super) fn fixed_width_bytes(data_type: &DataType) -> Option<usize> {
    match data_type {
        DataType::FixedSizeList(child, dimension) => {
            fixed_width_bytes(child.data_type())?.checked_mul(usize::try_from(*dimension).ok()?)
        }
        _ => data_type.byte_width_opt(),
    }
}

fn is_narrow(arrays: &[ArrayRef], num_values: u64) -> bool {
    match arrays.first().map(|array| array.data_type()) {
        Some(DataType::Binary) => arrays.iter().all(|array| {
            array
                .as_binary::<i32>()
                .value_offsets()
                .windows(2)
                .all(|v| v[1] - v[0] < 256)
        }),
        Some(DataType::LargeBinary) => arrays.iter().all(|array| {
            array
                .as_binary::<i64>()
                .value_offsets()
                .windows(2)
                .all(|v| v[1] - v[0] < 256)
        }),
        Some(DataType::Utf8) => arrays.iter().all(|array| {
            array
                .as_string::<i32>()
                .value_offsets()
                .windows(2)
                .all(|v| v[1] - v[0] < 256)
        }),
        Some(DataType::LargeUtf8) => arrays.iter().all(|array| {
            array
                .as_string::<i64>()
                .value_offsets()
                .windows(2)
                .all(|v| v[1] - v[0] < 256)
        }),
        Some(data_type) if fixed_width_bytes(data_type).is_some() => {
            fixed_width_bytes(data_type).is_some_and(|width| width < 256)
        }
        _ => PrimitiveStructuralEncoder::is_narrow(&DataBlock::from_arrays(arrays, num_values)),
    }
}

fn requests_pcodec(encoding_metadata: &HashMap<String, String>) -> bool {
    encoding_metadata
        .get(COMPRESSION_META_KEY)
        .is_some_and(|scheme| scheme == PCODEC_COMPRESSION)
}

/// Whether pcodec can store these leaf arrays: it rejects fixed-size lists
/// with null items, which then keep the usual layout choice.
fn pcodec_applies(encoding_metadata: &HashMap<String, String>, arrays: &[ArrayRef]) -> bool {
    requests_pcodec(encoding_metadata)
        && arrays.iter().all(|array| {
            let mut array = array.as_ref();
            while let Some(fsl) = array.as_fixed_size_list_opt() {
                array = fsl.values().as_ref();
                if array.null_count() > 0 {
                    return false;
                }
            }
            true
        })
}

#[derive(Debug)]
pub(super) struct PlanarPrimitiveEncoding {
    pub compression: Arc<dyn CompressionStrategy>,
}

impl PrimitivePageEncodingBehavior for PlanarPrimitiveEncoding {
    fn allows_dictionary(&self) -> bool {
        self.compression.allows_dictionary()
    }

    fn validate_field(&self, field: &Field, _metadata: &HashMap<String, String>) -> Result<()> {
        self.compression.minichunk_size(field).map(|_| ())
    }

    fn try_plan_pre_encoded_page(
        &self,
        ctx: &PrimitivePlanContext<'_>,
        pre_encoded: &mut Option<super::streaming_dict::PreEncodedPage>,
        normalized: &NormalizedStructuralPlan,
        row_number: u64,
        num_rows: u64,
        num_values: u64,
    ) -> Result<Option<PrimitivePageData>> {
        let Some(pre_encoded) = pre_encoded.take() else {
            return Ok(None);
        };
        match pre_encoded {
            super::streaming_dict::PreEncodedPage::AllNull { .. } => Ok(Some(PrimitivePageData {
                arrays: Vec::new(),
                pre_encoded: None,
                structure: PrimitivePageStructure::Sparse {
                    plan: sparse::writer::plan(normalized, num_values)?,
                    constant: None,
                },
                row_number,
                num_rows,
            })),
            super::streaming_dict::PreEncodedPage::Dictionary(pre) => {
                let (repdef, budget) = normalized.serialize_with_miniblock_repdef_budget(
                    miniblock::max_repdef_levels_per_chunk,
                    num_rows,
                    num_values,
                )?;
                let requested = ctx.encoding_metadata.get(STRUCTURAL_ENCODING_META_KEY);
                let nontrivial =
                    repdef.repetition_levels.is_some() || repdef.definition_levels.is_some();
                let sparse_for_budget = requested.is_none()
                    && matches!(
                        budget,
                        crate::repdef::MiniBlockRepDefBudget::RequiresPageSplit(_)
                            | crate::repdef::MiniBlockRepDefBudget::SingleRowOverBudget(_)
                    );
                let sparse_wide = requested.is_none()
                    && !requests_pcodec(ctx.encoding_metadata)
                    && pre.valid_count < pre.num_values / 2
                    && pre.max_value_len >= 256;
                if nontrivial && (sparse_for_budget || sparse_wide) {
                    Ok(Some(PrimitivePageData {
                        arrays: Vec::new(),
                        pre_encoded: Some(super::streaming_dict::PreEncodedPage::Dictionary(pre)),
                        structure: PrimitivePageStructure::Sparse {
                            plan: sparse::writer::plan(normalized, num_values)?,
                            constant: None,
                        },
                        row_number,
                        num_rows,
                    }))
                } else {
                    Ok(Some(PrimitivePageData {
                        arrays: Vec::new(),
                        pre_encoded: Some(super::streaming_dict::PreEncodedPage::Dictionary(pre)),
                        structure: PrimitivePageStructure::Dense {
                            repdef,
                            single_row_miniblock_repdef_levels: None,
                        },
                        row_number,
                        num_rows,
                    }))
                }
            }
        }
    }

    fn try_plan_pages(
        &self,
        ctx: &PrimitivePlanContext<'_>,
        arrays: &[ArrayRef],
        normalized: &NormalizedStructuralPlan,
        row_number: u64,
        num_rows: u64,
        num_values: u64,
    ) -> Result<Option<Vec<PrimitivePageData>>> {
        let requested = ctx.encoding_metadata.get(STRUCTURAL_ENCODING_META_KEY);
        let explicit_sparse =
            requested.is_some_and(|v| v.eq_ignore_ascii_case(STRUCTURAL_ENCODING_SPARSE));
        let trivial = normalized.layers().all(|layer| {
            matches!(layer,
            crate::repdef::NormalizedStructuralLayer::Validity { validity, .. }
                if validity.is_none_or(|v| v.count_set_bits() == v.len()))
        });
        let has_lists = normalized
            .layers()
            .any(|layer| matches!(layer, crate::repdef::NormalizedStructuralLayer::List { .. }));
        let has_fsl = normalized.layers().any(|layer| {
            matches!(
                layer,
                crate::repdef::NormalizedStructuralLayer::FixedSizeList { .. }
            )
        });
        // Slot domains avoid expanding nested fixed-size-list children into
        // dense structural events before a sparse page has even been selected.
        if (explicit_sparse && !trivial)
            || (requested.is_none()
                && has_lists
                && (has_fsl
                    || (num_rows > miniblock::max_repdef_levels_per_chunk(1)
                        && num_values < num_rows / 16)))
        {
            return Ok(Some(vec![PrimitivePageData {
                arrays: arrays.to_vec(),
                pre_encoded: None,
                structure: PrimitivePageStructure::Sparse {
                    plan: sparse::writer::plan(normalized, num_values)?,
                    constant: None,
                },
                row_number,
                num_rows,
            }]));
        }
        let (repdef, budget) = normalized.serialize_with_miniblock_repdef_budget(
            miniblock::max_repdef_levels_per_chunk,
            num_rows,
            num_values,
        )?;
        let validity = PrimitiveStructuralEncoder::leaf_validity(&repdef, num_values as usize)?;
        let no_values = num_values == 0
            || validity.as_ref().is_some_and(|v| v.count_set_bits() == 0)
            || matches!(ctx.field.data_type(), DataType::Struct(fields) if fields.is_empty());
        let constant = if no_values || trivial || !inline_type(&ctx.field.data_type()) {
            None
        } else {
            PrimitiveStructuralEncoder::find_constant_scalar(arrays, validity.as_ref())?
                .and_then(|scalar| lance_arrow::scalar::try_inline_value(&scalar))
        };
        let nontrivial = repdef.repetition_levels.is_some() || repdef.definition_levels.is_some();
        let sparse_for_budget = requested.is_none()
            && matches!(
                budget,
                crate::repdef::MiniBlockRepDefBudget::RequiresPageSplit(_)
                    | crate::repdef::MiniBlockRepDefBudget::SingleRowOverBudget(_)
            );
        // Wide mostly-null leaves benefit from per-value addressing even when the
        // dense level stream fits a page. Explicit dense requests remain authoritative.
        // pcodec values stay dense so their chunks can be compressed.
        let sparse_wide = requested.is_none()
            && !pcodec_applies(ctx.encoding_metadata, arrays)
            && validity
                .as_ref()
                .is_some_and(|v| v.count_set_bits() < v.len() / 2)
            && !is_narrow(arrays, num_values);
        if (nontrivial
            && (explicit_sparse || sparse_for_budget || sparse_wide || constant.is_some()))
            || no_values
        {
            return Ok(Some(vec![PrimitivePageData {
                arrays: arrays.to_vec(),
                pre_encoded: None,
                structure: PrimitivePageStructure::Sparse {
                    plan: sparse::writer::plan(normalized, num_values)?,
                    constant,
                },
                row_number,
                num_rows,
            }]));
        }
        let mut pages = PrimitiveStructuralEncoder::split_dense_pages(
            ctx,
            arrays.to_vec(),
            repdef,
            budget,
            row_number,
            num_rows,
        )?;
        // The page had values before the split, but a long run of null or empty lists can
        // leave some of the new pages without any. Dense structure cannot describe those.
        if pages.len() > 1 {
            for page in &mut pages {
                let PrimitivePageStructure::Dense { repdef, .. } = &page.structure else {
                    continue;
                };
                // Level 0 is a valid leaf. Without definition levels every leaf is valid.
                let has_values = repdef
                    .definition_levels
                    .as_ref()
                    .is_none_or(|levels| levels.contains(&0));
                if has_values {
                    continue;
                }
                let start = (page.row_number - row_number) as usize;
                let num_top_level_rows = page.num_rows / normalized.page_rows_per_row();
                let rows = normalized.slice_rows(start..start + num_top_level_rows as usize);
                let num_values = page.arrays.iter().map(|array| array.len() as u64).sum();
                page.structure = PrimitivePageStructure::Sparse {
                    plan: sparse::writer::plan(&rows, num_values)?,
                    constant: None,
                };
            }
        }
        Ok(Some(pages))
    }

    fn try_encode_page(
        &self,
        ctx: &PrimitiveEncodeContext,
        page: PrimitivePageData,
    ) -> Result<PrimitiveEncodeAttempt> {
        if matches!(page.structure, PrimitivePageStructure::Sparse { .. }) {
            let PrimitivePageData {
                arrays,
                pre_encoded,
                structure: PrimitivePageStructure::Sparse { plan, constant },
                row_number,
                num_rows,
            } = page
            else {
                return Err(Error::internal(
                    "Planar sparse page lost its structural plan",
                ));
            };
            return sparse::planar::encode(
                ctx,
                arrays,
                pre_encoded,
                plan,
                constant,
                row_number,
                num_rows,
                self.compression.clone(),
            );
        }
        // Nontrivial constant pages were selected before dense page splitting.
        // Only all-valid pages still need constant detection here.
        let all_valid = matches!(&page.structure, PrimitivePageStructure::Dense { repdef, .. }
            if repdef.repetition_levels.is_none() && repdef.definition_levels.is_none());
        let attempt = if all_valid && inline_type(&ctx.field.data_type()) {
            ConstantPrimitiveEncoding.try_encode_page(ctx, page)?
        } else {
            PrimitiveEncodeAttempt::Unhandled(page)
        };
        let page = match attempt {
            PrimitiveEncodeAttempt::Encoded(mut page) => {
                let PageEncoding::Structural(layout) = page.description else {
                    return Err(Error::internal(
                        "Dense constant encoder returned unexpected metadata",
                    ));
                };
                // Arbitrary scalar buffers remain a value-engine concern. Encode
                // these with the ordinary dense path instead of inventing a second
                // scalar wire representation in the planar format.
                if matches!(&layout.layout, Some(metadata::page_layout::Layout::ConstantLayout(c)) if c.inline_value.is_some())
                {
                    page.description = PageEncoding::from(from_dense_execution(*layout)?);
                    return Ok(PrimitiveEncodeAttempt::Encoded(page));
                }
                return Err(Error::internal(
                    "Non-inline constant reached the planar constant encoder",
                ));
            }
            PrimitiveEncodeAttempt::Unhandled(page) => page,
            PrimitiveEncodeAttempt::FullZip(request) => {
                return Ok(PrimitiveEncodeAttempt::FullZip(request));
            }
            PrimitiveEncodeAttempt::MiniBlock(request) => {
                return Ok(PrimitiveEncodeAttempt::MiniBlock(request));
            }
            PrimitiveEncodeAttempt::FixedSizeList(request) => {
                return Ok(PrimitiveEncodeAttempt::FixedSizeList(request));
            }
        };
        let mut dense_ctx = ctx.clone();
        if dense_ctx
            .encoding_metadata
            .get(STRUCTURAL_ENCODING_META_KEY)
            .is_some_and(|v| v.eq_ignore_ascii_case(STRUCTURAL_ENCODING_SPARSE))
        {
            let mut metadata = (*dense_ctx.encoding_metadata).clone();
            metadata.remove(STRUCTURAL_ENCODING_META_KEY);
            dense_ctx.encoding_metadata = Arc::new(metadata);
        }
        // pcodec compresses runs of rows, which the per-value full-zip layout
        // cannot provide, so wide pcodec values use mini-block as well.
        let requested = dense_ctx
            .encoding_metadata
            .get(STRUCTURAL_ENCODING_META_KEY);
        if requests_pcodec(&dense_ctx.encoding_metadata)
            && requested.is_some_and(|v| v.eq_ignore_ascii_case(STRUCTURAL_ENCODING_FULLZIP))
        {
            return Err(Error::invalid_input(format!(
                "Field '{}' requests pcodec compression, which cannot be used with {}={}",
                dense_ctx.field.name, STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_FULLZIP
            )));
        }
        if requested.is_none() && pcodec_applies(&dense_ctx.encoding_metadata, &page.arrays) {
            let mut metadata = (*dense_ctx.encoding_metadata).clone();
            metadata.insert(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
            );
            dense_ctx.encoding_metadata = Arc::new(metadata);
        }
        match PrimitiveStructuralEncoder::encode_dense_page(
            dense_ctx,
            page,
            self.compression.clone(),
            MiniblockChunkSize::U32,
            ComplexNullEncoding::CompressedLevels,
            DictionaryEncodingPolicy::Planar,
        )? {
            DensePageEncoding::Encoded(page) => Ok(PrimitiveEncodeAttempt::Encoded(
                PageFinalizer::DensePlanar.finalize(page)?,
            )),
            DensePageEncoding::FullZip(mut request) => {
                request.finalizer = PageFinalizer::DensePlanar;
                Ok(PrimitiveEncodeAttempt::FullZip(request))
            }
            DensePageEncoding::MiniBlock(mut request) => {
                request.finalizer = PageFinalizer::DensePlanar;
                Ok(PrimitiveEncodeAttempt::MiniBlock(request))
            }
            DensePageEncoding::FixedSizeList(mut request) => {
                request.finalizer = PageFinalizer::DensePlanar;
                Ok(PrimitiveEncodeAttempt::FixedSizeList(request))
            }
        }
    }
}

/// Validate the planar envelope before entering shared value engines. These
/// checks belong to 2.3 and do not change the stable readers' accepted grammar.
pub(super) fn validate_page(
    page: &PageInfo,
    layout: &crate::format::pb23::PlanarLayout,
    field: &Field,
    decompressors: &PlanarDecompressionStrategy<'_>,
) -> Result<()> {
    use crate::format::pb23::{structural_plane::Codec as Structure, value_plane::Codec as Values};
    let structure = layout
        .structure
        .as_ref()
        .and_then(|s| s.codec.as_ref())
        .ok_or_else(|| Error::invalid_input("Planar page is missing structure"))?;
    let values = layout
        .values
        .as_ref()
        .and_then(|s| s.codec.as_ref())
        .ok_or_else(|| Error::invalid_input("Planar page is missing values"))?;
    for &(position, size) in page.buffer_offsets_and_sizes.iter() {
        position
            .checked_add(size)
            .ok_or_else(|| Error::invalid_input("Planar buffer range overflows"))?;
    }
    let dense = matches!(structure, Structure::Dense(_));
    let expected_buffers = match values {
        Values::Chunked(v) => {
            let compression = v
                .compression
                .as_ref()
                .ok_or_else(|| Error::invalid_input("Planar chunked compression is missing"))?;
            let data_type = field.data_type();
            validate_fixed_size_list_type(compression, &data_type)?;
            #[cfg(feature = "bitpacking")]
            validate_leaf_type(compression, &data_type)?;
            let decoder =
                decompressors.create_miniblock_decompressor(compression, decompressors)?;
            if v.num_buffers != decoder.num_buffers() as u64 {
                return Err(Error::invalid_input(format!(
                    "Planar chunk declares {} value buffers, codec requires {}",
                    v.num_buffers,
                    decoder.num_buffers()
                )));
            }
            if let Some(levels) = &v.levels
                && levels.repetition_index_depth > u16::MAX as u32
            {
                return Err(Error::invalid_input("Planar repetition depth exceeds u16"));
            }
            2 + usize::from(v.dictionary.is_some())
                + usize::from(
                    v.levels
                        .as_ref()
                        .is_some_and(|l| l.repetition_index_depth > 0),
                )
        }
        Values::Zipped(v) => {
            let compression = v
                .compression
                .as_ref()
                .ok_or_else(|| Error::invalid_input("Planar zipped compression is missing"))?;
            validate_fixed_size_list_type(compression, &field.data_type())?;
            if v.levels
                .as_ref()
                .is_some_and(|l| l.bits_repetition > 16 || l.bits_definition > 16)
            {
                return Err(Error::invalid_input("Planar control levels exceed 16 bits"));
            }
            match v.addressing {
                Some(crate::format::pb23::zipped_values::Addressing::BitsPerValue(bits)) => {
                    decompressors.validate_fixed_zip_width(compression, u64::from(bits))?;
                    if dense
                        && let Some(levels) = &v.levels
                        && let Some(&(_, size)) = page.buffer_offsets_and_sizes.first()
                    {
                        let parser = ControlWordParser::new(
                            levels.bits_repetition as u8,
                            levels.bits_definition as u8,
                        );
                        let expected = u64::from(v.num_items)
                            .checked_mul(parser.bytes_per_word() as u64)
                            .and_then(|controls| {
                                u64::from(v.num_visible_items)
                                    .checked_mul(u64::from(bits / 8))?
                                    .checked_add(controls)
                            })
                            .ok_or_else(|| {
                                Error::invalid_input("Planar fixed zipped byte count overflows")
                            })?;
                        if size != expected
                            && !(levels.bits_repetition == 0
                                && has_padded_fixed_control_words(
                                    parser,
                                    u64::from(bits),
                                    page.num_rows,
                                    size,
                                ))
                        {
                            return Err(Error::corrupt_file_named(
                                "full_zip_layout",
                                format!(
                                    "Planar fixed zipped value buffer has {size} bytes, expected {expected}"
                                ),
                            ));
                        }
                    }
                }
                Some(crate::format::pb23::zipped_values::Addressing::BitsPerOffset(bits))
                    if [32, 64].contains(&bits) => {}
                _ => return Err(Error::invalid_input("Planar zipped addressing is invalid")),
            }
            1 + usize::from(v.has_repetition_index())
        }
        Values::Indexed(v) => {
            if dense {
                return Err(Error::invalid_input(
                    "Indexed values require sparse structure",
                ));
            }
            sparse::dictionary::validate(v, field, decompressors)?
        }
        Values::Constant(v) => {
            let dt = field.data_type();
            let width = if dt == DataType::Boolean {
                Some(1)
            } else {
                dt.byte_width_opt()
            };
            if v.scalar.is_empty()
                || v.scalar.len() > 32
                || width != Some(v.scalar.len())
                || matches!(dt, DataType::FixedSizeList(_, _) | DataType::Struct(_))
            {
                return Err(Error::invalid_input(
                    "Planar scalar length does not match its leaf type",
                ));
            }
            0
        }
        Values::None(_) => 0,
    };
    if dense && page.buffer_offsets_and_sizes.len() != expected_buffers {
        return Err(Error::invalid_input(format!(
            "Planar dense page has {} buffers, expected {expected_buffers}",
            page.buffer_offsets_and_sizes.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::PACKED_STRUCT_META_KEY;
    use crate::testing::{TestCases, TestEncoding, check_round_trip_encoding_of_data};
    use arrow_array::{
        FixedSizeListArray, Int32Array, ListArray, StringArray, StructArray, UInt32Array,
        types::Int32Type,
    };
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use arrow_schema::Field as ArrowField;
    use std::collections::HashMap;

    #[rstest::rstest]
    #[case::dense(false, false)]
    #[case::sparse(true, false)]
    #[case::wide_sparse(true, true)]
    #[tokio::test]
    async fn planar_round_trip(#[case] sparse: bool, #[case] wide: bool) {
        let array: ArrayRef = if wide {
            Arc::new(StringArray::from_iter((0..40).map(|i| {
                (i % 11 == 0).then(|| format!("{i:04}{}", "x".repeat(1024)))
            })))
        } else {
            Arc::new(Int32Array::from_iter(
                (0..40).map(|i| (!sparse || i % 3 == 0).then_some(i)),
            ))
        };
        let cases = TestCases::default()
            .with_encoding(TestEncoding::StructuralSparse)
            .with_page_sizes(vec![1 << 20])
            .with_ingest_batch_counts([1, 3])
            .with_range(2..27)
            .with_indices(vec![0, 1, 11, 22, 39])
            .with_batch_size(7)
            .with_verify_encoding(Arc::new(move |columns, _| {
                for column in columns {
                    for page in &column.final_pages {
                        assert!(matches!(page.description, PageEncoding::Planar(_)));
                    }
                }
            }));
        let metadata = if sparse {
            HashMap::from([(STRUCTURAL_ENCODING_META_KEY.to_owned(), "sparse".to_owned())])
        } else {
            HashMap::new()
        };
        check_round_trip_encoding_of_data(vec![array], &cases, metadata).await;
    }

    #[rstest::rstest]
    #[case::constant(false)]
    #[case::none(true)]
    #[tokio::test]
    async fn planar_sparse_constant_and_none(#[case] all_null: bool) {
        let array: ArrayRef = Arc::new(Int32Array::from_iter(
            (0..40).map(|i| (!all_null && i % 3 == 0).then_some(42)),
        ));
        let cases = TestCases::default()
            .with_encoding(TestEncoding::StructuralSparse)
            .with_page_sizes(vec![1 << 20])
            .with_ingest_batch_counts([1])
            .with_range(2..27)
            .with_indices(vec![0, 1, 3, 39])
            .with_batch_size(7)
            .with_verify_encoding(Arc::new(move |columns, _| {
                for column in columns {
                    for page in &column.final_pages {
                        let PageEncoding::Planar(layout) = &page.description else {
                            panic!("Expected planar page");
                        };
                        assert!(layout.sparse().is_some());
                        let values = layout.values.as_ref().unwrap().codec.as_ref().unwrap();
                        assert_eq!(
                            matches!(values, crate::format::pb23::value_plane::Codec::None(_)),
                            all_null
                        );
                        if !all_null {
                            assert!(matches!(
                                values,
                                crate::format::pb23::value_plane::Codec::Constant(_)
                            ));
                        }
                    }
                }
            }));
        check_round_trip_encoding_of_data(vec![array], &cases, HashMap::new()).await;
    }

    /// Splitting a list column into dense pages can leave a page with no values. Only sparse
    /// structure can describe that page, and the pages with values keep the requested layout.
    #[rstest::rstest]
    #[case::int(Arc::new(Int32Array::from(vec![Some(1), Some(2), None])), false)]
    #[case::utf8(Arc::new(StringArray::from(vec![Some("a"), Some("bc"), None])), false)]
    #[case::vector(
        Arc::new(FixedSizeListArray::from_iter_primitive::<Int32Type, _, _>(
            [Some([Some(1), Some(2)]), Some([Some(3), Some(4)]), None],
            2,
        )),
        false
    )]
    #[case::nested_list(
        Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(
            [Some(vec![Some(1)]), Some(vec![Some(2), Some(3)]), None],
        )),
        false
    )]
    #[case::nested_struct(nullable_struct(), false)]
    #[case::packed_struct(nullable_struct(), true)]
    #[tokio::test]
    async fn split_page_without_values_is_sparse(
        #[case] items: ArrayRef,
        #[case] packed: bool,
        #[values("empty_lists", "null_lists", "null_items")] gap: &str,
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)] layout: &str,
    ) {
        const GAP: usize = 200_000;
        const NULL_ITEM: u32 = 2;

        // Two lists with values, a gap without any, and one more list with a value.
        let in_gap = |row: usize| (2..GAP + 2).contains(&row);
        let has_item =
            |row: usize| !in_gap(row) || (gap == "null_items" && row.is_multiple_of(100));
        let rows = GAP + 3;
        let indices =
            UInt32Array::from_iter_values((0..rows).filter(|row| has_item(*row)).map(|row| {
                if in_gap(row) {
                    NULL_ITEM
                } else {
                    row as u32 % 2
                }
            }));
        let items = arrow_select::take::take(&items, &indices, None).unwrap();
        let mut item_field = ArrowField::new("item", items.data_type().clone(), true);
        if packed {
            item_field = item_field.with_metadata(HashMap::from([(
                PACKED_STRUCT_META_KEY.to_owned(),
                "true".to_owned(),
            )]));
        }
        let validity =
            (gap == "null_lists").then(|| NullBuffer::from_iter((0..rows).map(|row| !in_gap(row))));
        let array = Arc::new(ListArray::new(
            Arc::new(item_field),
            OffsetBuffer::from_lengths((0..rows).map(|row| usize::from(has_item(row)))),
            items,
            validity,
        ));

        let last = rows as u64 - 1;
        let cases = TestCases::default()
            .with_encoding(TestEncoding::StructuralSparse)
            .with_page_sizes(vec![64 << 20])
            .with_ingest_batch_counts([1, 3])
            .with_range(0..3)
            .with_range(100_000..100_101)
            .with_range(last - 1..last + 1)
            .with_indices(vec![0, 1, 2, 100_000, last - 1, last])
            .with_batch_size(50_000)
            .with_verify_column_pages(Arc::new(|columns| {
                use crate::format::pb23::value_plane::Codec;
                let layouts = columns
                    .iter()
                    .flat_map(|column| column.page_infos.iter())
                    .map(|page| match &page.encoding {
                        PageEncoding::Planar(layout) => layout,
                        _ => panic!("Expected planar page"),
                    })
                    .collect::<Vec<_>>();
                assert!(layouts.iter().any(|layout| layout.sparse().is_some()));
                assert!(layouts.iter().any(|layout| layout.sparse().is_none()));
                for layout in layouts {
                    let values = layout.values.as_ref().unwrap().codec.as_ref().unwrap();
                    assert_eq!(layout.sparse().is_some(), matches!(values, Codec::None(_)));
                }
            }));
        let metadata =
            HashMap::from([(STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned())]);
        check_round_trip_encoding_of_data(vec![array], &cases, metadata).await;
    }

    fn nullable_struct() -> ArrayRef {
        Arc::new(StructArray::new(
            vec![ArrowField::new("value", DataType::Int32, true)].into(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 0]))],
            Some(NullBuffer::from(vec![true, true, false])),
        ))
    }

    #[rstest::rstest]
    #[case::utf8(DataType::Utf8)]
    #[case::large_utf8(DataType::LargeUtf8)]
    #[case::binary(DataType::Binary)]
    #[case::large_binary(DataType::LargeBinary)]
    #[tokio::test]
    async fn planar_indexed_round_trip(
        #[case] data_type: DataType,
        #[values("leaf", "struct", "list")] nesting: &str,
    ) {
        // A dictionary larger than 64 KiB reaches automatic Indexed selection.
        // Relatively prime null periods retain every item in the dictionary.
        let strings = StringArray::from_iter(
            (0..1000).map(|i| (i % 11 != 0).then(|| format!("{:03}{}", i % 100, "x".repeat(1024)))),
        );
        let values = arrow_cast::cast(&strings, &data_type).unwrap();
        let array = if nesting == "leaf" {
            values
        } else {
            let structs: ArrayRef = Arc::new(arrow_array::StructArray::new(
                vec![Arc::new(ArrowField::new("value", data_type, true))].into(),
                vec![values],
                Some(NullBuffer::from_iter((0..1000).map(|i| i % 7 != 0))),
            ));
            if nesting == "list" {
                Arc::new(arrow_array::ListArray::new(
                    Arc::new(ArrowField::new("item", structs.data_type().clone(), true)),
                    arrow_buffer::OffsetBuffer::from_lengths(std::iter::repeat_n(2, 500)),
                    structs,
                    Some(NullBuffer::from_iter((0..500).map(|i| i % 13 != 0))),
                )) as ArrayRef
            } else {
                structs
            }
        };
        let rows = array.len() as u64;
        let cases = TestCases::default()
            .with_encoding(TestEncoding::StructuralSparse)
            .with_page_sizes(vec![2 << 20])
            .with_ingest_batch_counts([1])
            .with_range(3..rows - 1)
            .with_indices(vec![0, 1, 7, 11, 13, 99, 100, 101, rows - 1])
            .with_indices((0..rows).step_by(7).collect())
            .with_batch_size(37)
            .with_expected_encoding("indexed");
        check_round_trip_encoding_of_data(
            vec![array],
            &cases,
            HashMap::from([(STRUCTURAL_ENCODING_META_KEY.to_owned(), "sparse".to_owned())]),
        )
        .await;
    }

    #[tokio::test]
    async fn planar_sparse_wide_fixed_size_list() {
        let values: ArrayRef = Arc::new(Int32Array::from_iter_values(0..4096));
        let array: ArrayRef = Arc::new(FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", DataType::Int32, true)),
            128,
            values,
            Some(NullBuffer::from_iter((0..32).map(|i| i % 7 == 0))),
        ));
        let cases = TestCases::default()
            .with_encoding(TestEncoding::StructuralSparse)
            .with_page_sizes(vec![1 << 20])
            .with_ingest_batch_counts([1])
            .with_range(2..27)
            .with_indices(vec![0, 1, 7, 14, 31])
            .with_batch_size(7);
        check_round_trip_encoding_of_data(
            vec![array],
            &cases,
            HashMap::from([(STRUCTURAL_ENCODING_META_KEY.to_owned(), "sparse".to_owned())]),
        )
        .await;
    }
    #[rstest::rstest]
    #[case::struct_only(false)]
    #[case::inside_list(true)]
    #[tokio::test]
    async fn sparse_zipped_respects_null_ancestors(#[case] inside_list: bool) {
        use arrow_array::{ListArray, StructArray};
        use arrow_buffer::{OffsetBuffer, ScalarBuffer};
        let values: ArrayRef =
            Arc::new(StringArray::from_iter((0..12).map(|i| {
                (i % 5 != 0).then(|| format!("{i}{}", "x".repeat(1024)))
            })));
        let structs: ArrayRef = Arc::new(StructArray::new(
            vec![Arc::new(ArrowField::new("value", DataType::Utf8, true))].into(),
            vec![values],
            Some(NullBuffer::from_iter((0..12).map(|i| i % 3 != 0))),
        ));
        let array = if inside_list {
            Arc::new(ListArray::new(
                Arc::new(ArrowField::new("item", structs.data_type().clone(), true)),
                OffsetBuffer::new(ScalarBuffer::from(vec![0, 2, 2, 5, 8, 10, 12])),
                structs,
                Some(NullBuffer::from(vec![true, false, true, true, false, true])),
            )) as ArrayRef
        } else {
            structs
        };
        let cases = TestCases::default()
            .with_encoding(TestEncoding::StructuralSparse)
            .with_page_sizes(vec![1 << 20])
            .with_ingest_batch_counts([1, 3])
            .with_range(1..5)
            .with_indices(vec![0, 1, 3, 5])
            .with_batch_size(2)
            .with_verify_encoding(Arc::new(|columns, _| {
                for column in columns {
                    for page in &column.final_pages {
                        let PageEncoding::Planar(layout) = &page.description else {
                            panic!("expected planar page");
                        };
                        assert!(layout.sparse().is_some());
                        assert!(matches!(
                            layout.values.as_ref().unwrap().codec,
                            Some(crate::format::pb23::value_plane::Codec::Zipped(_))
                        ));
                    }
                }
            }));
        check_round_trip_encoding_of_data(
            vec![array],
            &cases,
            HashMap::from([(STRUCTURAL_ENCODING_META_KEY.to_owned(), "sparse".to_owned())]),
        )
        .await;
    }

    #[tokio::test]
    async fn planar_fixed_zipped_packed_struct_golden_bytes_and_io_bounds() {
        use std::ops::Range;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use arrow_array::types::{UInt8Type, UInt64Type};
        use arrow_array::{ListArray, StructArray, UInt8Array, UInt64Array, make_array};
        use arrow_schema::Fields;
        use bytes::Bytes;
        use futures::FutureExt;
        use futures::future::BoxFuture;

        use crate::EncodingsIo;
        use crate::compression::DefaultDecompressionStrategy;
        use crate::decoder::{
            ColumnInfo, FilterExpression, PageInfo, SchedulerContext, StructuralFieldScheduler,
        };
        use crate::encodings::logical::primitive::StructuralPrimitiveFieldScheduler;
        use crate::format::{EncodingUtils, metadata, pb23};
        use crate::repdef::CompositeRepDefUnraveler;

        #[derive(Debug)]
        struct CountingIo {
            bytes: Bytes,
            requests: AtomicUsize,
            ranges_requested: AtomicUsize,
        }

        impl CountingIo {
            fn new(bytes: Vec<u8>) -> Arc<Self> {
                Arc::new(Self {
                    bytes: Bytes::from(bytes),
                    requests: AtomicUsize::new(0),
                    ranges_requested: AtomicUsize::new(0),
                })
            }

            fn requests(&self) -> usize {
                self.requests.load(Ordering::SeqCst)
            }
        }

        impl EncodingsIo for CountingIo {
            fn submit_request(
                &self,
                ranges: Vec<Range<u64>>,
                _priority: u64,
            ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
                self.requests.fetch_add(1, Ordering::SeqCst);
                self.ranges_requested
                    .fetch_add(ranges.len(), Ordering::SeqCst);
                let out = ranges
                    .into_iter()
                    .map(|r| self.bytes.slice(r.start as usize..r.end as usize))
                    .collect();
                std::future::ready(Ok(out)).boxed()
            }

            fn submit_single(
                &self,
                range: Range<u64>,
                _priority: u64,
            ) -> BoxFuture<'static, Result<Bytes>> {
                self.requests.fetch_add(1, Ordering::SeqCst);
                self.ranges_requested.fetch_add(1, Ordering::SeqCst);
                let out = self.bytes.slice(range.start as usize..range.end as usize);
                std::future::ready(Ok(out)).boxed()
            }
        }

        let blob_fields: Fields = vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("size", DataType::UInt64, false),
            ArrowField::new("blob_uri", DataType::Utf8, false),
        ]
        .into();
        let packed_meta = HashMap::from([(
            crate::constants::PACKED_STRUCT_META_KEY.to_string(),
            "true".to_string(),
        )]);
        let struct_field = Field::try_from(
            &ArrowField::new("blob", DataType::Struct(blob_fields.clone()), true)
                .with_metadata(packed_meta),
        )
        .unwrap();

        let all_const_comp = EncodingUtils::packed_struct_variable(vec![
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(vec![4_u8].into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(64_u64.to_le_bytes().to_vec().into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(b"pack_0.blob".to_vec().into())),
                0,
            ),
        ]);

        // Helper to decode a single-page planar column over a range.
        async fn decode_page(
            field: &Field,
            page: PageInfo,
            io: Arc<CountingIo>,
            range: Range<u64>,
            list_mode: bool,
            cache_rep_index: bool,
        ) -> Result<ArrayRef> {
            let col_info = Arc::new(ColumnInfo::new(
                0,
                Arc::new([page]),
                Vec::new(),
                Default::default(),
            ));
            let decompressors: Arc<dyn crate::compression::DecompressionStrategy> =
                Arc::new(DefaultDecompressionStrategy::default());
            let mut scheduler = StructuralPrimitiveFieldScheduler::try_new_lazy(
                col_info,
                decompressors,
                cache_rep_index,
                field,
            )?;
            let io_dyn: Arc<dyn EncodingsIo> = io;
            let cache = Arc::new(lance_core::cache::LanceCache::no_cache());
            let mut context = SchedulerContext::new(io_dyn, cache);
            let filter = FilterExpression::no_filter();
            scheduler
                .initialize(Some(std::slice::from_ref(&range)), &filter, &context)
                .await?;
            let mut job = scheduler.schedule_ranges(std::slice::from_ref(&range), &filter)?;
            let scan_lines = job.schedule_next(&mut context)?;
            let unloaded = scan_lines
                .into_iter()
                .flat_map(|line| line.decoders)
                .next()
                .unwrap()
                .into_structural();
            let mut page_dec = unloaded.0.await?.decoder;
            let decoded = page_dec.drain(range.end - range.start)?.decode()?;
            let mut unraveler = CompositeRepDefUnraveler::new(vec![decoded.repdef]);
            if list_mode {
                let data = decoded.data.into_arrow(field.data_type(), true)?;
                let array = make_array(data);
                let (offsets, nulls) = unraveler.unravel_offsets::<i32>()?;
                Ok(Arc::new(ListArray::new(
                    Arc::new(ArrowField::new("item", field.data_type(), false)),
                    offsets,
                    array,
                    nulls,
                )) as ArrayRef)
            } else {
                let num_values = (range.end - range.start) as usize;
                let validity = unraveler.unravel_validity(num_values)?;
                let data = decoded.data.into_arrow(field.data_type(), true)?;
                let data = if let Some(validity) = validity {
                    data.into_builder().nulls(Some(validity)).build()?
                } else {
                    data
                };
                Ok(make_array(data))
            }
        }

        // Case A: Dense all-constant (B == 0, no control words) -> 0-byte Buffer 0, ZERO I/O requests!
        let dense_const_layout = pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                    layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
                })),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Zipped(pb23::ZippedValues {
                    compression: Some(all_const_comp.clone()),
                    levels: Some(pb23::DenseZipLevels::default()),
                    addressing: Some(pb23::zipped_values::Addressing::BitsPerValue(0)),
                    num_items: 4,
                    num_visible_items: 4,
                })),
            }),
        };
        let io_zero = CountingIo::new(Vec::new());
        let page_zero = PageInfo {
            num_rows: 4,
            priority: 0,
            buffer_offsets_and_sizes: Arc::from([(0_u64, 0_u64)]),
            encoding: PageEncoding::from(dense_const_layout.clone()),
        };
        let arr = decode_page(
            &struct_field,
            page_zero,
            io_zero.clone(),
            1..3,
            false,
            false,
        )
        .await
        .unwrap();
        assert_eq!(
            io_zero.requests(),
            0,
            "B=0 without control words must skip Buffer 0 I/O"
        );
        let sa = arr.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(sa.len(), 2);
        assert_eq!(
            sa.column(2).as_any().downcast_ref::<StringArray>().unwrap(),
            &StringArray::from(vec!["pack_0.blob", "pack_0.blob"])
        );

        // Non-zero Buffer 0 on B=0 without control words must be rejected.
        let bad_page_zero = PageInfo {
            num_rows: 4,
            priority: 0,
            buffer_offsets_and_sizes: Arc::from([(0_u64, 4_u64)]),
            encoding: PageEncoding::from(dense_const_layout),
        };
        assert!(
            decode_page(
                &struct_field,
                bad_page_zero,
                CountingIo::new(vec![0; 4]),
                0..4,
                false,
                false,
            )
            .await
            .is_err()
        );

        // Case B: Dense all-constant WITH definition control words (B == 0, bits_def = 1 -> 4 bytes of control words).
        let dense_def_layout = pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                    layers: vec![metadata::RepDefLayer::RepdefNullableItem as i32],
                })),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Zipped(pb23::ZippedValues {
                    compression: Some(all_const_comp.clone()),
                    levels: Some(pb23::DenseZipLevels {
                        bits_repetition: 0,
                        bits_definition: 1,
                    }),
                    addressing: Some(pb23::zipped_values::Addressing::BitsPerValue(0)),
                    num_items: 4,
                    num_visible_items: 4,
                })),
            }),
        };
        // Control words: row 0 valid (0), row 1 null (1), row 2 valid (0), row 3 null (1).
        let def_io = CountingIo::new(vec![0_u8, 1_u8, 0_u8, 1_u8]);
        let def_page = PageInfo {
            num_rows: 4,
            priority: 0,
            buffer_offsets_and_sizes: Arc::from([(0_u64, 4_u64)]),
            encoding: PageEncoding::from(dense_def_layout.clone()),
        };
        let def_arr = decode_page(&struct_field, def_page, def_io, 0..4, false, false)
            .await
            .unwrap();
        assert_eq!(def_arr.len(), 4);
        assert!(def_arr.is_valid(0));
        assert!(def_arr.is_null(1));
        assert!(def_arr.is_valid(2));
        assert!(def_arr.is_null(3));

        // All-null slice (visible_items == 0 in decoded slice) must decode cleanly without panicking.
        let all_null_def_page = PageInfo {
            num_rows: 4,
            priority: 0,
            buffer_offsets_and_sizes: Arc::from([(0_u64, 4_u64)]),
            encoding: PageEncoding::from(dense_def_layout),
        };
        let all_null_arr = decode_page(
            &struct_field,
            all_null_def_page,
            CountingIo::new(vec![1_u8, 1_u8, 1_u8, 1_u8]),
            0..4,
            false,
            false,
        )
        .await
        .unwrap();
        assert_eq!(all_null_arr.len(), 4);
        assert_eq!(all_null_arr.null_count(), 4);

        // Case C: Dense all-constant WITH repetition control words (B == 0, bits_rep = 1, bits_def = 0)
        // + Buffer 1 rep_index, plus corrupt rep_index rejection (both uncached and cached).
        let dense_rep_layout = pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                    layers: vec![
                        metadata::RepDefLayer::RepdefAllValidList as i32,
                        metadata::RepDefLayer::RepdefAllValidItem as i32,
                    ],
                })),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Zipped(pb23::ZippedValues {
                    compression: Some(all_const_comp.clone()),
                    levels: Some(pb23::DenseZipLevels {
                        bits_repetition: 1,
                        bits_definition: 0,
                    }),
                    addressing: Some(pb23::zipped_values::Addressing::BitsPerValue(0)),
                    num_items: 3,
                    num_visible_items: 3,
                })),
            }),
        };
        // 2 list rows: row 0 has 2 items (rep=1, rep=0), row 1 has 1 item (rep=1).
        // Buffer 0 = [1, 0, 1] (3 bytes); Buffer 1 (rep_index, 1B each) = [0, 2, 3].
        for cache_rep in [false, true] {
            let rep_io = CountingIo::new(vec![1_u8, 0_u8, 1_u8, 0_u8, 2_u8, 3_u8]);
            let rep_page = PageInfo {
                num_rows: 2,
                priority: 0,
                buffer_offsets_and_sizes: Arc::from([(0_u64, 3_u64), (3_u64, 3_u64)]),
                encoding: PageEncoding::from(dense_rep_layout.clone()),
            };
            let rep_arr = decode_page(&struct_field, rep_page, rep_io, 1..2, true, cache_rep)
                .await
                .unwrap();
            let la = rep_arr.as_any().downcast_ref::<ListArray>().unwrap();
            assert_eq!(la.len(), 1);
            assert_eq!(la.value(0).len(), 1);

            // Corrupt rep_index (out-of-bounds endpoint 9 > 3) must be rejected.
            let bad_oob_io = CountingIo::new(vec![1_u8, 0_u8, 1_u8, 0_u8, 2_u8, 9_u8]);
            let bad_oob_page = PageInfo {
                num_rows: 2,
                priority: 0,
                buffer_offsets_and_sizes: Arc::from([(0_u64, 3_u64), (3_u64, 3_u64)]),
                encoding: PageEncoding::from(dense_rep_layout.clone()),
            };
            assert!(
                decode_page(
                    &struct_field,
                    bad_oob_page,
                    bad_oob_io,
                    1..2,
                    true,
                    cache_rep
                )
                .await
                .is_err()
            );

            // Corrupt rep_index (non-monotonic [0, 3, 2]) must be rejected.
            let bad_mono_io = CountingIo::new(vec![1_u8, 0_u8, 1_u8, 0_u8, 3_u8, 2_u8]);
            let bad_mono_page = PageInfo {
                num_rows: 2,
                priority: 0,
                buffer_offsets_and_sizes: Arc::from([(0_u64, 3_u64), (3_u64, 3_u64)]),
                encoding: PageEncoding::from(dense_rep_layout.clone()),
            };
            assert!(
                decode_page(
                    &struct_field,
                    bad_mono_page,
                    bad_mono_io,
                    1..2,
                    true,
                    cache_rep
                )
                .await
                .is_err()
            );
        }

        // Case D: Dense fixed-width promoted VariablePackedStruct (Constant + Flat(64) + Variable(Range(32, 0, 16)))
        // = 24 B/row (192 bits), NO rep_index -> single-row take uses exactly 1 GET of 24 bytes!
        let fixed_comp = EncodingUtils::packed_struct_variable(vec![
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(vec![4_u8].into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::flat(64), 64),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::variable(EncodingUtils::range(32, 0, 16)),
                128,
            ),
        ]);
        let mut fixed_buf = Vec::new();
        for i in 0_u64..3 {
            fixed_buf.extend_from_slice(&(100 + i).to_le_bytes());
            fixed_buf.extend_from_slice(format!("blob_uuid_{i:06}").as_bytes());
        }
        assert_eq!(fixed_buf.len(), 72);
        let fixed_layout = pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                    layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
                })),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Zipped(pb23::ZippedValues {
                    compression: Some(fixed_comp.clone()),
                    levels: Some(pb23::DenseZipLevels::default()),
                    addressing: Some(pb23::zipped_values::Addressing::BitsPerValue(192)),
                    num_items: 3,
                    num_visible_items: 3,
                })),
            }),
        };
        let fixed_io = CountingIo::new(fixed_buf.clone());
        let fixed_page = PageInfo {
            num_rows: 3,
            priority: 0,
            buffer_offsets_and_sizes: Arc::from([(0_u64, 72_u64)]),
            encoding: PageEncoding::from(fixed_layout),
        };
        let single = decode_page(
            &struct_field,
            fixed_page,
            fixed_io.clone(),
            1..2,
            false,
            false,
        )
        .await
        .unwrap();
        assert_eq!(
            fixed_io.requests(),
            1,
            "Fixed-width promoted take must be 1 GET"
        );
        let single_sa = single.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(
            single_sa
                .column(1)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap(),
            &UInt64Array::from(vec![101_u64])
        );
        assert_eq!(
            single_sa
                .column(2)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap(),
            &StringArray::from(vec!["blob_uuid_000001"])
        );

        // A visible null struct still occupies a full fixed-width frame.
        let (fixed_frames, _) = fixed_buf.as_chunks::<24>();
        let interleaved: Vec<u8> = [0, 1, 0]
            .into_iter()
            .zip(fixed_frames)
            .flat_map(|(definition, frame)| {
                std::iter::once(definition).chain(frame.iter().copied())
            })
            .collect();
        let dense_page = PageInfo {
            num_rows: 3,
            priority: 0,
            buffer_offsets_and_sizes: Arc::from([(0_u64, interleaved.len() as u64)]),
            encoding: PageEncoding::from(pb23::PlanarLayout {
                structure: Some(pb23::StructuralPlane {
                    codec: Some(pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                        layers: vec![metadata::RepDefLayer::RepdefNullableItem as i32],
                    })),
                }),
                values: Some(pb23::ValuePlane {
                    codec: Some(pb23::value_plane::Codec::Zipped(pb23::ZippedValues {
                        compression: Some(fixed_comp.clone()),
                        levels: Some(pb23::DenseZipLevels {
                            bits_repetition: 0,
                            bits_definition: 1,
                        }),
                        addressing: Some(pb23::zipped_values::Addressing::BitsPerValue(192)),
                        num_items: 3,
                        num_visible_items: 3,
                    })),
                }),
            }),
        };
        let dense = decode_page(
            &struct_field,
            dense_page,
            CountingIo::new(interleaved),
            1..3,
            false,
            false,
        )
        .await
        .unwrap();
        let dense = dense.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(dense.len(), 2);
        assert!(dense.is_null(0));
        assert!(dense.is_valid(1));
        assert_eq!(dense.column(0).as_primitive::<UInt8Type>().value(1), 4);
        assert_eq!(dense.column(1).as_primitive::<UInt64Type>().value(1), 102);
        assert_eq!(
            dense.column(2).as_string::<i32>().value(1),
            "blob_uuid_000002"
        );

        // Case E: Sparse ZippedValues all-constant (B == 0) with 2 valid slots out of 4 rows.
        // Buffer 0 = 0 bytes (skipped I/O); Buffer 1 = SparseStructure valid positions [1, 3] (Flat u64).
        let mut sparse_pos_buf = Vec::new();
        sparse_pos_buf.extend_from_slice(&1_u64.to_le_bytes());
        sparse_pos_buf.extend_from_slice(&3_u64.to_le_bytes());
        let sparse_structure = pb23::StructuralPlane {
            codec: Some(pb23::structural_plane::Codec::Sparse(
                pb23::SparseStructure {
                    layers: vec![pb23::SparseStructuralLayer {
                        layer: Some(pb23::sparse_structural_layer::Layer::Validity(
                            pb23::SparseValiditySet {
                                meaning:
                                    pb23::sparse_validity_set::Meaning::SparseValidityValidPositions
                                        as i32,
                                positions: Some(EncodingUtils::flat(64)),
                                num_positions: 2,
                            },
                        )),
                    }],
                },
            )),
        };
        let sparse_const_layout = pb23::PlanarLayout {
            structure: Some(sparse_structure.clone()),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Zipped(pb23::ZippedValues {
                    compression: Some(all_const_comp),
                    levels: None,
                    addressing: Some(pb23::zipped_values::Addressing::BitsPerValue(0)),
                    num_items: 2,
                    num_visible_items: 2,
                })),
            }),
        };
        let sparse_io = CountingIo::new(sparse_pos_buf.clone());
        let sparse_page = PageInfo {
            num_rows: 4,
            priority: 0,
            buffer_offsets_and_sizes: Arc::from([(0_u64, 0_u64), (0_u64, 16_u64)]),
            encoding: PageEncoding::from(sparse_const_layout.clone()),
        };
        let sparse_arr = decode_page(
            &struct_field,
            sparse_page,
            sparse_io.clone(),
            0..4,
            false,
            false,
        )
        .await
        .unwrap();
        assert_eq!(
            sparse_io.requests(),
            1,
            "Sparse B=0 must only read structural Buffer 1 and skip Buffer 0"
        );
        assert_eq!(sparse_arr.len(), 4);
        assert!(sparse_arr.is_null(0));
        assert!(sparse_arr.is_valid(1));
        assert!(sparse_arr.is_null(2));
        assert!(sparse_arr.is_valid(3));
        let sparse_sa = sparse_arr.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(
            sparse_sa
                .column(0)
                .as_any()
                .downcast_ref::<UInt8Array>()
                .unwrap()
                .value(1),
            4
        );
        assert_eq!(
            sparse_sa
                .column(2)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(3),
            "pack_0.blob"
        );

        // Sparse B=0 with non-zero Buffer 0 must be rejected.
        let bad_sparse_page = PageInfo {
            num_rows: 4,
            priority: 0,
            buffer_offsets_and_sizes: Arc::from([(0_u64, 8_u64), (0_u64, 16_u64)]),
            encoding: PageEncoding::from(sparse_const_layout),
        };
        assert!(
            decode_page(
                &struct_field,
                bad_sparse_page,
                CountingIo::new(sparse_pos_buf.clone()),
                0..4,
                false,
                false,
            )
            .await
            .is_err()
        );

        // Case F: Sparse ZippedValues fixed-width promoted VariablePackedStruct (B = 192, 2 valid slots).
        let mut sparse_fixed_buf = Vec::new();
        for i in 0_u64..2 {
            sparse_fixed_buf.extend_from_slice(&(200 + i).to_le_bytes());
            sparse_fixed_buf.extend_from_slice(format!("sparse_id_{i:06}").as_bytes());
        }
        assert_eq!(sparse_fixed_buf.len(), 48);
        let pos_offset = sparse_fixed_buf.len() as u64;
        sparse_fixed_buf.extend_from_slice(&sparse_pos_buf);
        let sparse_fixed_layout = pb23::PlanarLayout {
            structure: Some(sparse_structure),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Zipped(pb23::ZippedValues {
                    compression: Some(fixed_comp),
                    levels: None,
                    addressing: Some(pb23::zipped_values::Addressing::BitsPerValue(192)),
                    num_items: 2,
                    num_visible_items: 2,
                })),
            }),
        };
        let sparse_fixed_page = PageInfo {
            num_rows: 4,
            priority: 0,
            buffer_offsets_and_sizes: Arc::from([(0_u64, 48_u64), (pos_offset, 16_u64)]),
            encoding: PageEncoding::from(sparse_fixed_layout),
        };
        let sparse_fixed_arr = decode_page(
            &struct_field,
            sparse_fixed_page,
            CountingIo::new(sparse_fixed_buf),
            0..4,
            false,
            false,
        )
        .await
        .unwrap();
        assert_eq!(sparse_fixed_arr.len(), 4);
        assert!(sparse_fixed_arr.is_null(0));
        assert!(sparse_fixed_arr.is_valid(1));
        assert!(sparse_fixed_arr.is_null(2));
        assert!(sparse_fixed_arr.is_valid(3));
        let sf_sa = sparse_fixed_arr
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert_eq!(
            sf_sa
                .column(1)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .value(1),
            200
        );
        assert_eq!(
            sf_sa
                .column(2)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(3),
            "sparse_id_000001"
        );
    }

    #[tokio::test]
    async fn adaptive_packed_struct_dense_sparse_and_v22_isolation() {
        use crate::constants::{
            PACKED_STRUCT_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
            STRUCTURAL_ENCODING_SPARSE,
        };
        use crate::encoder::{ColumnIndexSequence, EncodingOptions, OutOfLineBuffers};
        use crate::format::{metadata, pb23};
        use crate::testing::{
            TestCases, TestEncoding, check_round_trip_encoding_of_data, create_test_field_encoder,
            test_encoding_strategy,
        };
        use arrow_array::{
            Array, ArrayRef, ListArray, StringArray, StructArray, UInt8Array, UInt64Array,
        };
        use arrow_buffer::{NullBuffer, OffsetBuffer};
        use arrow_schema::{DataType, Field as ArrowField, Fields};
        use std::collections::HashMap;
        use std::sync::Arc;

        let packed_fields: Fields = vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("size", DataType::UInt64, false),
            ArrowField::new("uri", DataType::Utf8, false),
        ]
        .into();

        async fn encode_pages(
            encoding: TestEncoding,
            field: &Field,
            array: ArrayRef,
        ) -> Vec<crate::encoder::EncodedPage> {
            let mut col_idx = ColumnIndexSequence::default();
            let strategy = test_encoding_strategy(encoding);
            let mut encoder = create_test_field_encoder(
                strategy.as_ref(),
                field,
                &mut col_idx,
                &EncodingOptions::default(),
            )
            .unwrap();
            let mut ext = OutOfLineBuffers::new(0, 8);
            let num_rows = array.len() as u64;
            let mut tasks = encoder
                .maybe_encode(
                    array,
                    &mut ext,
                    crate::repdef::RepDefBuilder::default(),
                    0,
                    num_rows,
                )
                .unwrap();
            tasks.extend(encoder.flush(&mut ext).unwrap());
            let mut pages = Vec::with_capacity(tasks.len());
            for task in tasks {
                pages.push(task.await.unwrap());
            }
            pages
        }

        // Helper to build a dense/sparse packed struct array with optional nulls carrying conflicting placeholders.
        let make_packed_struct = |uris: Vec<&str>,
                                  kinds: Vec<u8>,
                                  sizes: Vec<u64>,
                                  nulls: Option<Vec<bool>>|
         -> ArrayRef {
            Arc::new(
                StructArray::try_new(
                    packed_fields.clone(),
                    vec![
                        Arc::new(UInt8Array::from(kinds)) as ArrayRef,
                        Arc::new(UInt64Array::from(sizes)) as ArrayRef,
                        Arc::new(StringArray::from(uris)) as ArrayRef,
                    ],
                    nulls.map(NullBuffer::from),
                )
                .unwrap(),
            )
        };

        let dense_meta = HashMap::from([
            (PACKED_STRUCT_META_KEY.to_string(), "true".to_string()),
            (
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_FULLZIP.to_string(),
            ),
        ]);
        let sparse_meta = HashMap::from([
            (PACKED_STRUCT_META_KEY.to_string(), "true".to_string()),
            (
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            ),
        ]);

        // 1. Dense all-valid: fixed-width promoted (BitsPerValue(192) = 24 B/row, 1 buffer, 0 rep_index)
        //    vs v2.2 (StructuralU32) which stays variable-width (BitsPerOffset, 2 buffers).
        let fixed_arr = make_packed_struct(
            vec!["blob_uuid_000001", "blob_uuid_000002", "blob_uuid_000003"],
            vec![4, 4, 4],
            vec![100, 200, 300],
            None,
        );
        let dense_field = Field::try_from(
            &ArrowField::new("item", DataType::Struct(packed_fields.clone()), false)
                .with_metadata(dense_meta.clone()),
        )
        .unwrap();

        let v23_pages = encode_pages(
            TestEncoding::StructuralSparse,
            &dense_field,
            fixed_arr.clone(),
        )
        .await;
        assert_eq!(v23_pages.len(), 1);
        assert_eq!(
            v23_pages[0].data.len(),
            1,
            "v2.3 fixed-width promoted page must have 1 buffer (no rep_index)"
        );
        assert_eq!(v23_pages[0].data[0].len(), 3 * 24);
        let PageEncoding::Planar(planar_layout) = &v23_pages[0].description else {
            panic!("expected planar layout for v2.3");
        };
        let Some(pb23::value_plane::Codec::Zipped(zipped)) =
            planar_layout.values.as_ref().and_then(|v| v.codec.as_ref())
        else {
            panic!("expected ZippedValues");
        };
        assert_eq!(
            zipped.addressing,
            Some(pb23::zipped_values::Addressing::BitsPerValue(192))
        );

        let v22_pages =
            encode_pages(TestEncoding::StructuralU32, &dense_field, fixed_arr.clone()).await;
        assert_eq!(v22_pages.len(), 1);
        assert_eq!(
            v22_pages[0].data.len(),
            2,
            "v2.2 must remain variable-width with rep_index"
        );
        let PageEncoding::Structural(v22_layout) = &v22_pages[0].description else {
            panic!("expected structural layout for v2.2");
        };
        assert!(matches!(
            v22_layout.layout.as_ref(),
            Some(metadata::page_layout::Layout::FullZipLayout(fz))
                if matches!(fz.details, Some(metadata::full_zip_layout::Details::BitsPerOffset(_)))
        ));

        check_round_trip_encoding_of_data(
            vec![fixed_arr],
            &TestCases::default()
                .with_encodings([TestEncoding::StructuralU32, TestEncoding::StructuralSparse]),
            dense_meta.clone(),
        )
        .await;

        // 2. Dense B == 0 all-constant (0-byte Buffer 0, 1 buffer).
        let const_arr = make_packed_struct(
            vec!["pack_0.blob", "pack_0.blob", "pack_0.blob"],
            vec![4, 4, 4],
            vec![0, 0, 0],
            None,
        );
        let const_pages = encode_pages(
            TestEncoding::StructuralSparse,
            &dense_field,
            const_arr.clone(),
        )
        .await;
        assert_eq!(const_pages.len(), 1);
        assert_eq!(const_pages[0].data.len(), 1);
        assert_eq!(const_pages[0].data[0].len(), 0);
        check_round_trip_encoding_of_data(
            vec![const_arr],
            &TestCases::default().with_encoding(TestEncoding::StructuralSparse),
            dense_meta.clone(),
        )
        .await;

        // 3. Dense nullable ([NullableItem]) with conflicting placeholder values in null slots.
        let nullable_arr = make_packed_struct(
            vec!["blob_uuid_000001", "", "blob_uuid_000003", "junk_len"],
            vec![4, 0, 4, 9],
            vec![10, 0, 30, 99],
            Some(vec![true, false, true, false]),
        );
        let nullable_field = Field::try_from(
            &ArrowField::new("item", DataType::Struct(packed_fields.clone()), true)
                .with_metadata(dense_meta.clone()),
        )
        .unwrap();
        let nullable_pages = encode_pages(
            TestEncoding::StructuralSparse,
            &nullable_field,
            nullable_arr.clone(),
        )
        .await;
        assert_eq!(nullable_pages.len(), 1);
        assert_eq!(nullable_pages[0].data.len(), 1);
        // 4 items * 1 byte def control word + 4 visible items * 24 bytes = 100 bytes.
        assert_eq!(nullable_pages[0].data[0].len(), 4 + 4 * 24);
        check_round_trip_encoding_of_data(
            vec![nullable_arr.clone()],
            &TestCases::default().with_encoding(TestEncoding::StructuralSparse),
            dense_meta.clone(),
        )
        .await;

        // 4. Dense [AllValidItem, NullableItem]: non-nullable packed struct inside nullable parent struct.
        //    Parent-null rows carry conflicting child placeholders that visible_row_validity must exclude.
        let outer_struct_fields: Fields = vec![
            ArrowField::new("packed", DataType::Struct(packed_fields.clone()), false)
                .with_metadata(dense_meta.clone()),
        ]
        .into();
        let inner_non_null = make_packed_struct(
            vec!["blob_uuid_000001", "", "blob_uuid_000003"],
            vec![4, 0, 4],
            vec![10, 0, 30],
            None,
        );
        let parent_nullable: ArrayRef = Arc::new(
            StructArray::try_new(
                outer_struct_fields.clone(),
                vec![inner_non_null],
                Some(NullBuffer::from(vec![true, false, true])),
            )
            .unwrap(),
        );
        let outer_field = Field::try_from(&ArrowField::new(
            "outer",
            DataType::Struct(outer_struct_fields.clone()),
            true,
        ))
        .unwrap();
        let parent_pages = encode_pages(
            TestEncoding::StructuralSparse,
            &outer_field,
            parent_nullable.clone(),
        )
        .await;
        assert_eq!(parent_pages.len(), 1);
        let PageEncoding::Planar(parent_planar) = &parent_pages[0].description else {
            panic!("expected planar layout for parent-nullable packed struct");
        };
        let Some(pb23::value_plane::Codec::Zipped(parent_zipped)) =
            parent_planar.values.as_ref().and_then(|v| v.codec.as_ref())
        else {
            panic!("expected ZippedValues");
        };
        assert_eq!(
            parent_zipped.addressing,
            Some(pb23::zipped_values::Addressing::BitsPerValue(192)),
            "[AllValidItem, NullableItem] must ignore parent-null placeholders and promote to fixed-width"
        );
        check_round_trip_encoding_of_data(
            vec![parent_nullable],
            &TestCases::default().with_encoding(TestEncoding::StructuralSparse),
            HashMap::new(),
        )
        .await;

        // Also verify all-null parent struct ([AllValidItem, NullableItem] with 0 valid rows).
        let all_null_parent_inner = make_packed_struct(vec!["", ""], vec![0, 0], vec![0, 0], None);
        let all_null_parent: ArrayRef = Arc::new(
            StructArray::try_new(
                outer_struct_fields,
                vec![all_null_parent_inner],
                Some(NullBuffer::from(vec![false, false])),
            )
            .unwrap(),
        );
        check_round_trip_encoding_of_data(
            vec![all_null_parent],
            &TestCases::default().with_encoding(TestEncoding::StructuralSparse),
            HashMap::new(),
        )
        .await;

        // 5. Dense pure repetition (bits_rep > 0, bits_def == 0): non-null non-empty List<PackedStruct>
        //    for both B == 0 (all constant) and B > 0 (fixed-width promoted).
        let list_item_field = Arc::new(
            ArrowField::new("item", DataType::Struct(packed_fields.clone()), false)
                .with_metadata(dense_meta.clone()),
        );
        for (vals, expected_bits) in [
            (
                make_packed_struct(
                    vec!["pack_0.blob", "pack_0.blob", "pack_0.blob"],
                    vec![4, 4, 4],
                    vec![7, 7, 7],
                    None,
                ),
                0_u32,
            ),
            (
                make_packed_struct(
                    vec!["blob_uuid_000001", "blob_uuid_000002", "blob_uuid_000003"],
                    vec![4, 4, 4],
                    vec![1, 2, 3],
                    None,
                ),
                192_u32,
            ),
        ] {
            let list_arr: ArrayRef = Arc::new(
                ListArray::try_new(
                    list_item_field.clone(),
                    OffsetBuffer::new(vec![0_i32, 2, 3].into()),
                    vals,
                    None,
                )
                .unwrap(),
            );
            let list_field = Field::try_from(&ArrowField::new(
                "lists",
                DataType::List(list_item_field.clone()),
                false,
            ))
            .unwrap();
            let list_pages = encode_pages(
                TestEncoding::StructuralSparse,
                &list_field,
                list_arr.clone(),
            )
            .await;
            assert_eq!(list_pages.len(), 1);
            // Pure repetition has Buffer 0 (cw + fixed data) + Buffer 1 (rep_index).
            assert_eq!(list_pages[0].data.len(), 2);
            assert_eq!(
                list_pages[0].data[0].len(),
                3 + 3 * (expected_bits as usize / 8)
            );
            check_round_trip_encoding_of_data(
                vec![list_arr],
                &TestCases::default().with_encoding(TestEncoding::StructuralSparse),
                HashMap::new(),
            )
            .await;
        }

        // 6. Dense all-null ([NullableItem] all null) & Sparse NoValues.
        let all_null_arr = make_packed_struct(
            vec!["", ""],
            vec![0, 0],
            vec![0, 0],
            Some(vec![false, false]),
        );
        let sparse_nullable_field = Field::try_from(
            &ArrowField::new("item", DataType::Struct(packed_fields.clone()), true)
                .with_metadata(sparse_meta.clone()),
        )
        .unwrap();
        let no_val_pages = encode_pages(
            TestEncoding::StructuralSparse,
            &sparse_nullable_field,
            all_null_arr.clone(),
        )
        .await;
        assert_eq!(no_val_pages.len(), 1);
        let PageEncoding::Planar(no_val_layout) = &no_val_pages[0].description else {
            panic!("expected planar layout");
        };
        assert!(matches!(
            no_val_layout.values.as_ref().and_then(|v| v.codec.as_ref()),
            Some(pb23::value_plane::Codec::None(_))
        ));
        check_round_trip_encoding_of_data(
            vec![all_null_arr],
            &TestCases::default().with_encoding(TestEncoding::StructuralSparse),
            dense_meta,
        )
        .await;

        // 7. Sparse flat nullable (B > 0 and B == 0) + Sparse List<PackedStruct> + Sparse Struct<PackedStruct>.
        let sparse_pages = encode_pages(
            TestEncoding::StructuralSparse,
            &sparse_nullable_field,
            nullable_arr.clone(),
        )
        .await;
        assert_eq!(sparse_pages.len(), 1);
        let PageEncoding::Planar(sparse_layout) = &sparse_pages[0].description else {
            panic!("expected planar layout");
        };
        assert!(sparse_layout.sparse().is_some());
        let Some(pb23::value_plane::Codec::Zipped(sparse_zipped)) =
            sparse_layout.values.as_ref().and_then(|v| v.codec.as_ref())
        else {
            panic!("expected sparse ZippedValues");
        };
        assert_eq!(
            sparse_zipped.addressing,
            Some(pb23::zipped_values::Addressing::BitsPerValue(192))
        );
        assert_eq!(sparse_pages[0].data[0].len(), 2 * 24);
        check_round_trip_encoding_of_data(
            vec![nullable_arr],
            &TestCases::default().with_encoding(TestEncoding::StructuralSparse),
            sparse_meta.clone(),
        )
        .await;

        // Sparse all-constant (B == 0) with nulls -> Buffer 0 length == 0.
        let sparse_const_arr = make_packed_struct(
            vec!["pack_0.blob", "ignored", "pack_0.blob"],
            vec![4, 0, 4],
            vec![0, 99, 0],
            Some(vec![true, false, true]),
        );
        let sparse_const_pages = encode_pages(
            TestEncoding::StructuralSparse,
            &sparse_nullable_field,
            sparse_const_arr.clone(),
        )
        .await;
        assert_eq!(sparse_const_pages.len(), 1);
        assert_eq!(sparse_const_pages[0].data[0].len(), 0);
        check_round_trip_encoding_of_data(
            vec![sparse_const_arr],
            &TestCases::default().with_encoding(TestEncoding::StructuralSparse),
            sparse_meta.clone(),
        )
        .await;

        // Sparse List<PackedStruct> (with null list, empty list, and valid lists).
        let sparse_list_item = Arc::new(
            ArrowField::new("item", DataType::Struct(packed_fields.clone()), true)
                .with_metadata(sparse_meta.clone()),
        );
        let sparse_list_vals = make_packed_struct(
            vec!["blob_uuid_000001", "ignored", "blob_uuid_000002"],
            vec![4, 0, 4],
            vec![11, 0, 22],
            Some(vec![true, false, true]),
        );
        let sparse_list_arr: ArrayRef = Arc::new(
            ListArray::try_new(
                sparse_list_item,
                OffsetBuffer::new(vec![0_i32, 0, 2, 2, 3].into()),
                sparse_list_vals,
                Some(NullBuffer::from(vec![true, true, false, true])),
            )
            .unwrap(),
        );
        check_round_trip_encoding_of_data(
            vec![sparse_list_arr],
            &TestCases::default().with_encoding(TestEncoding::StructuralSparse),
            HashMap::new(),
        )
        .await;

        // Sparse Struct<PackedStruct> (nullable outer struct).
        let sparse_outer_fields: Fields = vec![
            ArrowField::new("packed", DataType::Struct(packed_fields.clone()), true)
                .with_metadata(sparse_meta),
        ]
        .into();
        let sparse_outer_arr: ArrayRef = Arc::new(
            StructArray::try_new(
                sparse_outer_fields,
                vec![make_packed_struct(
                    vec!["blob_uuid_000001", "", "blob_uuid_000003"],
                    vec![4, 0, 4],
                    vec![10, 0, 30],
                    Some(vec![true, true, true]),
                )],
                Some(NullBuffer::from(vec![true, false, true])),
            )
            .unwrap(),
        );
        check_round_trip_encoding_of_data(
            vec![sparse_outer_arr],
            &TestCases::default().with_encoding(TestEncoding::StructuralSparse),
            HashMap::new(),
        )
        .await;
    }
}
