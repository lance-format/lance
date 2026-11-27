// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow_array::{FixedSizeListArray, Float64Array, StructArray, UInt64Array};
use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use lance_core::{Error, Result};
use lance_encoding::format::pb23::sparse_structural_layer::Layer as SparseLayer;
use lance_encoding::{
    buffer::LanceBuffer,
    compression::BlockCompressor,
    data::{BlockInfo, DataBlock, FixedWidthDataBlock},
    decoder::{ColumnInfo, PageEncoding, PageInfo},
    encodings::physical::{
        bitpacking::{InlineBitpacking, OutOfLineBitpacking},
        block::{CompressionConfig, CompressionScheme, GeneralBufferCompressor},
    },
    format::{EncodingUtils, metadata, pb, pb23},
    statistics::ComputeStat,
};
use std::ops::Range;

const ROWS: usize = 11;
const FIRST_CHUNK_ROWS: usize = 4;
const LIST_OFFSETS: [i32; ROWS + 1] = [0, 2, 2, 3, 3, 5, 5, 6, 8, 8, 9, ROWS as i32];
const PACKED_WIDTH: u64 = 17;
fn general_config() -> CompressionConfig {
    CompressionConfig::new(CompressionScheme::Zstd, None)
}

struct ListRows {
    dimensions: Vec<usize>,
    words: Vec<u64>,
    validity: Vec<Vec<bool>>,
    null_rows: Vec<usize>,
    batch: RecordBatch,
}

impl ListRows {
    fn new(dimensions: &[usize], with_validity: bool, with_null_rows: bool, floats: bool) -> Self {
        let dimension = dimensions.iter().product::<usize>();
        let words: Vec<u64> = (0..ROWS * dimension)
            .map(|index| {
                let mask = if (index / 1024) % 2 == 0 {
                    511
                } else {
                    (1 << PACKED_WIDTH) - 1
                };
                (index as u64 / 5 * 1259) & mask
            })
            .collect();
        let null_rows: Vec<usize> = if with_null_rows {
            vec![1, 5, 9]
        } else {
            vec![]
        };
        let validity: Vec<Vec<bool>> = if with_validity {
            dimensions
                .iter()
                .scan(1, |size, dimension| {
                    *size *= dimension;
                    Some((0..ROWS * *size).map(|idx| idx % 13 != 2).collect())
                })
                .collect()
        } else {
            vec![]
        };
        let leaf_validity = validity.last().map(|bits| NullBuffer::from(bits.clone()));
        let mut array: ArrayRef = if floats {
            Arc::new(Float64Array::new(
                ScalarBuffer::from_iter(words.iter().map(|&word| word as f64)),
                leaf_validity,
            ))
        } else {
            Arc::new(UInt64Array::new(
                ScalarBuffer::from(words.clone()),
                leaf_validity,
            ))
        };
        for (layer, &dimension) in dimensions.iter().enumerate().rev() {
            // Lance's primitive fixed-size list schema describes a nullable child.
            let child = Arc::new(Field::new("item", array.data_type().clone(), true));
            let validity = if layer == 0 {
                with_null_rows.then(|| {
                    NullBuffer::new(BooleanBuffer::from_iter(
                        (0..ROWS).map(|row| !null_rows.contains(&row)),
                    ))
                })
            } else {
                validity
                    .get(layer - 1)
                    .map(|bits| NullBuffer::from(bits.clone()))
            };
            array = Arc::new(FixedSizeListArray::new(
                child,
                dimension as i32,
                array,
                validity,
            ));
        }
        let batch = RecordBatch::try_from_iter([("value", array)]).unwrap();
        Self {
            dimensions: dimensions.to_vec(),
            words,
            validity,
            null_rows,
            batch,
        }
    }

    fn encoding(&self, leaf: metadata::CompressiveEncoding) -> metadata::CompressiveEncoding {
        self.dimensions
            .iter()
            .rev()
            .fold(leaf, |child, &dimension| {
                EncodingUtils::fsl(dimension as u64, !self.validity.is_empty(), child)
            })
    }

    fn row_words(&self, range: Range<usize>) -> &[u64] {
        let dimension = self.dimensions.iter().product::<usize>();
        &self.words[range.start * dimension..range.end * dimension]
    }

    fn validity_buffers(&self, rows: Range<usize>) -> Vec<Vec<u8>> {
        self.validity
            .iter()
            .map(|bitmap| {
                let bits_per_row = bitmap.len() / ROWS;
                BooleanBuffer::from_iter(
                    bitmap[rows.start * bits_per_row..rows.end * bits_per_row]
                        .iter()
                        .copied(),
                )
                .values()
                .to_vec()
            })
            .collect()
    }

    fn planar_file(&self, codec: pb23::value_plane::Codec, mut buffers: Vec<Vec<u8>>) -> Bytes {
        let structure = if self.null_rows.is_empty() {
            pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
            })
        } else {
            buffers.push(
                self.null_rows
                    .iter()
                    .flat_map(|&idx| (idx as u64).to_le_bytes())
                    .collect(),
            );
            pb23::structural_plane::Codec::Sparse(pb23::SparseStructure {
                layers: vec![pb23::SparseStructuralLayer {
                    layer: Some(pb23::sparse_structural_layer::Layer::Validity(
                        pb23::SparseValiditySet {
                            meaning: pb23::sparse_validity_set::Meaning::SparseValidityNullPositions
                                as i32,
                            positions: Some(EncodingUtils::flat(64, None)),
                            num_positions: self.null_rows.len() as u64,
                        },
                    )),
                }],
            })
        };
        planar_fixture(&self.batch, structure, codec, buffers)
    }

    fn packed_row(&self, row: usize) -> Vec<u8> {
        let mut physical = self.validity_buffers(row..row + 1).concat();
        let words = self.row_words(row..row + 1);
        let packed = pack_words(words, PACKED_WIDTH);
        if words.len() == 1296 {
            // Both tail layouts are 2176 bytes, and FastLanes packing would reorder the bits.
            assert_eq!(
                &packed[2176..],
                words[1024..]
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect::<Vec<_>>()
            );
        }
        physical.extend_from_slice(&packed);
        physical
    }
}

fn planar_fixture(
    batch: &RecordBatch,
    structure: pb23::structural_plane::Codec,
    codec: pb23::value_plane::Codec,
    buffers: Vec<Vec<u8>>,
) -> Bytes {
    let page = PageEncoding::Planar(pb23::PlanarLayout {
        structure: Some(pb23::StructuralPlane {
            codec: Some(structure),
        }),
        values: Some(pb23::ValuePlane { codec: Some(codec) }),
    });
    let encoded = encoded_fixture(batch, page, buffers);
    versions::v2_3::encode_self_described_batch(&encoded).unwrap()
}

/// Construct an external page, then use the ordinary file envelope and reader.
/// The chunk and row framing below comes from the format, so these fixtures can
/// exercise codec combinations before the writer learns to emit them.
fn encoded_fixture(
    batch: &RecordBatch,
    encoding: PageEncoding,
    buffers: Vec<Vec<u8>>,
) -> EncodedBatch {
    let mut data = Vec::new();
    let buffer_offsets_and_sizes = buffers
        .iter()
        .map(|buffer| {
            let offset = data.len().next_multiple_of(64);
            data.resize(offset, 0);
            data.extend_from_slice(buffer);
            (offset as u64, buffer.len() as u64)
        })
        .collect::<Vec<_>>();
    data.resize(data.len().next_multiple_of(64), 0);
    let num_rows = batch.num_rows() as u64;
    let page = PageInfo {
        buffer_offsets_and_sizes: buffer_offsets_and_sizes.into(),
        encoding,
        num_rows,
        priority: 0,
    };
    let column = ColumnInfo::new(
        0,
        vec![page].into(),
        vec![],
        pb::ColumnEncoding {
            column_encoding: Some(pb::column_encoding::ColumnEncoding::Values(())),
        },
    );
    EncodedBatch {
        data: data.into(),
        page_table: vec![Arc::new(column)],
        schema: Arc::new(LanceSchema::try_from(batch.schema().as_ref()).unwrap()),
        top_level_columns: vec![0],
        num_rows,
    }
}

fn fixed_words(words: &[u64]) -> DataBlock {
    DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::reinterpret_vec(words.to_vec()),
        bits_per_value: 64,
        num_values: words.len() as u64,
        block_info: BlockInfo::new(),
    })
}

fn pack_words(words: &[u64], bits: u64) -> Vec<u8> {
    OutOfLineBitpacking::new(bits, 64)
        .compress(fixed_words(words))
        .unwrap()
        .0
        .unwrap()
        .to_vec()
}

fn pack_inline(words: &[u64]) -> Vec<u8> {
    let mut block = fixed_words(words);
    block.compute_stat();
    InlineBitpacking::new(64)
        .compress(block)
        .unwrap()
        .0
        .unwrap()
        .to_vec()
}

fn compress_general(bytes: &[u8]) -> Vec<u8> {
    let mut compressed = Vec::new();
    GeneralBufferCompressor::get_compressor(general_config())
        .unwrap()
        .compress(bytes, &mut compressed)
        .unwrap();
    compressed
}

fn bitpacking() -> metadata::CompressiveEncoding {
    EncodingUtils::out_of_line_bitpacking(64, EncodingUtils::flat(PACKED_WIDTH, None))
}

#[derive(Copy, Clone, Debug)]
enum ChunkLeaf {
    Flat,
    OutOfLine,
    Inline,
    Rle,
    ByteStreamSplit,
    Alp,
    GeneralRle,
    GeneralInline,
}

impl ChunkLeaf {
    fn floats(self) -> bool {
        matches!(self, Self::ByteStreamSplit | Self::Alp)
    }

    fn encode(self, words: &[u64]) -> (metadata::CompressiveEncoding, Vec<Vec<u8>>) {
        match self {
            Self::Flat => (
                EncodingUtils::flat(64, None),
                vec![words.iter().flat_map(|word| word.to_le_bytes()).collect()],
            ),
            Self::OutOfLine => (bitpacking(), vec![pack_words(words, PACKED_WIDTH)]),
            Self::Inline => (
                EncodingUtils::inline_bitpacking(64, None),
                vec![pack_inline(words)],
            ),
            Self::Rle => {
                let mut values = Vec::new();
                let mut lengths = Vec::new();
                for run in words.chunk_by(|left, right| left == right) {
                    values.extend_from_slice(&run[0].to_le_bytes());
                    lengths.extend_from_slice(&(run.len() as u16).to_le_bytes());
                }
                (
                    EncodingUtils::rle(
                        EncodingUtils::flat(64, None),
                        EncodingUtils::flat(16, None),
                    ),
                    vec![values, lengths],
                )
            }
            Self::ByteStreamSplit => {
                let mut split = vec![0; words.len() * 8];
                for (idx, &word) in words.iter().enumerate() {
                    for (byte, value) in (word as f64).to_le_bytes().into_iter().enumerate() {
                        split[byte * words.len() + idx] = value;
                    }
                }
                (
                    EncodingUtils::byte_stream_split(EncodingUtils::flat(64, None)),
                    vec![split],
                )
            }
            Self::Alp => {
                // Division mode with both exponents and the base zero preserves the
                // integer offsets as floats. All chunks use the same four buffers.
                let mut header = vec![2, 0, 0, PACKED_WIDTH as u8];
                header.extend_from_slice(&0_i64.to_le_bytes());
                (
                    EncodingUtils::alp(64),
                    vec![pack_words(words, PACKED_WIDTH), header, vec![], vec![]],
                )
            }
            Self::GeneralRle | Self::GeneralInline => {
                let inner = if matches!(self, Self::GeneralRle) {
                    Self::Rle
                } else {
                    Self::Inline
                };
                let (encoding, mut buffers) = inner.encode(words);
                buffers[0] = compress_general(&buffers[0]);
                (
                    EncodingUtils::wrapped(general_config(), encoding).unwrap(),
                    buffers,
                )
            }
        }
    }
}

fn chunk_buffers(chunks: &[Vec<Vec<u8>>], has_large_chunk: bool) -> Vec<Vec<u8>> {
    let mut metadata = Vec::new();
    let mut payload = Vec::new();
    for (idx, buffers) in chunks.iter().enumerate() {
        let start = payload.len();
        payload.extend_from_slice(&0_u16.to_le_bytes()); // no rep/def levels
        for buffer in buffers {
            if has_large_chunk {
                payload.extend_from_slice(&(buffer.len() as u32).to_le_bytes());
            } else {
                payload.extend_from_slice(&(buffer.len() as u16).to_le_bytes());
            }
        }
        payload.resize(payload.len().next_multiple_of(8), 0);
        for buffer in buffers {
            payload.extend_from_slice(buffer);
            payload.resize(payload.len().next_multiple_of(8), 0);
        }
        let log_rows = if idx == chunks.len() - 1 {
            0
        } else {
            FIRST_CHUNK_ROWS.ilog2()
        };
        let word = (((payload.len() - start) / 8 - 1) as u32) << 4 | log_rows;
        if has_large_chunk {
            metadata.extend_from_slice(&word.to_le_bytes());
        } else {
            metadata.extend_from_slice(&(word as u16).to_le_bytes());
        }
    }
    vec![metadata, payload]
}

fn chunked_fixture(
    rows: &ListRows,
    leaf: ChunkLeaf,
    mutate_first_leaf: impl FnOnce(&mut Vec<u8>),
) -> Bytes {
    let mut encoding = None;
    let mut chunks = Vec::new();
    for start in (0..ROWS).step_by(FIRST_CHUNK_ROWS) {
        let range = start..(start + FIRST_CHUNK_ROWS).min(ROWS);
        let mut buffers = rows.validity_buffers(range.clone());
        let (leaf, leaf_buffers) = leaf.encode(rows.row_words(range));
        if let Some(expected) = &encoding {
            assert_eq!(&leaf, expected);
        } else {
            encoding = Some(leaf);
        }
        buffers.extend(leaf_buffers);
        chunks.push(buffers);
    }
    mutate_first_leaf(&mut chunks[0][rows.validity.len()]);
    let dense = rows.null_rows.is_empty();
    let chunked = pb23::ChunkedValues {
        compression: Some(rows.encoding(encoding.unwrap())),
        levels: dense.then(pb23::DenseChunkLevels::default),
        num_buffers: chunks[0].len() as u64,
        num_items: if dense { ROWS as u64 } else { 0 },
        ..Default::default()
    };
    rows.planar_file(
        pb23::value_plane::Codec::Chunked(chunked),
        chunk_buffers(&chunks, true),
    )
}

fn zipped_fixture(
    rows: &ListRows,
    sparse: bool,
    general: bool,
    mutate: impl FnOnce(&mut pb23::ZippedValues, &mut Vec<Vec<u8>>),
) -> Bytes {
    let mut payload = Vec::new();
    let mut offsets = Vec::new();
    offsets.extend_from_slice(&0_u64.to_le_bytes());
    let dense_nulls = !sparse && !rows.null_rows.is_empty();
    let width = rows.packed_row(0).len() as u32 * 8;
    for row in 0..ROWS {
        let is_null = rows.null_rows.contains(&row);
        if sparse && is_null {
            continue;
        }
        if dense_nulls {
            payload.push(u8::from(is_null));
        }
        if general {
            if !is_null {
                let encoded = compress_general(&rows.packed_row(row));
                payload.extend_from_slice(&(encoded.len() as u64).to_le_bytes());
                payload.extend_from_slice(&encoded);
            }
            offsets.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        } else {
            payload.extend_from_slice(&rows.packed_row(row));
        }
    }
    let num_items = if sparse {
        ROWS - rows.null_rows.len()
    } else {
        ROWS
    } as u64;
    let encoding = rows.encoding(bitpacking());
    let (encoding, addressing, mut buffers) = if general {
        (
            EncodingUtils::wrapped(general_config(), encoding).unwrap(),
            pb23::zipped_values::Addressing::BitsPerOffset(64),
            vec![payload, offsets],
        )
    } else {
        (
            encoding,
            pb23::zipped_values::Addressing::BitsPerValue(width),
            vec![payload],
        )
    };
    let mut zipped = pb23::ZippedValues {
        compression: Some(encoding),
        addressing: Some(addressing),
        num_items,
        num_visible_items: num_items,
        levels: (!sparse).then_some(pb23::DenseZipLevels {
            bits_repetition: 0,
            bits_definition: u32::from(dense_nulls),
        }),
    };
    mutate(&mut zipped, &mut buffers);
    let codec = pb23::value_plane::Codec::Zipped(zipped);
    if sparse {
        rows.planar_file(codec, buffers)
    } else {
        let layer = if dense_nulls {
            metadata::RepDefLayer::RepdefNullableItem
        } else {
            metadata::RepDefLayer::RepdefAllValidItem
        };
        let structure = pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
            layers: vec![layer as i32],
        });
        planar_fixture(&rows.batch, structure, codec, buffers)
    }
}

async fn read_selection(
    reader: &FileReader,
    selection: ReadBatchParams,
) -> Result<Vec<RecordBatch>> {
    reader
        .read_stream(selection, 3, 2, FilterExpression::no_filter())
        .await?
        .try_collect()
        .await
}

async fn assert_selections(bytes: &[u8], expected: &RecordBatch) {
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, bytes).await.unwrap();
    let indices = UInt32Array::from(vec![2, 3, 5, 8, 10]);
    for (selection, expected) in [
        (ReadBatchParams::RangeFull, expected.clone()),
        (ReadBatchParams::Range(3..9), expected.slice(3, 6)),
        (
            ReadBatchParams::Indices(indices.clone()),
            arrow_select::take::take_record_batch(expected, &indices).unwrap(),
        ),
    ] {
        let batches = read_selection(&reader, selection).await.unwrap();
        let actual = arrow_select::concat::concat_batches(&expected.schema(), &batches).unwrap();
        assert_record_batch_eq(&actual, &expected);
    }
}

#[rstest]
#[case::flat(ChunkLeaf::Flat, &[3], false, false)]
#[case::out_of_line(ChunkLeaf::OutOfLine, &[3, 256], false, true)]
#[case::inline(ChunkLeaf::Inline, &[3, 256], true, true)]
#[case::rle(ChunkLeaf::Rle, &[3], true, true)]
#[case::byte_stream_split(ChunkLeaf::ByteStreamSplit, &[3, 5], false, true)]
#[case::alp(ChunkLeaf::Alp, &[3, 256], true, true)]
#[case::general_rle(ChunkLeaf::GeneralRle, &[3, 5], false, true)]
#[case::general_inline(ChunkLeaf::GeneralInline, &[3, 256], false, true)]
#[tokio::test]
async fn chunked_fsl_leaf_roundtrip(
    #[case] leaf: ChunkLeaf,
    #[case] dimensions: &[usize],
    #[case] sparse: bool,
    #[case] with_validity: bool,
) {
    let rows = ListRows::new(dimensions, with_validity, sparse, leaf.floats());
    let bytes = chunked_fixture(&rows, leaf, |_| {});
    assert_selections(&bytes, &rows.batch).await;
}

#[rstest]
#[case::sparse_nested_padded(&[3, 256], true, true, false)]
#[case::raw_tie(&[1296], false, false, false)]
#[case::multiple_padded_rows(&[1500], true, false, false)]
#[case::two_full_blocks(&[2048], false, false, false)]
#[case::general_dense(&[1500], true, false, true)]
#[case::general_sparse(&[2, 1024], true, true, true)]
#[tokio::test]
async fn zipped_fsl_leaf_roundtrip(
    #[case] dimensions: &[usize],
    #[case] with_validity: bool,
    #[case] sparse: bool,
    #[case] general: bool,
) {
    let rows = ListRows::new(dimensions, with_validity, sparse, false);
    let bytes = zipped_fixture(&rows, sparse, general, |_, _| {});
    assert_selections(&bytes, &rows.batch).await;
}

#[rstest]
#[case::fixed(false)]
#[case::variable(true)]
#[tokio::test]
async fn dense_zipped_fsl_with_visible_null_rows(#[case] general: bool) {
    let rows = ListRows::new(&[3, 256], true, true, false);
    let bytes = zipped_fixture(&rows, false, general, |_, _| {});
    assert_selections(&bytes, &rows.batch).await;
}

#[rstest]
#[case::dense_fixed(false, false)]
#[case::dense_variable(false, true)]
#[case::sparse_fixed(true, false)]
#[tokio::test]
async fn zipped_fsl_values_inside_variable_lists(#[case] sparse: bool, #[case] general: bool) {
    let rows = ListRows::new(&[3, 256], true, false, false);
    let values = rows.batch.column(0).clone();
    let offsets = LIST_OFFSETS.to_vec();
    let counts: Vec<_> = offsets.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let list = ListArray::new(
        Arc::new(Field::new("item", values.data_type().clone(), false)),
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        values,
        None,
    );
    let expected = RecordBatch::try_from_iter([("value", Arc::new(list) as ArrayRef)]).unwrap();
    let mut encoding = rows.encoding(bitpacking());
    let addressing = if general {
        encoding = EncodingUtils::wrapped(general_config(), encoding).unwrap();
        pb23::zipped_values::Addressing::BitsPerOffset(64)
    } else {
        pb23::zipped_values::Addressing::BitsPerValue((rows.packed_row(0).len() * 8) as u32)
    };
    let mut zipped = pb23::ZippedValues {
        compression: Some(encoding),
        addressing: Some(addressing),
        num_visible_items: ROWS as u64,
        num_items: ROWS as u64,
        levels: None,
    };
    let (structure, buffers) = if sparse {
        let nonempty: Vec<_> = counts
            .iter()
            .enumerate()
            .filter(|(_, count)| **count != 0)
            .collect();
        let all_valid = all_valid_slots();
        let structure = pb23::SparseStructure {
            layers: vec![
                pb23::SparseStructuralLayer {
                    layer: Some(pb23::sparse_structural_layer::Layer::List(
                        pb23::SparseListLayer {
                            num_child_slots: ROWS as u64,
                            non_empty_positions: Some(EncodingUtils::flat(64, None)),
                            num_non_empty_positions: nonempty.len() as u64,
                            counts: Some(EncodingUtils::flat(64, None)),
                            validity: Some(all_valid.clone()),
                        },
                    )),
                },
                pb23::SparseStructuralLayer {
                    layer: Some(pb23::sparse_structural_layer::Layer::Validity(all_valid)),
                },
            ],
        };
        let buffers = vec![
            (0..ROWS).flat_map(|row| rows.packed_row(row)).collect(),
            nonempty
                .iter()
                .flat_map(|(position, _)| (*position as u64).to_le_bytes())
                .collect(),
            nonempty
                .iter()
                .flat_map(|(_, count)| (**count as u64).to_le_bytes())
                .collect(),
        ];
        (pb23::structural_plane::Codec::Sparse(structure), buffers)
    } else {
        let mut values = Vec::new();
        let mut index = Vec::new();
        let mut item = 0;
        for count in counts {
            index.extend_from_slice(&(values.len() as u32).to_le_bytes());
            if count == 0 {
                values.push(0b11); // new list (rep=1), empty (def=1)
                zipped.num_items += 1;
            }
            for child in 0..count {
                values.push(if child == 0 { 0b10 } else { 0 }); // visible child (def=0)
                let row = rows.packed_row(item);
                if general {
                    let frame = compress_general(&row);
                    values.extend_from_slice(&(frame.len() as u64).to_le_bytes());
                    values.extend_from_slice(&frame);
                } else {
                    values.extend_from_slice(&row);
                }
                item += 1;
            }
        }
        index.extend_from_slice(&(values.len() as u32).to_le_bytes());
        zipped.levels = Some(pb23::DenseZipLevels {
            bits_repetition: 1,
            bits_definition: 1,
        });
        let structure = pb23::DenseStructure {
            layers: vec![
                metadata::RepDefLayer::RepdefAllValidItem as i32,
                metadata::RepDefLayer::RepdefEmptyableList as i32,
            ],
        };
        (
            pb23::structural_plane::Codec::Dense(structure),
            vec![values, index],
        )
    };
    let bytes = planar_fixture(
        &expected,
        structure,
        pb23::value_plane::Codec::Zipped(zipped),
        buffers,
    );
    assert_selections(&bytes, &expected).await;
}

fn all_valid_slots() -> pb23::SparseValiditySet {
    pb23::SparseValiditySet {
        meaning: pb23::sparse_validity_set::Meaning::SparseValidityNullPositions as i32,
        positions: Some(EncodingUtils::constant(None)),
        num_positions: 0,
    }
}

#[rstest]
#[case::schema_ancestor(false)]
#[case::extra_structural_dimension(true)]
#[tokio::test]
async fn sparse_structural_fsl_ancestor_of_fsl_value(#[case] duplicate: bool) {
    let rows = ListRows::new(&[1], true, false, false);
    let tokens = rows.batch.column(0).clone();
    let struct_items = Arc::new(StructArray::from(vec![(
        Arc::new(Field::new("tokens", tokens.data_type().clone(), true)),
        tokens,
    )]));
    // Both dimensions are one, so duplicating a structural layer changes neither
    // page cardinality nor byte lengths. Only the schema path can reject it.
    let array = Arc::new(FixedSizeListArray::new(
        Arc::new(Field::new("item", struct_items.data_type().clone(), true)),
        1,
        struct_items,
        None,
    ));
    let expected = RecordBatch::try_from_iter([("value", array as ArrayRef)]).unwrap();
    let mut layers = vec![
        pb23::SparseStructuralLayer {
            layer: Some(SparseLayer::FixedSizeList(pb23::SparseFixedSizeListLayer {
                dimension: 1,
                validity: Some(all_valid_slots()),
            })),
        },
        pb23::SparseStructuralLayer {
            layer: Some(SparseLayer::Validity(all_valid_slots())),
        },
        pb23::SparseStructuralLayer {
            layer: Some(SparseLayer::Validity(all_valid_slots())),
        },
    ];
    if duplicate {
        layers.insert(0, layers[0].clone());
    }
    let structure = pb23::structural_plane::Codec::Sparse(pb23::SparseStructure { layers });
    let zipped = pb23::ZippedValues {
        compression: Some(rows.encoding(bitpacking())),
        addressing: Some(pb23::zipped_values::Addressing::BitsPerValue(
            (rows.packed_row(0).len() * 8) as u32,
        )),
        num_items: ROWS as u64,
        num_visible_items: ROWS as u64,
        levels: None,
    };
    let payload = (0..ROWS).flat_map(|row| rows.packed_row(row)).collect();
    let bytes = planar_fixture(
        &expected,
        structure,
        pb23::value_plane::Codec::Zipped(zipped),
        vec![payload],
    );
    if duplicate {
        let fs = FsFixture::default();
        let reader = open_current_fixture(&fs, &bytes).await.unwrap();
        let err = read_selection(&reader, ReadBatchParams::Range(2..5))
            .await
            .unwrap_err();
        assert!(matches!(&err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains("unconsumed layer"), "{err}");
    } else {
        assert_selections(&bytes, &expected).await;
    }
}

#[tokio::test]
async fn dense_chunked_fsl_inside_variable_list_counts_values() {
    let rows = ListRows::new(&[3], true, false, false);
    let values = rows.batch.column(0).clone();
    let item =
        Field::new("item", values.data_type().clone(), false).with_metadata(HashMap::from([(
            "lance-encoding:structural-encoding".into(),
            "miniblock".into(),
        )]));
    let list = ListArray::new(
        Arc::new(item),
        OffsetBuffer::new(ScalarBuffer::from(LIST_OFFSETS.to_vec())),
        values,
        None,
    );
    let expected = RecordBatch::try_from_iter([("value", Arc::new(list) as ArrayRef)]).unwrap();
    let schema = LanceSchema::try_from(expected.schema().as_ref()).unwrap();
    let bytes = write_current_fixture(ConcreteFileVersion::V2_3, &expected, &schema).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let pages = &reader.metadata().column_infos[0].page_infos;
    assert_eq!(pages.len(), 1);
    let PageEncoding::Planar(layout) = &pages[0].encoding else {
        panic!("expected a Planar page")
    };
    assert!(layout.sparse().is_none());
    let Some(pb23::value_plane::Codec::Chunked(chunked)) =
        layout.values.as_ref().unwrap().codec.as_ref()
    else {
        panic!("expected dense ChunkedValues");
    };
    assert_eq!(chunked.num_items, LIST_OFFSETS[ROWS] as u64);
    assert_eq!(
        chunked.compression,
        Some(rows.encoding(EncodingUtils::flat(64, None)))
    );
    let levels = chunked.levels.as_ref().unwrap();
    assert!(levels.repetition.is_some() && levels.definition.is_some());
    assert_selections(&bytes, &expected).await;
}

#[rstest]
#[case::ill_formed_width("width", "Invalid width 65")]
#[case::truncated("truncated", "needs")]
#[case::extra("extra", "trailing bytes")]
#[tokio::test]
async fn rejects_damaged_fsl_inline_segment(#[case] corruption: &str, #[case] message: &str) {
    let rows = ListRows::new(&[768], false, false, false);
    let bytes = chunked_fixture(&rows, ChunkLeaf::Inline, |leaf| {
        let width = u64::from_le_bytes(leaf[..8].try_into().unwrap()) as usize;
        let second = 8 + 128 * width;
        match corruption {
            "width" => leaf[second..second + 8].copy_from_slice(&65_u64.to_le_bytes()),
            "truncated" => {
                leaf.pop();
            }
            "extra" => leaf.push(0),
            _ => unreachable!(),
        }
    });
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let error = read_selection(&reader, ReadBatchParams::Range(2..3))
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::CorruptFile { .. }), "{error:?}");
    assert!(error.to_string().contains(message), "{error}");
}

#[rstest]
#[case::zero(0, "positive and byte-aligned")]
#[case::unaligned(17, "positive and byte-aligned")]
#[case::wrong(64, "codec requires")]
#[tokio::test]
async fn rejects_wrong_fsl_zipped_address_width(#[case] bits: u32, #[case] message: &str) {
    let rows = ListRows::new(&[3, 256], true, false, false);
    let bytes = zipped_fixture(&rows, false, false, |zipped, _| {
        zipped.addressing = Some(pb23::zipped_values::Addressing::BitsPerValue(bits));
    });
    let error = open_current_fixture(&FsFixture::default(), &bytes)
        .await
        .err()
        .unwrap();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains(message), "{error}");
}

#[rstest]
#[case::padded(true)]
#[case::truncated(false)]
#[tokio::test]
async fn dense_fixed_fsl_zipped_buffer_size(#[case] padded: bool) {
    let rows = ListRows::new(&[768], false, false, false);
    let bytes = zipped_fixture(&rows, false, false, |layout, buffers| {
        if padded {
            let Some(pb23::zipped_values::Addressing::BitsPerValue(bits)) = layout.addressing
            else {
                unreachable!()
            };
            buffers[0] = buffers[0]
                .chunks_exact(bits as usize / 8)
                .flat_map(|row| std::iter::once(0).chain(row.iter().copied()))
                .collect();
        } else {
            buffers[0].pop();
        }
    });
    if padded {
        assert_selections(&bytes, &rows.batch).await;
    } else {
        let fs = FsFixture::default();
        let reader = open_current_fixture(&fs, &bytes).await.unwrap();
        let error = read_selection(&reader, ReadBatchParams::Range(2..3))
            .await
            .unwrap_err();
        assert!(matches!(&error, Error::CorruptFile { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("Planar fixed zipped value buffer"),
            "{error}"
        );
    }
}

#[tokio::test]
async fn rejects_fixed_addressing_with_outer_general() {
    let rows = ListRows::new(&[3], false, false, false);
    let bytes = zipped_fixture(&rows, false, true, |zipped, _| {
        zipped.addressing = Some(pb23::zipped_values::Addressing::BitsPerValue(192));
    });
    let error = open_current_fixture(&FsFixture::default(), &bytes)
        .await
        .err()
        .unwrap();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("Outer General compression requires variable zipped addressing"),
        "{error}"
    );
}

#[rstest]
#[case::dictionary(Compression::Dictionary(Box::default()))]
#[case::variable(Compression::Variable(Box::default()))]
#[case::fsst(Compression::Fsst(Box::default()))]
#[case::packed_struct(Compression::PackedStruct(Box::default()))]
#[case::variable_packed_struct(Compression::VariablePackedStruct(Default::default()))]
#[case::range(Compression::Range(Default::default()))]
#[case::delta(EncodingUtils::delta(64, 0, EncodingUtils::flat(64, None)).compression.unwrap())]
#[case::axis_delta(Compression::AxisDelta(Box::default()))]
#[case::pcodec(Compression::Pcodec(Box::default()))]
#[tokio::test]
async fn rejects_non_leaf_codec_inside_chunked_fsl(#[case] leaf: Compression) {
    let rows = ListRows::new(&[3, 2], false, false, false);
    let chunked = pb23::ChunkedValues {
        compression: Some(rows.encoding(metadata::CompressiveEncoding {
            compression: Some(leaf),
        })),
        levels: Some(pb23::DenseChunkLevels::default()),
        num_items: ROWS as u64,
        num_buffers: 1,
        ..Default::default()
    };
    let bytes = rows.planar_file(
        pb23::value_plane::Codec::Chunked(chunked),
        vec![vec![0; 4], vec![0; 8]],
    );
    let error = open_current_fixture(&FsFixture::default(), &bytes)
        .await
        .err()
        .unwrap();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("Unsupported FSL mini-block leaf encoding"),
        "{error}"
    );
}

#[rstest]
#[case::dimension_overflow(u64::MAX, 2, "FSL dimension product overflows")]
#[case::packed_bytes_overflow(u64::MAX / 2, 1, "Bitpacking payload byte length overflows")]
#[case::row_width_overflow(u64::MAX / 4, 1, "FSL fixed zipped row width")]
#[tokio::test]
async fn rejects_overflowing_fsl_zip_descriptor(
    #[case] outer: u64,
    #[case] inner: u64,
    #[case] message: &str,
) {
    let rows = ListRows::new(&[3, 2], false, false, false);
    let bytes = zipped_fixture(&rows, false, false, |zipped, _| {
        zipped.compression = Some(EncodingUtils::fsl(
            outer,
            false,
            EncodingUtils::fsl(inner, false, bitpacking()),
        ));
    });
    let error = open_current_fixture(&FsFixture::default(), &bytes)
        .await
        .err()
        .unwrap();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains(message), "{error}");
}

#[tokio::test]
async fn rejects_fsl_dimensions_that_disagree_with_field() {
    let rows = ListRows::new(&[3, 2], false, false, false);
    let bytes = zipped_fixture(&rows, false, false, |zipped, _| {
        zipped.compression = Some(EncodingUtils::fsl(
            2,
            false,
            EncodingUtils::fsl(3, false, bitpacking()),
        ));
    });
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let error = read_selection(&reader, ReadBatchParams::Range(2..3))
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("FSL descriptor dimension 2 does not match field dimension 3"),
        "{error}"
    );
}

#[rstest]
#[case::v2_1(ConcreteFileVersion::V2_1)]
#[case::v2_2(ConcreteFileVersion::V2_2)]
#[tokio::test]
async fn stable_wire_fixed_size_lists(
    #[case] version: ConcreteFileVersion,
    #[values(false, true)] compressed: bool,
) {
    let rows = ListRows::new(&[3, 2], true, false, false);
    let has_large_chunk = version == ConcreteFileVersion::V2_2;
    let chunks = (0..ROWS)
        .step_by(FIRST_CHUNK_ROWS)
        .map(|start| {
            let range = start..(start + FIRST_CHUNK_ROWS).min(ROWS);
            let mut buffers = rows.validity_buffers(range.clone());
            let words = rows.row_words(range);
            buffers.push(if compressed {
                pack_words(words, PACKED_WIDTH)
            } else {
                words.iter().flat_map(|word| word.to_le_bytes()).collect()
            });
            buffers
        })
        .collect::<Vec<_>>();
    let page = PageEncoding::Structural(metadata::PageLayout {
        layout: Some(Layout::MiniBlockLayout(metadata::MiniBlockLayout {
            value_compression: Some(rows.encoding(if compressed {
                bitpacking()
            } else {
                EncodingUtils::flat(64, None)
            })),
            num_buffers: chunks[0].len() as u64,
            num_items: ROWS as u64,
            layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
            has_large_chunk,
            ..Default::default()
        })),
    });
    let encoded = encoded_fixture(&rows.batch, page, chunk_buffers(&chunks, has_large_chunk));
    let bytes = match version {
        ConcreteFileVersion::V2_1 => versions::v2_1::encode_self_described_batch(&encoded),
        ConcreteFileVersion::V2_2 => versions::v2_2::encode_self_described_batch(&encoded),
        _ => unreachable!(),
    }
    .unwrap();
    if compressed {
        let error = open_current_fixture(&FsFixture::default(), &bytes)
            .await
            .err()
            .unwrap();
        assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("Stable fixed-size list values require a Flat or Constant leaf"),
            "{error}"
        );
    } else {
        assert_selections(&bytes, &rows.batch).await;
    }
}

#[tokio::test]
async fn sparse_chunked_fsl_with_all_null_leaf() {
    let mut rows = ListRows::new(&[2, 3], true, true, false);
    let outer = rows.batch.column(0).as_fixed_size_list();
    let inner = outer.values().as_fixed_size_list();
    let items = Arc::new(UInt64Array::new_null(ROWS * 6));
    let inner = Arc::new(FixedSizeListArray::new(
        Arc::new(Field::new("item", DataType::UInt64, true)),
        3,
        items,
        inner.nulls().cloned(),
    ));
    let array = Arc::new(FixedSizeListArray::new(
        Arc::new(Field::new("item", inner.data_type().clone(), true)),
        2,
        inner,
        outer.nulls().cloned(),
    ));
    rows.batch = RecordBatch::try_from_iter([("value", array as ArrayRef)]).unwrap();
    let chunks: Vec<_> = (0..ROWS)
        .step_by(FIRST_CHUNK_ROWS)
        .map(|start| {
            let range = start..(start + FIRST_CHUNK_ROWS).min(ROWS);
            rows.validity_buffers(range).into_iter().take(1).collect()
        })
        .collect();
    let layout = pb23::ChunkedValues {
        compression: Some(EncodingUtils::fsl(
            2,
            true,
            EncodingUtils::fsl(3, false, EncodingUtils::constant(None)),
        )),
        num_buffers: 1,
        ..Default::default()
    };
    let bytes = rows.planar_file(
        pb23::value_plane::Codec::Chunked(layout),
        chunk_buffers(&chunks, true),
    );
    assert_selections(&bytes, &rows.batch).await;
}

#[rstest]
#[case::planar_dense(ConcreteFileVersion::V2_3, Some("miniblock"), false)]
#[case::planar_sparse(ConcreteFileVersion::V2_3, Some("sparse"), true)]
#[case::stable_v2_1(ConcreteFileVersion::V2_1, None, false)]
#[case::stable_v2_2(ConcreteFileVersion::V2_2, None, false)]
#[tokio::test]
async fn all_null_fsl_children_keep_valid_rows(
    #[case] version: ConcreteFileVersion,
    #[case] structural: Option<&str>,
    #[case] sparse: bool,
) {
    let items = Arc::new(UInt64Array::new_null(ROWS * 3));
    let item = Arc::new(Field::new("item", DataType::UInt64, true));
    let outer_validity = sparse
        .then(|| NullBuffer::new(BooleanBuffer::from_iter((0..ROWS).map(|row| row % 4 != 1))));
    let array = Arc::new(FixedSizeListArray::new(item, 3, items, outer_validity));
    let mut field = Field::new("value", array.data_type().clone(), sparse);
    if let Some(structural) = structural {
        field = field.with_metadata(HashMap::from([(
            "lance-encoding:structural-encoding".into(),
            structural.into(),
        )]));
    }
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
    let schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
    let bytes = write_current_fixture(version, &batch, &schema).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    for page in &*reader.metadata().column_infos[0].page_infos {
        match &page.encoding {
            PageEncoding::Planar(layout) => {
                assert_eq!(layout.sparse().is_some(), sparse);
                match (
                    sparse,
                    layout.values.as_ref().unwrap().codec.as_ref().unwrap(),
                ) {
                    (false, pb23::value_plane::Codec::Chunked(chunked)) => {
                        assert_eq!(
                            chunked.compression,
                            Some(EncodingUtils::fsl(3, false, EncodingUtils::constant(None)))
                        );
                        assert_eq!(chunked.num_buffers, 0);
                    }
                    (true, pb23::value_plane::Codec::Zipped(zipped)) => {
                        assert_eq!(
                            zipped.compression,
                            Some(EncodingUtils::fsl(3, true, EncodingUtils::constant(None)))
                        );
                    }
                    (_, codec) => panic!("unexpected Planar all-null FSL codec {codec:?}"),
                }
            }
            PageEncoding::Structural(layout) => {
                let Some(Layout::FullZipLayout(zipped)) = layout.layout.as_ref() else {
                    panic!("expected stable full-zip all-null FSL");
                };
                assert_eq!(
                    zipped.value_compression,
                    Some(EncodingUtils::fsl(3, true, EncodingUtils::constant(None)))
                );
            }
            other => panic!("unexpected encoding {other:?}"),
        }
    }
    assert_selections(&bytes, &batch).await;
}
