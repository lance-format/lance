// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow_array::types::{Int16Type, Int64Type, UInt8Type, UInt16Type, UInt32Type};
use arrow_array::{
    FixedSizeListArray, Float32Array, Float64Array, Int64Array, PrimitiveArray, StructArray,
    UInt64Array,
};
use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use lance_core::{Error, Result};
use lance_encoding::format::pb23::sparse_structural_layer::Layer as SparseLayer;
use lance_encoding::{
    buffer::LanceBuffer,
    compression::BlockCompressor,
    compression_config::{AlpMode, CompressionFieldParams, CompressionParams},
    constants::{AXIS_DELTA_META_KEY, COMPRESSION_META_KEY, STRUCTURAL_ENCODING_META_KEY},
    data::{BlockInfo, DataBlock, FixedWidthDataBlock},
    decoder::{ColumnInfo, PageEncoding, PageInfo},
    encodings::physical::{
        bitpacking::{InlineBitpacking, OutOfLineBitpacking},
        block::{CompressionConfig, CompressionScheme, GeneralBufferCompressor},
    },
    format::{EncodingUtils, metadata, pb, pb23},
    statistics::ComputeStat,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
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
    let page = PageEncoding::from(pb23::PlanarLayout {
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
    EncodingUtils::out_of_line_bitpacking(64, PACKED_WIDTH)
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
                (EncodingUtils::byte_stream_split(64), vec![split])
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
    assert_reader_selections(&reader, expected, 3..9, &[2, 3, 5, 8, 10]).await;
}

async fn assert_reader_selections(
    reader: &FileReader,
    expected: &RecordBatch,
    range: Range<usize>,
    indices: &[u32],
) {
    let slice = expected.slice(range.start, range.len());
    let indices = UInt32Array::from(indices.to_vec());
    for (selection, expected) in [
        (ReadBatchParams::RangeFull, expected.clone()),
        (ReadBatchParams::Range(range), slice),
        (
            ReadBatchParams::Indices(indices.clone()),
            arrow_select::take::take_record_batch(expected, &indices).unwrap(),
        ),
    ] {
        let batches = read_selection(reader, selection).await.unwrap();
        let actual = arrow_select::concat::concat_batches(&expected.schema(), &batches).unwrap();
        assert_record_batch_eq(&actual, &expected);
    }
}

#[rstest]
#[case::flat(ChunkLeaf::Flat, &[3], false, false)]
#[case::out_of_line(ChunkLeaf::OutOfLine, &[3, 256], false, true)]
#[case::out_of_line_range(ChunkLeaf::OutOfLine, &[3, 256], false, false)]
#[case::inline(ChunkLeaf::Inline, &[3, 256], true, true)]
#[case::inline_range(ChunkLeaf::Inline, &[3, 256], false, false)]
#[case::rle(ChunkLeaf::Rle, &[3], true, true)]
#[case::rle_range(ChunkLeaf::Rle, &[3], false, false)]
#[case::byte_stream_split(ChunkLeaf::ByteStreamSplit, &[3, 5], false, true)]
#[case::alp(ChunkLeaf::Alp, &[3, 256], true, true)]
#[case::general_rle(ChunkLeaf::GeneralRle, &[3, 5], false, true)]
#[case::general_inline_range(ChunkLeaf::GeneralInline, &[3, 256], false, false)]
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
    let item = Field::new("item", values.data_type().clone(), false).with_metadata(HashMap::from(
        [(COMPRESSION_META_KEY.into(), "none".into())],
    ));
    let list = ListArray::new(
        Arc::new(item),
        OffsetBuffer::new(ScalarBuffer::from(LIST_OFFSETS.to_vec())),
        values,
        None,
    );
    let expected = integer_fsl_batch(
        Arc::new(list),
        HashMap::from([(STRUCTURAL_ENCODING_META_KEY.into(), "miniblock".into())]),
    );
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
    let page = PageEncoding::from(metadata::PageLayout {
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

fn integer_fsl_array(
    dimensions: &[i32],
    mut children: ArrayRef,
    validity: &[Option<NullBuffer>],
) -> ArrayRef {
    for (layer, &dimension) in dimensions.iter().enumerate().rev() {
        let field = Arc::new(Field::new("item", children.data_type().clone(), true));
        let validity = validity.get(layer).cloned().flatten();
        children = Arc::new(FixedSizeListArray::new(
            field, dimension, children, validity,
        ));
    }
    children
}

fn integer_fsl_batch(array: ArrayRef, metadata: HashMap<String, String>) -> RecordBatch {
    let field = Field::new("value", array.data_type().clone(), array.null_count() != 0)
        .with_metadata(metadata);
    RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap()
}

async fn write_integer_fsl_file(batch: &RecordBatch, params: CompressionParams) -> Vec<u8> {
    let fs = FsFixture::default();
    let schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
    let object_writer = fs.object_store.create(&fs.tmp_path).await.unwrap();
    let options = FileWriterOptions {
        data_cache_bytes: Some(4 * 1024 * 1024),
        max_page_bytes: Some(4 * 1024 * 1024),
        ..Default::default()
    };
    let mut writer =
        versions::v2_3::create_writer_with_compression(object_writer, schema, options, params)
            .unwrap();
    for offset in (0..batch.num_rows()).step_by(128) {
        let slice = batch.slice(offset, (batch.num_rows() - offset).min(128));
        writer.write_batch(&slice).await.unwrap();
    }
    let summary = writer.finish().await.unwrap();
    fs.object_store
        .open(&fs.tmp_path)
        .await
        .unwrap()
        .get_range_u64(0..summary.size_bytes)
        .await
        .unwrap()
        .to_vec()
}

fn integer_words(count: usize, width: u32) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(413);
    let mask = u64::MAX >> (64 - width);
    (0..count).map(|_| rng.random::<u64>() & mask).collect()
}

fn fsl_leaf<'a>(
    mut encoding: &'a metadata::CompressiveEncoding,
    dimensions: &[i32],
) -> &'a Compression {
    for &dimension in dimensions {
        let Some(Compression::FixedSizeList(list)) = encoding.compression.as_ref() else {
            panic!("expected FSL of dimension {dimension}, got {encoding:?}");
        };
        assert_eq!(list.items_per_value, dimension as u64);
        encoding = list.values.as_deref().unwrap();
    }
    encoding.compression.as_ref().unwrap()
}

fn planar_values(page: &PageInfo) -> (&pb23::PlanarLayout, &pb23::value_plane::Codec) {
    let PageEncoding::Planar(layout) = &page.encoding else {
        panic!("expected a planar page, got {:?}", page.encoding);
    };
    (
        layout,
        layout.values.as_ref().unwrap().codec.as_ref().unwrap(),
    )
}

#[rstest]
#[case::rle_dense(ChunkLeaf::Rle, &[3, 5], false, false, 773, 128)]
#[case::rle_sparse(ChunkLeaf::Rle, &[3, 5], true, false, 773, 128)]
#[case::rle_nullable_items(ChunkLeaf::Rle, &[3, 5], false, true, 773, 128)]
#[case::alp(ChunkLeaf::Alp, &[3], false, false, 773, 256)]
#[case::alp_multi_segment(ChunkLeaf::Alp, &[3, 256], false, false, 17, 2)]
#[case::general_byte_stream_split(ChunkLeaf::ByteStreamSplit, &[3, 5], false, false, 773, 64)]
#[tokio::test]
async fn fsl_miniblock_writer_codecs(
    #[case] codec: ChunkLeaf,
    #[case] dimensions: &[i32],
    #[case] sparse: bool,
    #[case] nullable_items: bool,
    #[case] num_rows: usize,
    #[case] chunk_rows: usize,
) {
    let dimension = dimensions.iter().product::<i32>() as usize;
    let mut params = CompressionParams::default();
    let items: ArrayRef = match codec {
        ChunkLeaf::Rle => {
            let words: Vec<u32> = (0..num_rows as u32)
                .flat_map(|row| {
                    // Keep the rows distinct and their full 32-bit width while most items repeat.
                    std::iter::repeat_n(0xf800_0000 | (row / 64), dimension - 1)
                        .chain([0xe000_0000 | row])
                })
                .collect();
            // Vary the null position within each row so the range and take
            // cross chunk boundaries with different leaf validity patterns.
            let validity = nullable_items.then(|| {
                NullBuffer::from_iter((0..words.len()).map(|index| {
                    let row = index / dimension;
                    let item_in_row = index % dimension;
                    item_in_row != row % dimension
                }))
            });
            Arc::new(UInt32Array::new(words.into(), validity))
        }
        ChunkLeaf::Alp => Arc::new(Float32Array::from_iter_values(
            (0..num_rows * dimension).map(|item| {
                // The extra quarter every five items lets both page sizes'
                // strided ALP samples see all four fractional parts.
                let quarters = item + item / 5;
                1000.0 + quarters as f32 / 4.0
            }),
        )),
        ChunkLeaf::ByteStreamSplit => {
            params.columns.insert(
                "value".into(),
                CompressionFieldParams {
                    compression: Some("zstd".into()),
                    minichunk_size: Some(8192),
                    ..Default::default()
                },
            );
            let mut random = StdRng::seed_from_u64(113);
            Arc::new(Float64Array::from_iter_values(
                (0..num_rows * dimension).map(|_| {
                    f64::from_bits(
                        0x3ff0_0000_0000_0000 | (u64::from(random.random::<u32>()) << 16),
                    )
                }),
            ))
        }
        _ => unreachable!(),
    };
    let metadata = if sparse {
        HashMap::from([(STRUCTURAL_ENCODING_META_KEY.into(), "sparse".into())])
    } else {
        HashMap::new()
    };
    let mask = sparse.then(|| NullBuffer::from_iter((0..num_rows).map(|row| row % 23 != 1)));
    let batch = integer_fsl_batch(integer_fsl_array(dimensions, items, &[mask]), metadata);
    let mut flat = params.clone();
    flat.columns.entry("value".into()).or_default().compression = Some("none".into());
    let baseline = write_integer_fsl_file(&batch, flat).await;
    let bytes = write_integer_fsl_file(&batch, params).await;
    assert!(
        bytes.len() < baseline.len(),
        "{} vs {} bytes",
        bytes.len(),
        baseline.len()
    );
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    assert_eq!(reader.metadata().version(), ConcreteFileVersion::V2_3);
    let pages = &reader.metadata().column_infos[0].page_infos;
    assert_eq!(pages.len(), 1);
    let page = &pages[0];
    let (layout, values) = planar_values(page);
    assert_eq!(layout.sparse().is_some(), sparse);
    let pb23::value_plane::Codec::Chunked(chunked) = values else {
        panic!("expected FSL mini-blocks, got {values:?}");
    };
    assert!(chunked.dictionary.is_none());
    let encoding = chunked.compression.as_ref().unwrap();
    let leaf = fsl_leaf(encoding, dimensions);
    if nullable_items {
        let Some(Compression::FixedSizeList(outer)) = &encoding.compression else {
            panic!("expected nested FSL, got {encoding:?}");
        };
        assert!(!outer.has_validity);
        let inner = outer.values.as_deref().unwrap().compression.as_ref();
        assert!(matches!(inner, Some(Compression::FixedSizeList(list)) if list.has_validity));
    }
    match (codec, leaf) {
        (ChunkLeaf::Rle, Compression::Rle(_)) => {
            assert_eq!(chunked.num_buffers, 2 + u64::from(nullable_items));
        }
        (ChunkLeaf::Alp, Compression::Alp(alp)) => {
            assert_eq!(alp.bits_per_value, 32);
            assert_eq!(chunked.num_buffers, 4);
        }
        (ChunkLeaf::ByteStreamSplit, Compression::General(general)) => {
            assert_eq!(
                general.compression,
                Some(EncodingUtils::buffer_compression(general_config()).unwrap())
            );
            assert_eq!(
                general.values.as_deref(),
                Some(&EncodingUtils::byte_stream_split(64))
            );
            assert_eq!(chunked.num_buffers, 1);
        }
        _ => panic!("expected {codec:?} FSL leaf, got {leaf:?}"),
    }
    let (directory_offset, directory_size) = page.buffer_offsets_and_sizes[0];
    let (value_offset, value_size) = page.buffer_offsets_and_sizes[1];
    let directory = &bytes[directory_offset as usize..(directory_offset + directory_size) as usize];
    let mut cursor = value_offset as usize;
    let mut remaining_rows = num_rows;
    let (chunks, trailing) = directory.as_chunks::<4>();
    assert!(trailing.is_empty());
    assert_eq!(chunks.len(), num_rows.div_ceil(chunk_rows));
    for word in chunks {
        let word = u32::from_le_bytes(*word);
        let chunk_size = (((word >> 4) + 1) * 8) as usize;
        let row_log = word & 15;
        let rows = if row_log == 0 {
            remaining_rows
        } else {
            1 << row_log
        };
        assert_eq!(rows, remaining_rows.min(chunk_rows));
        remaining_rows -= rows;
        if matches!(codec, ChunkLeaf::Alp) {
            // No rep/def buffers. The 2-byte count and four 4-byte lengths
            // occupy 24 aligned bytes before the four ALP payload buffers.
            let (lengths, _) = bytes[cursor + 2..cursor + 18].as_chunks::<4>();
            let lengths: Vec<_> = lengths
                .iter()
                .map(|len| u32::from_le_bytes(*len) as usize)
                .collect();
            assert!(matches!(lengths[1], 8 | 12), "invalid ALP chunk header");
            assert_eq!(
                chunk_size,
                24 + lengths
                    .into_iter()
                    .map(|len| len.next_multiple_of(8))
                    .sum::<usize>()
            );
        }
        cursor += chunk_size;
    }
    assert_eq!(remaining_rows, 0);
    assert_eq!(cursor, (value_offset + value_size) as usize);
    assert_reader_selections(
        &reader,
        &batch,
        chunk_rows.saturating_sub(2).max(1)..chunk_rows + 4,
        &[
            1,
            chunk_rows as u32,
            chunk_rows as u32 + 1,
            num_rows as u32 - 1,
        ],
    )
    .await;
}

#[rstest]
#[case::rle_framing(false)]
#[case::alp_unsupported_chunk(true)]
#[tokio::test]
async fn fsl_miniblock_writer_flat_fallback(#[case] mixed_alp: bool) {
    let mut params = CompressionParams::default();
    let items: ArrayRef = if mixed_alp {
        params.columns.entry("value".into()).or_default().alp = Some(AlpMode::On);
        Arc::new(Float32Array::from_iter_values((0..3 * 773).map(|item| {
            // With D=3, one 256-row chunk has no ALP-encodable values.
            if (256..512).contains(&(item / 3)) {
                if item % 2 == 0 {
                    f32::INFINITY
                } else {
                    f32::NEG_INFINITY
                }
            } else {
                1000.0 + item as f32 / 8.0
            }
        })))
    } else {
        // One run saves seven leaf bytes, but its second buffer adds more framing.
        Arc::new(UInt32Array::from(vec![u32::MAX; 3]))
    };
    let batch = integer_fsl_batch(integer_fsl_array(&[3], items, &[]), HashMap::new());
    let mut flat = CompressionParams::default();
    flat.columns.entry("value".into()).or_default().compression = Some("none".into());
    let baseline = write_integer_fsl_file(&batch, flat).await;
    let bytes = write_integer_fsl_file(&batch, params).await;
    assert_wire_bytes_equal(&bytes, &baseline);
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let (_, values) = planar_values(&reader.metadata().column_infos[0].page_infos[0]);
    let pb23::value_plane::Codec::Chunked(values) = values else {
        panic!("expected Flat mini-blocks, got {values:?}");
    };
    assert_eq!(values.num_buffers, 1);
    assert!(matches!(
        fsl_leaf(values.compression.as_ref().unwrap(), &[3]),
        Compression::Flat(_)
    ));
    if mixed_alp {
        assert_reader_selections(&reader, &batch, 254..258, &[3, 255, 256, 512]).await;
    }
}

fn assert_zipped_integer_leaf(
    zipped: &pb23::ZippedValues,
    dimensions: &[i32],
    original_width: u64,
    packed_width: u64,
    validity_bytes: u64,
) {
    let leaf = fsl_leaf(zipped.compression.as_ref().unwrap(), dimensions);
    let Compression::OutOfLineBitpacking(leaf) = leaf else {
        panic!("expected out-of-line FSL leaf, got {leaf:?}");
    };
    assert_eq!(leaf.uncompressed_bits_per_value, original_width);
    assert_eq!(leaf.compressed_bits_per_value, Some(packed_width));
    let items = dimensions.iter().map(|&dim| dim as u64).product::<u64>();
    let full_block_bytes = 128 * packed_width;
    let tail_bytes = (items % 1024 * (original_width / 8)).min(full_block_bytes);
    let row_bytes = items / 1024 * full_block_bytes + tail_bytes + validity_bytes;
    assert_eq!(
        zipped.addressing,
        Some(pb23::zipped_values::Addressing::BitsPerValue(
            (row_bytes * 8) as u32
        ))
    );
}

#[rstest]
#[case::u8_narrow(DataType::UInt8, &[3], 4, None, true)]
#[case::i8_padded(DataType::Int8, &[768], 4, None, false)]
#[case::u16_nested(DataType::UInt16, &[3, 256], 9, None, false)]
#[case::i16_chunked(DataType::Int16, &[1296], 4, None, true)]
#[case::u32_raw_tail(DataType::UInt32, &[1296], 17, None, false)]
#[case::i32_padded_tail(DataType::Int32, &[1500], 4, Some("fullzip"), false)]
#[case::u64_raw_tail_on_tie(DataType::UInt64, &[1296], 17, Some("fullzip"), false)]
#[case::i64_wide(DataType::Int64, &[2048], 17, None, false)]
#[tokio::test]
async fn integer_fsl_writer_layouts(
    #[case] data_type: DataType,
    #[case] dimensions: &[i32],
    #[case] width: u32,
    #[case] structural: Option<&str>,
    #[case] expect_chunked: bool,
) {
    let dimension = dimensions.iter().product::<i32>() as usize;
    let rows = if dimension == 3 { 768 } else { ROWS };
    let words = if dimension == 3 {
        // Distinct rows of 4-bit values so the dictionary still has first refusal.
        (0..rows as u64)
            .flat_map(|row| [row % 16, row / 16 % 16, row / 256])
            .collect()
    } else {
        integer_words(rows * dimension, width)
    };
    macro_rules! integer_array {
        ($native:ty, $arrow:ty) => {
            Arc::new(PrimitiveArray::<$arrow>::from(
                words
                    .into_iter()
                    .map(|word| word as $native)
                    .collect::<Vec<_>>(),
            ))
        };
    }
    let items: ArrayRef = match data_type {
        DataType::Int8 => integer_array!(i8, Int8Type),
        DataType::UInt8 => integer_array!(u8, UInt8Type),
        DataType::Int16 => integer_array!(i16, Int16Type),
        DataType::UInt16 => integer_array!(u16, UInt16Type),
        DataType::Int32 => integer_array!(i32, Int32Type),
        DataType::UInt32 => integer_array!(u32, UInt32Type),
        DataType::Int64 => integer_array!(i64, Int64Type),
        DataType::UInt64 => Arc::new(UInt64Array::from(words)),
        _ => unreachable!(),
    };
    let metadata = structural
        .into_iter()
        .map(|layout| (STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned()))
        .collect();
    let batch = integer_fsl_batch(integer_fsl_array(dimensions, items, &[]), metadata);
    let bytes = write_integer_fsl_file(&batch, CompressionParams::default()).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let original_width = data_type.primitive_width().unwrap() as u64 * 8;
    for page in reader.metadata().column_infos[0].page_infos.iter() {
        let (layout, values) = planar_values(page);
        assert!(layout.sparse().is_none());
        match values {
            pb23::value_plane::Codec::Chunked(values) if expect_chunked => {
                assert!(values.dictionary.is_none());
                assert_eq!(values.num_items, page.num_rows);
                assert_eq!(values.num_buffers, 1);
                let leaf = fsl_leaf(values.compression.as_ref().unwrap(), dimensions);
                assert!(
                    matches!(leaf, Compression::InlineBitpacking(bits) if bits.uncompressed_bits_per_value == original_width && bits.values.is_none()),
                    "{leaf:?}"
                );
            }
            pb23::value_plane::Codec::Zipped(values) if !expect_chunked => {
                assert_zipped_integer_leaf(values, dimensions, original_width, u64::from(width), 0);
            }
            other => panic!("unexpected integer FSL value plane {other:?}"),
        }
    }
    if dimension == 3 {
        assert_reader_selections(&reader, &batch, 510..518, &[2, 511, 512, 767]).await;
    } else {
        assert_reader_selections(&reader, &batch, 3..9, &[2, 3, 5, 8, 10]).await;
    }
}

#[rstest]
#[case::zero_rle(false)]
#[case::negative_outlier_inline(true)]
#[tokio::test]
async fn integer_fsl_writer_wide_chunks(#[case] has_outlier: bool) {
    const DIMENSION: usize = 2048;
    const SEGMENT_ITEMS: usize = 1024;
    const ROWS_PER_CHUNK: usize = 2;
    let words = if has_outlier {
        let mut words = integer_words(ROWS * DIMENSION, 17);
        words[SEGMENT_ITEMS + 70] = u64::MAX;
        // Keep a zero-width InlineBitpacking segment in the final row.
        words[ROWS * DIMENSION - SEGMENT_ITEMS..].fill(0);
        words
    } else {
        vec![0; ROWS * DIMENSION]
    };
    let items = Arc::new(Int64Array::from(
        words
            .into_iter()
            .map(|word| word as i64)
            .collect::<Vec<_>>(),
    ));
    let batch = integer_fsl_batch(
        integer_fsl_array(&[DIMENSION as i32], items, &[]),
        HashMap::new(),
    );
    let bytes = write_integer_fsl_file(&batch, CompressionParams::default()).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let page = &reader.metadata().column_infos[0].page_infos[0];
    let (_, values) = planar_values(page);
    let pb23::value_plane::Codec::Chunked(chunked) = values else {
        panic!("expected wide FSL mini-blocks, got {values:?}");
    };
    let (expected_leaf, num_buffers) = if has_outlier {
        (EncodingUtils::inline_bitpacking(64, None), 1)
    } else {
        (
            EncodingUtils::rle(EncodingUtils::flat(64, None), EncodingUtils::flat(16, None)),
            2,
        )
    };
    assert_eq!(
        chunked.compression,
        Some(EncodingUtils::fsl(DIMENSION as u64, false, expected_leaf))
    );
    assert_eq!(chunked.num_buffers, num_buffers);
    assert_eq!(chunked.num_items, ROWS as u64);
    let [
        (metadata_offset, metadata_size),
        (values_offset, values_size),
    ] = page.buffer_offsets_and_sizes.as_ref()
    else {
        panic!(
            "unexpected mini-block buffers: {:?}",
            page.buffer_offsets_and_sizes
        );
    };
    let metadata = &bytes[*metadata_offset as usize..(*metadata_offset + *metadata_size) as usize];
    let (metadata_words, remainder) = metadata.as_chunks::<4>();
    assert!(remainder.is_empty(), "incomplete mini-block metadata word");
    assert_eq!(metadata_words.len(), ROWS.div_ceil(ROWS_PER_CHUNK));
    let mut cursor = *values_offset as usize;
    let mut widths = Vec::new();
    let mut rows_left = ROWS;
    let mut chunk_sizes = Vec::with_capacity(metadata_words.len());
    for &word in metadata_words {
        let word = u32::from_le_bytes(word);
        let size = (((word >> 4) + 1) * 8) as usize;
        let row_log = word & 15;
        let rows = if row_log == 0 {
            rows_left
        } else {
            1 << row_log
        };
        assert_eq!(rows, rows_left.min(ROWS_PER_CHUNK));
        rows_left -= rows;
        chunk_sizes.push(size);
        if has_outlier {
            // No level or validity buffers, so one length plus the level count
            // occupies 8 aligned bytes before the packed segments.
            let encoded_len =
                u32::from_le_bytes(bytes[cursor + 2..cursor + 6].try_into().unwrap()) as usize;
            let mut position = cursor + 8;
            for _ in 0..rows * DIMENSION / SEGMENT_ITEMS {
                let width =
                    u64::from_le_bytes(bytes[position..position + 8].try_into().unwrap()) as usize;
                widths.push(width);
                position += 8 + 128 * width;
            }
            assert_eq!(position, cursor + 8 + encoded_len);
            assert_eq!(position, cursor + size);
        } else {
            // The two length fields start after the level count and the two
            // aligned payloads start at byte 16. Each chunk has one zero run.
            let frame = &bytes[cursor..cursor + size];
            assert_eq!(frame.len(), 32);
            assert_eq!(u16::from_le_bytes(frame[..2].try_into().unwrap()), 0);
            assert_eq!(u32::from_le_bytes(frame[2..6].try_into().unwrap()), 8);
            assert_eq!(u32::from_le_bytes(frame[6..10].try_into().unwrap()), 2);
            assert_eq!(&frame[16..24], &0_u64.to_le_bytes());
            let run_length = u16::from_le_bytes(frame[24..26].try_into().unwrap());
            assert_eq!(usize::from(run_length), rows * DIMENSION);
        }
        cursor += size;
    }
    assert_eq!(rows_left, 0);
    assert_eq!(cursor, (*values_offset + *values_size) as usize);
    if has_outlier {
        assert!(chunk_sizes.iter().any(|&size| size > 8192));
        let mut expected_widths = vec![17; ROWS * DIMENSION / SEGMENT_ITEMS];
        expected_widths[1] = 64;
        *expected_widths.last_mut().unwrap() = 0;
        assert_eq!(widths, expected_widths);
    }
    assert_reader_selections(&reader, &batch, 3..9, &[2, 3, 5, 8, 10]).await;
}

#[rstest]
#[case::u8_auto(DataType::UInt8, 32, false)]
#[case::u16_auto(DataType::UInt16, 432, false)]
#[case::u8_forced_chunked(DataType::UInt8, 32, true)]
#[tokio::test]
async fn integer_fsl_writer_sparse_wide_pixels(
    #[case] data_type: DataType,
    #[case] rows: usize,
    #[case] force_chunked: bool,
) {
    const DIMENSION: usize = 1024;
    let word_width = data_type.primitive_width().unwrap() * 8;
    let full_width_bit = 1 << (word_width - 1);
    let words = (0..rows).flat_map(|row| {
        // Distinct materialized rows defeat the dictionary probe. Long runs
        // make Chunked RLE competitive, so the expected route exercises the
        // candidate restriction rather than relying on Flat winning on cost.
        let word = if row % 4 == 2 {
            full_width_bit | row
        } else {
            0
        };
        std::iter::repeat_n(word, DIMENSION)
    });
    let items: ArrayRef = match data_type {
        DataType::UInt8 => Arc::new(PrimitiveArray::<UInt8Type>::from_iter_values(
            words.map(|word| word as u8),
        )),
        DataType::UInt16 => Arc::new(PrimitiveArray::<UInt16Type>::from_iter_values(
            words.map(|word| word as u16),
        )),
        _ => unreachable!(),
    };
    let validity = NullBuffer::from_iter((0..rows).map(|row| row % 4 == 2));
    let mut metadata = HashMap::new();
    if force_chunked {
        metadata.insert(STRUCTURAL_ENCODING_META_KEY.into(), "miniblock".into());
    }
    let batch = integer_fsl_batch(
        integer_fsl_array(&[DIMENSION as i32], items, &[Some(validity)]),
        metadata,
    );
    let bytes = write_integer_fsl_file(&batch, CompressionParams::default()).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let [page] = reader.metadata().column_infos[0].page_infos.as_ref() else {
        panic!("expected a single page for the pixel rows");
    };
    let (layout, values) = planar_values(page);
    assert_eq!(layout.sparse().is_some(), !force_chunked);
    match values {
        pb23::value_plane::Codec::Chunked(chunked) if force_chunked => {
            assert!(matches!(
                fsl_leaf(chunked.compression.as_ref().unwrap(), &[DIMENSION as i32]),
                Compression::Rle(_)
            ));
        }
        pb23::value_plane::Codec::Zipped(zipped) if !force_chunked => {
            assert_eq!(zipped.num_visible_items, (rows / 4) as u64);
            assert_eq!(
                zipped.compression,
                Some(EncodingUtils::fsl(
                    DIMENSION as u64,
                    false,
                    EncodingUtils::flat(word_width as u64, None),
                )),
            );
            assert_eq!(
                page.buffer_offsets_and_sizes[0].1,
                (rows / 4 * DIMENSION * (word_width / 8)) as u64,
            );
        }
        other => panic!("unexpected pixel value plane {other:?}"),
    }
    assert_reader_selections(&reader, &batch, 3..9, &[2, 3, 5, 8, 10]).await;
}

#[rstest]
#[case::dense_zipped(&[3, 256], Some("fullzip"), false, false, false)]
#[case::dense_chunked(&[3, 256], Some("miniblock"), false, true, false)]
#[case::sparse_compact(&[2048], None, true, false, false)]
#[case::sparse_nested_compact(&[3, 512], Some("sparse"), true, false, false)]
#[case::sparse_nested_valid_high_bit(&[3, 512], Some("sparse"), true, false, true)]
#[case::sparse_narrow(&[27], Some("sparse"), true, true, false)]
#[tokio::test]
async fn integer_fsl_writer_nulls(
    #[case] dimensions: &[i32],
    #[case] structural: Option<&str>,
    #[case] sparse: bool,
    #[case] chunked: bool,
    #[case] has_valid_high_bit: bool,
) {
    let dimension = dimensions.iter().product::<i32>() as usize;
    let is_wide_sparse = sparse && !chunked;
    let num_rows = if is_wide_sparse {
        19
    } else if sparse {
        // Give narrow rows enough items per page to amortize Inline segment padding.
        256
    } else {
        ROWS
    };
    let row_validity = NullBuffer::from_iter((0..num_rows).map(|row| {
        if is_wide_sparse {
            [2, 5, 10].contains(&row)
        } else {
            row != 1 && row != 7
        }
    }));
    let inner_validity = (dimensions.len() == 2).then(|| {
        NullBuffer::from_iter((0..num_rows * dimensions[0] as usize).map(|child| child % 5 != 1))
    });
    let leaf_validity = NullBuffer::from_iter(
        (0..num_rows * dimension).map(|item| item / dimension != 5 && item % 13 != 2),
    );
    let mut words = integer_words(num_rows * dimension, 17);
    for (item, word) in words.iter_mut().enumerate() {
        if !leaf_validity.is_valid(item)
            || !row_validity.is_valid(item / dimension)
            || inner_validity
                .as_ref()
                .is_some_and(|validity| !validity.is_valid(item / dimensions[1] as usize))
        {
            *word = u64::MAX;
        }
    }
    if has_valid_high_bit {
        let first_valid_word = words.iter_mut().find(|word| **word != u64::MAX).unwrap();
        *first_valid_word |= 1 << 63;
    }
    let visible_rows = (num_rows - row_validity.null_count()) as u64;
    let items = Arc::new(UInt64Array::new(words.into(), Some(leaf_validity)));
    let array = integer_fsl_array(dimensions, items, &[Some(row_validity), inner_validity]);
    let metadata = structural
        .into_iter()
        .map(|layout| (STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned()))
        .collect();
    let batch = integer_fsl_batch(array, metadata);
    let bytes = write_integer_fsl_file(&batch, CompressionParams::default()).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let page = &reader.metadata().column_infos[0].page_infos[0];
    let (layout, values) = planar_values(page);
    assert_eq!(layout.sparse().is_some(), sparse);
    match values {
        pb23::value_plane::Codec::Chunked(values) if chunked => {
            assert!(matches!(
                fsl_leaf(values.compression.as_ref().unwrap(), dimensions),
                Compression::InlineBitpacking(_)
            ));
            assert_eq!(values.num_buffers, dimensions.len() as u64 + 1);
            assert_eq!(values.num_items, if sparse { 0 } else { num_rows as u64 });
        }
        pb23::value_plane::Codec::Zipped(values) if !chunked => {
            if has_valid_high_bit {
                assert!(matches!(
                    fsl_leaf(values.compression.as_ref().unwrap(), dimensions),
                    Compression::Flat(flat) if flat.bits_per_value == 64,
                ));
            } else {
                let validity_bytes = dimension.div_ceil(8) + usize::from(dimensions.len() == 2);
                assert_zipped_integer_leaf(values, dimensions, 64, 17, validity_bytes as u64);
            }
            let visible = if sparse {
                visible_rows
            } else {
                num_rows as u64
            };
            assert_eq!(values.num_items, visible);
            assert_eq!(values.num_visible_items, visible);
        }
        other => panic!("unexpected integer FSL value plane {other:?}"),
    }
    assert_reader_selections(&reader, &batch, 3..9, &[2, 3, 5, 8, 10]).await;
}

#[tokio::test]
async fn integer_fsl_writer_inside_variable_list() {
    let items = Arc::new(Int64Array::from(
        integer_words(ROWS * 2048, 17)
            .into_iter()
            .map(|word| word as i64)
            .collect::<Vec<_>>(),
    ));
    let vectors = integer_fsl_array(&[2048], items, &[]);
    let list = ListArray::new(
        Arc::new(Field::new("item", vectors.data_type().clone(), true)),
        OffsetBuffer::new(ScalarBuffer::from(LIST_OFFSETS.to_vec())),
        vectors,
        Some(NullBuffer::from_iter((0..ROWS).map(|row| row != 1))),
    );
    let batch = integer_fsl_batch(Arc::new(list), HashMap::new());
    let bytes = write_integer_fsl_file(&batch, CompressionParams::default()).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let page = &reader.metadata().column_infos[0].page_infos[0];
    let (layout, values) = planar_values(page);
    assert!(layout.sparse().is_none());
    let pb23::value_plane::Codec::Zipped(values) = values else {
        panic!("expected zipped FSL list items, got {values:?}");
    };
    assert_zipped_integer_leaf(values, &[2048], 64, 17, 0);
    assert_eq!(values.num_visible_items, ROWS as u64);
    assert!(values.num_items > values.num_visible_items);
    assert_eq!(page.buffer_offsets_and_sizes.len(), 2);
    assert_reader_selections(&reader, &batch, 3..9, &[2, 3, 5, 8, 10]).await;
}

#[rstest]
#[case::dense(false)]
#[case::sparse_without_omitted_vectors(true)]
#[tokio::test]
async fn integer_fsl_writer_inline_inside_variable_list(#[case] sparse: bool) {
    const DIMENSION: i32 = 1500;
    // Three 17-bit vectors take five segments in two mini-blocks, versus
    // six segments in fixed zip. The last list contains vectors from both chunks.
    let words: Vec<u64> = (0..3 * DIMENSION as u64)
        .map(|index| (1 << 16) + index)
        .collect();
    let vectors = integer_fsl_array(&[DIMENSION], Arc::new(UInt64Array::from(words)), &[]);
    let list = ListArray::new(
        Arc::new(Field::new("item", vectors.data_type().clone(), true)),
        OffsetBuffer::new(ScalarBuffer::from(vec![0, 1, 1, 1, 3])),
        vectors,
        Some(NullBuffer::from(vec![true, false, true, true])),
    );
    // The sparse list omits no FSL slots: neither the null list nor the empty
    // list has children, so the writer can still choose Inline for the vectors.
    let metadata = if sparse {
        HashMap::from([(STRUCTURAL_ENCODING_META_KEY.into(), "sparse".into())])
    } else {
        HashMap::new()
    };
    let batch = integer_fsl_batch(Arc::new(list), metadata);
    let bytes = write_integer_fsl_file(&batch, CompressionParams::default()).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let [page] = reader.metadata().column_infos[0].page_infos.as_ref() else {
        panic!("expected one page containing both chunks");
    };
    let (layout, values) = planar_values(page);
    assert_eq!(layout.sparse().is_some(), sparse);
    let pb23::value_plane::Codec::Chunked(chunked) = values else {
        panic!("expected mini-blocks for FSL list items, got {values:?}");
    };
    assert_eq!(
        chunked.compression,
        Some(EncodingUtils::fsl(
            DIMENSION as u64,
            false,
            EncodingUtils::inline_bitpacking(64, None)
        ))
    );
    let (directory_offset, directory_size) = page.buffer_offsets_and_sizes[0];
    assert_eq!(directory_size, 2 * size_of::<u32>() as u64);
    if let Some(structure) = layout.sparse() {
        assert_eq!(page.num_rows, 4);
        // The sparse structure supplies the leaf slot count instead of dense levels.
        assert_eq!(chunked.num_items, 0);
        assert!(chunked.levels.is_none());
        assert_eq!(chunked.num_buffers, 1);
        let [list_layer, item_layer] = structure.layers.as_slice() else {
            panic!("expected sparse list and leaf validity layers");
        };
        let Some(SparseLayer::List(list_layer)) = list_layer.layer.as_ref() else {
            panic!("expected sparse list layer");
        };
        assert_eq!(list_layer.num_child_slots, 3);
        assert_eq!(list_layer.num_non_empty_positions, 2);
        let Some(SparseLayer::Validity(items)) = item_layer.layer.as_ref() else {
            panic!("expected sparse leaf validity layer");
        };
        assert_eq!(
            items.meaning,
            pb23::sparse_validity_set::Meaning::SparseValidityNullPositions as i32
        );
        assert_eq!(items.num_positions, 0);
        // The first chunk holds two vectors. The final entry uses the remaining slot.
        let directory =
            &bytes[directory_offset as usize..(directory_offset + directory_size) as usize];
        let (entries, _) = directory.as_chunks::<4>();
        assert_eq!(u32::from_le_bytes(entries[0]) & 0xf, 1);
        assert_eq!(u32::from_le_bytes(entries[1]) & 0xf, 0);
    } else {
        assert_eq!(chunked.num_items, 3);
        let levels = chunked.levels.as_ref().unwrap();
        assert!(levels.repetition.is_some() && levels.definition.is_some());
        assert_eq!(levels.repetition_index_depth, 1);
    }
    assert_reader_selections(&reader, &batch, 1..4, &[1, 3]).await;
}

#[tokio::test]
async fn integer_fsl_writer_keeps_dictionary_precedence() {
    let words = (0..128).flat_map(|row| (0..768).map(move |item| (row % 2) * 101 + item));
    let items = Arc::new(UInt64Array::from_iter_values(words));
    let batch = integer_fsl_batch(integer_fsl_array(&[768], items, &[]), HashMap::new());
    let bytes = write_integer_fsl_file(&batch, CompressionParams::default()).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let (_, values) = planar_values(&reader.metadata().column_infos[0].page_infos[0]);
    let pb23::value_plane::Codec::Chunked(values) = values else {
        panic!("expected dictionary mini-blocks, got {values:?}");
    };
    assert_eq!(values.dictionary.as_ref().unwrap().num_items, 2);
    assert_reader_selections(&reader, &batch, 3..9, &[2, 3, 5, 8, 127]).await;
}

#[rstest]
#[case::none(Some("none"), None)]
#[case::lz4(Some("lz4"), Some("off"))]
#[case::zstd(Some("zstd"), Some("off"))]
#[case::axis_delta(None, Some("on:0"))]
#[tokio::test]
async fn integer_fsl_writer_explicit_codec(
    #[case] compression: Option<&str>,
    #[case] axis: Option<&str>,
) {
    let items = Arc::new(Int64Array::from_iter_values(
        (0..ROWS * 2048).map(|item| item as i64),
    ));
    let metadata = [
        (COMPRESSION_META_KEY, compression),
        (AXIS_DELTA_META_KEY, axis),
    ]
    .into_iter()
    .filter_map(|(key, value)| value.map(|value| (key.to_owned(), value.to_owned())))
    .collect();
    let batch = integer_fsl_batch(integer_fsl_array(&[2048], items, &[]), metadata);
    let bytes = write_integer_fsl_file(&batch, CompressionParams::default()).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    let (_, values) = planar_values(&reader.metadata().column_infos[0].page_infos[0]);
    let pb23::value_plane::Codec::Zipped(zipped) = values else {
        panic!("expected explicit zipped compression, got {values:?}");
    };
    let encoding = zipped.compression.as_ref().unwrap();
    match compression {
        Some("none") => assert_eq!(
            encoding,
            &EncodingUtils::fsl(2048, false, EncodingUtils::flat(64, None))
        ),
        Some("lz4" | "zstd") => {
            assert!(
                matches!(encoding.compression.as_ref(), Some(Compression::General(general)) if general.values.as_deref() == Some(&EncodingUtils::fsl(2048, false, EncodingUtils::flat(64, None)))),
                "{encoding:?}"
            );
        }
        None => assert!(
            matches!(
                encoding.compression.as_ref(),
                Some(Compression::AxisDelta(_))
            ),
            "{encoding:?}"
        ),
        _ => unreachable!(),
    }
    assert_reader_selections(&reader, &batch, 3..9, &[2, 3, 5, 8, 10]).await;
}

#[tokio::test]
async fn integer_fsl_writer_preserves_pcodec_type_error() {
    let items = Arc::new(UInt64Array::from(integer_words(ROWS * 2048, 17)));
    let batch = integer_fsl_batch(
        integer_fsl_array(&[2048], items, &[]),
        HashMap::from([(COMPRESSION_META_KEY.to_owned(), "pcodec".to_owned())]),
    );
    let schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
    let fs = FsFixture::default();
    let object_writer = fs.object_store.create(&fs.tmp_path).await.unwrap();
    let mut writer =
        versions::v2_3::create_writer(object_writer, schema, Default::default()).unwrap();
    let error = async {
        writer.write_batch(&batch).await?;
        writer.finish().await
    }
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("pcodec compression requires float16, float32 or float64"),
        "{error}"
    );
}

#[rstest]
#[case::v2_1(ConcreteFileVersion::V2_1)]
#[case::v2_2(ConcreteFileVersion::V2_2)]
#[tokio::test]
async fn stable_integer_fsl_writer_bytes(#[case] version: ConcreteFileVersion) {
    let words = integer_words(ROWS * 2048, 17);
    let items = Arc::new(UInt64Array::from(words.clone()));
    let batch = integer_fsl_batch(integer_fsl_array(&[2048], items, &[]), HashMap::new());
    let schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
    let bytes = write_current_fixture(version, &batch, &schema).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &bytes).await.unwrap();
    assert_eq!(reader.metadata().version(), version);
    let mut payload = Vec::new();
    for page in reader.metadata().column_infos[0].page_infos.iter() {
        let PageEncoding::Structural(layout) = &page.encoding else {
            panic!("expected a stable page");
        };
        let Some(Layout::FullZipLayout(zipped)) = layout.layout.as_ref() else {
            panic!("expected stable full zip");
        };
        assert_eq!(
            zipped.value_compression,
            Some(EncodingUtils::fsl(
                2048,
                false,
                EncodingUtils::flat(64, None)
            ))
        );
        let (offset, size) = page.buffer_offsets_and_sizes[0];
        payload.extend_from_slice(&bytes[offset as usize..(offset + size) as usize]);
    }
    assert_eq!(
        payload,
        words
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_reader_selections(&reader, &batch, 3..9, &[2, 3, 5, 8, 10]).await;
}

#[rstest]
#[case::vocabulary_128k(17, false)]
#[case::sparse_vocabulary_128k(17, true)]
#[case::high_entropy(64, false)]
#[test_log::test(tokio::test)]
async fn integer_fsl_writer_file_size(#[case] width: u32, #[case] sparse: bool) {
    const ROWS: usize = 512;
    const DIMENSION: usize = 2048;
    let items = Arc::new(UInt64Array::from(integer_words(ROWS * DIMENSION, width)));
    let validity = sparse.then(|| NullBuffer::from_iter((0..ROWS).map(|row| row % 4 == 2)));
    let materialized_rows = validity
        .as_ref()
        .map_or(ROWS, |validity| ROWS - validity.null_count());
    let batch = integer_fsl_batch(
        integer_fsl_array(&[DIMENSION as i32], items, &[validity]),
        HashMap::new(),
    );
    let mut flat = CompressionParams::default();
    flat.columns.insert(
        "value".into(),
        CompressionFieldParams {
            compression: Some("none".into()),
            ..Default::default()
        },
    );
    let baseline = write_integer_fsl_file(&batch, flat).await;
    let file = write_integer_fsl_file(&batch, CompressionParams::default()).await;
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, &file).await.unwrap();
    let mut page_bytes = 0;
    let pages = &reader.metadata().column_infos[0].page_infos;
    assert!(pages.len() > 1);
    for page in pages.iter() {
        let (layout, values) = planar_values(page);
        assert_eq!(layout.sparse().is_some(), sparse);
        let pb23::value_plane::Codec::Zipped(values) = values else {
            panic!("expected zipped token rows, got {values:?}");
        };
        if width == 17 {
            assert_zipped_integer_leaf(values, &[DIMENSION as i32], 64, 17, 0);
        } else {
            assert_eq!(
                values.compression,
                Some(EncodingUtils::fsl(
                    DIMENSION as u64,
                    false,
                    EncodingUtils::flat(64, None)
                ))
            );
        }
        page_bytes += page.buffer_offsets_and_sizes[0].1;
    }
    let total_tokens = materialized_rows * DIMENSION;
    let bytes_per_token = file.len() as f64 / total_tokens as f64;
    let flat_bytes_per_token = baseline.len() as f64 / total_tokens as f64;
    log::info!(
        "UInt64[{DIMENSION}] {width}-bit workload: {} bytes written ({bytes_per_token:.6} B/token, {page_bytes} bytes of value buffers); Flat {} bytes ({flat_bytes_per_token:.6} B/token)",
        file.len(),
        baseline.len()
    );
    if width == 17 {
        assert_eq!(page_bytes, (total_tokens * 17 / 8) as u64);
        assert!(
            (2.125..=2.2).contains(&bytes_per_token),
            "{bytes_per_token} bytes/token"
        );
        assert!(
            (8.0..=8.1).contains(&flat_bytes_per_token),
            "{flat_bytes_per_token} bytes/token"
        );
    } else {
        assert_wire_bytes_equal(&file, &baseline);
    }
    let indices = UInt32Array::from(vec![2, 130, 257, 510]);
    let batches = read_selection(&reader, ReadBatchParams::Indices(indices.clone()))
        .await
        .unwrap();
    let expected = arrow_select::take::take_record_batch(&batch, &indices).unwrap();
    let actual = arrow_select::concat::concat_batches(&expected.schema(), &batches).unwrap();
    assert_record_batch_eq(&actual, &expected);
}
