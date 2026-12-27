// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

pub(in super::super) struct PostingListBatchBuilder {
    schema: SchemaRef,
    postings: ListBuilder<LargeBinaryBuilder>,
    impacts: Option<ListBuilder<LargeBinaryBuilder>>,
    max_scores: Float32Builder,
    lengths: UInt32Builder,
    positions: BatchPositionsBuilder,
    len: usize,
}

pub(super) enum BatchPositionsBuilder {
    None,
    Legacy(ListBuilder<ListBuilder<LargeBinaryBuilder>>),
    Shared {
        bytes: LargeBinaryBuilder,
        block_offsets: ListBuilder<UInt32Builder>,
    },
}

pub(super) enum PostingListPositions {
    Legacy(ListArray),
    Shared(EncodedPositionBlocks),
}

pub(super) struct PostingListParts {
    pub(super) with_positions: bool,
    pub(super) posting_tail_codec: PostingTailCodec,
    pub(super) block_size: usize,
    pub(super) length: usize,
    pub(super) encoded_blocks: EncodedBlocks,
    pub(super) encoded_position_blocks: EncodedPositionBlocks,
    pub(super) tail_doc_ids: Vec<u32>,
    pub(super) tail_frequencies: Vec<u32>,
    pub(super) tail_position_block: Option<Vec<u8>>,
}

impl PostingListBatchBuilder {
    pub fn new(
        schema: SchemaRef,
        with_positions: bool,
        format_version: InvertedListFormatVersion,
        capacity: usize,
    ) -> Self {
        let positions = if !with_positions {
            BatchPositionsBuilder::None
        } else if format_version.uses_shared_position_stream() {
            BatchPositionsBuilder::Shared {
                bytes: LargeBinaryBuilder::with_capacity(capacity, 0),
                block_offsets: ListBuilder::with_capacity(
                    UInt32Builder::with_capacity(capacity),
                    capacity,
                ),
            }
        } else {
            BatchPositionsBuilder::Legacy(ListBuilder::with_capacity(
                ListBuilder::with_capacity(
                    LargeBinaryBuilder::with_capacity(capacity, 0),
                    capacity,
                ),
                capacity,
            ))
        };
        let impacts = schema.field_with_name(IMPACT_COL).ok().map(|_| {
            ListBuilder::with_capacity(LargeBinaryBuilder::with_capacity(capacity, 0), capacity)
        });
        Self {
            schema,
            postings: ListBuilder::with_capacity(
                LargeBinaryBuilder::with_capacity(capacity, 0),
                capacity,
            ),
            impacts,
            max_scores: Float32Builder::with_capacity(capacity),
            lengths: UInt32Builder::with_capacity(capacity),
            positions,
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(super) fn has_impacts(&self) -> bool {
        self.impacts.is_some()
    }

    /// Total allocated capacity across all value, offset (`i32`/`i64`),
    /// validity, and primitive buffers held by this builder.
    ///
    /// Arrow 59.3.3 transfers backing `Vec`s preserving allocated capacity on
    /// `finish()`, so this upper-bounds both live producer memory and the
    /// resulting `RecordBatch`'s retained heap footprint.
    pub(super) fn allocated_bytes(&self) -> usize {
        fn large_binary_alloc(b: &LargeBinaryBuilder) -> usize {
            b.values_capacity()
                + b.offsets_capacity() * std::mem::size_of::<i64>()
                + b.validity_capacity()
        }
        fn list_large_binary_alloc(b: &ListBuilder<LargeBinaryBuilder>) -> usize {
            large_binary_alloc(b.values_ref())
                + b.offsets_capacity() * std::mem::size_of::<i32>()
                + b.validity_capacity()
        }

        let postings = list_large_binary_alloc(&self.postings);
        let impacts = self.impacts.as_ref().map_or(0, list_large_binary_alloc);
        let max_scores = self.max_scores.capacity() * std::mem::size_of::<f32>()
            + self.max_scores.validity_capacity();
        let lengths =
            self.lengths.capacity() * std::mem::size_of::<u32>() + self.lengths.validity_capacity();
        let positions = match &self.positions {
            BatchPositionsBuilder::None => 0,
            BatchPositionsBuilder::Shared {
                bytes,
                block_offsets,
            } => {
                large_binary_alloc(bytes)
                    + block_offsets.values_ref().capacity() * std::mem::size_of::<u32>()
                    + block_offsets.values_ref().validity_capacity()
                    + block_offsets.offsets_capacity() * std::mem::size_of::<i32>()
                    + block_offsets.validity_capacity()
            }
            BatchPositionsBuilder::Legacy(position_lists) => {
                list_large_binary_alloc(position_lists.values_ref())
                    + position_lists.offsets_capacity() * std::mem::size_of::<i32>()
                    + position_lists.validity_capacity()
            }
        };
        postings + impacts + max_scores + lengths + positions
    }

    /// Encoded posting, impact, and position payload bytes, excluding array
    /// offsets and allocation slack.
    pub fn payload_bytes(&self) -> usize {
        let positions = match &self.positions {
            BatchPositionsBuilder::None => 0,
            BatchPositionsBuilder::Shared { bytes, .. } => bytes.values_slice().len(),
            BatchPositionsBuilder::Legacy(position_lists) => position_lists
                .values_ref()
                .values_ref()
                .values_slice()
                .len(),
        };
        self.postings.values_ref().values_slice().len()
            + self
                .impacts
                .as_ref()
                .map_or(0, |impacts| impacts.values_ref().values_slice().len())
            + positions
    }

    pub(super) fn append(
        &mut self,
        compressed: LargeBinaryArray,
        impacts: Option<&ImpactSkipData>,
        max_score: f32,
        length: u32,
        positions: Option<PostingListPositions>,
    ) -> Result<()> {
        {
            let values = self.postings.values();
            for index in 0..compressed.len() {
                values.append_value(compressed.value(index));
            }
        }
        self.postings.append(true);
        if let Some(impacts_builder) = &mut self.impacts {
            let impacts = impacts.ok_or_else(|| {
                Error::index(format!(
                    "impacts builder missing impact data for posting length {}",
                    length
                ))
            })?;
            let values = impacts_builder.values();
            for index in 0..impacts.entries().len() {
                values.append_value(impacts.entries().value(index));
            }
            impacts_builder.append(true);
        }
        self.max_scores.append_value(max_score);
        self.lengths.append_value(length);

        match &mut self.positions {
            BatchPositionsBuilder::None => {}
            BatchPositionsBuilder::Shared {
                bytes,
                block_offsets,
            } => {
                let positions = positions.ok_or_else(|| {
                    Error::index(format!(
                        "positions builder missing position data for posting length {}",
                        length
                    ))
                })?;
                let PostingListPositions::Shared(positions) = positions else {
                    return Err(Error::index(
                        "shared positions builder received legacy positions".to_owned(),
                    ));
                };
                positions.append_to(bytes, block_offsets)?;
            }
            BatchPositionsBuilder::Legacy(position_lists) => {
                let positions = positions.ok_or_else(|| {
                    Error::index(format!(
                        "positions builder missing position data for posting length {}",
                        length
                    ))
                })?;
                let PostingListPositions::Legacy(positions) = positions else {
                    return Err(Error::index(
                        "legacy positions builder received shared position stream".to_owned(),
                    ));
                };
                let docs_builder = position_lists.values();
                for doc_idx in 0..positions.len() {
                    let doc_positions = positions.value(doc_idx);
                    let compressed_positions = doc_positions.as_binary::<i64>();
                    for block_idx in 0..compressed_positions.len() {
                        docs_builder
                            .values()
                            .append_value(compressed_positions.value(block_idx));
                    }
                    docs_builder.append(true);
                }
                position_lists.append(true);
            }
        }

        self.len += 1;
        Ok(())
    }

    /// Append directly from reusable `EncodedBlocks` and optional shared
    /// `EncodedPositionBlocks` without allocating per-token `LargeBinaryArray`
    /// wrappers.
    pub(super) fn append_encoded_shared(
        &mut self,
        blocks: &EncodedBlocks,
        impacts: Option<&ImpactSkipData>,
        max_score: f32,
        length: u32,
        positions: Option<&mut EncodedPositionBlocks>,
    ) -> Result<()> {
        {
            let values = self.postings.values();
            for index in 0..blocks.len() {
                values.append_value(blocks.block(index));
            }
        }
        self.postings.append(true);
        if let Some(impacts_builder) = &mut self.impacts {
            let impacts = impacts.ok_or_else(|| {
                Error::index(format!(
                    "impacts builder missing impact data for posting length {}",
                    length
                ))
            })?;
            let values = impacts_builder.values();
            for index in 0..impacts.entries().len() {
                values.append_value(impacts.entries().value(index));
            }
            impacts_builder.append(true);
        }
        self.max_scores.append_value(max_score);
        self.lengths.append_value(length);

        match &mut self.positions {
            BatchPositionsBuilder::None => {}
            BatchPositionsBuilder::Shared {
                bytes,
                block_offsets,
            } => {
                let positions = positions.ok_or_else(|| {
                    Error::index(format!(
                        "positions builder missing position data for posting length {}",
                        length
                    ))
                })?;
                positions.append_to_and_clear(bytes, block_offsets)?;
            }
            BatchPositionsBuilder::Legacy(_) => {
                return Err(Error::index(
                    "append_encoded_shared cannot append to a legacy positions builder".to_owned(),
                ));
            }
        }

        self.len += 1;
        Ok(())
    }

    pub fn finish(&mut self) -> Result<RecordBatch> {
        let mut columns = vec![
            Arc::new(self.postings.finish()) as ArrayRef,
            Arc::new(self.max_scores.finish()) as ArrayRef,
            Arc::new(self.lengths.finish()) as ArrayRef,
        ];
        if let Some(impacts) = &mut self.impacts {
            columns.push(Arc::new(impacts.finish()) as ArrayRef);
        }
        match &mut self.positions {
            BatchPositionsBuilder::None => {}
            BatchPositionsBuilder::Legacy(position_lists) => {
                columns.push(Arc::new(position_lists.finish()) as ArrayRef);
            }
            BatchPositionsBuilder::Shared {
                bytes,
                block_offsets,
            } => {
                columns.push(Arc::new(bytes.finish()) as ArrayRef);
                columns.push(Arc::new(block_offsets.finish()) as ArrayRef);
            }
        }
        self.len = 0;
        RecordBatch::try_new(self.schema.clone(), columns).map_err(Error::from)
    }
}
