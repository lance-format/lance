// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{ops::Range, sync::Arc};

use arrow_array::{Array, ArrayRef, LargeListArray, ListArray, cast::AsArray, make_array};
use arrow_schema::DataType;
use futures::future::BoxFuture;
use lance_arrow::deepcopy::deep_copy_nulls;
use lance_arrow::list::ListArrayExt;
use lance_core::Result;

use crate::{
    decoder::{
        DecodedArray, DrainLimit, FilterExpression, ScheduledScanLine, SchedulerContext,
        StructuralDecodeArrayTask, StructuralFieldDecoder, StructuralFieldScheduler,
        StructuralSchedulingJob,
    },
    encoder::{EncodeTask, FieldEncoder, OutOfLineBuffers},
    repdef::RepDefBuilder,
};

/// A structural encoder for list fields
///
/// The list's offsets are added to the rep/def builder
/// and the list array's values are passed to the child encoder
///
/// The values will have any garbage values removed and will be trimmed
/// to only include the values that are actually used.
pub struct ListStructuralEncoder {
    keep_original_array: bool,
    child: Box<dyn FieldEncoder>,
}

impl ListStructuralEncoder {
    pub fn new(keep_original_array: bool, child: Box<dyn FieldEncoder>) -> Self {
        Self {
            keep_original_array,
            child,
        }
    }
}

impl FieldEncoder for ListStructuralEncoder {
    fn maybe_encode(
        &mut self,
        array: ArrayRef,
        external_buffers: &mut OutOfLineBuffers,
        mut repdef: RepDefBuilder,
        row_number: u64,
        num_rows: u64,
    ) -> Result<Vec<EncodeTask>> {
        let values = if let Some(list_arr) = array.as_list_opt::<i32>() {
            let has_garbage_values = if self.keep_original_array {
                repdef.add_offsets(list_arr.offsets().clone(), array.nulls().cloned())
            } else {
                // there is no need to deep copy offsets, because offset buffers will be cast to a common type (i64).
                repdef.add_offsets(list_arr.offsets().clone(), deep_copy_nulls(array.nulls()))
            };
            if has_garbage_values {
                list_arr.filter_garbage_nulls().trimmed_values()
            } else {
                list_arr.trimmed_values()
            }
        } else if let Some(list_arr) = array.as_list_opt::<i64>() {
            let has_garbage_values = if self.keep_original_array {
                repdef.add_offsets(list_arr.offsets().clone(), array.nulls().cloned())
            } else {
                repdef.add_offsets(list_arr.offsets().clone(), deep_copy_nulls(array.nulls()))
            };
            if has_garbage_values {
                list_arr.filter_garbage_nulls().trimmed_values()
            } else {
                list_arr.trimmed_values()
            }
        } else {
            panic!("List encoder used for non-list data")
        };
        self.child
            .maybe_encode(values, external_buffers, repdef, row_number, num_rows)
    }

    fn flush(&mut self, external_buffers: &mut OutOfLineBuffers) -> Result<Vec<EncodeTask>> {
        self.child.flush(external_buffers)
    }

    fn num_columns(&self) -> u32 {
        self.child.num_columns()
    }

    fn finish(
        &mut self,
        external_buffers: &mut OutOfLineBuffers,
    ) -> BoxFuture<'_, Result<Vec<crate::encoder::EncodedColumn>>> {
        self.child.finish(external_buffers)
    }
}

#[derive(Debug)]
pub struct StructuralListScheduler {
    child: Box<dyn StructuralFieldScheduler>,
}

impl StructuralListScheduler {
    pub fn new(child: Box<dyn StructuralFieldScheduler>) -> Self {
        Self { child }
    }
}

impl StructuralFieldScheduler for StructuralListScheduler {
    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
    ) -> Result<Box<dyn StructuralSchedulingJob + 'a>> {
        let child = self.child.schedule_ranges(ranges, filter)?;

        Ok(Box::new(StructuralListSchedulingJob::new(child)))
    }

    fn initialize<'a>(
        &'a mut self,
        requested_ranges: Option<&'a [Range<u64>]>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        // The child (items) column is scheduled with the same top-level row
        // ranges (see `schedule_ranges`); the page repetition index maps those
        // rows to items, so forward the ranges unchanged.
        self.child.initialize(requested_ranges, filter, context)
    }
}

#[derive(Debug)]
pub(crate) struct ReusableListScheduler {
    child: Box<dyn crate::decoder::ReusableFieldScheduler>,
}

impl ReusableListScheduler {
    pub(crate) fn new(child: Box<dyn crate::decoder::ReusableFieldScheduler>) -> Self {
        Self { child }
    }
}

impl StructuralFieldScheduler for ReusableListScheduler {
    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
    ) -> Result<Box<dyn StructuralSchedulingJob + 'a>> {
        let child = self.child.schedule_ranges(ranges, filter)?;
        Ok(Box::new(StructuralListSchedulingJob::new(child)))
    }

    fn initialize<'a>(
        &'a mut self,
        requested_ranges: Option<&'a [Range<u64>]>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        self.child.initialize(requested_ranges, filter, context)
    }
}

impl crate::decoder::ReusableFieldScheduler for ReusableListScheduler {
    fn try_pin_initialized(
        &self,
        requested_ranges: Option<&[Range<u64>]>,
        pinned: &mut crate::decoder::PinnedPages,
    ) -> bool {
        self.child.try_pin_initialized(requested_ranges, pinned)
    }

    fn initialize_and_pin<'a>(
        &'a self,
        requested_ranges: Option<&'a [Range<u64>]>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<crate::decoder::PinnedPages>> {
        self.child
            .initialize_and_pin(requested_ranges, filter, context)
    }
}

/// Scheduling job for list data
///
/// Scheduling is handled by the primitive encoder and nothing special
/// happens here.
#[derive(Debug)]
struct StructuralListSchedulingJob<'a> {
    child: Box<dyn StructuralSchedulingJob + 'a>,
}

impl<'a> StructuralListSchedulingJob<'a> {
    fn new(child: Box<dyn StructuralSchedulingJob + 'a>) -> Self {
        Self { child }
    }
}

impl StructuralSchedulingJob for StructuralListSchedulingJob<'_> {
    fn schedule_next(&mut self, context: &mut SchedulerContext) -> Result<Vec<ScheduledScanLine>> {
        self.child.schedule_next(context)
    }
}

#[derive(Debug)]
pub struct StructuralListDecoder {
    child: Box<dyn StructuralFieldDecoder>,
    data_type: DataType,
}

impl StructuralListDecoder {
    pub fn new(child: Box<dyn StructuralFieldDecoder>, data_type: DataType) -> Self {
        Self { child, data_type }
    }
}

impl StructuralFieldDecoder for StructuralListDecoder {
    fn max_rows_to_drain(&self, num_rows: u64, byte_budget: u64) -> Result<DrainLimit> {
        let child_limit = self.child.max_rows_to_drain(num_rows, byte_budget)?;
        let child_plan_rows = child_limit
            .dictionary_rows
            .map(|dictionary_rows| child_limit.rows.min(dictionary_rows))
            .unwrap_or(child_limit.rows);
        if child_plan_rows < num_rows {
            // The child limit is expressed in decoded child rows. Without walking
            // repetition levels here, one parent row is the largest universally safe
            // batch size. A single parent row that still exceeds the limit will be
            // reported by the dictionary conversion path.
            return Ok(DrainLimit {
                rows: num_rows,
                bytes: child_limit.bytes,
                dictionary_rows: Some(num_rows.min(1)),
            });
        }
        Ok(DrainLimit {
            rows: num_rows,
            bytes: child_limit.bytes,
            dictionary_rows: None,
        })
    }

    fn accept_page(&mut self, child: crate::decoder::LoadedPageShard) -> Result<()> {
        self.child.accept_page(child)
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn StructuralDecodeArrayTask>> {
        let child_task = self.child.drain(num_rows)?;
        Ok(Box::new(StructuralListDecodeTask::new(
            child_task,
            self.data_type.clone(),
        )))
    }

    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn plan_decoded_bytes(&self, rows_remaining: u64) -> Result<[u64; 8]> {
        plan_repeated_prefixes(self, rows_remaining)
    }

    fn decoded_repeated_bytes(
        &self,
        num_rows: u64,
    ) -> Result<crate::decoder::RepeatedSizeEstimate> {
        let width = match self.data_type {
            DataType::List(_) => 4,
            DataType::LargeList(_) => 8,
            _ => {
                return Err(lance_core::Error::not_supported(
                    "Expected List or LargeList",
                ));
            }
        };
        repeated_offset_bytes(self.child.as_ref(), num_rows, width)
    }
}

pub(super) fn plan_repeated_prefixes(
    decoder: &dyn StructuralFieldDecoder,
    rows_remaining: u64,
) -> Result<[u64; 8]> {
    let mut estimates = [0; 8];
    for (bytes, candidate) in estimates
        .iter_mut()
        .zip(crate::decoder::CANDIDATE_BATCH_SIZES)
    {
        *bytes = decoder
            .decoded_repeated_bytes(u64::from(candidate).min(rows_remaining))?
            .bytes;
    }
    Ok(estimates)
}

pub(super) fn repeated_offset_bytes(
    child: &dyn StructuralFieldDecoder,
    num_rows: u64,
    offset_width: u64,
) -> Result<crate::decoder::RepeatedSizeEstimate> {
    if num_rows == 0 {
        return Ok(crate::decoder::RepeatedSizeEstimate::default());
    }
    let mut estimate = child.decoded_repeated_bytes(num_rows)?;
    // Empty/null lists and maps also need offsets. The level count bounds
    // each nesting layer even when its length exceeds the leaf value count.
    estimate.bytes = estimate
        .max_items
        .checked_add(1)
        .and_then(|count| count.checked_mul(offset_width))
        .and_then(|offsets| estimate.bytes.checked_add(offsets))
        .and_then(|bytes| bytes.checked_add(estimate.max_items.div_ceil(8)))
        .ok_or_else(|| {
            lance_core::Error::not_supported("Repeated offsets or validity overflowed u64")
        })?;
    Ok(estimate)
}

#[derive(Debug)]
struct StructuralListDecodeTask {
    child_task: Box<dyn StructuralDecodeArrayTask>,
    data_type: DataType,
}

impl StructuralListDecodeTask {
    fn new(child_task: Box<dyn StructuralDecodeArrayTask>, data_type: DataType) -> Self {
        Self {
            child_task,
            data_type,
        }
    }
}

impl StructuralDecodeArrayTask for StructuralListDecodeTask {
    fn decode(self: Box<Self>) -> Result<DecodedArray> {
        let DecodedArray {
            array,
            mut repdef,
            data_size,
        } = self.child_task.decode()?;
        match &self.data_type {
            DataType::List(child_field) => {
                let (offsets, validity) = repdef.unravel_offsets::<i32>()?;
                let array = if !child_field.is_nullable() && array.null_count() == array.len() {
                    make_array(array.into_data().into_builder().nulls(None).build()?)
                } else {
                    array
                };
                let list_array = ListArray::try_new(child_field.clone(), offsets, array, validity)?;

                Ok(DecodedArray {
                    array: Arc::new(list_array),
                    repdef,
                    data_size,
                })
            }
            DataType::LargeList(child_field) => {
                let (offsets, validity) = repdef.unravel_offsets::<i64>()?;
                let list_array =
                    LargeListArray::try_new(child_field.clone(), offsets, array, validity)?;
                Ok(DecodedArray {
                    array: Arc::new(list_array),
                    repdef,
                    data_size,
                })
            }
            _ => panic!("List decoder did not have a list field"),
        }
    }
}

#[cfg(test)]
mod tests {

    use std::{collections::HashMap, sync::Arc};

    use crate::constants::{
        STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK,
    };
    use arrow_array::{
        Array, ArrayRef, BooleanArray, DictionaryArray, LargeStringArray, ListArray, StringArray,
        StructArray, UInt8Array, UInt64Array,
        builder::{
            Int32Builder, Int64Builder, LargeListBuilder, ListBuilder, StringBuilder, UInt32Builder,
        },
    };

    use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
    use arrow_schema::{DataType, Field, Fields};
    use lance_core::Result;
    use lance_datagen::{RowCount, Seed, array, gen_batch};
    use rstest::rstest;

    use crate::decoder::{
        DecodedArray, DrainLimit, StructuralDecodeArrayTask, StructuralFieldDecoder,
    };
    use crate::testing::{
        TestCases, TestEncoding, check_round_trip_encoding_of_data, create_test_field_encoder,
        test_encoding_strategy,
    };

    fn make_list_type(inner_type: DataType) -> DataType {
        DataType::List(Arc::new(Field::new("item", inner_type, true)))
    }

    fn make_large_list_type(inner_type: DataType) -> DataType {
        DataType::LargeList(Arc::new(Field::new("item", inner_type, true)))
    }

    #[derive(Clone, Copy)]
    enum NullPattern {
        None,
        Mixed,
        All,
    }

    async fn check_nested_type(
        data_type: DataType,
        null_pattern: NullPattern,
        encoding: TestEncoding,
    ) {
        check_nested_type_with_metadata(data_type, null_pattern, encoding, HashMap::new()).await;
    }

    async fn check_nested_type_with_metadata(
        data_type: DataType,
        null_pattern: NullPattern,
        encoding: TestEncoding,
        field_metadata: HashMap<String, String>,
    ) {
        let null_rate = match null_pattern {
            NullPattern::None => None,
            NullPattern::Mixed => Some(0.5),
            NullPattern::All => Some(1.0),
        };
        let make_batch = |seed, rows| {
            let mut generator = gen_batch()
                .with_seed(Seed::from(seed))
                .anon_col(array::rand_type(&data_type));
            if let Some(null_rate) = null_rate {
                generator.with_random_nulls(null_rate);
            }
            generator
                .into_batch_rows(RowCount::from(rows))
                .unwrap()
                .column(0)
                .clone()
        };

        // Combine a non-zero-offset slice with an independently generated batch.
        // This covers both offset rebasing and rep/def accumulation at the ingest
        // boundary without repeating the full generic random-test matrix.
        let first = make_batch(0, 513).slice(1, 512);
        let second = make_batch(1, 513);
        let test_cases = TestCases::default()
            .with_page_sizes(vec![4096])
            .with_encoding(encoding)
            .with_batch_size(257)
            .with_range(510..515)
            .with_indices(vec![0, 511, 512, 1024]);

        check_round_trip_encoding_of_data(vec![first, second], &test_cases, field_metadata).await;
    }

    async fn try_encode_v22_pages(
        array: ArrayRef,
    ) -> lance_core::Result<Vec<crate::encoder::EncodedPage>> {
        try_encode_v22_pages_with_metadata(array, HashMap::new()).await
    }

    async fn try_encode_v22_pages_with_metadata(
        array: ArrayRef,
        field_metadata: HashMap<String, String>,
    ) -> lance_core::Result<Vec<crate::encoder::EncodedPage>> {
        let arrow_field =
            Field::new("", array.data_type().clone(), true).with_metadata(field_metadata);
        let lance_field = lance_core::datatypes::Field::try_from(&arrow_field).unwrap();
        let encoding_strategy = test_encoding_strategy(TestEncoding::StructuralU32);
        let mut column_index_seq = crate::encoder::ColumnIndexSequence::default();
        let encoding_options = crate::encoder::EncodingOptions::default();
        let mut encoder = create_test_field_encoder(
            encoding_strategy.as_ref(),
            &lance_field,
            &mut column_index_seq,
            &encoding_options,
        )
        .unwrap();
        let mut external_buffers =
            crate::encoder::OutOfLineBuffers::new(0, crate::encoder::MIN_PAGE_BUFFER_ALIGNMENT);
        let num_rows = array.len() as u64;
        let mut pages = Vec::new();
        for task in encoder
            .maybe_encode(
                array,
                &mut external_buffers,
                crate::repdef::RepDefBuilder::default(),
                0,
                num_rows,
            )
            .unwrap()
        {
            pages.push(task.await?);
        }
        for task in encoder.flush(&mut external_buffers).unwrap() {
            pages.push(task.await?);
        }
        Ok(pages)
    }

    async fn encode_v22_pages(array: ArrayRef) -> Vec<crate::encoder::EncodedPage> {
        try_encode_v22_pages(array).await.unwrap()
    }

    fn assert_split_miniblock_layout(
        pages: &[crate::encoder::EncodedPage],
        min_miniblock_pages: usize,
        expect_structural_only_page: bool,
    ) {
        let mut miniblock_pages = 0;
        let mut fullzip_pages = 0;
        let mut structural_only_pages = 0;

        for page in pages {
            let crate::decoder::PageEncoding::Structural(layout) = &page.description else {
                continue;
            };
            match layout.layout.as_ref().unwrap() {
                crate::format::metadata::page_layout::Layout::MiniBlockLayout(_) => {
                    miniblock_pages += 1;
                }
                crate::format::metadata::page_layout::Layout::FullZipLayout(_) => {
                    fullzip_pages += 1;
                }
                crate::format::metadata::page_layout::Layout::ConstantLayout(layout) => {
                    if layout.inline_value.is_none()
                        && (layout.num_rep_values > 0 || layout.num_def_values > 0)
                    {
                        structural_only_pages += 1;
                    }
                }
                crate::format::metadata::page_layout::Layout::BlobLayout(_) => {}
            }
        }

        assert!(
            miniblock_pages >= min_miniblock_pages,
            "expected at least {min_miniblock_pages} mini-block pages, got {miniblock_pages}"
        );
        assert_eq!(
            fullzip_pages, 0,
            "split list pages should not fall back to full-zip"
        );
        assert_eq!(
            structural_only_pages > 0,
            expect_structural_only_page,
            "structural-only page presence did not match expectation; got {structural_only_pages}"
        );
    }

    fn assert_has_fullzip_layout(pages: &[crate::encoder::EncodedPage]) {
        let has_fullzip = pages.iter().any(|page| {
            let crate::decoder::PageEncoding::Structural(layout) = &page.description else {
                return false;
            };
            matches!(
                layout.layout.as_ref().unwrap(),
                crate::format::metadata::page_layout::Layout::FullZipLayout(_)
            )
        });
        assert!(has_fullzip, "expected at least one full-zip page");
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_list(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
        #[values(NullPattern::None, NullPattern::Mixed, NullPattern::All)]
        null_pattern: NullPattern,
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );
        check_nested_type_with_metadata(
            make_list_type(DataType::Int32),
            null_pattern,
            encoding,
            field_metadata,
        )
        .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_deeply_nested_lists(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
        #[values(1, 2, 3, 4, 5)] depth: usize,
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        test_encoding: TestEncoding,
    ) {
        let mut data_type = DataType::Int32;
        for _ in 0..depth {
            data_type = make_list_type(data_type);
        }

        let mut generator = gen_batch()
            .with_seed(Seed::from(depth as u64))
            .anon_col(array::rand_type(&data_type));
        generator.with_random_nulls(0.2);
        let source = generator
            .into_batch_rows(RowCount::from(1026))
            .unwrap()
            .column(0)
            .clone();

        // Two non-zero-offset slices cover nested offset rebasing across ingest
        // batches. The selected range and indices straddle that batch boundary.
        let data = vec![source.slice(1, 512), source.slice(513, 513)];
        let test_cases = TestCases::default()
            .with_page_sizes(vec![4096])
            .with_encoding(test_encoding)
            .with_batch_size(257)
            .with_range(510..515)
            .with_indices(vec![0, 511, 512, 1024]);
        let field_metadata = HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        )]);

        check_round_trip_encoding_of_data(data, &test_cases, field_metadata).await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_large_list(
        #[values(NullPattern::None, NullPattern::Mixed, NullPattern::All)]
        null_pattern: NullPattern,
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        check_nested_type(
            make_large_list_type(DataType::Int32),
            null_pattern,
            encoding,
        )
        .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_nested_strings(
        #[values(NullPattern::None, NullPattern::Mixed, NullPattern::All)]
        null_pattern: NullPattern,
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        check_nested_type(make_list_type(DataType::Utf8), null_pattern, encoding).await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_nested_list(
        #[values(NullPattern::None, NullPattern::Mixed, NullPattern::All)]
        null_pattern: NullPattern,
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        check_nested_type(
            make_list_type(make_list_type(DataType::Int32)),
            null_pattern,
            encoding,
        )
        .await;
    }

    /// Regression test: a `List<List<Float32>>` column written as MULTIPLE
    /// batches (chunks) whose flattened leaf values cross a value-page boundary
    /// fails to decode with "Max offset N exceeds length of values M" (Arrow
    /// error raised by `ListArray::try_new` in `StructuralListDecodeTask::decode`).
    ///
    /// The trigger (verified against the production file and pylance 7.0.0b12 /
    /// 7.0.0 / 9.0.0-beta.10) requires ALL of:
    ///   1. >= 2 list layers (`List<List<..>>`),
    ///   2. a leaf large enough to be chunked into multiple value pages,
    ///   3. the column written as more than one batch.
    /// A single batch of the identical data round-trips fine — which is why the
    /// earlier single-chunk version of this test (and the small `test_nested_list`
    /// cases) did not catch it. Found in production on the gaming TransNet
    /// `dino_embedding_per_frame` column (rectangular 3 x 768 float per row).
    ///
    /// Each element of the `vec![..]` passed to `check_round_trip_encoding_of_data`
    /// is encoded as a separate batch (its own `RepDefBuilder`), so we split the
    /// rows into two chunks to exercise the multi-batch repdef accumulation path.
    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_multipage_nested_float_list(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
        #[values(
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        test_encoding: TestEncoding,
    ) {
        use arrow_array::Float32Array;

        // Production shape: 3 inner lists per row, 768 floats each.
        let inner_per_row: usize = 3;
        let inner_len: usize = 768;
        // Each chunk contains ~1.38 MiB of leaf values, so both cross the 1 MiB
        // value-page limit. A read batch that spans the ingest boundary is where
        // the multi-page outer-offset bug triggered.
        let chunk_rows: &[usize] = &[150, 149];

        let make_chunk = |start_row: usize, num_rows: usize| -> Arc<dyn Array> {
            let total_inner = num_rows * inner_per_row;
            let total_values = total_inner * inner_len;
            let values = Float32Array::from(
                (0..total_values)
                    .map(|i| (start_row + i) as f32)
                    .collect::<Vec<_>>(),
            );
            let inner_offsets = ScalarBuffer::<i32>::from(
                (0..=total_inner)
                    .map(|i| (i * inner_len) as i32)
                    .collect::<Vec<_>>(),
            );
            let inner_list = ListArray::new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                OffsetBuffer::new(inner_offsets),
                Arc::new(values),
                None,
            );
            let outer_offsets = ScalarBuffer::<i32>::from(
                (0..=num_rows)
                    .map(|i| (i * inner_per_row) as i32)
                    .collect::<Vec<_>>(),
            );
            Arc::new(ListArray::new(
                Arc::new(Field::new(
                    "item",
                    DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                    true,
                )),
                OffsetBuffer::new(outer_offsets),
                Arc::new(inner_list),
                None,
            ))
        };

        let mut start = 0;
        let chunks: Vec<Arc<dyn Array>> = chunk_rows
            .iter()
            .map(|&n| {
                let c = make_chunk(start, n);
                start += n;
                c
            })
            .collect();

        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        let test_cases = TestCases::default()
            .with_page_sizes(vec![1024 * 1024])
            .with_encoding(test_encoding)
            .with_batch_size(151)
            .with_range(148..152)
            .with_indices(vec![0, 149, 150, 298]);
        check_round_trip_encoding_of_data(chunks, &test_cases, field_metadata).await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_list_struct_list(
        #[values(NullPattern::None, NullPattern::Mixed, NullPattern::All)]
        null_pattern: NullPattern,
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        let struct_type = DataType::Struct(Fields::from(vec![Field::new(
            "inner_str",
            DataType::Utf8,
            false,
        )]));

        check_nested_type(make_list_type(struct_type), null_pattern, encoding).await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_list_struct_empty(
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        let fields = Fields::from(vec![Field::new("inner", DataType::UInt64, true)]);
        let items = UInt64Array::from(Vec::<u64>::new());
        let structs = StructArray::new(fields, vec![Arc::new(items)], None);
        // Exceed two 1 MiB offset pages so flushing the empty struct child is
        // still exercised multiple times (the original #2762 regression).
        let num_rows = 2 * 1024 * 1024 / size_of::<i32>() + 1;
        let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0; num_rows + 1]));
        let lists = ListArray::new(
            Arc::new(Field::new("item", structs.data_type().clone(), true)),
            offsets,
            Arc::new(structs),
            None,
        );

        check_round_trip_encoding_of_data(
            vec![Arc::new(lists)],
            &TestCases::default()
                .with_page_sizes(vec![1024 * 1024])
                .with_encoding(encoding),
            HashMap::new(),
        )
        .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_simple_list(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
    ) {
        let items_builder = Int32Builder::new();
        let mut list_builder = ListBuilder::new(items_builder);
        list_builder.append_value([Some(1), Some(2), Some(3)]);
        list_builder.append_value([Some(4), Some(5)]);
        list_builder.append_null();
        list_builder.append_value([Some(6), Some(7), Some(8)]);
        let list_array = list_builder.finish();

        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        let test_cases = TestCases::default()
            .with_range(0..2)
            .with_range(0..3)
            .with_range(1..3)
            .with_indices(vec![1, 3])
            .with_indices(vec![2]);
        check_round_trip_encoding_of_data(vec![Arc::new(list_array)], &test_cases, field_metadata)
            .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_simple_nested_list_ends_with_null(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
    ) {
        use arrow_array::Int32Array;

        let values = Int32Array::from(vec![1, 2, 3, 4, 5]);
        let inner_offsets = ScalarBuffer::<i32>::from(vec![0, 1, 2, 3, 4, 5, 5]);
        let inner_validity = BooleanBuffer::from(vec![true, true, true, true, true, false]);
        let outer_offsets = ScalarBuffer::<i32>::from(vec![0, 1, 2, 3, 4, 5, 6, 6]);
        let outer_validity = BooleanBuffer::from(vec![true, true, true, true, true, true, false]);

        let inner_list = ListArray::new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            OffsetBuffer::new(inner_offsets),
            Arc::new(values),
            Some(NullBuffer::new(inner_validity)),
        );
        let outer_list = ListArray::new(
            Arc::new(Field::new(
                "item",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            )),
            OffsetBuffer::new(outer_offsets),
            Arc::new(inner_list),
            Some(NullBuffer::new(outer_validity)),
        );

        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        let test_cases = TestCases::default()
            .with_range(0..2)
            .with_range(0..3)
            .with_range(5..7)
            .with_indices(vec![1, 6])
            .with_indices(vec![6])
            .with_structural_encodings();
        check_round_trip_encoding_of_data(vec![Arc::new(outer_list)], &test_cases, field_metadata)
            .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_simple_string_list(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
    ) {
        let items_builder = StringBuilder::new();
        let mut list_builder = ListBuilder::new(items_builder);
        list_builder.append_value([Some("a"), Some("bc"), Some("def")]);
        list_builder.append_value([Some("gh"), None]);
        list_builder.append_null();
        list_builder.append_value([Some("ijk"), Some("lmnop"), Some("qrs")]);
        let list_array = list_builder.finish();

        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        let test_cases = TestCases::default()
            .with_range(0..2)
            .with_range(0..3)
            .with_range(1..3)
            .with_indices(vec![1, 3])
            .with_indices(vec![2])
            .with_structural_encodings();
        check_round_trip_encoding_of_data(vec![Arc::new(list_array)], &test_cases, field_metadata)
            .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_simple_string_list_no_null(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
    ) {
        let items_builder = StringBuilder::new();
        let mut list_builder = ListBuilder::new(items_builder);
        list_builder.append_value([Some("a"), Some("bc"), Some("def")]);
        list_builder.append_value([Some("gh"), Some("zxy")]);
        list_builder.append_value([Some("gh"), Some("z")]);
        list_builder.append_value([Some("ijk"), Some("lmnop"), Some("qrs")]);
        let list_array = list_builder.finish();

        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        let test_cases = TestCases::default()
            .with_range(0..2)
            .with_range(0..3)
            .with_range(1..3)
            .with_indices(vec![1, 3])
            .with_indices(vec![2])
            .with_structural_encodings();
        check_round_trip_encoding_of_data(vec![Arc::new(list_array)], &test_cases, field_metadata)
            .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_simple_sliced_list(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
    ) {
        let items_builder = Int32Builder::new();
        let mut list_builder = ListBuilder::new(items_builder);
        list_builder.append_value([Some(1), Some(2), Some(3)]);
        list_builder.append_value([Some(4), Some(5)]);
        list_builder.append_null();
        list_builder.append_value([Some(6), Some(7), Some(8)]);
        let list_array = list_builder.finish();

        let list_array = list_array.slice(1, 2);

        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        let test_cases = TestCases::default()
            .with_range(0..2)
            .with_range(1..2)
            .with_indices(vec![0])
            .with_indices(vec![1])
            .with_structural_encodings();
        check_round_trip_encoding_of_data(vec![Arc::new(list_array)], &test_cases, field_metadata)
            .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_simple_list_dict() {
        let values = LargeStringArray::from_iter_values(["a", "bb", "ccc"]);
        let indices = UInt8Array::from(vec![0, 1, 2, 0, 1, 2, 0, 1, 2]);
        let dict_array = DictionaryArray::new(indices, Arc::new(values));
        let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 3, 5, 6, 9]));
        let list_array = ListArray::new(
            Arc::new(Field::new("item", dict_array.data_type().clone(), true)),
            offsets,
            Arc::new(dict_array),
            None,
        );

        let test_cases = TestCases::default()
            .with_range(0..2)
            .with_range(1..3)
            .with_range(2..4)
            .with_indices(vec![1])
            .with_indices(vec![2]);
        check_round_trip_encoding_of_data(
            vec![Arc::new(list_array)],
            &test_cases,
            HashMap::default(),
        )
        .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_simple_list_all_null() {
        let items = UInt64Array::from(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        let offsets = ScalarBuffer::<i32>::from(vec![0, 5, 8, 10]);
        let offsets = OffsetBuffer::new(offsets);
        let list_validity = NullBuffer::new(BooleanBuffer::from(vec![false, false, false]));

        // The list array is nullable but the items are not.  Then, all lists are null.
        let list_arr = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, false)),
            offsets,
            Arc::new(items),
            Some(list_validity),
        );

        let test_cases = TestCases::default()
            .with_range(0..3)
            .with_range(1..2)
            .with_indices(vec![1])
            .with_indices(vec![2])
            .with_structural_encodings();
        check_round_trip_encoding_of_data(
            vec![Arc::new(list_arr)],
            &test_cases,
            HashMap::default(),
        )
        .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_list_with_garbage_nulls(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
    ) {
        // In Arrow, list nulls are allowed to be non-empty, with masked garbage values
        // Here we make a list with a null row in the middle with 3 garbage values
        let items = UInt64Array::from(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        let offsets = ScalarBuffer::<i32>::from(vec![0, 5, 8, 10]);
        let offsets = OffsetBuffer::new(offsets);
        let list_validity = NullBuffer::new(BooleanBuffer::from(vec![true, false, true]));
        let list_arr = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, true)),
            offsets,
            Arc::new(items),
            Some(list_validity),
        );

        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        let test_cases = TestCases::default()
            .with_range(0..3)
            .with_range(1..2)
            .with_indices(vec![1])
            .with_indices(vec![2])
            .with_structural_encodings();
        check_round_trip_encoding_of_data(vec![Arc::new(list_arr)], &test_cases, field_metadata)
            .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_simple_two_page_list(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
    ) {
        // This is a simple pre-defined list that spans two pages.  This test is useful for
        // debugging the repetition index

        let items_builder = Int64Builder::new();
        let mut list_builder = ListBuilder::new(items_builder);
        for i in 0..512 {
            list_builder.append_value([Some(i), Some(i * 2)]);
        }
        let list_array_1 = list_builder.finish();

        let items_builder = Int64Builder::new();
        let mut list_builder = ListBuilder::new(items_builder);
        for i in 0..512 {
            let i = i + 512;
            list_builder.append_value([Some(i), Some(i * 2)]);
        }
        let list_array_2 = list_builder.finish();

        let mut metadata = HashMap::new();
        metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        let test_cases = TestCases::default()
            .with_structural_encodings()
            .with_page_sizes(vec![100])
            .with_range(800..900);
        check_round_trip_encoding_of_data(
            vec![Arc::new(list_array_1), Arc::new(list_array_2)],
            &test_cases,
            metadata,
        )
        .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_simple_large_list() {
        let items_builder = Int32Builder::new();
        let mut list_builder = LargeListBuilder::new(items_builder);
        list_builder.append_value([Some(1), Some(2), Some(3)]);
        list_builder.append_value([Some(4), Some(5)]);
        list_builder.append_null();
        list_builder.append_value([Some(6), Some(7), Some(8)]);
        let list_array = list_builder.finish();

        let test_cases = TestCases::default()
            .with_range(0..2)
            .with_range(0..3)
            .with_range(1..3)
            .with_indices(vec![1, 3]);
        check_round_trip_encoding_of_data(vec![Arc::new(list_array)], &test_cases, HashMap::new())
            .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_empty_lists(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
    ) {
        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        // Scenario 1: Some lists are empty

        let values = [vec![Some(1), Some(2), Some(3)], vec![], vec![None]];
        // Test empty list at beginning, middle, and end
        for order in [[0, 1, 2], [1, 0, 2], [2, 0, 1]] {
            let items_builder = Int32Builder::new();
            let mut list_builder = ListBuilder::new(items_builder);
            for idx in order {
                list_builder.append_value(values[idx].clone());
            }
            let list_array = Arc::new(list_builder.finish());
            let test_cases = TestCases::default()
                .with_indices(vec![1])
                .with_indices(vec![0])
                .with_indices(vec![2])
                .with_indices(vec![0, 1]);
            check_round_trip_encoding_of_data(
                vec![list_array.clone()],
                &test_cases,
                field_metadata.clone(),
            )
            .await;
            let test_cases = test_cases.with_batch_size(1);
            check_round_trip_encoding_of_data(
                vec![list_array],
                &test_cases,
                field_metadata.clone(),
            )
            .await;
        }

        // Scenario 2: All lists are empty

        // When encoding a list of empty lists there are no items to encode
        // which is strange and we want to ensure we handle it
        let items_builder = Int32Builder::new();
        let mut list_builder = ListBuilder::new(items_builder);
        list_builder.append(true);
        list_builder.append_null();
        list_builder.append(true);
        let list_array = Arc::new(list_builder.finish());

        let test_cases = TestCases::default().with_range(0..2).with_indices(vec![1]);
        check_round_trip_encoding_of_data(
            vec![list_array.clone()],
            &test_cases,
            field_metadata.clone(),
        )
        .await;
        let test_cases = test_cases.with_batch_size(1);
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, field_metadata.clone())
            .await;

        // Scenario 2B: All lists are empty (but now with strings)

        // When encoding a list of empty lists there are no items to encode
        // which is strange and we want to ensure we handle it
        let items_builder = StringBuilder::new();
        let mut list_builder = ListBuilder::new(items_builder);
        list_builder.append(true);
        list_builder.append_null();
        list_builder.append(true);
        let list_array = Arc::new(list_builder.finish());

        let test_cases = TestCases::default().with_range(0..2).with_indices(vec![1]);
        check_round_trip_encoding_of_data(
            vec![list_array.clone()],
            &test_cases,
            field_metadata.clone(),
        )
        .await;
        let test_cases = test_cases.with_batch_size(1);
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, field_metadata.clone())
            .await;

        // Scenario 3: All lists are null

        let items_builder = Int32Builder::new();
        let mut list_builder = ListBuilder::new(items_builder);
        list_builder.append_null();
        list_builder.append_null();
        list_builder.append_null();
        let list_array = Arc::new(list_builder.finish());

        let test_cases = TestCases::default().with_range(0..2).with_indices(vec![1]);
        check_round_trip_encoding_of_data(
            vec![list_array.clone()],
            &test_cases,
            field_metadata.clone(),
        )
        .await;
        let test_cases = test_cases.with_batch_size(1);
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, field_metadata.clone())
            .await;

        // Scenario 4: All lists are null and inside a struct (only valid for 2.1 since 2.0 doesn't
        // support null structs)
        let items_builder = Int32Builder::new();
        let mut list_builder = ListBuilder::new(items_builder);
        list_builder.append_null();
        list_builder.append_null();
        list_builder.append_null();
        let list_array = Arc::new(list_builder.finish());

        let struct_validity = NullBuffer::new(BooleanBuffer::from(vec![true, false, true]));
        let struct_array = Arc::new(StructArray::new(
            Fields::from(vec![Field::new(
                "lists",
                list_array.data_type().clone(),
                true,
            )]),
            vec![list_array],
            Some(struct_validity),
        ));

        let test_cases = TestCases::default()
            .with_range(0..2)
            .with_indices(vec![1])
            .with_structural_encodings();
        check_round_trip_encoding_of_data(
            vec![struct_array.clone()],
            &test_cases,
            field_metadata.clone(),
        )
        .await;
        let test_cases = test_cases.with_batch_size(1);
        check_round_trip_encoding_of_data(vec![struct_array], &test_cases, field_metadata.clone())
            .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_empty_list_list() {
        let items_builder = Int32Builder::new();
        let list_builder = ListBuilder::new(items_builder);
        let mut outer_list_builder = ListBuilder::new(list_builder);
        outer_list_builder.append_null();
        outer_list_builder.append_null();
        outer_list_builder.append_null();
        let list_array = Arc::new(outer_list_builder.finish());

        let test_cases = TestCases::default().with_structural_encodings();
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, HashMap::new()).await;
    }

    #[test_log::test(tokio::test)]
    #[ignore] // This test is quite slow in debug mode
    async fn test_jumbo_list() {
        // This is an overflow test.  We have a list of lists where each list
        // has 1Mi items.  We encode 5000 of these lists and so we have over 4Gi in the
        // offsets range
        let items = BooleanArray::new_null(1024 * 1024);
        let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0, 1024 * 1024]));
        let list_arr = Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Boolean, true)),
            offsets,
            Arc::new(items),
            None,
        )) as ArrayRef;
        let arrs = vec![list_arr; 5000];

        // We can't validate because our validation relies on concatenating all input arrays
        let test_cases = TestCases::default().without_validation();
        check_round_trip_encoding_of_data(arrs, &test_cases, HashMap::new()).await;
    }

    // Regression test for issue with ListArray encoding when crossing 1024 value boundary
    // This test reproduces the bug where rows_avail assertion fails in schedule_instructions
    // when encoding a ListArray with specific size patterns that cross the 1024 value boundary
    #[tokio::test]
    async fn test_fuzz_issue_4466() {
        // This specific pattern of list sizes triggers the bug when total values cross 1024
        // 94 lists total 1009 values (passes), 95 lists total 1025 values (fails)
        let list_sizes = vec![
            13, 18, 12, 7, 14, 12, 6, 13, 18, 8, // 0-9: 119 values
            6, 11, 17, 12, 8, 19, 5, 6, 10, 13, // 10-19: 107 values
            8, 6, 10, 4, 8, 16, 14, 12, 18, 9, // 20-29: 105 values
            17, 8, 14, 18, 15, 3, 2, 4, 5, 1, // 30-39: 82 values
            3, 13, 1, 2, 10, 4, 10, 18, 7, 14, // 40-49: 75 values
            18, 13, 9, 17, 3, 13, 10, 14, 8, 19, // 50-59: 125 values
            17, 10, 5, 11, 6, 15, 10, 18, 18, 20, // 60-69: 130 values
            16, 11, 12, 15, 7, 9, 3, 10, 20, 5, // 70-79: 102 values
            2, 3, 17, 4, 8, 12, 15, 6, 3, 20, // 80-89: 90 values
            15, 20, 1, 19, 16, // 90-94: 71 values
        ];

        // Build the ListArray
        let mut list_builder = ListBuilder::new(Int32Builder::new());
        let mut total_values = 0;

        for size in &list_sizes {
            for i in 0..*size {
                list_builder.values().append_value(i);
            }
            list_builder.append(true);
            total_values += size;
        }

        let list_array = Arc::new(list_builder.finish());

        // Verify we have the expected number of values
        assert_eq!(list_array.len(), 95);
        assert_eq!(total_values, 1025);

        // This should trigger the assertion failure at primitive.rs:1362
        // debug_assert!(rows_avail > 0)
        let test_cases = TestCases::default().with_structural_encodings();

        // The bug manifests when encoding this specific pattern
        // Expected: successful round-trip encoding
        // Actual: panic at primitive.rs:1362 - assertion failed: rows_avail > 0
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, HashMap::new()).await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_sparse_large_string_list(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
    ) {
        // Three chunks' worth of rep/def levels (1 rep bit + 1 def bit each), so the
        // planner must split the page. See #6184.
        let levels_per_chunk =
            crate::encodings::logical::primitive::miniblock::max_repdef_levels_per_chunk(2);
        let num_rows = (levels_per_chunk * 3) as u32;
        let num_non_empty = 100u32;
        let strings_per_list = 10;

        let items_builder = StringBuilder::new();
        let mut list_builder = ListBuilder::new(items_builder);

        // Spread non-empty lists evenly across the range
        let step = num_rows / num_non_empty;
        let mut next_non_empty = step / 2;

        for i in 0..num_rows {
            if i == next_non_empty {
                let vals: Vec<Option<&str>> = (0..strings_per_list)
                    .map(|j| match j % 4 {
                        0 => Some("a"),
                        1 => Some("bb"),
                        2 => Some("ccc"),
                        _ => Some("d"),
                    })
                    .collect();
                list_builder.append_value(vals);
                next_non_empty = next_non_empty.saturating_add(step);
            } else {
                list_builder.append_value([] as [Option<&str>; 0]);
            }
        }
        let list_array = list_builder.finish();

        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        let list_array = Arc::new(list_array) as ArrayRef;
        let pages = try_encode_v22_pages_with_metadata(list_array.clone(), field_metadata.clone())
            .await
            .unwrap();
        if structural_encoding == STRUCTURAL_ENCODING_MINIBLOCK {
            assert_split_miniblock_layout(&pages, 2, true);
        }

        let chunk_boundary = levels_per_chunk;
        let test_cases = TestCases::default()
            .with_range(chunk_boundary - 2..chunk_boundary + 2)
            .with_indices(vec![
                0,
                (step / 2) as u64,
                chunk_boundary - 1,
                chunk_boundary,
                num_rows as u64 - 1,
            ])
            .with_batch_size(64 * 1024)
            .with_page_sizes(vec![1024 * 1024])
            .with_encoding(TestEncoding::StructuralU32);
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, field_metadata).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_sparse_boolean_list_uses_miniblock() {
        // Redacted reproduction from a production schema shape containing ARRAY(BOOLEAN).
        // The field names are not relevant; the failure requires sparse list structure
        // with a 1-bit Boolean leaf value.
        let levels_per_chunk =
            crate::encodings::logical::primitive::miniblock::max_repdef_levels_per_chunk(2);
        // One row past the chunk limit forces a split. Keeping values at both ends ensures
        // both sides of that split remain mini-block pages instead of structural-only pages.
        let num_rows = (levels_per_chunk + 1) as usize;
        let booleans_per_list = 8usize;

        let mut offsets = Vec::with_capacity(num_rows + 1);
        let mut values = Vec::with_capacity(2 * booleans_per_list);
        offsets.push(0i32);

        for row in 0..num_rows {
            if row == 0 || row == num_rows - 1 {
                values.extend((0..booleans_per_list).map(|idx| idx % 2 == 0));
            }
            offsets.push(values.len() as i32);
        }

        let items = BooleanArray::from(values);
        let list_array = ListArray::new(
            Arc::new(Field::new("item", DataType::Boolean, true)),
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            Arc::new(items),
            None,
        );

        let test_cases = TestCases::default()
            .with_range(0..1000)
            .with_indices(vec![0, levels_per_chunk / 2, num_rows as u64 - 1])
            .with_batch_size(64 * 1024)
            .with_page_sizes(vec![1024 * 1024])
            .with_encoding(TestEncoding::StructuralU32);
        let list_array = Arc::new(list_array) as ArrayRef;
        let pages = encode_v22_pages(list_array.clone()).await;
        assert_split_miniblock_layout(&pages, 2, false);
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, HashMap::new()).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_sparse_boolean_list_with_long_empty_prefix() {
        let empty_prefix_rows = 70_000usize;
        let trailing_empty_rows = 9usize;
        let booleans_per_list = 8usize;
        let num_rows = empty_prefix_rows + 1 + trailing_empty_rows;

        let mut offsets = Vec::with_capacity(num_rows + 1);
        offsets.extend(std::iter::repeat_n(0i32, empty_prefix_rows + 1));
        let values = (0..booleans_per_list)
            .map(|idx| idx % 2 == 0)
            .collect::<Vec<_>>();
        offsets.push(values.len() as i32);
        offsets.extend(std::iter::repeat_n(
            values.len() as i32,
            trailing_empty_rows,
        ));

        let items = BooleanArray::from(values);
        let list_array = ListArray::new(
            Arc::new(Field::new("item", DataType::Boolean, true)),
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            Arc::new(items),
            None,
        );

        let test_cases = TestCases::default()
            .with_range(0..num_rows as u64)
            .with_indices(vec![0, empty_prefix_rows as u64, num_rows as u64 - 1])
            .with_dense_encodings();
        let list_array = Arc::new(list_array) as ArrayRef;
        let pages = encode_v22_pages(list_array.clone()).await;
        assert_split_miniblock_layout(&pages, 1, true);
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, HashMap::new()).await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_sparse_boolean_list_with_long_null_prefix(
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32
        )]
        encoding: TestEncoding,
    ) {
        let null_prefix_rows = 70_000usize;
        let trailing_empty_rows = 9usize;
        let booleans_per_list = 8usize;
        let num_rows = null_prefix_rows + 1 + trailing_empty_rows;

        let mut offsets = Vec::with_capacity(num_rows + 1);
        offsets.extend(std::iter::repeat_n(0i32, null_prefix_rows + 1));
        let values = (0..booleans_per_list)
            .map(|idx| idx % 2 == 0)
            .collect::<Vec<_>>();
        offsets.push(values.len() as i32);
        offsets.extend(std::iter::repeat_n(
            values.len() as i32,
            trailing_empty_rows,
        ));
        let validity = BooleanBuffer::from_iter((0..num_rows).map(|row| row >= null_prefix_rows));

        let items = BooleanArray::from(values);
        let list_array = ListArray::new(
            Arc::new(Field::new("item", DataType::Boolean, true)),
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            Arc::new(items),
            Some(NullBuffer::new(validity)),
        );

        let test_cases = TestCases::default()
            .with_range(0..num_rows as u64)
            .with_indices(vec![0, null_prefix_rows as u64, num_rows as u64 - 1])
            .with_encoding(encoding);
        let list_array = Arc::new(list_array) as ArrayRef;
        let pages = encode_v22_pages(list_array.clone()).await;
        assert_split_miniblock_layout(&pages, 1, true);
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, HashMap::new()).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_sparse_boolean_list_with_amortized_long_empty_prefix() {
        let empty_prefix_rows = 62_000usize;
        let booleans_per_list = 8_192usize;
        let num_rows = empty_prefix_rows + 1;

        let mut offsets = Vec::with_capacity(num_rows + 1);
        offsets.extend(std::iter::repeat_n(0i32, empty_prefix_rows + 1));
        let values = (0..booleans_per_list)
            .map(|idx| idx % 2 == 0)
            .collect::<Vec<_>>();
        offsets.push(values.len() as i32);

        let items = BooleanArray::from(values);
        let list_array = ListArray::new(
            Arc::new(Field::new("item", DataType::Boolean, true)),
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            Arc::new(items),
            None,
        );

        let test_cases = TestCases::default()
            .with_range(0..num_rows as u64)
            .with_indices(vec![0, empty_prefix_rows as u64])
            .with_dense_encodings();
        let list_array = Arc::new(list_array) as ArrayRef;
        let pages = encode_v22_pages(list_array.clone()).await;
        assert_split_miniblock_layout(&pages, 1, true);
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, HashMap::new()).await;
    }

    fn unsplittable_nested_list(items: ArrayRef, empty_inner_lists: usize) -> ArrayRef {
        let mut inner_offsets = vec![0i32; empty_inner_lists + 1];
        inner_offsets.push(items.len() as i32);
        let inner_list = ListArray::new(
            Arc::new(Field::new("item", items.data_type().clone(), true)),
            OffsetBuffer::new(ScalarBuffer::from(inner_offsets)),
            items,
            None,
        );
        Arc::new(ListArray::new(
            Arc::new(Field::new("item", inner_list.data_type().clone(), true)),
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32, empty_inner_lists as i32 + 1])),
            Arc::new(inner_list),
            None,
        ))
    }

    #[rstest]
    #[case::boolean(Arc::new(BooleanArray::from(vec![true, false, true, false, true, false, true, false])))]
    #[case::string(Arc::new(StringArray::from(vec!["value", "other"])))]
    #[test_log::test(tokio::test)]
    async fn test_nested_sparse_single_row_falls_back_to_fullzip(#[case] items: ArrayRef) {
        let list = unsplittable_nested_list(items, 70_000);
        let pages = encode_v22_pages(list.clone()).await;
        assert_has_fullzip_layout(&pages);

        let test_cases = TestCases::default()
            .with_range(0..1)
            .with_indices(vec![0])
            .with_dense_encodings();
        check_round_trip_encoding_of_data(vec![list], &test_cases, HashMap::new()).await;
    }

    fn boolean_fsl_items(dimension: i32, has_null_items: bool) -> ArrayRef {
        let num_lists = 4;
        let items = BooleanArray::from_iter(
            (0..num_lists * dimension)
                .map(|i| (!has_null_items || i % 5 != 0).then_some(i % 3 == 0)),
        );
        Arc::new(arrow_array::FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Boolean, true)),
            dimension,
            Arc::new(items),
            None,
        ))
    }

    /// A row too nested for mini-block falls back to full-zip. A list of booleans
    /// that full-zip has to widen to a byte each only takes that path in 2.3, and
    /// 2.1 and 2.2 return the same error as a requested full-zip page.
    #[rstest]
    #[case::partial_byte_rows(3, false)]
    #[case::null_items(8, true)]
    #[test_log::test(tokio::test)]
    async fn test_nested_single_row_byte_wide_boolean_fsl(
        #[case] dimension: i32,
        #[case] has_null_items: bool,
    ) {
        use crate::encoder::{EncodingOptions, encode_batch};
        use crate::testing::test_encoding_strategy;
        use arrow_array::RecordBatch;

        let list = unsplittable_nested_list(boolean_fsl_items(dimension, has_null_items), 70_000);
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![Field::new(
                "lists",
                list.data_type().clone(),
                true,
            )])),
            vec![list.clone()],
        )
        .unwrap();
        let schema =
            Arc::new(lance_core::datatypes::Schema::try_from(batch.schema().as_ref()).unwrap());
        for encoding in [TestEncoding::StructuralU16, TestEncoding::StructuralU32] {
            let strategy = test_encoding_strategy(encoding);
            let err = encode_batch(
                &batch,
                schema.clone(),
                strategy.as_ref(),
                &EncodingOptions::default(),
            )
            .await
            .unwrap_err();
            assert!(
                err.to_string().contains("write it with file version 2.3"),
                "{encoding}: {err}"
            );
        }

        // 2.3 writes it on its own, and also when full-zip is requested, which
        // takes the same fallback check as 2.1 and 2.2.
        let test_cases = TestCases::default()
            .with_range(0..1)
            .with_indices(vec![0])
            .with_encoding(TestEncoding::StructuralSparse);
        check_round_trip_encoding_of_data(vec![list.clone()], &test_cases, HashMap::new()).await;
        check_round_trip_encoding_of_data(
            vec![list],
            &test_cases,
            HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_FULLZIP.to_string(),
            )]),
        )
        .await;
    }

    /// A null-free list of booleans whose rows fill whole bytes keeps the
    /// bit-packed full-zip fallback in 2.1 and 2.2.
    #[test_log::test(tokio::test)]
    async fn test_nested_single_row_bit_packed_boolean_fsl_falls_back_to_fullzip() {
        let list = unsplittable_nested_list(boolean_fsl_items(8, false), 70_000);
        let pages = encode_v22_pages(list.clone()).await;
        assert_has_fullzip_layout(&pages);

        let test_cases = TestCases::default()
            .with_range(0..1)
            .with_indices(vec![0])
            .with_structural_encodings();
        check_round_trip_encoding_of_data(vec![list], &test_cases, HashMap::new()).await;
    }

    /// Builds the HNSW-flush repro shape: a dense prefix where every row has
    /// `NEIGHBORS_PER_ROW` distinct values, followed by a long tail of empty
    /// lists. Mirrors `HNSW::schema()` `__neighbors` / `__dists` columns:
    /// dense level-0 lists, then ~6x as many mostly-empty higher-level rows.
    fn make_hnsw_shaped_list_u32() -> ListArray {
        const DENSE_ROWS: u32 = 5_000;
        const NEIGHBORS_PER_ROW: u32 = 32;
        const EMPTY_TAIL_ROWS: u32 = 70_000;

        let mut list_builder = ListBuilder::new(UInt32Builder::new());
        let mut next_val: u32 = 0;
        for _ in 0..DENSE_ROWS {
            for _ in 0..NEIGHBORS_PER_ROW {
                list_builder.values().append_value(next_val);
                next_val = next_val.wrapping_add(1);
            }
            list_builder.append(true);
        }
        for _ in 0..EMPTY_TAIL_ROWS {
            list_builder.append(true);
        }
        list_builder.finish()
    }

    /// Reproduces the HNSW-flush shape at v2.2 on the auto path (no
    /// `STRUCTURAL_ENCODING` metadata): a dense level-0 prefix followed by a
    /// long tail of empty lists. The global levels/values ratio looks dense,
    /// so this used to encode as a single mini-block page whose final chunk
    /// absorbed every trailing empty list and overflowed the per-chunk `u16`
    /// `num_levels`, corrupting the read. The structural page planner now
    /// splits on top-level row boundaries: the dense prefix stays on
    /// mini-block pages and the empty tail becomes structural-only pages, so
    /// the round-trip is lossless without falling back to full-zip.
    #[test_log::test(tokio::test)]
    async fn test_list_hnsw_shape_splits_to_miniblock_v2_2() {
        let list_array = make_hnsw_shaped_list_u32();
        let dense_rows: u64 = 5_000;
        let total_rows = list_array.len() as u64;

        let test_cases = TestCases::default()
            .with_range(0..1000)
            .with_range(dense_rows.saturating_sub(8)..(dense_rows + 8))
            .with_range(0..total_rows)
            .with_indices(vec![0, dense_rows - 1, dense_rows, total_rows - 1])
            .with_encoding(TestEncoding::StructuralU32);
        let list_array = Arc::new(list_array) as ArrayRef;
        let pages = encode_v22_pages(list_array.clone()).await;
        assert_split_miniblock_layout(&pages, 1, true);
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, HashMap::new()).await;
    }

    /// Companion to the auto-path test: even when the user explicitly requests
    /// `STRUCTURAL_ENCODING_MINIBLOCK`, the structural page planner splits the
    /// HNSW shape so every emitted page fits the mini-block per-chunk budget.
    /// The request is honored (the dense prefix stays on mini-block pages
    /// rather than being forced to full-zip) and the round-trip is lossless.
    #[test_log::test(tokio::test)]
    async fn test_forced_miniblock_hnsw_shape_splits_to_miniblock_v2_2() {
        let list_array = make_hnsw_shaped_list_u32();
        let total_rows = list_array.len() as u64;

        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_MINIBLOCK.into(),
        );

        let test_cases = TestCases::default()
            .with_range(0..total_rows)
            .with_encoding(TestEncoding::StructuralU32);
        let list_array = Arc::new(list_array) as ArrayRef;
        let pages = try_encode_v22_pages_with_metadata(list_array.clone(), field_metadata.clone())
            .await
            .unwrap();
        assert_split_miniblock_layout(&pages, 1, true);
        check_round_trip_encoding_of_data(vec![list_array], &test_cases, field_metadata).await;
    }

    #[test]
    fn test_plan_decoded_bytes_list_requires_loaded_pages() {
        let item_field = Arc::new(Field::new("item", DataType::Int32, true));
        let child = Box::new(
            crate::encodings::logical::primitive::StructuralPrimitiveFieldDecoder::new(
                &item_field,
                false,
            ),
        );
        let decoder = super::StructuralListDecoder::new(child, DataType::List(item_field));
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
        let err = decoder.plan_decoded_bytes(7).unwrap_err();
        assert!(matches!(err, lance_core::Error::NotSupported { .. }));
        assert!(err.to_string().contains("queued pages"));
    }

    #[derive(Debug)]
    struct RowLimitedStructuralDecoder {
        data_type: DataType,
        row_limit: u64,
        estimate: crate::decoder::RepeatedSizeEstimate,
    }

    #[derive(Debug)]
    struct UnusedStructuralDecodeTask;

    impl StructuralDecodeArrayTask for UnusedStructuralDecodeTask {
        fn decode(self: Box<Self>) -> Result<DecodedArray> {
            Err(lance_core::Error::internal(
                "row-limited structural decoder is used only for planning".to_string(),
            ))
        }
    }

    impl StructuralFieldDecoder for RowLimitedStructuralDecoder {
        fn max_rows_to_drain(&self, num_rows: u64, _byte_budget: u64) -> Result<DrainLimit> {
            Ok(DrainLimit {
                rows: num_rows,
                bytes: 0,
                dictionary_rows: Some(self.row_limit),
            })
        }

        fn accept_page(&mut self, _child: crate::decoder::LoadedPageShard) -> Result<()> {
            Ok(())
        }

        fn drain(&mut self, _num_rows: u64) -> Result<Box<dyn StructuralDecodeArrayTask>> {
            Ok(Box::new(UnusedStructuralDecodeTask))
        }

        fn decoded_repeated_bytes(&self, _: u64) -> Result<crate::decoder::RepeatedSizeEstimate> {
            Ok(self.estimate)
        }

        fn data_type(&self) -> &DataType {
            &self.data_type
        }
    }

    #[rstest]
    #[case::offset_count(u64::MAX, 0)]
    #[case::offset_bytes(u64::MAX / 4, 0)]
    #[case::child_bytes(0, u64::MAX)]
    #[case::validity(8, u64::MAX - 36)]
    fn test_plan_decoded_bytes_list_overflow(#[case] max_items: u64, #[case] bytes: u64) {
        let child = Box::new(RowLimitedStructuralDecoder {
            data_type: DataType::Int32,
            row_limit: 1,
            estimate: crate::decoder::RepeatedSizeEstimate { bytes, max_items },
        });
        let decoder = super::StructuralListDecoder::new(child, make_list_type(DataType::Int32));
        let err = decoder.plan_decoded_bytes(1).unwrap_err();
        assert!(matches!(err, lance_core::Error::NotSupported { .. }));
        assert!(err.to_string().contains("overflowed u64"));
    }

    #[test]
    fn test_list_caps_parent_rows_when_repeated_child_has_row_limit() {
        let item_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        let list_type = DataType::List(Arc::new(Field::new("item", item_type.clone(), true)));
        let child = Box::new(RowLimitedStructuralDecoder {
            data_type: item_type,
            row_limit: 128,
            estimate: Default::default(),
        });
        let decoder = super::StructuralListDecoder::new(child, list_type);

        let limit = decoder.max_rows_to_drain(300, i32::MAX as u64).unwrap();

        assert_eq!(limit.rows, 300);
        assert_eq!(limit.bytes, 0);
        assert_eq!(limit.dictionary_rows, Some(1));
    }
}
