// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use bytes::Bytes;
use futures::{FutureExt, channel::oneshot, future::BoxFuture};
use lance_core::{Error, Result, error::CloneableError};

use std::{collections::VecDeque, sync::Arc};

use super::{ChunkInstructions, MiniBlockChunkIndex, PreambleAction, SparseInstructionSpan};

pub(super) enum LoadInstructions {
    Owned(Vec<ChunkInstructions>),
    Shared {
        all: Arc<Vec<ChunkInstructions>>,
        span: SparseInstructionSpan,
    },
}

impl LoadInstructions {
    pub(super) fn as_slice(&self) -> &[ChunkInstructions] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Shared { all, span } => &all[span.start_idx..span.slice_end()],
        }
    }

    pub(super) fn into_deque(self) -> VecDeque<ChunkInstructions> {
        match self {
            Self::Owned(v) => VecDeque::from(v),
            Self::Shared { all, span } => span.materialize(&all),
        }
    }
}

pub(super) struct Load {
    pub rows: u64,
    pub instructions: Vec<ChunkInstructions>,
    pub shares_last: bool,
}

/// Start small so a caller that stops early does not fetch a whole page.
/// A scan that keeps consuming can use a wider request to keep parallel
/// range reads busy. Limit subsequent groups to a quarter of the stored
/// page and the scan's I/O window, clamped to `[load_bytes, 8 * load_bytes]`
/// so constrained `< 2 GiB` cgroups scale follow-up bypass reads down too.
pub(super) fn follow_up_bytes(page: u64, io_window: Option<u64>, load_bytes: u64) -> u64 {
    let window = match io_window {
        Some(0) => u64::MAX,
        Some(bytes) => bytes,
        None => load_bytes,
    };
    (page / 4).min(window).clamp(load_bytes, 8 * load_bytes)
}

/// Count stored bytes once per selected chunk. A load must end at a complete
/// top-level row, even if that row spans many more bytes than the target.
pub(super) fn plan(
    index: &MiniBlockChunkIndex,
    instructions: Vec<ChunkInstructions>,
    first_target: u64,
    follow_target: u64,
) -> Vec<Load> {
    let mut target = first_target;
    let mut loads = Vec::new();
    let mut current = Vec::new();
    let mut rows = 0;
    let mut bytes = 0_u64;
    let mut previous = None;
    let mut last_start = None;
    for instruction in instructions {
        if previous != Some(instruction.chunk_idx) {
            // A row can continue for many chunks. Remember the last safe
            // cut so those bytes count before we decide which load owns it.
            if rows > 0 && instruction.rows_to_take > 0 {
                last_start = Some((current.len(), rows, bytes));
            }
            let range = index.byte_range(instruction.chunk_idx);
            bytes = bytes.saturating_add(range.end - range.start);
            previous = Some(instruction.chunk_idx);
        }
        rows += instruction.rows_to_take;
        current.push(instruction);
        if bytes > target
            && let Some((cut, load_rows, load_bytes)) = last_start.take()
        {
            let mut next = current.split_off(cut);
            // One chunk can finish the previous list and start the next.
            let first = &mut next[0];
            let shares_last = first.preamble == PreambleAction::Take;
            if shares_last {
                current.push(ChunkInstructions {
                    rows_to_take: 0,
                    take_trailer: false,
                    ..first.clone()
                });
                first.preamble = PreambleAction::Skip;
            }
            loads.push(Load {
                rows: load_rows,
                instructions: std::mem::replace(&mut current, next),
                shares_last,
            });
            target = follow_target;
            rows -= load_rows;
            bytes -= load_bytes;
        }
    }
    loads.push(Load {
        rows,
        instructions: current,
        shares_last: false,
    });
    loads
}

type Chunks = BoxFuture<'static, Result<Vec<Bytes>>>;
pub(in super::super) type Boundary = BoxFuture<'static, Result<Bytes>>;

/// Both loads can be polled independently. Only the last chunk crosses the
/// boundary: cloning its slice would pin the entire coalesced I/O allocation
/// until the following load is consumed.
pub(super) fn share_last(read: Chunks) -> (Chunks, Boundary) {
    let (send, receive) = oneshot::channel();
    let last = async move {
        let chunks = read.await.map_err(CloneableError::new)?;
        let last = chunks.last().ok_or_else(|| {
            CloneableError::new(Error::internal("Missing shared mini-block chunk"))
        })?;
        let boundary = Bytes::copy_from_slice(last);
        let _ = send.send(chunks);
        Ok::<_, CloneableError>(boundary)
    }
    .boxed()
    .shared();
    let other = last.clone();
    let chunks = async move {
        last.await.map_err(CloneableError::into_inner)?;
        receive
            .await
            .map_err(|_| Error::internal("Dropped mini-block load"))
    };
    let boundary = async move { other.await.map_err(CloneableError::into_inner) };
    (chunks.boxed(), boundary.boxed())
}

#[cfg(test)]
mod tests {
    use super::super::{MiniBlockBuffers, MiniBlockCacheableState, MiniBlockScheduler};
    use super::*;
    use crate::EncodingsIo;
    use crate::decoder::{FilterExpression, SchedulerContext, StructuralFieldScheduler};
    use crate::encodings::logical::list::StructuralListScheduler;
    use crate::encodings::logical::primitive::{
        PageSchedulingContext, StructuralPageScheduler, StructuralPrimitiveFieldScheduler,
        chunk_index::{PrefixSums, RowMapping},
    };
    use crate::encodings::logical::r#struct::StructuralStructScheduler;
    use crate::encodings::physical::value::ValueDecompressor;
    use crate::format::metadata;
    use crate::repdef::DefinitionInterpretation::{AllValidItem, AllValidList, NullableItem};
    use arrow_schema::{DataType, Field as ArrowField, Fields};
    use lance_core::cache::LanceCache;
    use std::{
        ops::Range,
        sync::{Arc, Mutex},
    };

    #[test]
    fn test_miniblock_follow_up_respects_page_and_io_window() {
        const MIB: u64 = 1024 * 1024;
        const LOAD: u64 = super::super::super::LARGE_PAGE_LOAD_BYTES;
        for (page, budget, load, target) in [
            (128, Some(512), LOAD, 32),
            (800, Some(256), LOAD, 200),
            (800, Some(64), LOAD, 64),
            (800, Some(8), LOAD, 32),
            (800, None, LOAD, 32),
            (4096, Some(0), LOAD, 256),
            // Under a 256 MiB cgroup (`load_bytes = 4 MiB`), follow-ups cap at 32 MiB.
            (800, Some(256), 4 * MIB, 32),
            (64, Some(256), 4 * MIB, 16),
        ] {
            assert_eq!(
                follow_up_bytes(page * MIB, budget.map(|b| b * MIB), load),
                target * MIB
            );
        }

        let scheduler = large_page();
        let index = &scheduler.page_meta.as_ref().unwrap().chunk_index;
        let instructions =
            ChunkInstructions::schedule_instructions(index, std::slice::from_ref(&(0..24)));
        let groups = plan(index, instructions, CHUNK, 3 * CHUNK);
        assert_eq!(
            groups.iter().map(|l| l.rows).collect::<Vec<_>>(),
            [4, 12, 8]
        );
    }

    #[test]
    fn test_miniblock_loads_preserve_disjoint_ranges() {
        // The second list spans three chunks. Two of the chunks both end a
        // previous list and start the next one. Each test chunk is eight bytes.
        let rep: Vec<_> = [1_u64, 2, 0, 3, 3, 5, 2, 0, 2, 0]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        let index = MiniBlockChunkIndex::new_nested_for_test(&rep, 2);
        for bits in 1..256 {
            let selected: Vec<_> = (0..8)
                .filter(|i| bits & (1 << i) != 0)
                .map(|i| i..i + 1)
                .collect();
            let instructions = ChunkInstructions::schedule_instructions(&index, &selected);
            for (target, follow) in [
                (8, 8),
                (16, 16),
                (24, 24),
                (32, 32),
                (40, 40),
                (8, 24),
                (16, 40),
            ] {
                let loads = plan(&index, instructions.clone(), target, follow);
                let mut rows = 0;
                let mut previous = None;
                let mut share = false;
                for load in loads {
                    assert!(load.rows > 0);
                    let until = rows + load.rows as usize;
                    let expected =
                        ChunkInstructions::schedule_instructions(&index, &selected[rows..until]);
                    assert_eq!(load.instructions, expected, "{bits:08b} at {target}");
                    assert_eq!(previous == Some(load.instructions[0].chunk_idx), share);
                    previous = load.instructions.last().map(|ci| ci.chunk_idx);
                    share = load.shares_last;
                    rows = until;
                }
                assert_eq!(rows, selected.len());
                assert!(!share);
            }
        }
    }

    #[test]
    fn test_miniblock_loads_charge_continuation_chunks() {
        // The middle row needs three complete chunks, exactly one target.
        // Ending the load only when the next row starts would take four.
        let rep: Vec<_> = [1_u64, 0, 0, 1, 0, 2, 1, 0, 1, 0]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        let index = MiniBlockChunkIndex::new_nested_for_test(&rep, 2);
        let instructions =
            ChunkInstructions::schedule_instructions(&index, std::slice::from_ref(&(0..3)));
        let loads = plan(&index, instructions, 24, 24);
        let chunks = loads
            .iter()
            .map(|l| l.instructions.len())
            .collect::<Vec<_>>();
        assert_eq!(chunks, [1, 3, 1]);
    }

    #[tokio::test]
    async fn test_miniblock_boundary_does_not_pin_the_previous_load() {
        let owner: Arc<[u8]> = Arc::from([1, 2, 3, 4]);
        let weak = Arc::downgrade(&owner);
        let bytes = Bytes::from_owner(owner);
        let (read, next) =
            share_last(async move { Ok(vec![bytes.slice(..2), bytes.slice(2..)]) }.boxed());
        let chunks = read.await.unwrap();
        assert!(weak.upgrade().is_some());
        drop(chunks);
        assert!(weak.upgrade().is_none());
        assert_eq!(next.await.unwrap().as_ref(), &[3, 4]);
    }

    #[tokio::test]
    async fn test_miniblock_boundary_cancellation_and_error() {
        // Polling the second load first must not require the previous decoder
        // to remain live. Errors must reach either consumer in either order.
        let (first, next) = share_last(async { Ok(vec![Bytes::from_static(b"last")]) }.boxed());
        drop(first);
        assert_eq!(next.await.unwrap().as_ref(), b"last");
        let (first, next) =
            share_last(async { Err(Error::execution("injected read failure")) }.boxed());
        assert!(
            next.await
                .unwrap_err()
                .to_string()
                .contains("injected read failure")
        );
        assert!(
            first
                .await
                .unwrap_err()
                .to_string()
                .contains("injected read failure")
        );
    }

    #[derive(Debug, Default)]
    struct RecordingIo(Mutex<Vec<Vec<Range<u64>>>>);

    impl EncodingsIo for RecordingIo {
        fn submit_request(&self, ranges: Vec<Range<u64>>, _priority: u64) -> Chunks {
            // Test only admission and cancellation. No chunk needs decoding.
            let n = ranges.len();
            self.0.lock().unwrap().push(ranges);
            async move { Ok(vec![Bytes::new(); n]) }.boxed()
        }
    }

    const CHUNK: u64 = 16 * 1024 * 1024;

    fn large_page() -> MiniBlockScheduler {
        let index = MiniBlockChunkIndex::new(
            0,
            PrefixSums::from_deltas(std::iter::repeat_n(CHUNK, 6), 6, CHUNK * 6),
            RowMapping::UniformFlat {
                values_per_chunk: 4,
                last_chunk_values: 4,
            },
        );
        MiniBlockScheduler {
            allow_sharding: true,
            structural_projection: None,
            structural_cache: None,
            buffers: MiniBlockBuffers {
                chunk_data: (0, CHUNK * 6),
                chunk_metadata: (CHUNK * 6, 24),
                dictionary: None,
                repetition_index: None,
                metadata_word_bytes: 4,
            },
            priority: 0,
            items_in_page: 24,
            repetition_index: None,
            num_buffers: 1,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 8,
            })),
            def_meaning: Arc::from([]),
            dictionary: None,
            page_meta: Some(Arc::new(MiniBlockCacheableState {
                chunk_index: index,
                dictionary: None,
            })),
            has_large_chunk: true,
        }
    }

    #[test]
    fn test_miniblock_keeps_variable_width_leaves_together() {
        let io: Arc<dyn EncodingsIo> = Arc::new(RecordingIo::default());
        let mut page = large_page();
        let ranges = [0..3, 4..18, 19..24];
        for leaf in [
            DataType::new_fixed_size_list(DataType::Utf8, 3, true),
            DataType::new_fixed_size_list(DataType::Binary, 3, true),
            DataType::new_fixed_size_list(
                DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
                3,
                true,
            ),
            DataType::new_fixed_size_list(DataType::Int32, 0, true),
            DataType::FixedSizeBinary(0),
            DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8View)),
            DataType::Dictionary(
                Box::new(DataType::UInt32),
                Box::new(DataType::Struct(
                    vec![ArrowField::new("a", DataType::Int32, true)].into(),
                )),
            ),
            DataType::Dictionary(
                Box::new(DataType::UInt32),
                Box::new(DataType::new_fixed_size_list(DataType::Float32, 3, true)),
            ),
            DataType::Utf8View,
            DataType::BinaryView,
            DataType::Struct(vec![ArrowField::new("a", DataType::Int32, true)].into()),
        ] {
            page.enable_sharding_for(&leaf);
            let tasks = page.schedule_ranges(&ranges, &io).unwrap();
            assert_eq!(tasks.len(), 1, "expected {leaf:?} to stay unsharded");
            assert_eq!(tasks[0].num_rows, 22);
        }
        for leaf in [
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Binary,
            DataType::LargeBinary,
            DataType::Boolean,
            DataType::FixedSizeBinary(16),
            DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
            DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::Binary)),
            DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Int64)),
            DataType::Dictionary(Box::new(DataType::UInt16), Box::new(DataType::Boolean)),
            DataType::Dictionary(
                Box::new(DataType::UInt32),
                Box::new(DataType::FixedSizeBinary(8)),
            ),
            DataType::new_fixed_size_list(DataType::Boolean, 3, true),
            DataType::new_fixed_size_list(DataType::FixedSizeBinary(4), 2, true),
            DataType::Int16,
            DataType::new_fixed_size_list(DataType::Float32, 3, true),
        ] {
            page.enable_sharding_for(&leaf);
            let tasks = page.schedule_ranges(&ranges, &io).unwrap();
            assert!(tasks.len() > 1, "expected {leaf:?} to shard");
            assert_eq!(tasks.iter().map(|t| t.num_rows).sum::<u64>(), 22);
        }
    }

    #[test]
    fn test_miniblock_keeps_fixed_size_list_children_together() {
        let mut page = large_page();
        let io: Arc<dyn EncodingsIo> = Arc::new(RecordingIo::default());
        // The first two chunks hold eight child rows, which would cut a
        // parent of dimension three in the middle. An intervening list
        // layer still leaves the outer fixed-size-list grouping unknown.
        for (layers, struct_depth) in [
            (vec![AllValidItem, NullableItem], 0),
            (vec![AllValidItem, AllValidList, AllValidItem], 0),
            // FixedSizeList<Struct<List<Int16>>, 3> still scales child rows.
            (
                vec![AllValidItem, AllValidList, NullableItem, AllValidItem],
                1,
            ),
        ] {
            page.def_meaning = layers.into();
            let tasks = page
                .schedule_ranges_with_context(
                    std::slice::from_ref(&(0..24)),
                    &io,
                    PageSchedulingContext {
                        struct_depth,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(tasks.len(), 1);
            assert_eq!(tasks[0].num_rows, 24);
        }
    }

    #[rstest::rstest]
    #[case::single_page(1)]
    #[case::multiple_pages(2)]
    fn test_struct_list_miniblock_shards_through_field_scheduler(#[case] pages: u64) {
        const PAGE_ROWS: u64 = 24;
        let leaf = StructuralPrimitiveFieldScheduler::from_test_pages((0..pages).map(|i| {
            let mut page = large_page();
            page.def_meaning = Arc::from([AllValidItem, AllValidList, NullableItem]);
            (i * PAGE_ROWS..(i + 1) * PAGE_ROWS, page)
        }));
        let list = StructuralListScheduler::new(Box::new(leaf));
        let fields = Fields::from(vec![ArrowField::new(
            "values",
            DataType::new_list(DataType::UInt8, false),
            false,
        )]);
        let nested = StructuralStructScheduler::new(vec![Box::new(list)], fields.clone());
        // The synthetic root contributes a path index but no definition layer.
        let root = StructuralStructScheduler::new(
            vec![Box::new(nested)],
            vec![ArrowField::new(
                "observation",
                DataType::Struct(fields),
                true,
            )]
            .into(),
        );
        let mut context = SchedulerContext::new(
            Arc::new(RecordingIo::default()),
            Arc::new(LanceCache::no_cache()),
        );
        let mut job = root
            .schedule_ranges(
                std::slice::from_ref(&(0..pages * PAGE_ROWS)),
                &FilterExpression::no_filter(),
            )
            .unwrap();
        let first = job.schedule_next(&mut context).unwrap();
        assert_eq!(first.len(), 1);
        let rows = first[0].rows_scheduled;
        assert!(
            (1..PAGE_ROWS).contains(&rows),
            "first shard scheduled {rows} rows"
        );
    }

    #[tokio::test]
    async fn test_miniblock_loads_follow_demand() {
        let scheduler = large_page();
        let log = Arc::new(RecordingIo::default());
        let io: Arc<dyn EncodingsIo> = log.clone();
        let mut tasks = scheduler
            .schedule_ranges(std::slice::from_ref(&(0..24)), &io)
            .unwrap()
            .into_iter();
        assert_eq!(tasks.len(), 3);
        assert_eq!(log.0.lock().unwrap().len(), 1);
        for expected in 1..=2 {
            let task = tasks.next().unwrap();
            assert_eq!(task.num_rows, 8);
            drop(task.decoder_fut.await.unwrap());
            assert_eq!(log.0.lock().unwrap().len(), expected);
        }
        drop(tasks);
        assert_eq!(
            log.0.lock().unwrap().as_slice(),
            &[
                vec![0..CHUNK, CHUNK..2 * CHUNK],
                vec![2 * CHUNK..3 * CHUNK, 3 * CHUNK..4 * CHUNK],
            ]
        );
        let sparse = scheduler
            .schedule_ranges(&[1..2, 3..4, 23..24], &io)
            .unwrap();
        assert_eq!(sparse.len(), 1);
        assert_eq!(sparse[0].num_rows, 3);
        assert_eq!(
            log.0.lock().unwrap()[2],
            vec![0..CHUNK, 5 * CHUNK..6 * CHUNK]
        );
    }

    #[tokio::test]
    async fn test_miniblock_follow_up_with_full_io_buffer() {
        // Earlier-priority sibling responses can occupy the entire I/O
        // buffer until we finish the batch waiting for this second load.
        #[derive(Debug, Default)]
        struct FullBuffer {
            bypass: Arc<RecordingIo>,
        }

        impl EncodingsIo for FullBuffer {
            fn submit_request(&self, ranges: Vec<Range<u64>>, _priority: u64) -> Chunks {
                if ranges[0].start > 0 {
                    return futures::future::pending().boxed();
                }
                futures::future::ready(Ok(vec![Bytes::new(); ranges.len()])).boxed()
            }

            fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
                Some(self.bypass.clone())
            }
        }

        let buffer = Arc::new(FullBuffer::default());
        let io: Arc<dyn EncodingsIo> = buffer.clone();
        let mut tasks = large_page()
            .schedule_ranges(std::slice::from_ref(&(0..24)), &io)
            .unwrap()
            .into_iter();
        drop(tasks.next().unwrap().decoder_fut.await.unwrap());
        assert!(buffer.bypass.0.lock().unwrap().is_empty());
        drop(
            tasks
                .next()
                .unwrap()
                .decoder_fut
                .now_or_never()
                .expect("the next batch must make progress with a full I/O buffer")
                .unwrap(),
        );
        assert_eq!(buffer.bypass.0.lock().unwrap().len(), 1);
    }

    #[derive(Clone, Copy, PartialEq)]
    enum ListShape {
        Direct,
        Struct,
        ListOfStruct,
        FixedSizeList,
    }

    #[rstest::rstest]
    #[case::direct(ListShape::Direct)]
    #[case::struct_list(ListShape::Struct)]
    #[case::list_struct_list(ListShape::ListOfStruct)]
    #[case::list_fixed_size_list(ListShape::FixedSizeList)]
    #[tokio::test]
    async fn test_miniblock_split_load_round_trip_and_midstream_fault(#[case] shape: ListShape) {
        use arrow_array::{
            Array, ArrayRef, FixedSizeListArray, Int16Array, ListArray, StructArray, cast::AsArray,
        };
        use arrow_buffer::{NullBuffer, OffsetBuffer};
        use arrow_select::concat::concat;
        use std::collections::{HashSet, VecDeque};

        use crate::compression::DefaultDecompressionStrategy;
        use crate::decoder::{LoadedPageShard, PageEncoding, StructuralFieldDecoder};
        use crate::encoder::{
            ColumnIndexSequence, EncodingOptions, MIN_PAGE_BUFFER_ALIGNMENT, OutOfLineBuffers,
        };
        use crate::encodings::logical::r#struct::StructuralStructDecoder;
        use crate::format::metadata::page_layout::Layout;
        use crate::repdef::RepDefBuilder;
        use crate::testing::{TestEncoding, create_test_field_encoder, test_encoding_strategy};

        type RecordedCall = (Vec<Range<u64>>, bool);

        #[derive(Debug)]
        struct BytesRecordingIo {
            data: Bytes,
            bypass: bool,
            fail_on_call: Option<usize>,
            calls: Arc<Mutex<Vec<RecordedCall>>>,
        }

        impl BytesRecordingIo {
            fn new(data: Bytes, fail_on_call: Option<usize>) -> Arc<Self> {
                Arc::new(Self {
                    data,
                    bypass: false,
                    fail_on_call,
                    calls: Arc::new(Mutex::new(Vec::new())),
                })
            }
        }

        impl EncodingsIo for BytesRecordingIo {
            fn submit_request(&self, ranges: Vec<Range<u64>>, _priority: u64) -> Chunks {
                let mut log = self.calls.lock().unwrap();
                let call_idx = log.len();
                log.push((ranges.clone(), self.bypass));
                drop(log);
                if self.fail_on_call == Some(call_idx) {
                    return futures::future::ready(Err(Error::io("injected follow-up I/O error")))
                        .boxed();
                }
                let slices = ranges
                    .into_iter()
                    .map(|r| self.data.slice(r.start as usize..r.end as usize))
                    .collect();
                futures::future::ready(Ok(slices)).boxed()
            }

            fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
                Some(Arc::new(Self {
                    data: self.data.clone(),
                    bypass: true,
                    fail_on_call: self.fail_on_call,
                    calls: self.calls.clone(),
                }))
            }
        }

        // Build a nullable List<Int16> array with nulls, non-null empty lists,
        // short rows that share chunks, and a wide row spanning >= 3 chunks.
        let dimension = if shape == ListShape::FixedSizeList {
            3
        } else {
            1
        };
        let mut values = Vec::<i16>::new();
        let mut lengths = Vec::<usize>::new();
        let mut valid = Vec::<bool>::new();
        let row_specs: &[(bool, usize)] = &[
            (true, 1200),
            (false, 0), // null list
            (true, 0),  // non-null empty list
            (true, 1800),
            (true, 950),
            (true, 14000), // spans >= 3 mini-block chunks (4096 values/chunk)
            (true, 1300),
            (false, 0), // null list
            (true, 2100),
            (true, 0), // non-null empty list
            (true, 3400),
            (true, 1750),
            (true, 4100),
            (false, 0),
            (true, 2600),
            (true, 1900),
        ];
        for (row_idx, &(is_valid, len)) in row_specs.iter().enumerate() {
            // The outer list needs more bits per level. Keep its rep/def stream in one page.
            let len = if shape == ListShape::ListOfStruct {
                len * 3 / 5
            } else {
                len
            };
            valid.push(is_valid);
            lengths.push(len);
            for j in 0..len * dimension {
                values.push(((row_idx * 997 + j * 13 + 7) % 30000) as i16 - 15000);
            }
        }
        let mut values: ArrayRef = Arc::new(Int16Array::from(values));
        if shape == ListShape::FixedSizeList {
            values = Arc::new(FixedSizeListArray::new(
                Arc::new(ArrowField::new("item", DataType::Int16, true)),
                dimension as i32,
                values,
                None,
            ));
        }
        let leaf = values.data_type().clone();
        let item_field = Arc::new(ArrowField::new("item", leaf.clone(), true));
        let list_field = ArrowField::new("series", DataType::List(item_field.clone()), true);
        let mut input: ArrayRef = Arc::new(ListArray::new(
            item_field,
            OffsetBuffer::from_lengths(lengths),
            values,
            Some(NullBuffer::from(valid)),
        ));

        if matches!(shape, ListShape::Struct | ListShape::ListOfStruct) {
            input = Arc::new(StructArray::new(
                vec![list_field].into(),
                vec![input],
                Some(NullBuffer::from_iter((0..row_specs.len()).map(|i| i != 7))),
            ));
        }
        if shape == ListShape::ListOfStruct {
            // Keep the same row count while exercising empty and multi-item outer lists.
            input = Arc::new(ListArray::new(
                Arc::new(ArrowField::new("item", input.data_type().clone(), true)),
                OffsetBuffer::from_lengths([2, 0, 1, 1, 2, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
                input,
                None,
            ));
        }
        let path = match shape {
            ListShape::Direct | ListShape::FixedSizeList => VecDeque::from([0]),
            ListShape::Struct | ListShape::ListOfStruct => VecDeque::from([0, 0]),
        };
        let field = ArrowField::new("data", input.data_type().clone(), true);
        let make_decoder =
            || StructuralStructDecoder::new(vec![field.clone()].into(), true, true, false).unwrap();

        // Encode into a single 2.2 dense MiniBlock page.
        let lance_field = lance_core::datatypes::Field::try_from(&field).unwrap();
        let strategy = test_encoding_strategy(TestEncoding::StructuralU32);
        let mut col_seq = ColumnIndexSequence::default();
        let options = EncodingOptions {
            max_page_bytes: 32 * 1024 * 1024,
            cache_bytes_per_column: 32 * 1024 * 1024,
            keep_original_array: true,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        };
        let mut encoder =
            create_test_field_encoder(strategy.as_ref(), &lance_field, &mut col_seq, &options)
                .unwrap();
        let mut external = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
        let mut tasks = encoder
            .maybe_encode(
                input.clone(),
                &mut external,
                RepDefBuilder::default(),
                0,
                input.len() as u64,
            )
            .unwrap();
        tasks.extend(encoder.flush(&mut external).unwrap());
        let mut pages = Vec::new();
        for t in tasks {
            pages.push(t.await.unwrap());
        }
        let cols = encoder.finish(&mut external).await.unwrap();
        assert_eq!(cols.len(), 1);
        pages.extend(cols.into_iter().next().unwrap().final_pages);
        assert_eq!(pages.len(), 1, "expected a single encoded MiniBlock page");
        let encoded_page = pages.into_iter().next().unwrap();

        let mut blob = Vec::<u8>::new();
        let mut offsets_and_sizes = Vec::new();
        for buf in encoded_page.data {
            let pad = lance_core::utils::bit::pad_bytes::<{ MIN_PAGE_BUFFER_ALIGNMENT as usize }>(
                blob.len(),
            );
            blob.resize(blob.len() + pad, 0);
            let start = blob.len() as u64;
            let len = buf.len() as u64;
            blob.extend_from_slice(&buf);
            offsets_and_sizes.push((start, len));
        }
        let raw_bytes = Bytes::from(blob);

        let PageEncoding::Structural(page_layout) = &encoded_page.description else {
            panic!("expected structural page layout");
        };
        let Some(Layout::MiniBlockLayout(mini_block)) = &page_layout.layout else {
            panic!("expected MiniBlockLayout");
        };
        let decompressors = DefaultDecompressionStrategy::default();
        let mut scheduler =
            MiniBlockScheduler::try_new(&offsets_and_sizes, 7, None, mini_block, &decompressors)
                .unwrap();
        scheduler.enable_sharding_for(&leaf);

        let init_io: Arc<dyn EncodingsIo> = BytesRecordingIo::new(raw_bytes.clone(), None);
        let init = scheduler.init_layout().unwrap();
        let init_ranges: Vec<Range<u64>> = init.required_ranges().cloned().collect();
        let init_bufs = init_io.submit_request(init_ranges, 0).await.unwrap();
        let cached = scheduler
            .init_from_buffers(init.with_buffers(init_bufs).unwrap(), &init_io)
            .await
            .unwrap();
        scheduler.try_load(&cached).unwrap();

        let num_chunks = scheduler
            .page_meta
            .as_ref()
            .unwrap()
            .chunk_index
            .num_chunks();
        assert!(
            num_chunks >= 5,
            "expected multi-chunk page, got {num_chunks}"
        );

        // Verify both full-page and disjoint-range split loads decode bit-identical values
        // across varying output drain sizes, sharing boundary chunks without duplicate reads.
        let selections: &[&[Range<u64>]] = &[
            &[0..input.len() as u64],
            &[0..3, 4..9, 10..12, 13..input.len() as u64],
        ];
        for &ranges in selections {
            let expected_parts: Vec<ArrayRef> = ranges
                .iter()
                .map(|r| input.slice(r.start as usize, (r.end - r.start) as usize))
                .collect();
            let expected_refs: Vec<&dyn Array> =
                expected_parts.iter().map(|a| a.as_ref()).collect();
            let expected = concat(&expected_refs).unwrap();

            for drain_step in [1_u64, 3, expected.len() as u64] {
                let rec = BytesRecordingIo::new(raw_bytes.clone(), None);
                let io: Arc<dyn EncodingsIo> = rec.clone();
                let load_tasks = scheduler
                    .schedule_ranges_with_policy(ranges, &io, path.len() - 1, 512, 512)
                    .unwrap();
                assert!(
                    load_tasks.len() >= 3,
                    "expected >= 3 split loads, got {}",
                    load_tasks.len()
                );
                assert_eq!(
                    rec.calls.lock().unwrap().len(),
                    1,
                    "only the first load may submit eagerly"
                );
                assert!(!rec.calls.lock().unwrap()[0].1);

                let mut field_decoder = make_decoder();
                let mut prev_calls = 1;
                for (idx, task) in load_tasks.into_iter().enumerate() {
                    let decoder = task.decoder_fut.await.unwrap();
                    let now_calls = rec.calls.lock().unwrap().len();
                    if idx == 0 {
                        assert_eq!(now_calls, 1);
                    } else {
                        // A load fully satisfied by the shared boundary chunk issues 0 new reads;
                        // otherwise it submits exactly 1 lazy bypass read when polled.
                        assert!(now_calls == prev_calls || now_calls == prev_calls + 1);
                        if now_calls > prev_calls {
                            assert!(
                                rec.calls.lock().unwrap()[now_calls - 1].1,
                                "follow-up must bypass"
                            );
                        }
                    }
                    prev_calls = now_calls;
                    field_decoder
                        .accept_page(LoadedPageShard {
                            decoder,
                            path: path.clone(),
                        })
                        .unwrap();
                }
                assert!(prev_calls >= 3, "expected multiple lazy follow-up reads");

                // Shared boundary chunks must be copied in memory rather than fetched twice.
                let calls = rec.calls.lock().unwrap();
                let mut seen_ranges = HashSet::new();
                for (req_ranges, _) in calls.iter() {
                    for r in req_ranges {
                        assert!(
                            seen_ranges.insert(r.clone()),
                            "duplicate chunk fetch {r:?} across split loads"
                        );
                    }
                }
                drop(calls);

                let mut remaining = expected.len() as u64;
                let mut batches = Vec::new();
                while remaining > 0 {
                    let take = remaining.min(drain_step);
                    let arr = field_decoder.drain(take).unwrap().decode().unwrap().array;
                    batches.push(arr.as_struct().column(0).clone());
                    remaining -= take;
                }
                let batch_refs: Vec<&dyn Array> = batches.iter().map(|a| a.as_ref()).collect();
                let actual = concat(&batch_refs).unwrap();
                assert_eq!(actual.to_data(), expected.to_data());
            }
        }

        // Confirm at least one load boundary shared a chunk (`shares_last == true`) on full scan.
        let index = &scheduler.page_meta.as_ref().unwrap().chunk_index;
        let full_inst = ChunkInstructions::schedule_instructions(
            index,
            std::slice::from_ref(&(0..input.len() as u64)),
        );
        let planned = plan(index, full_inst, 512, 512);
        assert!(
            planned.iter().any(|l| l.shares_last),
            "fixture must exercise a shared boundary chunk across loads"
        );

        // Inject a mid-stream I/O error on follow-up load 1: load 0 must decode valid
        // leading rows, load 1 must surface the error, and a fresh retry must succeed.
        let failing_rec = BytesRecordingIo::new(raw_bytes.clone(), Some(1));
        let failing_io: Arc<dyn EncodingsIo> = failing_rec;
        let mut tasks = scheduler
            .schedule_ranges_with_policy(
                std::slice::from_ref(&(0..input.len() as u64)),
                &failing_io,
                path.len() - 1,
                512,
                512,
            )
            .unwrap()
            .into_iter();
        let first_task = tasks.next().unwrap();
        let first_rows = first_task.num_rows;
        assert!(first_rows > 0 && (first_rows as usize) < input.len());
        let mut prefix_decoder = make_decoder();
        prefix_decoder
            .accept_page(LoadedPageShard {
                decoder: first_task.decoder_fut.await.unwrap(),
                path,
            })
            .unwrap();
        let prefix = prefix_decoder
            .drain(first_rows)
            .unwrap()
            .decode()
            .unwrap()
            .array;
        assert_eq!(
            prefix.as_struct().column(0).to_data(),
            input.slice(0, first_rows as usize).to_data()
        );
        let Err(err) = tasks.next().unwrap().decoder_fut.await else {
            panic!("expected injected follow-up I/O error");
        };
        assert!(err.to_string().contains("injected follow-up I/O error"));
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ExtendedCase {
        Utf8Raw,
        Utf8RawNonNull,
        LargeUtf8Raw,
        BinaryRaw,
        LargeBinaryRaw,
        Utf8Dict,
        Utf8Fsst,
        ListUtf8,
        StructListUtf8,
        Boolean,
        ListBoolean,
        FixedSizeListBoolean,
    }

    #[rstest::rstest]
    #[case::utf8_raw(ExtendedCase::Utf8Raw)]
    #[case::utf8_raw_non_null(ExtendedCase::Utf8RawNonNull)]
    #[case::large_utf8_raw(ExtendedCase::LargeUtf8Raw)]
    #[case::binary_raw(ExtendedCase::BinaryRaw)]
    #[case::large_binary_raw(ExtendedCase::LargeBinaryRaw)]
    #[case::utf8_dict(ExtendedCase::Utf8Dict)]
    #[case::utf8_fsst(ExtendedCase::Utf8Fsst)]
    #[case::list_utf8(ExtendedCase::ListUtf8)]
    #[case::struct_list_utf8(ExtendedCase::StructListUtf8)]
    #[case::boolean(ExtendedCase::Boolean)]
    #[case::list_boolean(ExtendedCase::ListBoolean)]
    #[case::fsl_boolean(ExtendedCase::FixedSizeListBoolean)]
    #[tokio::test]
    async fn test_miniblock_variable_and_bool_split_load_round_trip_and_fault(
        #[case] case: ExtendedCase,
    ) {
        use arrow_array::{
            Array, ArrayRef, BinaryArray, BooleanArray, FixedSizeListArray, LargeBinaryArray,
            LargeStringArray, ListArray, StringArray, StructArray, cast::AsArray,
        };
        use arrow_buffer::{NullBuffer, OffsetBuffer};
        use arrow_select::concat::concat;
        use std::collections::{HashMap, VecDeque};

        use crate::compression::DefaultDecompressionStrategy;
        use crate::decoder::{LoadedPageShard, PageEncoding, StructuralFieldDecoder};
        use crate::encoder::{
            ColumnIndexSequence, EncodingOptions, MIN_PAGE_BUFFER_ALIGNMENT, OutOfLineBuffers,
        };
        use crate::encodings::logical::r#struct::StructuralStructDecoder;
        use crate::format::metadata::compressive_encoding::Compression;
        use crate::format::metadata::page_layout::Layout;
        use crate::repdef::RepDefBuilder;
        use crate::testing::{TestEncoding, create_test_field_encoder, test_encoding_strategy};

        type RecordedCall = (Vec<Range<u64>>, bool);

        #[derive(Debug)]
        struct BytesRecordingIo {
            data: Bytes,
            bypass: bool,
            fail_on_call: Option<usize>,
            calls: Arc<Mutex<Vec<RecordedCall>>>,
        }

        impl BytesRecordingIo {
            fn new(data: Bytes, fail_on_call: Option<usize>) -> Arc<Self> {
                Arc::new(Self {
                    data,
                    bypass: false,
                    fail_on_call,
                    calls: Arc::new(Mutex::new(Vec::new())),
                })
            }
        }

        impl EncodingsIo for BytesRecordingIo {
            fn submit_request(&self, ranges: Vec<Range<u64>>, _priority: u64) -> Chunks {
                let mut log = self.calls.lock().unwrap();
                let call_idx = log.len();
                log.push((ranges.clone(), self.bypass));
                drop(log);
                if self.fail_on_call == Some(call_idx) {
                    return futures::future::ready(Err(Error::io("injected follow-up I/O error")))
                        .boxed();
                }
                let slices = ranges
                    .into_iter()
                    .map(|r| self.data.slice(r.start as usize..r.end as usize))
                    .collect();
                futures::future::ready(Ok(slices)).boxed()
            }

            fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
                Some(Arc::new(Self {
                    data: self.data.clone(),
                    bypass: true,
                    fail_on_call: self.fail_on_call,
                    calls: self.calls.clone(),
                }))
            }
        }

        let with_meta = |field: ArrowField, kv: &[(&str, &str)]| {
            let mut meta = HashMap::new();
            for &(k, v) in kv {
                meta.insert(k.to_string(), v.to_string());
            }
            field.with_metadata(meta)
        };

        let make_string_rows =
            |n: usize, nullable: bool, repetitive: bool| -> Vec<Option<String>> {
                (0..n)
                    .map(|i| {
                        if nullable && i % 13 == 0 {
                            None
                        } else if repetitive {
                            Some(format!("category_{:02}_repeated_value_tag", i % 4))
                        } else if i % 17 == 0 {
                            Some(String::new())
                        } else {
                            Some(format!("row_{i:05}_payload_{}", "x".repeat(24 + (i % 19))))
                        }
                    })
                    .collect()
            };

        let (input, field, leaf, path): (ArrayRef, ArrowField, DataType, VecDeque<u32>) = match case
        {
            ExtendedCase::Utf8Raw => {
                let arr: ArrayRef =
                    Arc::new(StringArray::from(make_string_rows(1200, true, false)));
                let f = with_meta(
                    ArrowField::new("data", DataType::Utf8, true),
                    &[("lance-encoding:compression", "none")],
                );
                (arr, f, DataType::Utf8, VecDeque::from([0]))
            }
            ExtendedCase::Utf8RawNonNull => {
                let arr: ArrayRef =
                    Arc::new(StringArray::from(make_string_rows(1200, false, false)));
                let f = with_meta(
                    ArrowField::new("data", DataType::Utf8, false),
                    &[("lance-encoding:compression", "none")],
                );
                (arr, f, DataType::Utf8, VecDeque::from([0]))
            }
            ExtendedCase::LargeUtf8Raw => {
                let rows = make_string_rows(1200, true, false);
                let arr: ArrayRef = Arc::new(LargeStringArray::from(rows));
                let f = with_meta(
                    ArrowField::new("data", DataType::LargeUtf8, true),
                    &[("lance-encoding:compression", "none")],
                );
                (arr, f, DataType::LargeUtf8, VecDeque::from([0]))
            }
            ExtendedCase::BinaryRaw => {
                let rows: Vec<Option<Vec<u8>>> = (0..1200)
                    .map(|i| {
                        (i % 11 != 0).then(|| {
                            if i % 19 == 0 {
                                Vec::new()
                            } else {
                                vec![(i % 251) as u8; 20 + (i % 29)]
                            }
                        })
                    })
                    .collect();
                let refs: Vec<Option<&[u8]>> = rows.iter().map(|r| r.as_deref()).collect();
                let arr: ArrayRef = Arc::new(BinaryArray::from(refs));
                let f = with_meta(
                    ArrowField::new("data", DataType::Binary, true),
                    &[("lance-encoding:compression", "none")],
                );
                (arr, f, DataType::Binary, VecDeque::from([0]))
            }
            ExtendedCase::LargeBinaryRaw => {
                let rows: Vec<Option<Vec<u8>>> = (0..1200)
                    .map(|i| (i % 11 != 0).then(|| vec![(i % 251) as u8; 20 + (i % 29)]))
                    .collect();
                let refs: Vec<Option<&[u8]>> = rows.iter().map(|r| r.as_deref()).collect();
                let arr: ArrayRef = Arc::new(LargeBinaryArray::from(refs));
                let f = with_meta(
                    ArrowField::new("data", DataType::LargeBinary, true),
                    &[("lance-encoding:compression", "none")],
                );
                (arr, f, DataType::LargeBinary, VecDeque::from([0]))
            }
            ExtendedCase::Utf8Dict => {
                let arr: ArrayRef = Arc::new(StringArray::from(make_string_rows(5000, true, true)));
                let f = ArrowField::new("data", DataType::Utf8, true);
                (arr, f, DataType::Utf8, VecDeque::from([0]))
            }
            ExtendedCase::Utf8Fsst => {
                let rows: Vec<Option<String>> = (0..1500)
                    .map(|i| {
                        (i % 13 != 0).then(|| {
                            format!(
                                "the_quick_brown_fox_jumps_over_the_lazy_dog_segment_{i:05}_suffix"
                            )
                        })
                    })
                    .collect();
                let arr: ArrayRef = Arc::new(StringArray::from(rows));
                let f = with_meta(
                    ArrowField::new("data", DataType::Utf8, true),
                    &[("lance-encoding:compression", "fsst")],
                );
                (arr, f, DataType::Utf8, VecDeque::from([0]))
            }
            ExtendedCase::ListUtf8 | ExtendedCase::StructListUtf8 => {
                let row_specs: &[(bool, usize)] = &[
                    (false, 0), // leading null list
                    (true, 0),  // leading empty list
                    (true, 120),
                    (true, 180),
                    (true, 0),
                    (true, 900), // spans >= 3 chunks with small minichunk_size
                    (false, 0),
                    (true, 140),
                    (true, 260),
                    (true, 0),
                    (true, 150),
                    (true, 200),
                ];
                let mut vals = Vec::new();
                let mut lens = Vec::new();
                let mut valid = Vec::new();
                for (r, &(ok, len)) in row_specs.iter().enumerate() {
                    valid.push(ok);
                    lens.push(len);
                    for j in 0..len {
                        if j % 23 == 0 {
                            vals.push(None);
                        } else {
                            vals.push(Some(format!("r{r}_j{j}_{}", "s".repeat(12 + (j % 9)))));
                        }
                    }
                }
                let item_field = Arc::new(with_meta(
                    ArrowField::new("item", DataType::Utf8, true),
                    &[("lance-encoding:compression", "none")],
                ));
                let mut arr: ArrayRef = Arc::new(ListArray::new(
                    item_field,
                    OffsetBuffer::from_lengths(lens),
                    Arc::new(StringArray::from(vals)),
                    Some(NullBuffer::from(valid)),
                ));
                if case == ExtendedCase::StructListUtf8 {
                    let list_field = ArrowField::new("items", arr.data_type().clone(), true);
                    arr = Arc::new(StructArray::new(
                        vec![list_field].into(),
                        vec![arr],
                        Some(NullBuffer::from_iter((0..row_specs.len()).map(|i| i != 6))),
                    ));
                    let f = ArrowField::new("data", arr.data_type().clone(), true);
                    (arr, f, DataType::Utf8, VecDeque::from([0, 0]))
                } else {
                    let f = ArrowField::new("data", arr.data_type().clone(), true);
                    (arr, f, DataType::Utf8, VecDeque::from([0]))
                }
            }
            ExtendedCase::Boolean => {
                let arr: ArrayRef = Arc::new(BooleanArray::from_iter(
                    (0..20_000).map(|i| (i % 17 != 0).then_some(i % 3 == 0)),
                ));
                let f = ArrowField::new("data", DataType::Boolean, true);
                (arr, f, DataType::Boolean, VecDeque::from([0]))
            }
            ExtendedCase::ListBoolean => {
                let row_specs: &[(bool, usize)] = &[
                    (false, 0),
                    (true, 0),
                    (true, 1200),
                    (true, 1500),
                    (true, 14_000), // spans >= 3 chunks
                    (false, 0),
                    (true, 1800),
                    (true, 2200),
                    (true, 0),
                    (true, 1900),
                ];
                let mut vals = Vec::new();
                let mut lens = Vec::new();
                let mut valid = Vec::new();
                for (r, &(ok, len)) in row_specs.iter().enumerate() {
                    valid.push(ok);
                    lens.push(len);
                    for j in 0..len {
                        vals.push((j % 19 != 0).then_some((r + j) % 2 == 0));
                    }
                }
                let item_field = Arc::new(ArrowField::new("item", DataType::Boolean, true));
                let arr: ArrayRef = Arc::new(ListArray::new(
                    item_field,
                    OffsetBuffer::from_lengths(lens),
                    Arc::new(BooleanArray::from_iter(vals)),
                    Some(NullBuffer::from(valid)),
                ));
                let f = ArrowField::new("data", arr.data_type().clone(), true);
                (arr, f, DataType::Boolean, VecDeque::from([0]))
            }
            ExtendedCase::FixedSizeListBoolean => {
                let n = 8_000;
                let dim = 3;
                let vals = Arc::new(BooleanArray::from_iter(
                    (0..n * dim).map(|i| (i % 23 != 0).then_some(i % 5 < 2)),
                ));
                let item_field = Arc::new(ArrowField::new("item", DataType::Boolean, true));
                let arr: ArrayRef = Arc::new(FixedSizeListArray::new(
                    item_field,
                    dim,
                    vals,
                    Some(NullBuffer::from_iter((0..n).map(|i| i % 13 != 0))),
                ));
                let leaf = arr.data_type().clone();
                let f = ArrowField::new("data", leaf.clone(), true);
                (arr, f, leaf, VecDeque::from([0]))
            }
        };

        let make_decoder =
            || StructuralStructDecoder::new(vec![field.clone()].into(), true, true, false).unwrap();
        let lance_field = lance_core::datatypes::Field::try_from(&field).unwrap();
        let strategy = test_encoding_strategy(TestEncoding::StructuralU32);
        let mut col_seq = ColumnIndexSequence::default();
        let options = EncodingOptions {
            max_page_bytes: 32 * 1024 * 1024,
            cache_bytes_per_column: 32 * 1024 * 1024,
            keep_original_array: true,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        };
        let mut encoder =
            create_test_field_encoder(strategy.as_ref(), &lance_field, &mut col_seq, &options)
                .unwrap();
        let mut external = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
        let mut tasks = encoder
            .maybe_encode(
                input.clone(),
                &mut external,
                RepDefBuilder::default(),
                0,
                input.len() as u64,
            )
            .unwrap();
        tasks.extend(encoder.flush(&mut external).unwrap());
        let mut pages = Vec::new();
        for t in tasks {
            pages.push(t.await.unwrap());
        }
        let cols = encoder.finish(&mut external).await.unwrap();
        assert_eq!(cols.len(), 1);
        pages.extend(cols.into_iter().next().unwrap().final_pages);
        assert_eq!(pages.len(), 1, "{case:?}: expected a single MiniBlock page");
        let encoded_page = pages.into_iter().next().unwrap();

        let PageEncoding::Structural(page_layout) = &encoded_page.description else {
            panic!("{case:?}: expected structural page layout");
        };
        let Some(Layout::MiniBlockLayout(mini_block)) = &page_layout.layout else {
            panic!(
                "{case:?}: expected MiniBlockLayout, got {:?}",
                page_layout.layout
            );
        };
        // Assert we actually exercised the intended codecs!
        match case {
            ExtendedCase::Utf8Dict => {
                assert!(
                    mini_block.dictionary.is_some(),
                    "expected dictionary-encoded Utf8"
                );
            }
            ExtendedCase::Utf8Fsst => {
                let comp = mini_block
                    .value_compression
                    .as_ref()
                    .and_then(|v| v.compression.as_ref());
                assert!(
                    matches!(comp, Some(Compression::Fsst(_))),
                    "expected FSST compression, got {comp:?}"
                );
            }
            ExtendedCase::Utf8Raw
            | ExtendedCase::Utf8RawNonNull
            | ExtendedCase::LargeUtf8Raw
            | ExtendedCase::BinaryRaw
            | ExtendedCase::LargeBinaryRaw => {
                let comp = mini_block
                    .value_compression
                    .as_ref()
                    .and_then(|v| v.compression.as_ref());
                assert!(
                    matches!(comp, Some(Compression::Variable(_))),
                    "expected Variable (BinaryMiniBlock), got {comp:?}"
                );
            }
            _ => {}
        }

        let mut blob = Vec::<u8>::new();
        let mut offsets_and_sizes = Vec::new();
        for buf in encoded_page.data {
            let pad = lance_core::utils::bit::pad_bytes::<{ MIN_PAGE_BUFFER_ALIGNMENT as usize }>(
                blob.len(),
            );
            blob.resize(blob.len() + pad, 0);
            let start = blob.len() as u64;
            let len = buf.len() as u64;
            blob.extend_from_slice(&buf);
            offsets_and_sizes.push((start, len));
        }
        let raw_bytes = Bytes::from(blob);

        let decompressors = DefaultDecompressionStrategy::default();
        let mut scheduler =
            MiniBlockScheduler::try_new(&offsets_and_sizes, 7, None, mini_block, &decompressors)
                .unwrap();
        scheduler.enable_sharding_for(&leaf);

        let init_io: Arc<dyn EncodingsIo> = BytesRecordingIo::new(raw_bytes.clone(), None);
        let init = scheduler.init_layout().unwrap();
        let init_ranges: Vec<Range<u64>> = init.required_ranges().cloned().collect();
        let init_bufs = init_io.submit_request(init_ranges, 0).await.unwrap();
        let cached = scheduler
            .init_from_buffers(init.with_buffers(init_bufs).unwrap(), &init_io)
            .await
            .unwrap();
        scheduler.try_load(&cached).unwrap();

        let num_chunks = scheduler
            .page_meta
            .as_ref()
            .unwrap()
            .chunk_index
            .num_chunks();
        assert!(
            num_chunks >= 3,
            "{case:?}: expected multi-chunk page (>=3), got {num_chunks}"
        );

        let len = input.len() as u64;
        let full = vec![0..len];
        let disjoint = vec![0..2, 3..5, 6..8, 9..len];
        let mut selections = vec![&full];
        if len >= 12 {
            selections.push(&disjoint);
        }
        for ranges in selections {
            let expected_parts: Vec<ArrayRef> = ranges
                .iter()
                .map(|r| input.slice(r.start as usize, (r.end - r.start) as usize))
                .collect();
            let expected_refs: Vec<&dyn Array> =
                expected_parts.iter().map(|a| a.as_ref()).collect();
            let expected = concat(&expected_refs).unwrap();

            for drain_step in [1_u64, 5, expected.len() as u64] {
                let rec = BytesRecordingIo::new(raw_bytes.clone(), None);
                let io: Arc<dyn EncodingsIo> = rec.clone();
                let load_tasks = scheduler
                    .schedule_ranges_with_policy(ranges, &io, path.len() - 1, 256, 256)
                    .unwrap();
                assert!(
                    load_tasks.len() >= 2,
                    "{case:?}: expected split loads, got {}",
                    load_tasks.len()
                );
                let mut field_decoder = make_decoder();
                for task in load_tasks {
                    let decoder = task.decoder_fut.await.unwrap();
                    field_decoder
                        .accept_page(LoadedPageShard {
                            decoder,
                            path: path.clone(),
                        })
                        .unwrap();
                }
                // Check no duplicate or overlapping byte range reads across loads.
                let calls = rec.calls.lock().unwrap();
                let mut seen: Vec<Range<u64>> = calls
                    .iter()
                    .flat_map(|(req_ranges, _)| req_ranges.iter().cloned())
                    .collect();
                drop(calls);
                seen.sort_by_key(|r| (r.start, r.end));
                for pair in seen.windows(2) {
                    assert!(
                        pair[0].end <= pair[1].start,
                        "{case:?}: overlapping chunk fetches {:?} and {:?}",
                        pair[0],
                        pair[1]
                    );
                }

                let mut remaining = expected.len() as u64;
                let mut batches = Vec::new();
                while remaining > 0 {
                    let take = remaining.min(drain_step);
                    let arr = field_decoder.drain(take).unwrap().decode().unwrap().array;
                    batches.push(arr.as_struct().column(0).clone());
                    remaining -= take;
                }
                let batch_refs: Vec<&dyn Array> = batches.iter().map(|a| a.as_ref()).collect();
                let actual = concat(&batch_refs).unwrap();
                assert_eq!(actual.to_data(), expected.to_data(), "{case:?} mismatch");
            }
        }

        // Inject mid-stream I/O error on follow-up load 1 when there are >= 2 loads.
        let failing_rec = BytesRecordingIo::new(raw_bytes, Some(1));
        let failing_io: Arc<dyn EncodingsIo> = failing_rec;
        let mut tasks = scheduler
            .schedule_ranges_with_policy(&full, &failing_io, path.len() - 1, 256, 256)
            .unwrap()
            .into_iter();
        let first_task = tasks.next().unwrap();
        let first_rows = first_task.num_rows;
        let mut prefix_decoder = make_decoder();
        prefix_decoder
            .accept_page(LoadedPageShard {
                decoder: first_task.decoder_fut.await.unwrap(),
                path,
            })
            .unwrap();
        let prefix = prefix_decoder
            .drain(first_rows)
            .unwrap()
            .decode()
            .unwrap()
            .array;
        assert_eq!(
            prefix.as_struct().column(0).to_data(),
            input.slice(0, first_rows as usize).to_data()
        );
        let second_task = tasks
            .next()
            .expect("expected at least two split loads for fault injection");
        let err = second_task.decoder_fut.await.unwrap_err();
        assert!(err.to_string().contains("injected follow-up I/O error"));
    }

    #[derive(Debug, Clone, Copy)]
    enum DictShardCase {
        U8Utf8Full256,
        U16Binary,
        U32Int64,
        ListU32Utf8,
        StructU32Utf8,
    }

    #[rstest::rstest]
    #[case::u8_utf8_full_256(DictShardCase::U8Utf8Full256)]
    #[case::u16_binary(DictShardCase::U16Binary)]
    #[case::u32_i64(DictShardCase::U32Int64)]
    #[case::list_u32_utf8(DictShardCase::ListU32Utf8)]
    #[case::struct_u32_utf8(DictShardCase::StructU32Utf8)]
    #[tokio::test]
    async fn test_dictionary_miniblock_sharding_roundtrip_and_state_reuse(
        #[case] case: DictShardCase,
    ) {
        use crate::compression::DefaultDecompressionStrategy;
        use crate::decoder::{LoadedPageShard, PageEncoding, StructuralFieldDecoder};
        use crate::encoder::{
            ColumnIndexSequence, EncodingOptions, MIN_PAGE_BUFFER_ALIGNMENT, OutOfLineBuffers,
        };
        use crate::encodings::logical::r#struct::StructuralStructDecoder;
        use crate::format::metadata::page_layout::Layout;
        use crate::repdef::RepDefBuilder;
        use crate::testing::{TestEncoding, create_test_field_encoder, test_encoding_strategy};
        use arrow_array::cast::AsArray;
        use arrow_array::{
            Array, ArrayRef, BinaryArray, DictionaryArray, Int64Array, ListArray, StringArray,
            StructArray, UInt8Array, UInt16Array, UInt32Array,
        };
        use arrow_buffer::{NullBuffer, OffsetBuffer};
        use arrow_select::concat::concat;
        use std::collections::VecDeque;

        #[derive(Debug)]
        struct DictIo(Bytes, Arc<Mutex<Vec<Range<u64>>>>);
        impl EncodingsIo for DictIo {
            fn submit_request(&self, ranges: Vec<Range<u64>>, _priority: u64) -> Chunks {
                self.1.lock().unwrap().extend(ranges.iter().cloned());
                let out = ranges
                    .into_iter()
                    .map(|r| self.0.slice(r.start as usize..r.end as usize))
                    .collect();
                futures::future::ready(Ok(out)).boxed()
            }
            fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
                Some(Arc::new(Self(self.0.clone(), self.1.clone())))
            }
        }

        let (input, leaf, path): (ArrayRef, DataType, VecDeque<u32>) = match case {
            DictShardCase::U8Utf8Full256 => {
                // 256 UInt8 entries: naive concat overflows u8 keys; shared dict reuses values.
                let vals: ArrayRef = Arc::new(StringArray::from_iter_values(
                    (0..256).map(|i| format!("dict_val_{i:03}")),
                ));
                let keys = UInt8Array::from_iter(
                    (0..12_000).map(|i| (i % 17 != 0).then_some((i % 256) as u8)),
                );
                let arr: ArrayRef = Arc::new(DictionaryArray::try_new(keys, vals).unwrap());
                let dt = arr.data_type().clone();
                (arr, dt, VecDeque::from([0]))
            }
            DictShardCase::U16Binary => {
                let vals: ArrayRef = Arc::new(BinaryArray::from_iter_values(
                    (0..64u64).map(|i| i.to_le_bytes().to_vec()),
                ));
                let keys = UInt16Array::from_iter(
                    (0..8_000).map(|i| (i % 19 != 0).then_some((i % 64) as u16)),
                );
                let arr: ArrayRef = Arc::new(DictionaryArray::try_new(keys, vals).unwrap());
                let dt = arr.data_type().clone();
                (arr, dt, VecDeque::from([0]))
            }
            DictShardCase::U32Int64 => {
                let vals: ArrayRef = Arc::new(Int64Array::from_iter_values(
                    (0..32i64).map(|i| i * 1009 - 7),
                ));
                let keys = UInt32Array::from_iter(
                    (0..1500).map(|i| (i % 11 != 0).then_some((i % 32) as u32)),
                );
                let arr: ArrayRef = Arc::new(DictionaryArray::try_new(keys, vals).unwrap());
                let dt = arr.data_type().clone();
                (arr, dt, VecDeque::from([0]))
            }
            DictShardCase::ListU32Utf8 | DictShardCase::StructU32Utf8 => {
                let specs: &[(bool, usize)] = &[
                    (false, 0),
                    (true, 0),
                    (true, 180),
                    (true, 220),
                    (true, 900),
                    (false, 0),
                    (true, 240),
                    (true, 300),
                    (true, 0),
                    (true, 250),
                ];
                let mut keys = Vec::new();
                for (r, &(_, len)) in specs.iter().enumerate() {
                    for j in 0..len {
                        keys.push(((r + j) % 23 != 0).then_some(((r * 31 + j) % 48) as u32));
                    }
                }
                let dict_vals: ArrayRef = Arc::new(StringArray::from_iter_values(
                    (0..48).map(|i| format!("token_{i:02}")),
                ));
                let dict_arr: ArrayRef = Arc::new(
                    DictionaryArray::try_new(UInt32Array::from_iter(keys), dict_vals).unwrap(),
                );
                let dict_dt = dict_arr.data_type().clone();
                let list: ArrayRef = Arc::new(ListArray::new(
                    Arc::new(ArrowField::new("item", dict_dt.clone(), true)),
                    OffsetBuffer::from_lengths(specs.iter().map(|&(_, l)| l)),
                    dict_arr,
                    Some(NullBuffer::from_iter(specs.iter().map(|&(ok, _)| ok))),
                ));
                if matches!(case, DictShardCase::StructU32Utf8) {
                    let s: ArrayRef = Arc::new(StructArray::new(
                        vec![ArrowField::new("items", list.data_type().clone(), true)].into(),
                        vec![list],
                        Some(NullBuffer::from_iter((0..specs.len()).map(|i| i != 5))),
                    ));
                    (s, dict_dt, VecDeque::from([0, 0]))
                } else {
                    (list, dict_dt, VecDeque::from([0]))
                }
            }
        };
        let field = ArrowField::new("data", input.data_type().clone(), true);
        let make_decoder =
            || StructuralStructDecoder::new(vec![field.clone()].into(), true, true, false).unwrap();
        let lance_field = lance_core::datatypes::Field::try_from(&field).unwrap();
        let strategy = test_encoding_strategy(TestEncoding::StructuralU32);
        let mut col_seq = ColumnIndexSequence::default();
        let options = EncodingOptions {
            cache_bytes_per_column: 32 * 1024 * 1024,
            max_page_bytes: 32 * 1024 * 1024,
            keep_original_array: true,
            buffer_alignment: MIN_PAGE_BUFFER_ALIGNMENT,
        };
        let mut encoder =
            create_test_field_encoder(strategy.as_ref(), &lance_field, &mut col_seq, &options)
                .unwrap();
        let mut external = OutOfLineBuffers::new(0, MIN_PAGE_BUFFER_ALIGNMENT);
        let mut enc_tasks = encoder
            .maybe_encode(
                input.clone(),
                &mut external,
                RepDefBuilder::default(),
                0,
                input.len() as u64,
            )
            .unwrap();
        enc_tasks.extend(encoder.flush(&mut external).unwrap());
        let mut pages = Vec::new();
        for t in enc_tasks {
            pages.push(t.await.unwrap());
        }
        for col in encoder.finish(&mut external).await.unwrap() {
            pages.extend(col.final_pages);
        }
        assert_eq!(pages.len(), 1, "{case:?}: expected 1 MiniBlock page");
        let encoded_page = pages.into_iter().next().unwrap();
        let PageEncoding::Structural(page_layout) = &encoded_page.description else {
            panic!("{case:?}: expected structural page");
        };
        let Some(Layout::MiniBlockLayout(mini_block)) = &page_layout.layout else {
            panic!("{case:?}: expected MiniBlockLayout");
        };
        assert!(mini_block.dictionary.is_some());

        let mut blob = Vec::new();
        let mut offsets_and_sizes = Vec::new();
        for buf in encoded_page.data {
            blob.resize(
                blob.len()
                    + lance_core::utils::bit::pad_bytes::<{ MIN_PAGE_BUFFER_ALIGNMENT as usize }>(
                        blob.len(),
                    ),
                0,
            );
            offsets_and_sizes.push((blob.len() as u64, buf.len() as u64));
            blob.extend_from_slice(&buf);
        }
        let raw_bytes = Bytes::from(blob);
        let mut scheduler = MiniBlockScheduler::try_new(
            &offsets_and_sizes,
            7,
            None,
            mini_block,
            &DefaultDecompressionStrategy::default(),
        )
        .unwrap();
        scheduler.enable_sharding_for(&leaf);

        let init_io: Arc<dyn EncodingsIo> = Arc::new(DictIo(raw_bytes.clone(), Default::default()));
        let init = scheduler.init_layout().unwrap();
        let init_bufs = init_io
            .submit_request(init.required_ranges().cloned().collect(), 0)
            .await
            .unwrap();
        let cached = scheduler
            .init_from_buffers(init.with_buffers(init_bufs).unwrap(), &init_io)
            .await
            .unwrap();
        scheduler.try_load(&cached).unwrap();
        assert!(scheduler.num_chunks_for_test() >= 2);
        let dict_range = scheduler.buffers.dictionary.unwrap();
        let dict_end = dict_range.0 + dict_range.1;

        let full = vec![0..input.len() as u64];
        let disjoint = vec![0..2, 3..6, 7..input.len() as u64];
        for ranges in [&full, &disjoint] {
            let parts: Vec<ArrayRef> = ranges
                .iter()
                .map(|r| input.slice(r.start as usize, (r.end - r.start) as usize))
                .collect();
            let expected = concat(&parts.iter().map(|a| a.as_ref()).collect::<Vec<_>>()).unwrap();

            for (limit, expect_split) in [(u64::MAX, false), (256, true)] {
                let fetched = Arc::new(Mutex::new(Vec::new()));
                let io: Arc<dyn EncodingsIo> = Arc::new(DictIo(raw_bytes.clone(), fetched.clone()));
                let tasks = scheduler
                    .schedule_ranges_with_policy(ranges, &io, path.len() - 1, limit, limit)
                    .unwrap();
                assert_eq!(tasks.len() >= 2, expect_split, "{case:?} limit={limit}");
                let mut dec = make_decoder();
                for task in tasks {
                    dec.accept_page(LoadedPageShard {
                        decoder: task.decoder_fut.await.unwrap(),
                        path: path.clone(),
                    })
                    .unwrap();
                }
                for r in fetched.lock().unwrap().iter() {
                    assert!(r.end <= dict_range.0 || r.start >= dict_end);
                }
                let actual = dec
                    .drain(expected.len() as u64)
                    .unwrap()
                    .decode()
                    .unwrap()
                    .array;
                assert_eq!(actual.as_struct().column(0).to_data(), expected.to_data());
            }
        }

        let early_fetched = Arc::new(Mutex::new(Vec::new()));
        let early_io: Arc<dyn EncodingsIo> = Arc::new(DictIo(raw_bytes, early_fetched.clone()));
        let mut early_tasks = scheduler
            .schedule_ranges_with_policy(&full, &early_io, path.len() - 1, 256, 256)
            .unwrap()
            .into_iter();
        let _ = early_tasks.next().unwrap().decoder_fut.await.unwrap();
        drop(early_tasks);
        let early_bytes: u64 = early_fetched
            .lock()
            .unwrap()
            .iter()
            .map(|r| r.end - r.start)
            .sum();
        assert!(early_bytes < scheduler.buffers.chunk_data.1);
    }
}
