// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    vec,
};

use arrow_array::{
    Array, ArrayRef, LargeBinaryArray, PrimitiveArray, StructArray, UInt64Array, cast::AsArray,
    types::UInt64Type,
};
use arrow_buffer::{
    BooleanBuffer, BooleanBufferBuilder, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer,
};
use arrow_schema::DataType;
use bytes::Bytes;
use futures::{FutureExt, future::BoxFuture};

use lance_core::{Error, Result, datatypes::BLOB_DESC_FIELDS};

use crate::{
    EncodingsIo,
    array_encoding::v20_budget::V20PageController,
    buffer::LanceBuffer,
    decoder::{
        DecodeArrayTask, FilterExpression, MessageType, NextDecodeTask, PriorityRange,
        ScheduledScanLine, SchedulerContext,
    },
    decoder::{DecoderReady, DrainLimit, FieldScheduler, LogicalPageDecoder, SchedulingJob},
    encoder::{EncodeTask, FieldEncoder, OutOfLineBuffers},
    format::pb::{Blob, ColumnEncoding, column_encoding},
    repdef::RepDefBuilder,
};

/// A field scheduler for large binary data
///
/// Large binary data (1MiB+) can be inefficient if we store as a regular primitive.  We
/// essentially end up with 1 page per row (or a few rows) and the overhead of the
/// metadata can be significant.
///
/// At the same time the benefits of using pages (contiguous arrays) are pretty small since
/// we can generally perform random access at these sizes without much penalty.
///
/// This encoder gives up the random access and stores the large binary data out of line.  This
/// keeps the metadata small.
#[derive(Debug)]
pub struct BlobFieldScheduler {
    descriptions_scheduler: Arc<dyn FieldScheduler>,
}

impl BlobFieldScheduler {
    pub fn new(descriptions_scheduler: Arc<dyn FieldScheduler>) -> Self {
        Self {
            descriptions_scheduler,
        }
    }
}

#[derive(Debug)]
struct BlobFieldSchedulingJob<'a> {
    descriptions_job: Box<dyn SchedulingJob + 'a>,
}

impl SchedulingJob for BlobFieldSchedulingJob<'_> {
    fn schedule_next(
        &mut self,
        context: &mut SchedulerContext,
        priority: &dyn PriorityRange,
    ) -> Result<ScheduledScanLine> {
        let v20_admission = context.take_v20_admission();
        let next_descriptions_res = self.descriptions_job.schedule_next(context, priority);
        context.restore_v20_admission(v20_admission.clone());
        let next_descriptions = next_descriptions_res?;
        let mut priority = priority.current_priority();
        let decoders = next_descriptions.decoders.into_iter().map(|decoder| {
            let decoder = decoder.into_array();
            let path = decoder.path;
            let mut decoder = decoder.decoder;
            let num_rows = decoder.num_rows();
            let descriptions_fut = async move {
                // A scheduled line can carry a zero-row decoder; there is no
                // last row to wait for in that case.
                if num_rows > 0 {
                    decoder.wait_for_loaded(num_rows - 1).await?;
                }
                let descriptions_task = decoder.drain(num_rows)?;
                descriptions_task.task.decode().map(|(arr, _)| arr)
            }
            .boxed();
            let (unloaded_descriptions, shared_descriptions) =
                if let Some(admission) = &v20_admission {
                    let state = Arc::new(DeferredBlobDescriptions {
                        num_rows,
                        unloaded: tokio::sync::Mutex::new(Some(descriptions_fut)),
                        ready: Mutex::new(None),
                    });
                    let reg_path: Vec<u32> = path.iter().copied().collect();
                    admission.register_page(reg_path, state.clone());
                    (None, Some(state))
                } else {
                    (Some(descriptions_fut), None)
                };
            let decoder = Box::new(BlobFieldDecoder {
                io: if v20_admission.is_some() {
                    context.raw_io()
                } else {
                    context.io().clone()
                },
                unloaded_descriptions,
                shared_descriptions,
                positions: PrimitiveArray::<UInt64Type>::from_iter_values(vec![]),
                sizes: PrimitiveArray::<UInt64Type>::from_iter_values(vec![]),
                num_rows,
                loaded: VecDeque::new(),
                validity: VecDeque::new(),
                rows_loaded: 0,
                rows_drained: 0,
                base_priority: priority,
            });
            priority += num_rows;
            MessageType::DecoderReady(DecoderReady { decoder, path })
        });
        Ok(ScheduledScanLine {
            decoders: decoders.collect(),
            rows_scheduled: next_descriptions.rows_scheduled,
        })
    }

    fn num_rows(&self) -> u64 {
        self.descriptions_job.num_rows()
    }
}

impl FieldScheduler for BlobFieldScheduler {
    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[std::ops::Range<u64>],
        filter: &FilterExpression,
    ) -> Result<Box<dyn SchedulingJob + 'a>> {
        let descriptions_job = self
            .descriptions_scheduler
            .schedule_ranges(ranges, filter)?;
        Ok(Box::new(BlobFieldSchedulingJob { descriptions_job }))
    }

    fn num_rows(&self) -> u64 {
        self.descriptions_scheduler.num_rows()
    }

    fn initialize<'a>(
        &'a self,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        self.descriptions_scheduler.initialize(filter, context)
    }
}

/// A field scheduler for the descriptions of a 2.0 blob column
///
/// The 2.0 blob encoder stores a null value as the description `(1, 0)` and writes
/// no validity for the descriptions struct.  Later file versions return a null
/// description for a null value.  This scheduler marks those descriptions as null
/// so that readers (and filters such as `IS NULL`) see the same nulls in every
/// file version.
#[derive(Debug)]
pub struct BlobDescriptionsFieldScheduler {
    inner: Arc<dyn FieldScheduler>,
}

impl BlobDescriptionsFieldScheduler {
    pub fn new(inner: Arc<dyn FieldScheduler>) -> Self {
        Self { inner }
    }
}

#[derive(Debug)]
struct BlobDescriptionsSchedulingJob<'a> {
    inner: Box<dyn SchedulingJob + 'a>,
}

impl SchedulingJob for BlobDescriptionsSchedulingJob<'_> {
    fn schedule_next(
        &mut self,
        context: &mut SchedulerContext,
        priority: &dyn PriorityRange,
    ) -> Result<ScheduledScanLine> {
        let inner_scan = self.inner.schedule_next(context, priority)?;
        let decoders = inner_scan
            .decoders
            .into_iter()
            .map(|message| {
                let decoder = message.into_array();
                MessageType::DecoderReady(DecoderReady {
                    path: decoder.path,
                    decoder: Box::new(BlobDescriptionsDecoder {
                        inner: decoder.decoder,
                    }),
                })
            })
            .collect();
        Ok(ScheduledScanLine {
            decoders,
            rows_scheduled: inner_scan.rows_scheduled,
        })
    }

    fn num_rows(&self) -> u64 {
        self.inner.num_rows()
    }
}

impl FieldScheduler for BlobDescriptionsFieldScheduler {
    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[std::ops::Range<u64>],
        filter: &FilterExpression,
    ) -> Result<Box<dyn SchedulingJob + 'a>> {
        let inner = self.inner.schedule_ranges(ranges, filter)?;
        Ok(Box::new(BlobDescriptionsSchedulingJob { inner }))
    }

    fn num_rows(&self) -> u64 {
        self.inner.num_rows()
    }

    fn initialize<'a>(
        &'a self,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        self.inner.initialize(filter, context)
    }
}

#[derive(Debug)]
struct BlobDescriptionsDecoder {
    inner: Box<dyn LogicalPageDecoder>,
}

impl LogicalPageDecoder for BlobDescriptionsDecoder {
    fn wait_for_loaded(&mut self, loaded_need: u64) -> BoxFuture<'_, Result<()>> {
        self.inner.wait_for_loaded(loaded_need)
    }

    fn rows_loaded(&self) -> u64 {
        self.inner.rows_loaded()
    }

    fn num_rows(&self) -> u64 {
        self.inner.num_rows()
    }

    fn rows_drained(&self) -> u64 {
        self.inner.rows_drained()
    }

    fn drain(&mut self, num_rows: u64) -> Result<NextDecodeTask> {
        let inner = self.inner.drain(num_rows)?;
        Ok(NextDecodeTask {
            num_rows: inner.num_rows,
            task: Box::new(BlobDescriptionsDecodeTask { inner: inner.task }),
        })
    }

    fn max_rows_to_drain(&self, num_rows: u64, byte_budget: u64) -> Result<DrainLimit> {
        self.inner.max_rows_to_drain(num_rows, byte_budget)
    }

    fn data_type(&self) -> &DataType {
        self.inner.data_type()
    }
}

struct BlobDescriptionsDecodeTask {
    inner: Box<dyn DecodeArrayTask>,
}

impl DecodeArrayTask for BlobDescriptionsDecodeTask {
    fn decode(self: Box<Self>) -> Result<(ArrayRef, u64)> {
        let (array, data_size) = self.inner.decode()?;
        Ok((null_blob_descriptions(array)?, data_size))
    }
}

/// Marks the `(1, 0)` descriptions that the 2.0 blob encoder writes for nulls as null
fn null_blob_descriptions(array: ArrayRef) -> Result<ArrayRef> {
    let Some(descriptions) = array.as_struct_opt() else {
        return Err(Error::internal(format!(
            "Expected blob descriptions to be a struct but got {}",
            array.data_type()
        )));
    };
    let (Some(positions), Some(sizes)) = (
        descriptions.column(0).as_primitive_opt::<UInt64Type>(),
        descriptions.column(1).as_primitive_opt::<UInt64Type>(),
    ) else {
        return Err(Error::internal(format!(
            "Expected blob descriptions of two u64 columns but got {}",
            array.data_type()
        )));
    };
    let valid = positions
        .values()
        .iter()
        .zip(sizes.values().iter())
        .map(|(position, size)| *position != 1 || *size != 0)
        .collect::<BooleanBuffer>();
    if valid.count_set_bits() == valid.len() {
        return Ok(array);
    }
    let nulls = NullBuffer::union(descriptions.nulls(), Some(&NullBuffer::new(valid)));
    let (fields, columns, _) = descriptions.clone().into_parts();
    Ok(Arc::new(StructArray::try_new(fields, columns, nulls)?))
}

struct DeferredBlobDescriptions {
    num_rows: u64,
    unloaded: tokio::sync::Mutex<Option<BoxFuture<'static, Result<ArrayRef>>>>,
    ready: Mutex<Option<(PrimitiveArray<UInt64Type>, PrimitiveArray<UInt64Type>)>>,
}

impl std::fmt::Debug for DeferredBlobDescriptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeferredBlobDescriptions")
            .field("num_rows", &self.num_rows)
            .finish()
    }
}

impl V20PageController for DeferredBlobDescriptions {
    fn num_rows(&self) -> u64 {
        self.num_rows
    }

    fn ensure_offsets_loaded(
        &self,
        _rows_to_skip: u64,
        _min_rows: u64,
    ) -> BoxFuture<'_, Result<()>> {
        async move {
            if self.ready.lock().unwrap().is_some() {
                return Ok(());
            }
            let mut guard = self.unloaded.lock().await;
            if self.ready.lock().unwrap().is_some() {
                return Ok(());
            }
            let Some(fut) = guard.take() else {
                return Err(Error::internal(
                    "V2.0 deferred blob descriptions future missing",
                ));
            };
            let descriptions = fut.await?;
            let descriptions = descriptions.as_struct();
            let positions = descriptions.column(0).as_primitive::<UInt64Type>().clone();
            let sizes = descriptions.column(1).as_primitive::<UInt64Type>().clone();
            *self.ready.lock().unwrap() = Some((positions, sizes));
            Ok(())
        }
        .boxed()
    }

    fn loaded_metadata_rows_from(&self, rows_to_skip: u64) -> u64 {
        if self.ready.lock().unwrap().is_some() {
            self.num_rows.saturating_sub(rows_to_skip)
        } else {
            0
        }
    }

    fn prefix_decoded_bytes(&self, rows_to_skip: u64, num_rows: u64) -> Result<u64> {
        if num_rows == 0 {
            return Ok(0);
        }
        let guard = self.ready.lock().unwrap();
        let (_, sizes) = guard.as_ref().ok_or_else(|| {
            Error::internal("V2.0 deferred blob descriptions accessed before load")
        })?;
        let start = rows_to_skip as usize;
        let payload = sizes
            .values()
            .slice(start, num_rows as usize)
            .iter()
            .fold(0u64, |acc, &sz| acc.saturating_add(sz));
        Ok(payload
            .saturating_add((num_rows + 1).saturating_mul(8))
            .saturating_add(num_rows.div_ceil(8)))
    }

    fn load_payload_prefix(&self, _rows_to_skip: u64, _num_rows: u64) -> BoxFuture<'_, Result<()>> {
        // BlobFieldDecoder::wait_for_loaded already loads only the requested row range.
        std::future::ready(Ok(())).boxed()
    }
}

pub struct BlobFieldDecoder {
    io: Arc<dyn EncodingsIo>,
    unloaded_descriptions: Option<BoxFuture<'static, Result<ArrayRef>>>,
    shared_descriptions: Option<Arc<DeferredBlobDescriptions>>,
    positions: PrimitiveArray<UInt64Type>,
    sizes: PrimitiveArray<UInt64Type>,
    num_rows: u64,
    loaded: VecDeque<Bytes>,
    validity: VecDeque<BooleanBuffer>,
    rows_loaded: u64,
    rows_drained: u64,
    base_priority: u64,
}

impl BlobFieldDecoder {
    fn drain_validity(&mut self, num_values: usize) -> Result<Option<NullBuffer>> {
        let mut validity = BooleanBufferBuilder::new(num_values);
        let mut remaining = num_values;
        while remaining > 0 {
            let next = self.validity.front_mut().unwrap();
            if remaining < next.len() {
                let slice = next.slice(0, remaining);
                validity.append_buffer(&slice);
                *next = next.slice(remaining, next.len() - remaining);
                remaining = 0;
            } else {
                validity.append_buffer(next);
                remaining -= next.len();
                self.validity.pop_front();
            }
        }
        let nulls = NullBuffer::new(validity.finish());
        if nulls.null_count() == 0 {
            Ok(None)
        } else {
            Ok(Some(nulls))
        }
    }
}

impl std::fmt::Debug for BlobFieldDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlobFieldDecoder")
            .field("num_rows", &self.num_rows)
            .field("rows_loaded", &self.rows_loaded)
            .field("rows_drained", &self.rows_drained)
            .finish()
    }
}

impl LogicalPageDecoder for BlobFieldDecoder {
    fn wait_for_loaded(&mut self, loaded_need: u64) -> BoxFuture<'_, Result<()>> {
        async move {
            if let Some(shared) = &self.shared_descriptions {
                if self.positions.is_empty() && self.num_rows > 0 {
                    shared.ensure_offsets_loaded(0, 1).await?;
                    let guard = shared.ready.lock().unwrap();
                    let (positions, sizes) = guard.as_ref().unwrap();
                    self.positions = positions.clone();
                    self.sizes = sizes.clone();
                }
            } else if self.unloaded_descriptions.is_some() {
                let descriptions = self.unloaded_descriptions.take().unwrap().await?;
                let descriptions = descriptions.as_struct();
                self.positions = descriptions.column(0).as_primitive().clone();
                self.sizes = descriptions.column(1).as_primitive().clone();
            }
            let start = self.rows_loaded as usize;
            let end = (loaded_need + 1).min(self.num_rows) as usize;
            let positions = self.positions.values().slice(start, end - start);
            let sizes = self.sizes.values().slice(start, end - start);
            let ranges = positions
                .iter()
                .zip(sizes.iter())
                .map(|(position, size)| *position..(*position + *size))
                .collect::<Vec<_>>();
            let validity = positions
                .iter()
                .zip(sizes.iter())
                .map(|(p, s)| *p != 1 || *s != 0)
                .collect::<BooleanBuffer>();
            // Run the I/O before mutating decoder state, so a failed load
            // leaves the decoder untouched and `wait_for_loaded` is the single,
            // clean point of failure.
            let bytes = self
                .io
                .submit_request(ranges, self.base_priority + start as u64)
                .await?;
            self.validity.push_back(validity);
            self.loaded.extend(bytes);
            self.rows_loaded = end as u64;
            Ok(())
        }
        .boxed()
    }

    fn rows_loaded(&self) -> u64 {
        self.rows_loaded
    }

    fn num_rows(&self) -> u64 {
        self.num_rows
    }

    fn rows_drained(&self) -> u64 {
        self.rows_drained
    }

    fn drain(&mut self, num_rows: u64) -> Result<NextDecodeTask> {
        if num_rows as usize > self.loaded.len() {
            // `loaded` is populated by `wait_for_loaded`; guard the
            // load-before-drain contract so a violation surfaces as an error
            // rather than an out-of-bounds drain panic.
            return Err(Error::internal(format!(
                "BlobFieldDecoder was asked to drain {num_rows} rows but only \
                 {} are loaded",
                self.loaded.len(),
            )));
        }
        let bytes = self.loaded.drain(0..num_rows as usize).collect::<Vec<_>>();
        let validity = self.drain_validity(num_rows as usize)?;
        self.rows_drained += num_rows;
        Ok(NextDecodeTask {
            num_rows,
            task: Box::new(BlobArrayDecodeTask::new(bytes, validity)),
        })
    }

    fn data_type(&self) -> &DataType {
        &DataType::LargeBinary
    }
}

struct BlobArrayDecodeTask {
    bytes: Vec<Bytes>,
    validity: Option<NullBuffer>,
}

impl BlobArrayDecodeTask {
    fn new(bytes: Vec<Bytes>, validity: Option<NullBuffer>) -> Self {
        Self { bytes, validity }
    }
}

impl DecodeArrayTask for BlobArrayDecodeTask {
    fn decode(self: Box<Self>) -> Result<(ArrayRef, u64)> {
        let num_bytes = self.bytes.iter().map(|b| b.len()).sum::<usize>();
        let offsets = self
            .bytes
            .iter()
            .scan(0, |state, b| {
                let start = *state;
                *state += b.len();
                Some(start as i64)
            })
            .chain(std::iter::once(num_bytes as i64))
            .collect::<Vec<_>>();
        let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
        let mut buffer = Vec::with_capacity(num_bytes);
        for bytes in self.bytes {
            buffer.extend_from_slice(&bytes);
        }
        let data_buf = Buffer::from_vec(buffer);
        // data_size is only tracked in the v2.1 structural decode path; the v2.0 array
        // v2.0 path does not need it so we return 0.
        Ok((
            Arc::new(LargeBinaryArray::new(offsets, data_buf, self.validity)),
            0,
        ))
    }
}

pub struct BlobFieldEncoder {
    description_encoder: Box<dyn FieldEncoder>,
}

impl BlobFieldEncoder {
    pub fn new(description_encoder: Box<dyn FieldEncoder>) -> Self {
        Self {
            description_encoder,
        }
    }

    fn write_bins(array: ArrayRef, external_buffers: &mut OutOfLineBuffers) -> Result<ArrayRef> {
        let binarray = array.as_binary_opt::<i64>().ok_or_else(|| {
            Error::invalid_input_source(
                format!("Expected large_binary and received {}", array.data_type()).into(),
            )
        })?;
        let mut positions = Vec::with_capacity(array.len());
        let mut sizes = Vec::with_capacity(array.len());
        let data = binarray.values();
        let nulls = binarray
            .nulls()
            .cloned()
            .unwrap_or(NullBuffer::new_valid(binarray.len()));
        for (w, is_valid) in binarray.value_offsets().windows(2).zip(&nulls) {
            if is_valid {
                let start = w[0] as u64;
                let end = w[1] as u64;
                let size = end - start;
                if size > 0 {
                    let val = data.slice_with_length(start as usize, size as usize);
                    let position = external_buffers.add_buffer(LanceBuffer::from(val));
                    positions.push(position);
                    sizes.push(size);
                } else {
                    // Empty values are always (0,0)
                    positions.push(0);
                    sizes.push(0);
                }
            } else {
                // Null values are always (1, 0)
                positions.push(1);
                sizes.push(0);
            }
        }
        let positions = Arc::new(UInt64Array::from(positions));
        let sizes = Arc::new(UInt64Array::from(sizes));
        let descriptions = Arc::new(StructArray::new(
            BLOB_DESC_FIELDS.clone(),
            vec![positions, sizes],
            None,
        ));
        Ok(descriptions)
    }
}

impl FieldEncoder for BlobFieldEncoder {
    fn maybe_encode(
        &mut self,
        array: ArrayRef,
        external_buffers: &mut OutOfLineBuffers,
        repdef: RepDefBuilder,
        row_number: u64,
        num_rows: u64,
    ) -> Result<Vec<EncodeTask>> {
        let descriptions = Self::write_bins(array, external_buffers)?;
        self.description_encoder.maybe_encode(
            descriptions,
            external_buffers,
            repdef,
            row_number,
            num_rows,
        )
    }

    // If there is any data left in the buffer then create an encode task from it
    fn flush(&mut self, external_buffers: &mut OutOfLineBuffers) -> Result<Vec<EncodeTask>> {
        self.description_encoder.flush(external_buffers)
    }

    fn num_columns(&self) -> u32 {
        self.description_encoder.num_columns()
    }

    fn finish(
        &mut self,
        external_buffers: &mut OutOfLineBuffers,
    ) -> BoxFuture<'_, Result<Vec<crate::encoder::EncodedColumn>>> {
        let inner_finished = self.description_encoder.finish(external_buffers);
        async move {
            let mut cols = inner_finished.await?;
            assert_eq!(cols.len(), 1);
            let encoding = std::mem::take(&mut cols[0].encoding);
            let wrapped_encoding = ColumnEncoding {
                column_encoding: Some(column_encoding::ColumnEncoding::Blob(Box::new(Blob {
                    inner: Some(Box::new(encoding)),
                }))),
            };
            cols[0].encoding = wrapped_encoding;
            Ok(cols)
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{HashMap, VecDeque},
        ops::Range,
        sync::{
            Arc, LazyLock,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use arrow_array::{
        ArrayRef, LargeBinaryArray, PrimitiveArray, StructArray, UInt64Array, types::UInt64Type,
    };
    use arrow_schema::{DataType, Field};
    use bytes::Bytes;
    use futures::{FutureExt, future::BoxFuture};
    use lance_arrow::BLOB_META_KEY;
    use lance_core::{Error, Result};

    use super::{BlobFieldDecoder, BlobFieldSchedulingJob};
    use crate::{
        EncodingsIo,
        decoder::{
            DecodeArrayTask, DecoderReady, LogicalPageDecoder, MessageType, NextDecodeTask,
            PriorityRange, ScheduledScanLine, SchedulerContext, SchedulingJob,
        },
        format::pb::column_encoding,
        testing::TestEncoding,
        testing::{TestCases, check_round_trip_encoding_of_data, check_specific_random},
    };

    static BLOB_META: LazyLock<HashMap<String, String>> = LazyLock::new(|| {
        [(BLOB_META_KEY.to_string(), "true".to_string())]
            .iter()
            .cloned()
            .collect::<HashMap<_, _>>()
    });

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_basic_blob(
        #[values(TestEncoding::Array, TestEncoding::StructuralU16)] encoding: TestEncoding,
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let field = Field::new("", DataType::LargeBinary, false).with_metadata(BLOB_META.clone());
        check_specific_random(
            field,
            TestCases::basic()
                .with_encoding(encoding)
                .with_page_sizes(vec![page_size])
                .with_slicing_modes([use_slicing]),
        )
        .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_simple_blob() {
        let val1: &[u8] = &[1, 2, 3];
        let val2: &[u8] = &[7, 8, 9];
        let array = Arc::new(LargeBinaryArray::from(vec![Some(val1), None, Some(val2)]));
        let test_cases = TestCases::default()
            .with_array_and_u16_encodings()
            .with_expected_encoding("packed_struct")
            .with_verify_encoding(Arc::new(|cols, encoding| {
                if *encoding == TestEncoding::Array {
                    // In 2.0 we used a special "column encoding" to mark blob fields.  In 2.1 we
                    // don't do this and just rely on the regular page encoding.
                    assert_eq!(cols.len(), 1);
                    let col = &cols[0];
                    assert!(matches!(
                        col.encoding.column_encoding.as_ref().unwrap(),
                        column_encoding::ColumnEncoding::Blob(_)
                    ));
                }
            }));
        // Use blob encoding if requested
        check_round_trip_encoding_of_data(vec![array.clone()], &test_cases, BLOB_META.clone())
            .await;

        let test_cases = TestCases::default()
            .with_structural_encodings()
            .with_verify_encoding(Arc::new(|cols, encoding| {
                if *encoding == TestEncoding::Array {
                    assert_eq!(cols.len(), 1);
                    let col = &cols[0];
                    assert!(!matches!(
                        col.encoding.column_encoding.as_ref().unwrap(),
                        column_encoding::ColumnEncoding::Blob(_)
                    ));
                }
            }));
        // Don't use blob encoding if not requested
        check_round_trip_encoding_of_data(vec![array], &test_cases, Default::default()).await;
    }

    /// An `EncodingsIo` that rejects every request, simulating cloud storage
    /// returning a retryable error (e.g. an exhausted HTTP 503 retry budget).
    #[derive(Debug)]
    struct FailingScheduler;

    impl EncodingsIo for FailingScheduler {
        fn submit_request(
            &self,
            _ranges: Vec<Range<u64>>,
            _priority: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            std::future::ready(Err(Error::io("simulated HTTP 503 from cloud storage"))).boxed()
        }
    }

    /// A failed blob load must surface through `wait_for_loaded` and leave the
    /// decoder untouched -- never half-advanced into a state where a later
    /// `drain` reads rows that never loaded (which panicked with "range end
    /// index N out of range for slice of length 0").
    #[test_log::test(tokio::test)]
    async fn test_io_failure_leaves_blob_decoder_consistent() {
        let num_rows = 8u64;
        // `positions`/`sizes` only need `num_rows` entries; the failing
        // scheduler rejects the request regardless of the ranges it is given.
        let descs = PrimitiveArray::<UInt64Type>::from_iter_values(std::iter::repeat_n(
            0u64,
            num_rows as usize,
        ));

        let mut decoder = BlobFieldDecoder {
            io: Arc::new(FailingScheduler),
            unloaded_descriptions: None,
            shared_descriptions: None,
            positions: descs.clone(),
            sizes: descs,
            num_rows,
            loaded: VecDeque::new(),
            validity: VecDeque::new(),
            rows_loaded: 0,
            rows_drained: 0,
            base_priority: 0,
        };

        // `wait_for_loaded` propagates the I/O failure...
        assert!(decoder.wait_for_loaded(num_rows - 1).await.is_err());

        // ...and leaves no half-loaded state behind.
        assert_eq!(decoder.rows_loaded, 0);
        assert!(decoder.loaded.is_empty());
        assert!(decoder.validity.is_empty());

        // A drain in this state errors instead of panicking on the empty buffer.
        assert!(decoder.drain(num_rows).is_err());
    }

    fn empty_descriptions() -> ArrayRef {
        let field =
            |name| Arc::new(Field::new(name, DataType::UInt64, false)) as arrow_schema::FieldRef;
        let empty: ArrayRef = Arc::new(UInt64Array::from_iter_values(std::iter::empty::<u64>()));
        Arc::new(StructArray::new(
            vec![field("position"), field("size")].into(),
            vec![empty.clone(), empty],
            None,
        ))
    }

    #[derive(Debug)]
    struct TestDescriptionsDecoder {
        num_rows: u64,
        fail_drain: bool,
        waits: Arc<AtomicUsize>,
        data_type: DataType,
    }

    impl LogicalPageDecoder for TestDescriptionsDecoder {
        fn wait_for_loaded(&mut self, _loaded_need: u64) -> BoxFuture<'_, Result<()>> {
            self.waits.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Ok(())).boxed()
        }

        fn rows_loaded(&self) -> u64 {
            0
        }

        fn num_rows(&self) -> u64 {
            self.num_rows
        }

        fn rows_drained(&self) -> u64 {
            0
        }

        fn data_type(&self) -> &DataType {
            &self.data_type
        }

        fn drain(&mut self, num_rows: u64) -> Result<NextDecodeTask> {
            if self.fail_drain {
                return Err(Error::io("simulated descriptions decode failure"));
            }
            Ok(NextDecodeTask {
                num_rows,
                task: Box::new(EmptyDescriptionsTask(empty_descriptions())),
            })
        }
    }

    struct EmptyDescriptionsTask(ArrayRef);

    impl DecodeArrayTask for EmptyDescriptionsTask {
        fn decode(self: Box<Self>) -> Result<(ArrayRef, u64)> {
            Ok((self.0, 0))
        }
    }

    #[derive(Debug)]
    struct OnePageDescriptionsJob {
        decoder: Option<Box<dyn LogicalPageDecoder>>,
        num_rows: u64,
    }

    impl SchedulingJob for OnePageDescriptionsJob {
        fn schedule_next(
            &mut self,
            _context: &mut SchedulerContext,
            _priority: &dyn PriorityRange,
        ) -> Result<ScheduledScanLine> {
            let decoder = self.decoder.take().expect("scheduled once");
            Ok(ScheduledScanLine {
                rows_scheduled: self.num_rows,
                decoders: vec![MessageType::DecoderReady(DecoderReady {
                    decoder,
                    path: VecDeque::new(),
                })],
            })
        }

        fn num_rows(&self) -> u64 {
            self.num_rows
        }
    }

    #[derive(Debug)]
    struct ZeroPriority;

    impl PriorityRange for ZeroPriority {
        fn advance(&mut self, _num_rows: u64) {}

        fn current_priority(&self) -> u64 {
            0
        }

        fn box_clone(&self) -> Box<dyn PriorityRange> {
            Box::new(Self)
        }
    }

    #[derive(Debug)]
    struct NoopScheduler;

    impl EncodingsIo for NoopScheduler {
        fn submit_request(
            &self,
            _ranges: Vec<Range<u64>>,
            _priority: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            std::future::ready(Ok(Vec::new())).boxed()
        }
    }

    async fn schedule_blob_decoder(
        decoder: TestDescriptionsDecoder,
        num_rows: u64,
    ) -> Box<dyn LogicalPageDecoder> {
        let mut job = BlobFieldSchedulingJob {
            descriptions_job: Box::new(OnePageDescriptionsJob {
                decoder: Some(Box::new(decoder)),
                num_rows,
            }),
        };
        let mut context = SchedulerContext::new(
            Arc::new(NoopScheduler),
            Arc::new(lance_core::cache::LanceCache::no_cache()),
        );
        let line = job.schedule_next(&mut context, &ZeroPriority).unwrap();
        let mut decoders = line.decoders.into_iter();
        let Some(MessageType::DecoderReady(ready)) = decoders.next() else {
            panic!("expected a decoder-ready message");
        };
        ready.decoder
    }

    #[test_log::test(tokio::test)]
    async fn test_zero_row_descriptions_do_not_underflow() {
        let waits = Arc::new(AtomicUsize::new(0));
        let mut decoder = schedule_blob_decoder(
            TestDescriptionsDecoder {
                num_rows: 0,
                fail_drain: false,
                waits: waits.clone(),
                data_type: DataType::UInt64,
            },
            0,
        )
        .await;

        // A zero-row decoder has no last row to wait for; this used to
        // underflow `num_rows() - 1`.
        decoder.wait_for_loaded(0).await.unwrap();
        assert_eq!(waits.load(Ordering::SeqCst), 0);

        let task = decoder.drain(0).unwrap();
        let (decoded, _) = task.task.decode().unwrap();
        assert_eq!(decoded.len(), 0);
    }

    #[test_log::test(tokio::test)]
    async fn test_descriptions_drain_error_propagates() {
        let mut decoder = schedule_blob_decoder(
            TestDescriptionsDecoder {
                num_rows: 1,
                fail_drain: true,
                waits: Arc::new(AtomicUsize::new(0)),
                data_type: DataType::UInt64,
            },
            1,
        )
        .await;

        // A descriptions decode failure used to hit `.unwrap()` and panic.
        let error = decoder.wait_for_loaded(0).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("simulated descriptions decode failure"),
            "{error}"
        );
    }
}
