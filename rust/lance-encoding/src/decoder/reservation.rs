// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{mem::size_of, panic::AssertUnwindSafe, ptr::NonNull, sync::Arc};

use arrow_array::{
    ArrayRef, Int64Array, LargeListArray, LargeStringArray, RecordBatch, RecordBatchOptions,
    StructArray, make_array,
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer};
use arrow_data::{ArrayData, ArrayDataBuilder};
use arrow_schema::{DataType, FieldRef, Schema};
use lance_core::{Error, Result};

use super::{NextDecodeTask, ReadBatchTask};
use crate::EncodingsIo;

pub(super) type DecodeReservation = Arc<dyn Send + Sync>;

/// Leases held by one pending, running, or assembling Arrow batch.
#[doc(hidden)]
#[derive(Default)]
pub struct BatchDecodeReservation {
    scratch: Option<DecodeReservation>,
    retained: Option<DecodeReservation>,
}

impl BatchDecodeReservation {
    pub(crate) fn read_only(read: Option<DecodeReservation>) -> Self {
        Self {
            scratch: None,
            retained: read,
        }
    }

    /// Hand off the retained lease to Arrow and release scratch after wrapping.
    pub fn finish(self, batch: RecordBatch) -> Result<RecordBatch> {
        let Self { scratch, retained } = self;
        let result = retain_batch_reservation(batch, retained);
        drop(scratch);
        result
    }
}

pub(super) fn reserve_batch(io: Option<&dyn EncodingsIo>) -> Result<BatchDecodeReservation> {
    Ok(io
        .map(|io| io.reserve_decode_batch(1))
        .transpose()?
        .unwrap_or_default())
}

pub(super) async fn run_batch_decode(
    decode: impl FnOnce() -> Result<(RecordBatch, u64)> + Send + 'static,
    reservation: BatchDecodeReservation,
    spawn: bool,
) -> Result<(RecordBatch, u64)> {
    let decode = move || {
        let (batch, size) = decode()?;
        Ok((reservation.finish(batch)?, size))
    };
    if spawn {
        // The task owns the reservation even if the waiter is dropped.
        lance_core::utils::tokio::spawn(async move { decode() })
            .await
            .map_err(|err| Error::wrapped(err.into()))?
    } else {
        decode()
    }
}

struct ReservedBuffer {
    _buffer: Buffer,
    _reservation: DecodeReservation,
}

/// Fixed overhead of emitting a structural batch for a flat index projection.
/// Page workspace and row-proportional buffers are charged to the read.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct BatchDecodeWorkspace {
    /// Temporary descriptors, builders, and decode or assembly task state.
    pub scratch: u64,
    /// Descriptors, owners, and buffer rounding carried by the returned batch.
    pub retained: u64,
}

impl BatchDecodeWorkspace {
    /// Reserve both leases from the file's pool before starting work. Concat
    /// keeps descriptor lists and temporaries for multiple inputs at once.
    pub fn reserve(self, io: &dyn EncodingsIo, inputs: usize) -> Result<BatchDecodeReservation> {
        let scratch_bytes = self
            .scratch
            .checked_mul(inputs.max(1) as u64)
            .ok_or_else(workspace_overflow)?;
        let reserve = |bytes| {
            io.reserve_payload_workspace(bytes)?.ok_or_else(|| {
                Error::backpressure("admitted flat reader needs a batch decode reservation")
            })
        };
        let scratch = reserve(scratch_bytes)?;
        let output = reserve(self.retained)?;
        let retained: DecodeReservation = match io.decode_reservation() {
            Some(read) => Arc::new((read, output)),
            None => output,
        };
        Ok(BatchDecodeReservation {
            scratch: Some(scratch),
            retained: Some(retained),
        })
    }

    fn checked_add(self, other: Self) -> Result<Self> {
        Ok(Self {
            scratch: self
                .scratch
                .checked_add(other.scratch)
                .ok_or_else(workspace_overflow)?,
            retained: self
                .retained
                .checked_add(other.retained)
                .ok_or_else(workspace_overflow)?,
        })
    }
}

/// Size the fixed scratch and retained overheads of one emitted Arrow batch.
#[doc(hidden)]
pub fn batch_decode_workspace(
    fields: impl IntoIterator<Item = DataType>,
) -> Result<BatchDecodeWorkspace> {
    let base = BatchDecodeWorkspace {
        scratch: (arc_allocation::<StructArray>()
            + size_of::<RecordBatch>()
            + size_of::<NextDecodeTask>()
            + size_of::<ReadBatchTask>()
            + 512) as u64, // decode future, executor and temporary pool owner
        retained: (size_of::<RecordBatch>()
            + arc_allocation::<Schema>()
            + 2 * arc_allocation::<(DecodeReservation, DecodeReservation)>() // read and batch lease owners
            + 64) as u64, // retained pool owner, including its allocation
    };
    fields.into_iter().try_fold(base, |workspace, data_type| {
        workspace
            .checked_add(array_handoff_workspace(&data_type)?)?
            .checked_add(BatchDecodeWorkspace {
                scratch: (3 * size_of::<ArrayRef>() + size_of::<FieldRef>()) as u64,
                retained: size_of::<ArrayRef>() as u64,
            })
    })
}

fn workspace_overflow() -> Error {
    Error::backpressure("per-batch decode workspace size overflows")
}

const fn arc_allocation<T>() -> usize {
    size_of::<T>() + 2 * size_of::<usize>()
}

fn array_handoff_workspace(data_type: &DataType) -> Result<BatchDecodeWorkspace> {
    let (array, data_buffers, offset_bytes, child) = match data_type {
        DataType::Boolean => (arc_allocation::<arrow_array::BooleanArray>(), 1, 0, None),
        DataType::Utf8 | DataType::Binary => (arc_allocation::<LargeStringArray>(), 2, 4, None),
        DataType::LargeUtf8 | DataType::LargeBinary => {
            (arc_allocation::<LargeStringArray>(), 2, 8, None)
        }
        DataType::List(child) => (arc_allocation::<LargeListArray>(), 1, 4, Some(child)),
        DataType::LargeList(child) => (arc_allocation::<LargeListArray>(), 1, 8, Some(child)),
        data_type if data_type.primitive_width().is_some() => {
            (arc_allocation::<Int64Array>(), 1, 0, None)
        }
        _ => {
            return Err(Error::backpressure(format!(
                "cannot size per-batch decode workspace for {data_type}"
            )));
        }
    };
    // Arrow's private backing includes pointer, length, deallocation, the
    // Arc header, and, when enabled, the pool registration. The output owns
    // both the original backing and the wrapper around it.
    let arrow_backing = 10 * size_of::<usize>();
    // Arrow rounds MutableBuffer capacity in 64-byte steps, independently of
    // the buffer's address alignment.
    const BUFFER_ROUNDING: usize = 64;
    let buffers = data_buffers + 1; // optional validity, including for list children
    let workspace = BatchDecodeWorkspace {
        scratch: (array
            + 2 * size_of::<ArrayData>()
            + 2 * size_of::<ArrayDataBuilder>()
            + buffers * (4 * size_of::<Buffer>() + arrow_backing + 2 * BUFFER_ROUNDING)
            + 2 * offset_bytes) as u64,
        retained: (array
            + buffers * (2 * arrow_backing + arc_allocation::<ReservedBuffer>() + BUFFER_ROUNDING)
            + offset_bytes) as u64,
    };
    match child {
        Some(child) => workspace.checked_add(array_handoff_workspace(child.data_type())?),
        None => Ok(workspace),
    }
}

fn retain_buffer(buffer: &Buffer, reservation: &DecodeReservation) -> Buffer {
    // An empty child array can outlive its list and still own its descriptors.
    let ptr = NonNull::from(buffer.as_slice()).cast();
    let owner = Arc::new(AssertUnwindSafe(ReservedBuffer {
        _buffer: buffer.clone(),
        _reservation: reservation.clone(),
    }));
    // SAFETY: The pointer and length come from the same Buffer. The owner
    // keeps its backing alive, including when the view is a zero-length slice.
    unsafe { Buffer::from_custom_allocation(ptr, buffer.len(), owner) }
}

fn retain_data(data: ArrayData, reservation: &Arc<dyn Send + Sync>) -> Result<ArrayData> {
    let buffers = data
        .buffers()
        .iter()
        .map(|buffer| retain_buffer(buffer, reservation))
        .collect();
    let children = data
        .child_data()
        .iter()
        .map(|child| retain_data(child.clone(), reservation))
        .collect::<Result<Vec<_>>>()?;
    let nulls = data.nulls().map(|nulls| {
        NullBuffer::new(BooleanBuffer::new(
            retain_buffer(nulls.inner().inner(), reservation),
            nulls.offset(),
            nulls.len(),
        ))
    });
    Ok(data
        .into_builder()
        .buffers(buffers)
        .child_data(children)
        .nulls(nulls)
        .build()?)
}

/// Transfer an already admitted reservation into the decoded buffers. A
/// batch's owner alone would release it before downstream slices are freed.
pub fn retain_batch_reservation(
    batch: RecordBatch,
    reservation: Option<Arc<dyn Send + Sync>>,
) -> Result<RecordBatch> {
    let Some(reservation) = reservation else {
        return Ok(batch);
    };
    let columns = batch
        .columns()
        .iter()
        .map(|column| retain_data(column.to_data(), &reservation).map(make_array))
        .collect::<Result<Vec<_>>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    Ok(RecordBatch::try_new_with_options(
        batch.schema(),
        columns,
        &options,
    )?)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use arrow_array::{Array, Int32Array, ListArray, cast::AsArray, types::Int32Type};
    use arrow_schema::{Field, Schema};
    use tokio::sync::{Semaphore, oneshot};

    use super::*;

    #[test]
    fn a_nested_slice_keeps_the_reservation_after_dropping_the_batch() {
        let list = ListArray::from_iter_primitive::<Int32Type, _, _>([Some([Some(1), None]), None]);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "postings",
            list.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(list)]).unwrap();
        let lease = Arc::new(());
        let weak = Arc::downgrade(&lease);
        let reserved = retain_batch_reservation(batch.clone(), Some(lease)).unwrap();
        assert_eq!(reserved, batch);
        let child = reserved.column(0).as_list::<i32>().value(0);
        let values = child.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(values.value(0), 1);
        assert!(values.is_null(1));
        drop(reserved);
        assert!(weak.upgrade().is_some());
        drop(child);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn an_empty_child_keeps_the_batch_reservation() {
        let list = ListArray::from_iter_primitive::<Int32Type, _, _>([Some([])]);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "values",
            list.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(list)]).unwrap();
        let lease = Arc::new(());
        let weak = Arc::downgrade(&lease);
        let reserved = retain_batch_reservation(batch, Some(lease)).unwrap();
        let child = reserved.column(0).as_list::<i32>().values().clone();
        assert!(child.is_empty());
        drop(reserved);
        assert!(weak.upgrade().is_some());
        drop(child);
        assert!(weak.upgrade().is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_started_decode_keeps_its_reservation_after_waiter_cancellation() {
        verify_detached_decode(false).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_started_decode_keeps_its_reservation_after_sibling_failure() {
        verify_detached_decode(true).await;
    }

    async fn verify_detached_decode(sibling_failure: bool) {
        let timeout = Duration::from_secs(5);
        let budget = Arc::new(Semaphore::new(3));
        let read = budget.clone().try_acquire_owned().unwrap();
        let batch = budget.clone().try_acquire_owned().unwrap();
        let scratch = budget.clone().try_acquire_owned().unwrap();
        let (start, started) = oneshot::channel();
        let (release, released) = std::sync::mpsc::channel();
        let decode = run_batch_decode(
            move || {
                start.send(()).unwrap();
                released.recv_timeout(timeout).unwrap();
                Ok((RecordBatch::new_empty(Arc::new(Schema::empty())), 0))
            },
            BatchDecodeReservation {
                scratch: Some(Arc::new(scratch)),
                retained: Some(Arc::new((read, batch))),
            },
            true,
        );
        if sibling_failure {
            let sibling = async move {
                tokio::time::timeout(timeout, started)
                    .await
                    .unwrap()
                    .unwrap();
                Err::<(), _>(Error::internal("sibling decode failed"))
            };
            assert!(tokio::try_join!(decode, sibling).is_err());
        } else {
            let waiter = tokio::spawn(decode);
            tokio::time::timeout(timeout, started)
                .await
                .unwrap()
                .unwrap();
            waiter.abort();
            assert!(waiter.await.unwrap_err().is_cancelled());
        }
        assert!(budget.try_acquire().is_err());
        release.send(()).unwrap();
        let _permit = tokio::time::timeout(timeout, budget.acquire_many(3))
            .await
            .expect("the completed decode released all three permits")
            .unwrap();
    }
}
