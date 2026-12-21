// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions, make_array};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer};
use arrow_data::ArrayData;
use bytes::Bytes;
use lance_core::{Error, Result};

pub(super) async fn run_batch_decode(
    decode: impl FnOnce() -> Result<(RecordBatch, u64)> + Send + 'static,
    reservation: Option<Arc<dyn Send + Sync>>,
    spawn: bool,
) -> Result<(RecordBatch, u64)> {
    let decode = move || {
        let (batch, size) = decode()?;
        Ok((retain_batch_reservation(batch, reservation)?, size))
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
    buffer: Buffer,
    _reservation: Arc<dyn Send + Sync>,
}

impl AsRef<[u8]> for ReservedBuffer {
    fn as_ref(&self) -> &[u8] {
        self.buffer.as_slice()
    }
}

fn retain_buffer(buffer: &Buffer, reservation: &Arc<dyn Send + Sync>) -> Buffer {
    if buffer.is_empty() {
        return buffer.clone();
    }
    Buffer::from(Bytes::from_owner(ReservedBuffer {
        buffer: buffer.clone(),
        _reservation: reservation.clone(),
    }))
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
        let budget = Arc::new(Semaphore::new(1));
        let permit = budget.clone().try_acquire_owned().unwrap();
        let (start, started) = oneshot::channel();
        let (release, released) = std::sync::mpsc::channel();
        let decode = run_batch_decode(
            move || {
                start.send(()).unwrap();
                released.recv_timeout(timeout).unwrap();
                Ok((RecordBatch::new_empty(Arc::new(Schema::empty())), 0))
            },
            Some(Arc::new(permit)),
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
        let _permit = tokio::time::timeout(timeout, budget.acquire())
            .await
            .expect("the completed decode released its permit")
            .unwrap();
    }
}
