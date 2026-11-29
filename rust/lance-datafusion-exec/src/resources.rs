// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Experimental bridge to one existing DataFusion pool, without another budget.

use arrow::array::{ArrayData, make_array};
use arrow::buffer::{BooleanBuffer, Buffer, NullBuffer};
use arrow_schema::{DataType, Schema};
use std::{collections::HashMap, panic::AssertUnwindSafe, ptr::NonNull, sync::Arc};

use arrow_array::RecordBatch;

use datafusion_execution::{
    TaskContext,
    memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation},
};
use lance_core::{
    Error, Result,
    utils::{
        memory::{MemoryLease, MemoryReserver},
        tasks::ResourceTaskGroup,
    },
};

/// Experimental adapter. Every returned owner uses the supplied pool directly.
#[derive(Debug)]
#[doc(hidden)]
pub struct DataFusionMemoryReserver {
    pool: Arc<dyn MemoryPool>,
    tasks: Arc<ResourceTaskGroup>,
    _control: MemoryReservation,
}

impl DataFusionMemoryReserver {
    /// Attach an operation resource owner to the supplied context. The
    /// adapter only draws from this context's memory pool.
    pub fn configure(context: TaskContext) -> Result<TaskContext> {
        let pool = context.memory_pool().clone();
        let control = Self::reservation(&pool, "scan resource adapter", 1024)?;
        let resources = Arc::new(Self {
            pool,
            tasks: Arc::default(),
            _control: control,
        });
        let config = context.session_config().clone().with_extension(resources);
        Ok(context.with_session_config(config))
    }

    /// Resolve the single operation adapter and verify that it corresponds to
    /// the context's current pool, including any execution tracking wrapper.
    pub fn from_context(context: &TaskContext) -> Result<Option<Arc<Self>>> {
        let resources = context.session_config().get_extension::<Self>();
        if resources
            .as_ref()
            .is_some_and(|resources| !Arc::ptr_eq(&resources.pool, context.memory_pool()))
        {
            return Err(Error::invalid_input(
                "scan resource adapter must share the TaskContext memory pool",
            ));
        }
        Ok(resources)
    }

    /// Admit backing that will be split among the Arrow allocations it covers.
    #[doc(hidden)]
    pub fn reserve_backing(&self, stage: &str, bytes: usize) -> Result<MemoryReservation> {
        Self::reservation(&self.pool, stage, bytes)
    }

    fn reservation(
        pool: &Arc<dyn MemoryPool>,
        stage: &str,
        bytes: usize,
    ) -> Result<MemoryReservation> {
        let reservation = MemoryConsumer::new(stage).register(pool);
        reservation
            .try_grow(bytes)
            .map_err(|source| Error::External {
                source: Box::new(source),
            })?;
        Ok(reservation)
    }
}

struct DataFusionLease(MemoryReservation);
impl MemoryLease for DataFusionLease {
    fn try_shrink(&mut self, bytes: usize) -> Result<bool> {
        let reserved = self.0.size();
        if bytes > reserved {
            return Err(Error::invalid_input(format!(
                "memory lease cannot grow: requested_bytes={bytes}, reserved_bytes={reserved}"
            )));
        }
        self.0.shrink(reserved - bytes);
        Ok(true)
    }
}
impl MemoryReserver for DataFusionMemoryReserver {
    fn task_group(&self) -> Option<Arc<ResourceTaskGroup>> {
        Some(self.tasks.clone())
    }
    fn reserve_lease(&self, stage: &str, bytes: usize) -> Result<Box<dyn MemoryLease>> {
        Ok(Box::new(DataFusionLease(Self::reservation(
            &self.pool, stage, bytes,
        )?)))
    }
    fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
        Ok(Box::new(Self::reservation(&self.pool, stage, bytes)?))
    }
}

// Covers the custom Arrow allocation, its owner and reservation handles, and
// the retained share of the array metadata.
const BUFFER_WRAPPER_BYTES: usize = 512;
// Covers the temporary ArrayData, buffer lists, and allocation directory used
// during handoff, as well as the construction of the resulting batch.
const HANDOFF_BYTES_PER_COLUMN: usize = 1024;

fn flat_width(field: &arrow_schema::Field) -> Result<usize> {
    match field.data_type() {
        DataType::Int32 => Ok(4),
        DataType::Int64 => Ok(8),
        data_type => Err(Error::not_supported(format!(
            "accounted scan batches require Int32 or Int64, got {data_type} for {}",
            field.name()
        ))),
    }
}

/// Maximum backing, owner storage, and handoff workspace for flat integer batches.
pub fn flat_batch_allowance(schema: &Schema, rows: usize) -> Result<usize> {
    let control = flat_batch_view_allowance(schema)?;
    schema.fields().iter().try_fold(control, |total, field| {
        let width = flat_width(field)?;
        rows.checked_mul(width)
            .and_then(|n| n.checked_add(rows.div_ceil(8)))
            // Arrow can round both the values buffer and the validity bitmap up.
            .and_then(|n| n.checked_add(128))
            .and_then(|n| n.checked_add(total))
            .ok_or_else(|| Error::invalid_input("accounted batch allowance overflow"))
    })
}

pub(crate) fn flat_batch_view_allowance(schema: &Schema) -> Result<usize> {
    if schema.fields().is_empty() {
        return Err(Error::not_supported(
            "accounted scan batches require at least one column",
        ));
    }
    for field in schema.fields() {
        flat_width(field)?;
    }
    schema
        .fields()
        .len()
        .checked_mul(2 * BUFFER_WRAPPER_BYTES + HANDOFF_BYTES_PER_COLUMN)
        .ok_or_else(|| Error::invalid_input("accounted batch control allowance overflow"))
}

/// Transfer a pre-admitted reservation to the original backing allocations and
/// wrapper control of a newly produced flat integer batch. Views of one Arrow
/// allocation share its backing charge until the last view is dropped.
#[doc(hidden)]
pub fn retain_batch_backing(
    reservation: MemoryReservation,
    batch: RecordBatch,
) -> Result<RecordBatch> {
    attach_batch_reservation(reservation, batch, true)
}

pub(crate) fn retain_batch_view_control(
    reservation: MemoryReservation,
    batch: RecordBatch,
) -> Result<RecordBatch> {
    attach_batch_reservation(reservation, batch, false)
}

#[derive(Default)]
struct Allocation {
    capacity: usize,
    lease: Option<Arc<MemoryReservation>>,
}

struct OwnedBuffer {
    // The original buffer can release its Arrow allocation on drop.
    _buffer: Buffer,
    _backing: AssertUnwindSafe<Option<Arc<MemoryReservation>>>,
    _control: AssertUnwindSafe<MemoryReservation>,
}

fn attach_batch_reservation(
    reservation: MemoryReservation,
    original: RecordBatch,
    charge_backing: bool,
) -> Result<RecordBatch> {
    let view_allowance = flat_batch_view_allowance(original.schema_ref())?;
    if view_allowance > reservation.size() {
        return Err(Error::internal(format!(
            "accounted batch control exceeds reservation: required={view_allowance}, reserved={}",
            reservation.size()
        )));
    }
    // Keep the allocation owners alive until the original arrays and all
    // temporary views have been dropped, including on a failed handoff.
    let mut allocations = HashMap::<usize, Allocation>::new();
    let batch = original;
    let columns = batch
        .columns()
        .iter()
        .map(|column| column.to_data())
        .collect::<Vec<_>>();
    let mut required = batch.num_columns() * HANDOFF_BYTES_PER_COLUMN;
    for column in &columns {
        if column.buffers().len() != 1 || !column.child_data().is_empty() {
            return Err(Error::not_supported(format!(
                "accounted batch has unsupported Arrow layout for {}",
                column.data_type()
            )));
        }
        for buffer in column_buffers(column) {
            let mut charge = BUFFER_WRAPPER_BYTES;
            if charge_backing && buffer.capacity() != 0 {
                let key = buffer.data_ptr().as_ptr().addr();
                let allocation = allocations.entry(key).or_default();
                if allocation.capacity == 0 {
                    allocation.capacity = buffer.capacity();
                    charge = charge.checked_add(allocation.capacity).ok_or_else(|| {
                        Error::invalid_input("accounted buffer allowance overflow")
                    })?;
                } else if allocation.capacity != buffer.capacity() {
                    return Err(Error::internal(format!(
                        "shared Arrow backing reports different capacities: {} and {}",
                        allocation.capacity,
                        buffer.capacity()
                    )));
                }
            }
            required = required.checked_add(charge).ok_or_else(|| {
                Error::invalid_input("accounted batch retained allowance overflow")
            })?;
        }
    }
    if required > reservation.size() {
        return Err(Error::internal(format!(
            "accounted batch backing exceeds reservation: required={required}, reserved={}",
            reservation.size()
        )));
    }
    for allocation in allocations.values_mut() {
        allocation.lease = Some(Arc::new(reservation.split(allocation.capacity)));
    }
    let wrap = |buffer: &Buffer| -> Result<Buffer> {
        let ptr = NonNull::new(buffer.as_ptr().cast_mut())
            .ok_or_else(|| Error::internal("Arrow backing pointer is null"))?;
        let backing = if buffer.capacity() == 0 {
            None
        } else {
            allocations
                .get(&buffer.data_ptr().as_ptr().addr())
                .and_then(|allocation| allocation.lease.clone())
        };
        // Use the valid bytes of this view. The original Buffer also retains
        // any custom owner even when Arrow reports zero backing capacity.
        // SAFETY: the owner keeps the immutable original buffer and offset alive.
        Ok(unsafe {
            Buffer::from_custom_allocation(
                ptr,
                buffer.len(),
                Arc::new(OwnedBuffer {
                    _buffer: buffer.clone(),
                    _backing: AssertUnwindSafe(backing),
                    _control: AssertUnwindSafe(reservation.split(BUFFER_WRAPPER_BYTES)),
                }),
            )
        })
    };
    let columns = columns
        .into_iter()
        .map(|data| {
            let values = wrap(&data.buffers()[0])?;
            let nulls = data
                .nulls()
                .map(|nulls| {
                    wrap(nulls.inner().inner()).map(|buffer| {
                        let bitmap = BooleanBuffer::new(buffer, nulls.offset(), nulls.len());
                        // SAFETY: this is the original bitmap and original slice.
                        unsafe { NullBuffer::new_unchecked(bitmap, nulls.null_count()) }
                    })
                })
                .transpose()?;
            Ok(make_array(
                data.into_builder()
                    .buffers(vec![values])
                    .nulls(nulls)
                    .build()?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(batch.schema(), columns)?)
}

fn column_buffers(column: &ArrayData) -> impl Iterator<Item = &Buffer> {
    column
        .buffers()
        .iter()
        .chain(column.nulls().map(|nulls| nulls.inner().inner()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::buffer::ScalarBuffer;
    use arrow_array::{Array, Int32Array};
    use datafusion_execution::memory_pool::GreedyMemoryPool;
    #[test]
    fn test_batch_reservation_shares_backing_across_offset_views() {
        const CAP: usize = 16 * 1024;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(CAP));
        let values = Buffer::from_iter(0..10_i32);
        let validity = BooleanBuffer::collect_bool(10, |index| index % 3 != 0);
        let payload = values.capacity() + validity.inner().capacity();
        let array = Int32Array::new(
            ScalarBuffer::new(values, 0, 10),
            Some(NullBuffer::new(validity)),
        );
        let left = array.slice(1, 4);
        let right = array.slice(4, 4);
        let left_data = left.to_data();
        let right_data = right.to_data();
        assert_ne!(
            left_data.buffers()[0].as_ptr(),
            right_data.buffers()[0].as_ptr()
        );
        assert_eq!(
            left_data.buffers()[0].data_ptr(),
            right_data.buffers()[0].data_ptr()
        );
        assert_ne!(
            left.nulls().unwrap().offset(),
            right.nulls().unwrap().offset()
        );
        drop((array, left_data, right_data));
        let batch = RecordBatch::try_from_iter([
            ("left", Arc::new(left) as arrow_array::ArrayRef),
            ("right", Arc::new(right) as arrow_array::ArrayRef),
        ])
        .unwrap();
        let allowance = flat_batch_view_allowance(batch.schema_ref()).unwrap() + payload;
        let lease =
            DataFusionMemoryReserver::reservation(&pool, "aliased backing", allowance).unwrap();
        let blocker =
            DataFusionMemoryReserver::reservation(&pool, "block growth", CAP - allowance).unwrap();
        let batch = retain_batch_backing(lease, batch).unwrap();
        drop(blocker);

        let left = batch.column(0).slice(1, 2);
        let right = batch.column(1).slice(1, 2);
        drop(batch);
        assert_eq!(
            left.as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            [Some(2), None]
        );
        assert_eq!(
            right
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            [Some(5), None]
        );
        assert_eq!(pool.reserved(), payload + 4 * BUFFER_WRAPPER_BYTES);
        drop(left);
        assert_eq!(pool.reserved(), payload + 2 * BUFFER_WRAPPER_BYTES);
        drop(right);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn test_reserver_shares_the_task_context_pool() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1104));
        let context = TaskContext::default().with_runtime(
            datafusion_execution::runtime_env::RuntimeEnvBuilder::new()
                .with_memory_pool(pool.clone())
                .build_arc()
                .unwrap(),
        );
        let context = DataFusionMemoryReserver::configure(context).unwrap();
        let adapter = DataFusionMemoryReserver::from_context(&context)
            .unwrap()
            .unwrap();
        let baseline = pool.reserved();
        let external = MemoryConsumer::new("DataFusion operator").register(&pool);
        external.try_grow(32).unwrap();
        let error = adapter.reserve("scratch serialization", 64).err().unwrap();
        assert!(matches!(error, Error::External { .. }));
        assert!(error.to_string().contains("scratch serialization"));
        assert_eq!(pool.reserved(), baseline + 32);
        drop(external);
        let mut lease = adapter.reserve_lease("scratch serialization", 64).unwrap();
        assert_eq!(pool.reserved(), baseline + 64);
        assert!(lease.try_shrink(8).unwrap());
        assert_eq!(pool.reserved(), baseline + 8);
        drop(lease);
        assert_eq!(pool.reserved(), baseline);
        let other_runtime = datafusion_execution::runtime_env::RuntimeEnvBuilder::new()
            .build_arc()
            .unwrap();
        let context = context.with_runtime(other_runtime);
        let error = DataFusionMemoryReserver::from_context(&context).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("TaskContext memory pool"));
        drop((context, adapter));
        assert_eq!(pool.reserved(), 0);
    }
}
