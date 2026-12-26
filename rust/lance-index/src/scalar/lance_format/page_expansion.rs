// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{any::Any, fmt, sync::Arc};

use arrow::{array::ArrayData, buffer::NullBuffer};
use arrow_array::{Array, ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, SchemaRef};
use lance_core::{Error, Result};
use lance_encoding::decoder::{batch_decode_workspace, retain_batch_reservation};
use lance_file::reader::FileReader;

// Amortize the reservation and array owners across repeated pages while
// limiting the metadata charge an extracted column reference can retain.
const PAGES_PER_RESERVATION: usize = 64;
type Lease = Arc<dyn Send + Sync>;

struct PageMetadataOwner {
    array: ArrayRef,
    _lease: Lease,
}

impl fmt::Debug for PageMetadataOwner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.array.fmt(f)
    }
}

// SAFETY: All Arrow data and type information, including downcasts, come from
// the underlying array. The extra owner has no effect on the Arrow layout.
unsafe impl Array for PageMetadataOwner {
    fn as_any(&self) -> &dyn Any {
        self.array.as_any()
    }

    fn to_data(&self) -> ArrayData {
        self.array.to_data()
    }

    fn into_data(self) -> ArrayData {
        self.array.to_data()
    }

    fn data_type(&self) -> &DataType {
        self.array.data_type()
    }

    fn slice(&self, offset: usize, length: usize) -> ArrayRef {
        // A slice needs the decoded buffers, which own their own reservations.
        self.array.slice(offset, length)
    }

    fn len(&self) -> usize {
        self.array.len()
    }

    fn is_empty(&self) -> bool {
        self.array.is_empty()
    }

    fn offset(&self) -> usize {
        self.array.offset()
    }

    fn nulls(&self) -> Option<&NullBuffer> {
        self.array.nulls()
    }

    fn logical_nulls(&self) -> Option<NullBuffer> {
        self.array.logical_nulls()
    }

    fn get_buffer_memory_size(&self) -> usize {
        self.array.get_buffer_memory_size()
    }

    fn get_array_memory_size(&self) -> usize {
        size_of::<Self>() + self.array.get_array_memory_size()
    }
}

pub(super) fn workspace_overflow() -> Error {
    Error::backpressure("index page expansion workspace size overflows")
}

pub(super) struct PageExpansion {
    // Drop the temporary owners before releasing the workspace that sizes them.
    empty: Option<RecordBatch>,
    leases: Vec<Lease>,
    _scratch: Option<Lease>,
}

impl PageExpansion {
    pub(super) fn reserve(
        reader: &FileReader,
        schema: SchemaRef,
        requested: usize,
        unique_pages: usize,
        has_empty: bool,
    ) -> Result<Self> {
        let group_count = requested.div_ceil(PAGES_PER_RESERVATION);
        let source_count = unique_pages + usize::from(has_empty);
        let scratch_bytes = group_count
            .checked_mul(size_of::<Lease>())
            .and_then(|bytes| {
                bytes.checked_add(
                    source_count.min(PAGES_PER_RESERVATION) * size_of::<(usize, ArrayRef)>(),
                )
            })
            .ok_or_else(workspace_overflow)?;
        let scratch = reader.reserve_payload_workspace(scratch_bytes as u64)?;
        let mut leases = Vec::new();
        let mut empty_lease = None;
        let mut empty_scratch = None;
        if scratch.is_some() {
            if schema.fields().is_empty() {
                return Err(Error::invalid_input(
                    "index page expansion requires at least one output column",
                ));
            }
            let occurrence_bytes = schema
                .fields()
                .len()
                .checked_mul(size_of::<ArrayRef>())
                .and_then(|bytes| bytes.checked_add(size_of::<RecordBatch>()))
                .ok_or_else(workspace_overflow)?;
            let wrapper_bytes = size_of::<PageMetadataOwner>() + 2 * size_of::<usize>();
            leases.reserve_exact(group_count);
            for start in (0..requested).step_by(PAGES_PER_RESERVATION) {
                let rows = (requested - start).min(PAGES_PER_RESERVATION);
                let bytes = occurrence_bytes
                    .checked_mul(rows)
                    .and_then(|bytes| {
                        // Allow for the shared pool lease and the owners for
                        // the distinct source pages in this group.
                        bytes.checked_add(64 + rows.min(source_count) * wrapper_bytes)
                    })
                    .ok_or_else(workspace_overflow)?;
                leases.push(
                    reader
                        .reserve_payload_workspace(bytes as u64)?
                        .ok_or_else(|| Error::internal("page expansion lost its payload budget"))?,
                );
            }
            if has_empty {
                let workspace = batch_decode_workspace(
                    schema
                        .fields()
                        .iter()
                        .map(|field| field.data_type().clone()),
                )?;
                empty_scratch = reader.reserve_payload_workspace(workspace.scratch)?;
                empty_lease = reader.reserve_payload_workspace(workspace.retained)?;
            }
        }
        let empty = has_empty
            .then(|| retain_batch_reservation(RecordBatch::new_empty(schema), empty_lease))
            .transpose()?;
        drop(empty_scratch);
        Ok(Self {
            empty,
            leases,
            _scratch: scratch,
        })
    }

    pub(super) fn expand(
        self,
        requested: &[u64],
        unique: &[u64],
        batches: Vec<RecordBatch>,
    ) -> Result<Vec<RecordBatch>> {
        let mut output = Vec::with_capacity(requested.len());
        let mut owners = Vec::<(usize, ArrayRef)>::new();
        for (group, numbers) in requested.chunks(PAGES_PER_RESERVATION).enumerate() {
            owners.clear();
            let lease = self.leases.get(group);
            if lease.is_some() {
                owners.reserve_exact(
                    numbers
                        .len()
                        .min(unique.len() + usize::from(self.empty.is_some())),
                );
            }
            for number in numbers {
                let index = unique.binary_search(number).unwrap_or(unique.len());
                let page = batches.get(index).or(self.empty.as_ref()).ok_or_else(|| {
                    Error::internal(format!("batch {number} missing from index page request"))
                })?;
                let Some(lease) = lease else {
                    output.push(page.clone());
                    continue;
                };
                let owner = match owners.iter().find(|(source, _)| *source == index) {
                    Some((_, owner)) => owner.clone(),
                    None => {
                        let owner = Arc::new(PageMetadataOwner {
                            array: page.column(0).clone(),
                            _lease: lease.clone(),
                        }) as ArrayRef;
                        owners.push((index, owner.clone()));
                        owner
                    }
                };
                let mut columns = page.columns().to_vec();
                columns[0] = owner;
                let options = RecordBatchOptions::new().with_row_count(Some(page.num_rows()));
                output.push(RecordBatch::try_new_with_options(
                    page.schema(),
                    columns,
                    &options,
                )?);
            }
        }
        Ok(output)
    }
}
