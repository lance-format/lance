// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Sequential two-way run merging with two retained frame cursors.

use std::sync::Arc;

use arrow_array::{RecordBatch, make_array};
use arrow_ord::ord::make_comparator;
use arrow_schema::{SchemaRef, SortOptions};
use arrow_select::interleave::interleave;
use lance_core::{
    Error, Result,
    utils::{memory::MemoryReserver, tokio::MemoryOwned},
};

use lance_encoding::utils::batch::visible_batch_bytes;

use super::{
    BatchSpill, BatchSpillReader, BatchSpillWriter, batch_backing_bytes, resident_batch_bytes,
    retention_capacity,
};

struct Cursor {
    batch: Arc<MemoryOwned<RecordBatch>>,
    position: usize,
    _control: Box<dyn Send + Sync>,
}

async fn advance_cursor(
    reader: &mut BatchSpillReader,
    cursor: &mut Option<Cursor>,
    pool: &dyn MemoryReserver,
) -> Result<()> {
    if cursor
        .as_ref()
        .is_some_and(|cursor| cursor.position < cursor.batch.value().num_rows())
    {
        return Ok(());
    }
    // Release the exhausted frame before admitting its replacement. Zero-row
    // frames are valid scratch, but do not need a retained merge cursor.
    *cursor = None;
    while let Some(batch) = reader.next_batch().await? {
        if batch.value().num_rows() == 0 {
            continue;
        }
        let control = pool.reserve("sort merge cursor", 1024)?;
        *cursor = Some(Cursor {
            batch: Arc::new(batch),
            position: 0,
            _control: control,
        });
        break;
    }
    Ok(())
}

struct MergeOutput {
    batch: RecordBatch,
    left_used: usize,
    right_used: usize,
}

/// Merge two globally sorted runs using the same operation resources.
///
/// Both runs must already be sorted by `column` with `options`. Output is
/// another sorted run in the shared scratch store. The configured disk quota
/// covers retained input runs and new output simultaneously. At most two input
/// frames participate in each row-copy task; a frame boundary may flush fewer
/// than `output_rows` rows. Inputs and output remain owned through cancellation.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_schema::SortOptions;
/// # use lance_core::Result;
/// # use lance_index::scalar::sort::{BatchSpill, merge_batch_spills};
/// async fn merge(left: Arc<BatchSpill>, right: Arc<BatchSpill>) -> Result<BatchSpill> {
///     merge_batch_spills(left, right, "value", SortOptions::default(), 1024).await
/// }
/// ```
pub async fn merge_batch_spills(
    left: Arc<BatchSpill>,
    right: Arc<BatchSpill>,
    column: &str,
    options: SortOptions,
    output_rows: usize,
) -> Result<BatchSpill> {
    if output_rows == 0 || u32::try_from(output_rows).is_err() {
        return Err(Error::invalid_input(format!(
            "sort merge output_rows={output_rows} must be positive and fit UInt32",
        )));
    }
    if !Arc::ptr_eq(&left.resources, &right.resources)
        || left.schema.value() != right.schema.value()
    {
        return Err(Error::invalid_input(
            "sort merge inputs must share one operation and schema",
        ));
    }
    let schema = left.schema.clone();
    let column_index = schema.value().index_of(column)?;
    let resources = left.resources.clone();
    let pool = resources.scratch_memory_pool();
    // Keep frames small enough that two decoders and serialization can coexist.
    let byte_target = (retention_capacity(&resources)?.0 / 256).max(1);
    let _state = pool.reserve("sort merge driver", 16384)?;
    let mut left_reader = left.reader().await?;
    let mut right_reader = right.reader().await?;
    let mut writer = BatchSpillWriter::try_new(schema.clone(), resources).await?;
    let mut left_cursor: Option<Cursor> = None;
    let mut right_cursor: Option<Cursor> = None;
    loop {
        advance_cursor(&mut left_reader, &mut left_cursor, pool.as_ref()).await?;
        advance_cursor(&mut right_reader, &mut right_cursor, pool.as_ref()).await?;
        if left_cursor.is_none() && right_cursor.is_none() {
            break;
        }
        let left_input = left_cursor
            .as_ref()
            .or(right_cursor.as_ref())
            .ok_or_else(|| Error::internal("sort merge has no input frame"))?;
        let right_input = right_cursor
            .as_ref()
            .or(left_cursor.as_ref())
            .ok_or_else(|| Error::internal("sort merge has no input frame"))?;
        let remaining = left_cursor
            .as_ref()
            .map_or(0, |cursor| {
                cursor.batch.value().num_rows() - cursor.position
            })
            .checked_add(right_cursor.as_ref().map_or(0, |cursor| {
                cursor.batch.value().num_rows() - cursor.position
            }))
            .ok_or_else(|| Error::invalid_input("sort merge remaining row count overflow"))?;
        let rows = output_rows.min(remaining);
        let backing = batch_backing_bytes(left_input.batch.value())?
            .checked_add(batch_backing_bytes(right_input.batch.value())?)
            .and_then(|bytes| bytes.checked_mul(4))
            .and_then(|bytes| {
                rows.checked_mul(128)
                    .and_then(|indices| bytes.checked_add(indices))
            })
            .and_then(|bytes| {
                schema
                    .value()
                    .fields()
                    .len()
                    .checked_mul(8192)
                    .and_then(|columns| bytes.checked_add(columns))
            })
            .and_then(|bytes| bytes.checked_add(16384))
            .ok_or_else(|| Error::invalid_input("sort merge copied output workspace overflow"))?;
        let output = MemoryOwned::<Option<Result<MergeOutput>>>::try_new(
            pool.as_ref(),
            "sort merge copied output",
            backing,
            || Ok(None),
        )?
        .with_owner(schema.clone())?;
        let inputs = Arc::new(
            MemoryOwned::try_new(pool.as_ref(), "sort merge input descriptors", 8192, || {
                Ok([left_input.batch.clone(), right_input.batch.clone()])
            })?
            .with_owner(schema.clone())?,
        );
        let left_start = left_cursor.as_ref().map(|cursor| cursor.position);
        let right_start = right_cursor.as_ref().map(|cursor| cursor.position);
        let merge_input = inputs.clone();
        let merge_schema = schema.clone();
        let output = output
            .into_cpu_task(
                pool.clone(),
                "sort merge row copy",
                4096,
                inputs,
                move |_| {
                    Ok(copy_rows(
                        &merge_schema,
                        merge_input.value(),
                        left_start,
                        right_start,
                        column_index,
                        options,
                        (rows, byte_target),
                    ))
                },
            )?
            .await?;
        let mut output = output.try_map(|result| result)?;
        let resident = resident_batch_bytes(&output.value().batch)?;
        output.try_shrink_workspace(resident)?;
        if let Some(cursor) = &mut left_cursor {
            cursor.position = cursor
                .position
                .checked_add(output.value().left_used)
                .ok_or_else(|| Error::invalid_input("sort merge left cursor overflow"))?;
        }
        if let Some(cursor) = &mut right_cursor {
            cursor.position = cursor
                .position
                .checked_add(output.value().right_used)
                .ok_or_else(|| Error::invalid_input("sort merge right cursor overflow"))?;
        }
        let batch = output.try_map(|output| Ok(output.batch))?;
        // Exhausted input frames need not coexist with output serialization.
        if left_cursor
            .as_ref()
            .is_some_and(|cursor| cursor.position == cursor.batch.value().num_rows())
        {
            left_cursor = None;
        }
        if right_cursor
            .as_ref()
            .is_some_and(|cursor| cursor.position == cursor.batch.value().num_rows())
        {
            right_cursor = None;
        }
        writer.append(batch).await?;
    }
    writer.finish().await
}

fn copy_rows(
    schema: &MemoryOwned<SchemaRef>,
    inputs: &[Arc<MemoryOwned<RecordBatch>>; 2],
    left_start: Option<usize>,
    right_start: Option<usize>,
    column: usize,
    options: SortOptions,
    target: (usize, usize),
) -> Result<MergeOutput> {
    let (rows, byte_target) = target;
    let column_name = schema.value().field(column).name();
    let left = inputs[0].value();
    let right = inputs[1].value();
    let left_values = left
        .column_by_name(column_name)
        .ok_or_else(|| Error::invalid_input("sort merge left frame is missing its key column"))?;
    let right_values = right
        .column_by_name(column_name)
        .ok_or_else(|| Error::invalid_input("sort merge right frame is missing its key column"))?;
    let compare = make_comparator(left_values.as_ref(), right_values.as_ref(), options)?;
    let mut left_position = left_start.unwrap_or(0);
    let mut right_position = right_start.unwrap_or(0);
    let left_end = if left_start.is_some() {
        left.num_rows()
    } else {
        0
    };
    let right_end = if right_start.is_some() {
        right.num_rows()
    } else {
        0
    };
    let mut selections = Vec::with_capacity(rows);
    let mut selected_bytes = 0_usize;
    for _ in 0..rows {
        let use_left = if left_position >= left_end {
            false
        } else if right_position >= right_end {
            true
        } else {
            compare(left_position, right_position).is_le()
        };
        let (selected, position) = if use_left {
            (left, left_position)
        } else {
            (right, right_position)
        };
        let next_bytes = selected_bytes
            .checked_add(visible_batch_bytes(selected, position, 1)?)
            .ok_or_else(|| Error::invalid_input("sort merge selected byte count overflow"))?;
        if !selections.is_empty() && next_bytes > byte_target {
            break;
        }
        selected_bytes = next_bytes;
        if use_left {
            selections.push((0, left_position));
            left_position = left_position.checked_add(1).ok_or_else(|| {
                Error::invalid_input("sort merge selected left position overflow")
            })?;
            if left_position == left_end {
                break;
            }
        } else {
            selections.push((1, right_position));
            right_position = right_position.checked_add(1).ok_or_else(|| {
                Error::invalid_input("sort merge selected right position overflow")
            })?;
            if right_position == right_end {
                break;
            }
        }
    }
    if selections.is_empty() {
        return Err(Error::internal(
            "sort merge selected no rows from nonempty input frames",
        ));
    }
    let arrays = schema
        .value()
        .fields()
        .iter()
        .map(|field| {
            let left = left
                .column_by_name(field.name())
                .ok_or_else(|| Error::invalid_input("sort merge left frame schema mismatch"))?;
            let right = right
                .column_by_name(field.name())
                .ok_or_else(|| Error::invalid_input("sort merge right frame schema mismatch"))?;
            let copied = interleave(&[left.as_ref(), right.as_ref()], &selections)?;
            let data = copied
                .to_data()
                .into_builder()
                .data_type(field.data_type().clone())
                .build()?;
            Ok(make_array(data))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(MergeOutput {
        batch: RecordBatch::try_new(schema.value().clone(), arrays)?,
        left_used: left_position - left_start.unwrap_or(0),
        right_used: right_position - right_start.unwrap_or(0),
    })
}
