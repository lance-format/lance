// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Admitted single-batch sorting, with independently owned copied output.

use std::sync::Arc;

use arrow_array::{RecordBatch, make_array};
use arrow_ord::sort::sort_to_indices;
use arrow_schema::{SchemaRef, SortOptions};
use arrow_select::take::take;
use lance_core::{
    Error, Result,
    utils::{
        memory::MemoryReserver,
        tokio::{MemoryOwned, ResourceCpuTask},
    },
};

use super::{resident_batch_bytes, validate_copy_schema, visible_array_bytes};

/// Prepare a lazy sort of one accounted flat batch by a named column.
///
/// Arrow's ordering, including IEEE totalOrder for floats, applies. This sorts
/// one batch only; globally sorting a stream requires an external run/merge
/// stage. Schema and input backing must already be accounted. Copies receive
/// their own reservation, so completed output does not retain the input peak.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::RecordBatch;
/// # use arrow_schema::{SchemaRef, SortOptions};
/// # use lance_core::{Result, utils::{memory::MemoryReserver, tokio::MemoryOwned}};
/// # use lance_encoding::utils::batch::sort_batch_with_resources;
/// # async fn example(pool: Arc<dyn MemoryReserver>, schema: Arc<MemoryOwned<SchemaRef>>,
/// # input: MemoryOwned<RecordBatch>) -> Result<()> {
/// let sorted = sort_batch_with_resources(pool, schema, input, "value",
///     SortOptions { descending: false, nulls_first: true })?.await?;
/// let _batch = sorted.value();
/// # Ok(())
/// # }
/// ```
pub fn sort_batch_with_resources(
    pool: Arc<dyn MemoryReserver>,
    schema: Arc<MemoryOwned<SchemaRef>>,
    input: MemoryOwned<RecordBatch>,
    column: &str,
    options: SortOptions,
) -> Result<ResourceCpuTask<RecordBatch>> {
    validate_copy_schema(schema.value())?;
    if input.value().schema().as_ref() != schema.value().as_ref() {
        return Err(Error::invalid_input(
            "resource sort input schema differs from declared schema",
        ));
    }
    let column_index = schema.value().index_of(column)?;
    let rows = input.value().num_rows();
    u32::try_from(rows).map_err(|_| {
        Error::invalid_input(format!(
            "resource sort num_rows={rows} exceeds UInt32 sort indices",
        ))
    })?;
    let visible_bytes = input
        .value()
        .columns()
        .iter()
        .try_fold(0_usize, |bytes, array| {
            bytes
                .checked_add(visible_array_bytes(array, 0, array.len())?)
                .ok_or_else(|| Error::invalid_input("resource sort visible input size overflow"))
        })?;
    // Arrow partitions valid/null indices and constructs typed value/index
    // pairs (up to a 64-byte tuple for Decimal256), plus the final permutation.
    // Take then builds copied output buffers with geometric capacity growth.
    let output_bytes = visible_bytes
        .checked_mul(8)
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
        .ok_or_else(|| Error::invalid_input("resource sort workspace size overflow"))?;
    let output = MemoryOwned::<Option<Result<RecordBatch>>>::try_new(
        pool.as_ref(),
        "sorted batch output",
        output_bytes,
        || Ok(None),
    )?
    .with_owner(schema.clone())?;
    let input = Arc::new(input);
    let sort_input = input.clone();
    let task = output.into_cpu_task(pool, "sort batch", 4096, input, move |_| {
        Ok(sort_batch(
            &schema,
            sort_input.value(),
            column_index,
            options,
        ))
    })?;
    Ok(Box::pin(async move {
        let output = task.await?;
        let mut output = output.try_map(|result| result)?;
        let resident = resident_batch_bytes(output.value())?;
        if resident < output_bytes {
            output.try_shrink_workspace(resident)?;
        }
        Ok(output)
    }))
}

fn sort_batch(
    schema: &MemoryOwned<SchemaRef>,
    input: &RecordBatch,
    column: usize,
    options: SortOptions,
) -> Result<RecordBatch> {
    let indices = sort_to_indices(input.column(column).as_ref(), Some(options), None)?;
    let arrays = input
        .columns()
        .iter()
        .zip(schema.value().fields())
        .map(|(array, field)| {
            let copied = take(array.as_ref(), &indices, None)?;
            // Retain datatype metadata from the declared schema instead of from a
            // source array whose buffers and reservation are about to be released.
            let data = copied
                .to_data()
                .into_builder()
                .data_type(field.data_type().clone())
                .build()?;
            Ok(make_array(data))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(schema.value().clone(), arrays)?)
}
