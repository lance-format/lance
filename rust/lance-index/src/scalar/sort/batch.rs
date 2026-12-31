// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! DataFusion batch sorting under an admitted, independently retained workspace.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{SchemaRef, SortOptions};
use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr, expressions::Column};
use datafusion_physical_plan::sorts::sort::sort_batch;
use lance_core::{
    Error, Result,
    utils::tokio::{MemoryOwned, ResourceCpuTask},
};

use super::{batch_backing_bytes, resident_batch_bytes};
use crate::resources::IndexBuildResources;

pub(super) fn sort_with_resources(
    input: MemoryOwned<RecordBatch>,
    schema: Arc<MemoryOwned<SchemaRef>>,
    resources: &IndexBuildResources,
    column: &str,
    options: SortOptions,
) -> Result<ResourceCpuTask<RecordBatch>> {
    if input.value().schema().as_ref() != schema.value().as_ref() {
        return Err(Error::invalid_input(
            "scalar sort input schema differs from its accounted schema",
        ));
    }
    let index = schema.value().index_of(column)?;
    let rows = input.value().num_rows();
    u32::try_from(rows).map_err(|_| {
        Error::invalid_input(format!(
            "scalar sort num_rows={rows} exceeds UInt32 sort indices"
        ))
    })?;
    // DataFusion evaluates one column, lexsorts its indices and takes copied
    // output columns. Include tuple/permutation storage, output growth and the
    // temporary column expression; source backing remains independently owned.
    let workspace = batch_backing_bytes(input.value())?
        .checked_mul(16)
        .and_then(|bytes| {
            rows.checked_mul(256)
                .and_then(|rows| bytes.checked_add(rows))
        })
        .and_then(|bytes| {
            schema
                .value()
                .fields()
                .len()
                .checked_mul(32768)
                .and_then(|columns| bytes.checked_add(columns))
        })
        .and_then(|bytes| {
            column
                .len()
                .checked_mul(2)
                .and_then(|name| bytes.checked_add(name))
        })
        .and_then(|bytes| bytes.checked_add(131072))
        .ok_or_else(|| Error::invalid_input("DataFusion scalar sort workspace overflow"))?;
    let pool = resources.scratch_memory_pool();
    let output = MemoryOwned::<Option<Result<RecordBatch>>>::try_new(
        pool.as_ref(),
        "DataFusion scalar sort output",
        workspace,
        || Ok(None),
    )?
    .with_owner(schema)?;
    let column = column.to_owned();
    let input = Arc::new(input);
    let sort_input = input.clone();
    let task = output.into_cpu_task(pool, "DataFusion scalar sort", 4096, input, move |_| {
        let ordering = LexOrdering::new(vec![PhysicalSortExpr {
            expr: Arc::new(Column::new(&column, index)),
            options,
        }])
        .ok_or_else(|| Error::internal("scalar sort ordering unexpectedly empty"))?;
        Ok(sort_batch(sort_input.value(), &ordering, None).map_err(Error::from))
    })?;
    Ok(Box::pin(async move {
        let mut output = task.await?.try_map(|result| result)?;
        let resident = resident_batch_bytes(output.value())?;
        output.try_shrink_workspace(resident)?;
        Ok(output)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::IndexBuildOptions;
    use arrow_array::{
        Float64Array, UInt64Array,
        cast::AsArray,
        types::{Float64Type, UInt64Type},
    };
    use arrow_schema::{DataType, Field, Schema};
    use lance_io::spill::LocalSpillStore;
    use rstest::rstest;

    #[rstest]
    #[tokio::test]
    async fn resource_datafusion_sort_total_order(
        #[values(false, true)] descending: bool,
        #[values(false, true)] nulls_first: bool,
    ) {
        let values = vec![
            None,
            Some(f64::NAN),
            Some(-0.0),
            Some(0.0),
            Some(f64::NEG_INFINITY),
            Some(f64::INFINITY),
            Some(f64::from_bits(0xfff8000000000001)),
            Some(-1.0),
        ];
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions {
                memory_limit_bytes: Some(8 * 1024 * 1024),
                ..Default::default()
            },
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap();
        let pool = resources.memory_pool().clone();
        let callback = resources.scratch_memory_pool();
        let schema = Arc::new(
            MemoryOwned::try_new(callback.as_ref(), "schema", 8192, || {
                Ok(Arc::new(Schema::new(vec![
                    Field::new("value", DataType::Float64, true),
                    Field::new("id", DataType::UInt64, false),
                ])))
            })
            .unwrap(),
        );
        let input = MemoryOwned::try_new(callback.as_ref(), "input", 8192, || {
            Ok(RecordBatch::try_new(
                schema.value().clone(),
                vec![
                    Arc::new(Float64Array::from(values.clone())),
                    Arc::new(UInt64Array::from((0..8).collect::<Vec<u64>>())),
                ],
            )?)
        })
        .unwrap();
        let output = sort_with_resources(
            input,
            schema.clone(),
            &resources,
            "value",
            SortOptions {
                descending,
                nulls_first,
            },
        )
        .unwrap()
        .await
        .unwrap();
        let mut expected = vec![6_u64, 4, 7, 2, 3, 5, 1];
        if descending {
            expected.reverse();
        }
        if nulls_first {
            expected.insert(0, 0);
        } else {
            expected.push(0);
        }
        assert_eq!(
            output.value()["id"]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            expected.as_slice()
        );
        let actual = output.value()["value"].as_primitive::<Float64Type>();
        for (row, id) in expected.into_iter().enumerate() {
            match values[id as usize] {
                Some(value) => assert_eq!(actual.value(row).to_bits(), value.to_bits()),
                None => assert!(arrow_array::Array::is_null(actual, row)),
            }
        }
        drop(output);
        drop(schema);
        drop(callback);
        drop(resources);
        assert_eq!(pool.reserved(), 0);
    }
}
