// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Alternate serial/parallel production index probes in the same process.
//! cargo bench --profile release-with-debug -p lance --features update-join-bench \
//!   --bench index_probes -- --rows 1000000 --repetitions 5

#![allow(clippy::print_stdout)]

use std::sync::Arc;
use std::time::Instant;

use arrow_array::{
    RecordBatch, RecordBatchIterator, UInt64Array, cast::AsArray, types::UInt64Type,
};
use arrow_schema::{DataType, Field, Schema};
use clap::Parser;
use datafusion::execution::context::SessionContext;
use datafusion::physical_plan::{ExecutionPlan, stream::RecordBatchStreamAdapter};
use futures::TryStreamExt;
use lance::Dataset;
use lance::dataset::WriteParams;
use lance::index::DatasetIndexExt;
use lance::io::exec::scalar_index::MapIndexExec;
use lance_core::{ROW_ID, utils::tempfile::TempStrDir};
use lance_datafusion::exec::OneShotExec;
use lance_index::{IndexType, scalar::ScalarIndexParams};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 1_000_000)]
    rows: usize,
    #[arg(long, default_value_t = 4)]
    concurrency: usize,
    /// Input rows per probe batch; use 1 for individual indexed point lookups.
    #[arg(long, default_value_t = 4096)]
    batch_size: usize,
    #[arg(long, default_value_t = 5)]
    repetitions: usize,
    #[arg(long, hide = true)]
    bench: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.rows == 0 || args.concurrency == 0 || args.batch_size == 0 {
        return Err("rows, concurrency and batch_size must be positive".into());
    }
    tokio::runtime::Runtime::new()?.block_on(async {
        let directory = TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![Field::new("key", DataType::UInt64, false)]));
        let target = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt64Array::from_iter_values(0..args.rows as u64))],
        )?;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(target)], schema.clone()),
            directory.as_str(),
            Some(WriteParams {
                max_rows_per_file: args.rows,
                ..Default::default()
            }),
        )
        .await?;
        dataset
            .create_index(
                &["key"],
                IndexType::BTree,
                Some("key_idx".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await?;
        let dataset = Arc::new(dataset);
        let context = SessionContext::new();
        for repetition in 0..args.repetitions + 1 {
            let order = if repetition % 2 == 0 {
                [1, args.concurrency]
            } else {
                [args.concurrency, 1]
            };
            for concurrency in order {
                let batches = (0..args.rows)
                    .step_by(args.batch_size)
                    .map(|start| {
                        let end = start.saturating_add(args.batch_size).min(args.rows);
                        RecordBatch::try_new(
                            schema.clone(),
                            vec![Arc::new(UInt64Array::from_iter_values(start as u64..end as u64))],
                        )
                        .map_err(datafusion::error::DataFusionError::from)
                    })
                    .collect::<Vec<_>>();
                let input = Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
                    schema.clone(),
                    futures::stream::iter(batches),
                ))));
                let plan = MapIndexExec::new(dataset.clone(), "key".into(), "key_idx".into(), input)
                    .with_probe_concurrency(concurrency)?;
                let start = Instant::now();
                let mut output = plan.execute(0, context.task_ctx())?;
                let (mut rows, mut checksum) = (0usize, 0u64);
                while let Some(batch) = output.try_next().await? {
                    let values = batch[ROW_ID].as_primitive::<UInt64Type>().values();
                    rows += values.len();
                    for &value in values {
                        checksum = checksum.wrapping_add(value);
                    }
                }
                let seconds = start.elapsed().as_secs_f64();
                assert_eq!(rows, args.rows);
                assert_eq!(checksum, (args.rows as u64).wrapping_mul(args.rows as u64 - 1) / 2);
                println!("{{\"concurrency\":{concurrency},\"batch_size\":{},\"repetition\":{repetition},\"warmup\":{},\"rows\":{rows},\"seconds\":{seconds},\"checksum\":{checksum}}}", args.batch_size, repetition == 0);
            }
        }
        Ok::<_, Box<dyn std::error::Error>>(())
    })
}
