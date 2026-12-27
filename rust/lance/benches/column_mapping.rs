// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Same-process alternating serial/parallel complete-batch column mapping.
//! cargo bench --profile release-with-debug -p lance --features update-join-bench \
//!   --bench column_mapping -- --rows 1000000 --repetitions 5

#![allow(clippy::print_stdout)]

use std::sync::Arc;
use std::time::Instant;

use arrow_array::{
    RecordBatch, RecordBatchIterator, UInt64Array, cast::AsArray, types::UInt64Type,
};
use arrow_schema::{DataType, Field, Schema};
use clap::Parser;
use lance::Dataset;
use lance::dataset::update_join_bench::map_fragment;
use lance::dataset::{BatchUDF, NewColumnTransform, WriteParams};
use lance_core::utils::tempfile::TempStrDir;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 1_000_000)]
    rows: usize,
    #[arg(long, default_value_t = 512)]
    rounds: usize,
    #[arg(long, default_value_t = 4096)]
    batch_size: u32,
    /// Compare the public SQL copy path with an inline UDF copy.
    #[arg(long)]
    sql_copy: bool,
    #[arg(long, default_value_t = 4)]
    concurrency: usize,
    #[arg(long, default_value_t = 5)]
    repetitions: usize,
    #[arg(long, hide = true)]
    bench: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.rows == 0 || args.concurrency == 0 || args.batch_size == 0 {
        return Err("rows, concurrency and batch-size must be positive".into());
    }
    if args.sql_copy && args.rounds != 0 {
        return Err("sql-copy requires rounds=0".into());
    }
    if args.sql_copy && args.concurrency == 1 {
        return Err("sql-copy requires concurrency greater than one to select both paths".into());
    }
    let runtime = tokio::runtime::Runtime::new()?;
    runtime.block_on(async {
        let directory = TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::UInt64, false)]));
        let input = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt64Array::from_iter_values(0..args.rows as u64))],
        )?;
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(input)], schema),
                directory.as_str(),
                Some(WriteParams {
                    max_rows_per_file: args.rows,
                    ..Default::default()
                }),
            )
            .await?,
        );
        let fragment = dataset.get_fragment(0).ok_or("missing fragment")?;
        let rounds = args.rounds;
        let mapper = Arc::new(move |batch: &RecordBatch| {
            let values = batch["id"]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .map(|&id| {
                    let mut value = id;
                    for _ in 0..rounds {
                        value = value
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        value ^= value >> 17;
                    }
                    value
                })
                .collect::<Vec<_>>();
            Ok(RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new("value", DataType::UInt64, false)])),
                vec![Arc::new(UInt64Array::from(values))],
            )?)
        });
        let mut expected = None;
        let mut sql_dataset = dataset.as_ref().clone();
        for repetition in 0..args.repetitions + 1 {
            let order = if repetition % 2 == 0 {
                [1, args.concurrency]
            } else {
                [args.concurrency, 1]
            };
            for concurrency in order {
                if args.sql_copy && sql_dataset.schema().field("value").is_some() {
                    sql_dataset.drop_columns(&["value"]).await?;
                }
                let start = Instant::now();
                let mode;
                let batch = if args.sql_copy {
                    let transform = if concurrency == 1 {
                        mode = "serial_udf";
                        let output_schema = Arc::new(Schema::new(vec![Field::new("value", DataType::UInt64, false)]));
                        let schema = output_schema.clone();
                        NewColumnTransform::BatchUDF(BatchUDF {
                            mapper: Box::new(move |batch| Ok(RecordBatch::try_new(schema.clone(), vec![batch["id"].clone()])?)),
                            output_schema,
                            result_checkpoint: None,
                        })
                    } else {
                        mode = "sql";
                        NewColumnTransform::SqlExpressions(vec![("value".into(), "id".into())])
                    };
                    sql_dataset.add_columns(transform, None, Some(args.batch_size)).await?;
                    let seconds = start.elapsed().as_secs_f64();
                    (sql_dataset.scan().try_into_batch().await?, seconds)
                } else {
                    mode = "batch_mapper";
                    let result = map_fragment(&fragment, mapper.clone(), args.batch_size, concurrency).await?;
                    let seconds = start.elapsed().as_secs_f64();
                    (result.scan().try_into_batch().await?, seconds)
                };
                let (batch, seconds) = batch;
                let values = batch["value"].as_primitive::<UInt64Type>().values();
                assert_eq!(values.len(), args.rows);
                let checksum = values
                    .iter()
                    .fold(0u64, |acc, &v| acc.wrapping_mul(31).wrapping_add(v));
                if let Some(expected) = expected {
                    assert_eq!(checksum, expected);
                } else {
                    expected = Some(checksum);
                }
                println!("{{\"mode\":\"{mode}\",\"concurrency\":{concurrency},\"repetition\":{repetition},\"warmup\":{},\"rows\":{},\"batch_size\":{},\"rounds\":{},\"seconds\":{seconds},\"checksum\":{checksum}}}", repetition == 0, args.rows, args.batch_size, args.rounds);
            }
        }
        Ok::<_, Box<dyn std::error::Error>>(())
    })
}
