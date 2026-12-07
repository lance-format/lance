// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compare identity clustering pruning on and off on one local Lance snapshot.
//!
//! Run with `cargo run --profile release-with-debug -p lance --example clustering_pruning_ab`.
//! Standard output contains one JSON object per line.

use std::collections::{BTreeMap, HashSet};
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int64Type};
use arrow_array::{
    FixedSizeListArray, Float32Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use clap::Parser;
use lance::dataset::scanner::ExprFilter;
use lance::dataset::{WriteMode, WriteParams};
use lance::{Dataset, Error, Result};
use lance_io::object_store::ObjectStore;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use serde_json::json;

const DAYS: usize = 28;
const VECTOR_DIMENSION: usize = 32;
const SEED: u64 = 42;
const TOP_K: usize = 10;

#[derive(Parser)]
#[command(about = "Benchmark identity clustering pruning on one local snapshot")]
struct Args {
    #[arg(long, default_value_t = 8192, value_parser = clap::value_parser!(u32).range(64..=32768))]
    rows_per_day: u32,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=100))]
    warmup: u32,
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(2..=1000))]
    iterations: u32,
}

struct Case {
    name: &'static str,
    predicate: &'static str,
    expected_candidates: usize,
    vector_prefilter: bool,
}

const CASES: &[Case] = &[
    Case {
        name: "equality",
        predicate: "dt = '2026-01-15'",
        expected_candidates: 1,
        vector_prefilter: false,
    },
    Case {
        name: "in",
        predicate: "dt IN ('2026-01-03', '2026-01-09', '2026-01-15', '2026-01-21')",
        expected_candidates: 4,
        vector_prefilter: false,
    },
    Case {
        name: "range",
        predicate: "dt >= '2026-01-15' AND dt < '2026-01-19'",
        expected_candidates: 4,
        vector_prefilter: false,
    },
    Case {
        name: "or_fallback",
        predicate: "dt = '2026-01-15' OR document_id = 0",
        expected_candidates: DAYS,
        vector_prefilter: false,
    },
    Case {
        name: "vector_prefilter",
        predicate: "dt >= '2026-01-15' AND dt < '2026-01-19' AND quality >= 0.8",
        expected_candidates: 4,
        vector_prefilter: true,
    },
];

async fn create_dataset(uri: &str, rows_per_day: usize) -> Result<Dataset> {
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("document_id", DataType::Int64, false),
        Field::new("dt", DataType::Utf8, false),
        Field::new("quality", DataType::Float32, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(item.clone(), VECTOR_DIMENSION as i32),
            false,
        ),
    ]));

    let empty = RecordBatchIterator::new(std::iter::empty(), schema.clone());
    let mut dataset = Dataset::write(empty, uri, None).await?;
    let field_id = dataset
        .schema()
        .field("dt")
        .ok_or_else(|| Error::internal("missing generated dt field"))?
        .id;
    dataset
        .enable_identity_clustering(field_id, BTreeMap::new(), true)
        .await?;

    let mut rng = SmallRng::seed_from_u64(SEED);
    let batch_schema = schema.clone();
    let batches = (0..DAYS).map(move |day| {
        let date = format!("2026-01-{:02}", day + 1);
        let first_id = (day * rows_per_day) as i64;
        let ids = Int64Array::from_iter_values(first_id..first_id + rows_per_day as i64);
        let dates = StringArray::from_iter_values(std::iter::repeat_n(date.as_str(), rows_per_day));
        let quality =
            Float32Array::from_iter_values((0..rows_per_day).map(|row| (row % 10) as f32 / 10.0));
        let vectors = Float32Array::from_iter_values(
            (0..rows_per_day * VECTOR_DIMENSION).map(|_| rng.random::<f32>()),
        );
        let embedding = FixedSizeListArray::try_new(
            item.clone(),
            VECTOR_DIMENSION as i32,
            Arc::new(vectors),
            None,
        )?;
        RecordBatch::try_new(
            batch_schema.clone(),
            vec![
                Arc::new(ids),
                Arc::new(dates),
                Arc::new(quality),
                Arc::new(embedding),
            ],
        )
    });
    dataset
        .append(
            RecordBatchIterator::new(batches, schema),
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: rows_per_day,
                max_rows_per_group: rows_per_day,
                ..Default::default()
            }),
        )
        .await?;
    Ok(dataset)
}

#[derive(Clone, Copy, Serialize)]
struct Measurement {
    elapsed_ns: u64,
    read_requests: u64,
    read_bytes: u64,
    data_files_read: usize,
    rows: usize,
}

fn result_rows(batch: &RecordBatch, vector_prefilter: bool) -> Result<Vec<(i64, Option<u32>)>> {
    let ids = batch
        .column_by_name("document_id")
        .ok_or_else(|| Error::internal("query did not return document_id"))?
        .as_primitive::<Int64Type>();
    let distances = batch
        .column_by_name("_distance")
        .map(|distance| distance.as_primitive::<Float32Type>());
    if vector_prefilter && distances.is_none() {
        return Err(Error::internal("vector query did not return _distance"));
    }
    let mut rows: Vec<_> = ids
        .values()
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, distances.map(|distances| distances.value(i).to_bits())))
        .collect();
    rows.sort_unstable();
    Ok(rows)
}

fn percentile(values: impl Iterator<Item = u64>, percent: usize) -> u64 {
    let mut sorted: Vec<_> = values.collect();
    sorted.sort_unstable();
    sorted[(sorted.len() * percent).div_ceil(100) - 1]
}

async fn run_case(
    output: &mut impl Write,
    args: &Args,
    dataset: &Dataset,
    store: &ObjectStore,
    case: &Case,
) -> Result<()> {
    let fragments = dataset.fragments();
    let available_files: HashSet<_> = fragments
        .iter()
        .flat_map(|fragment| fragment.files.iter().map(|file| file.path.as_str()))
        .collect();
    let pruned_candidates = dataset
        .candidate_fragment_ids(ExprFilter::Sql(case.predicate.into()))
        .await?
        .len() as usize;
    if pruned_candidates != case.expected_candidates {
        return Err(Error::internal(format!(
            "{}: expected {} candidate fragments, found {pruned_candidates}",
            case.name, case.expected_candidates,
        )));
    }
    // The fixture has no other indices and each mode sees the full snapshot.
    let candidates = [fragments.len(), pruned_candidates];
    let query = Float32Array::from(vec![0.5; VECTOR_DIMENSION]);
    let mut samples = [Vec::new(), Vec::new()];
    let mut expected = None;
    for round in 0..args.warmup + args.iterations {
        let order = if round % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        for enabled in order {
            let index = usize::from(enabled);
            store.io_stats_incremental();
            let start = Instant::now();
            let mut scan = dataset.scan();
            scan.project(&["document_id"])?
                .filter(case.predicate)?
                .use_clustering_pruning(enabled);
            if case.vector_prefilter {
                scan.nearest("embedding", &query, TOP_K)?.prefilter(true);
            }
            let batch = scan.try_into_batch().await?;
            let elapsed_ns = start.elapsed().as_nanos() as u64;
            let stats = store.io_stats_incremental();
            let rows = result_rows(&batch, case.vector_prefilter)?;
            if rows.is_empty() || (case.vector_prefilter && rows.len() != TOP_K) {
                return Err(Error::internal(format!(
                    "{}: unexpected query result size {}",
                    case.name,
                    rows.len()
                )));
            }
            if let Some(expected) = &expected {
                if *expected != rows {
                    return Err(Error::internal(format!(
                        "{}: result changed in round {round}, pruning={enabled}",
                        case.name,
                    )));
                }
            } else {
                expected = Some(rows);
            }
            if round >= args.warmup {
                let data_files_read = stats
                    .requests
                    .iter()
                    .filter_map(|request| request.path.filename())
                    .filter(|name| available_files.contains(name))
                    .collect::<HashSet<_>>()
                    .len();
                let sample = Measurement {
                    elapsed_ns,
                    read_requests: stats.read_iops,
                    read_bytes: stats.read_bytes,
                    data_files_read,
                    rows: batch.num_rows(),
                };
                writeln!(
                    output,
                    "{}",
                    json!({
                        "kind": "sample", "case": case.name, "iteration": round - args.warmup,
                        "pruning": enabled, "candidates": candidates[index], "measurement": sample,
                    })
                )?;
                samples[index].push(sample);
            }
        }
    }

    for (index, trials) in samples.iter().enumerate() {
        writeln!(
            output,
            "{}",
            json!({
                "kind": "summary", "case": case.name, "predicate": case.predicate,
                "pruning": index == 1, "iterations": trials.len(),
                "candidates": candidates[index], "results_equal": true, "rows": trials[0].rows,
                "data_files_read_p50": percentile(trials.iter().map(|s| s.data_files_read as u64), 50),
                "read_requests_p50": percentile(trials.iter().map(|s| s.read_requests), 50),
                "read_bytes_p50": percentile(trials.iter().map(|s| s.read_bytes), 50),
                "elapsed_ns_p50": percentile(trials.iter().map(|s| s.elapsed_ns), 50),
                "elapsed_ns_p95": percentile(trials.iter().map(|s| s.elapsed_ns), 95),
            })
        )?;
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let temp = tempfile::tempdir()?;
    let uri = temp.path().join("dates.lance");
    let uri = uri
        .to_str()
        .ok_or_else(|| Error::invalid_input("non-UTF-8 temporary path"))?;
    let dataset = create_dataset(uri, args.rows_per_day as usize).await?;
    if dataset.fragments().len() != DAYS {
        return Err(Error::internal(format!(
            "expected one fragment per day ({DAYS}), found {}",
            dataset.fragments().len(),
        )));
    }

    let store = dataset.object_store(None).await?;
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(
        output,
        "{}",
        json!({
            "kind": "config", "snapshot": dataset.version_id(), "days": DAYS,
            "fragments": dataset.fragments().len(), "rows_per_day": args.rows_per_day,
            "rows": DAYS * args.rows_per_day as usize, "vector_dimension": VECTOR_DIMENSION,
            "seed": SEED, "warmup": args.warmup, "iterations": args.iterations,
        })
    )?;
    for case in CASES {
        run_case(&mut output, &args, &dataset, &store, case).await?;
    }
    output.flush()?;
    Ok(())
}
