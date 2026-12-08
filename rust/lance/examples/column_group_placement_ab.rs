// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compare column-group placement with co-located files on local storage.
//!
//! Run with
//! `cargo run --locked --profile release-with-debug -p lance --example column_group_placement_ab`.
//! Standard output contains one JSON object per line.

use std::collections::{HashMap, HashSet};
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

use arrow_array::{BinaryArray, Int64Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema};
use clap::Parser;
use lance::dataset::{WriteMode, WriteParams};
use lance::{Dataset, Error, Result};
use lance_io::object_store::ObjectStore;
use lance_table::format::{BasePath, ColumnGroupSpec};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use serde_json::json;

const HOT_BASE: u32 = 1;
const COLD_BASE: u32 = 2;
const SEED: u64 = 42;
const PROJECTIONS: &[(&str, &[&str])] = &[
    ("hot_only", &["document_id", "score"]),
    ("with_payload", &["document_id", "score", "payload"]),
];

#[derive(Parser)]
#[command(about = "Benchmark local hot and cold column-group placement")]
struct Args {
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..=32))]
    fragments: u32,
    #[arg(long, default_value_t = 2048, value_parser = clap::value_parser!(u32).range(64..=8192))]
    rows_per_fragment: u32,
    #[arg(long, default_value_t = 2048, value_parser = clap::value_parser!(u32).range(64..=4096))]
    payload_bytes: u32,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=100))]
    warmup: u32,
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(2..=1000))]
    iterations: u32,
}

struct DataFile {
    fragment: u64,
    base_id: u32,
    size: u64,
}

struct Layout {
    name: &'static str,
    dataset: Dataset,
    stores: Vec<Arc<ObjectStore>>,
    files: HashMap<String, DataFile>,
}

async fn write_layout(
    name: &'static str,
    uri: &str,
    bases: &[BasePath],
    schema: Arc<Schema>,
    batches: Vec<RecordBatch>,
    rows_per_fragment: usize,
    is_split: bool,
) -> Result<Layout> {
    let empty = RecordBatchIterator::new(std::iter::empty(), schema.clone());
    let mut dataset = Dataset::write(
        empty,
        uri,
        Some(WriteParams {
            initial_bases: Some(bases.to_vec()),
            ..Default::default()
        }),
    )
    .await?;
    if is_split {
        let field_id = |name| -> Result<i32> {
            dataset
                .schema()
                .field(name)
                .map(|field| field.id)
                .ok_or_else(|| Error::internal(format!("Missing benchmark field {name}")))
        };
        dataset
            .set_column_group_placement(vec![
                ColumnGroupSpec {
                    name: "hot".into(),
                    field_ids: vec![field_id("document_id")?, field_id("score")?],
                    base_id: Some(HOT_BASE),
                },
                ColumnGroupSpec {
                    name: "cold".into(),
                    field_ids: vec![field_id("payload")?],
                    base_id: Some(COLD_BASE),
                },
            ])
            .await?;
    }
    let fragment_count = batches.len();
    dataset
        .append(
            RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: rows_per_fragment,
                max_rows_per_group: rows_per_fragment,
                target_bases: (!is_split).then(|| vec![COLD_BASE]),
                ..Default::default()
            }),
        )
        .await?;

    let expected_bases = if is_split {
        &[Some(HOT_BASE), Some(COLD_BASE)][..]
    } else {
        &[Some(COLD_BASE)][..]
    };
    let fragments = dataset.fragments();
    if fragments.len() != fragment_count {
        return Err(Error::internal(format!(
            "{name}: expected {fragment_count} fragments, found {}",
            fragments.len()
        )));
    }
    let mut files = HashMap::with_capacity(fragments.len() * expected_bases.len());
    for fragment in fragments.iter() {
        let mut bases: Vec<_> = fragment.files.iter().map(|file| file.base_id).collect();
        bases.sort_unstable();
        if fragment.physical_rows != Some(rows_per_fragment) || bases != expected_bases {
            return Err(Error::internal(format!(
                "{name}: fragment {} has rows {:?} and bases {bases:?}",
                fragment.id, fragment.physical_rows
            )));
        }
        for file in &fragment.files {
            let entry = DataFile {
                fragment: fragment.id,
                base_id: file
                    .base_id
                    .ok_or_else(|| Error::internal("Expected a registered data base"))?,
                size: file
                    .file_size_bytes
                    .get()
                    .ok_or_else(|| Error::internal("Missing benchmark data file size"))?
                    .get(),
            };
            if files.insert(file.path.clone(), entry).is_some() {
                return Err(Error::internal("Duplicate benchmark data file name"));
            }
        }
    }

    // The local provider can share a tracker across bases. Reset and read each
    // unique store once, then attribute requests using the manifest's files.
    let mut stores = vec![dataset.object_store(None).await?];
    for base in [HOT_BASE, COLD_BASE] {
        let store = dataset.object_store(Some(base)).await?;
        if stores.iter().all(|existing| !Arc::ptr_eq(existing, &store)) {
            stores.push(store);
        }
    }
    Ok(Layout {
        name,
        dataset,
        stores,
        files,
    })
}

#[derive(Default, Serialize)]
struct Sample {
    elapsed_ns: u64,
    fragments_read: usize,
    data_files_read: usize,
    read_requests: u64,
    read_bytes: u64,
    cold_files_read: usize,
    cold_read_requests: u64,
    cold_read_bytes: u64,
}

impl Layout {
    async fn measure(&self, projection: &[&str]) -> Result<(RecordBatch, Sample)> {
        for store in &self.stores {
            store.io_stats_incremental();
        }
        let start = Instant::now();
        let batch = self
            .dataset
            .scan()
            .project(projection)?
            .scan_in_order(true)
            .try_into_batch()
            .await?;
        let mut sample = Sample {
            elapsed_ns: start.elapsed().as_nanos() as u64,
            ..Default::default()
        };
        let mut fragments_read = HashSet::new();
        let mut files_read = HashSet::new();
        let mut cold_files_read = HashSet::new();
        let mut attributed_bytes = 0;
        for store in &self.stores {
            let stats = store.io_stats_incremental();
            sample.read_requests += stats.read_iops;
            sample.read_bytes += stats.read_bytes;
            for request in &stats.requests {
                let Some((name, file)) = request
                    .path
                    .filename()
                    .and_then(|name| self.files.get_key_value(name))
                else {
                    continue;
                };
                let bytes = match (&request.range, request.method) {
                    (Some(range), _) => range.end - range.start,
                    (None, "get_all") => file.size,
                    (None, "head") => 0,
                    (None, method) => {
                        return Err(Error::internal(format!(
                            "Unattributable local read {method} for {name}"
                        )));
                    }
                };
                attributed_bytes += bytes;
                fragments_read.insert(file.fragment);
                files_read.insert(name);
                if file.base_id == COLD_BASE {
                    cold_files_read.insert(name);
                    sample.cold_read_requests += 1;
                    sample.cold_read_bytes += bytes;
                }
            }
        }
        if attributed_bytes != sample.read_bytes {
            return Err(Error::internal(format!(
                "{}: attributed {attributed_bytes} of {} bytes to data files",
                self.name, sample.read_bytes
            )));
        }
        sample.fragments_read = fragments_read.len();
        sample.data_files_read = files_read.len();
        sample.cold_files_read = cold_files_read.len();
        Ok((batch, sample))
    }
}

fn percentile(values: impl Iterator<Item = u64>, percent: usize) -> u64 {
    let mut sorted: Vec<_> = values.collect();
    sorted.sort_unstable();
    sorted[(sorted.len() * percent).div_ceil(100) - 1]
}

async fn run_projection(
    output: &mut impl Write,
    layouts: &[Layout; 2],
    name: &str,
    columns: &[&str],
    args: &Args,
) -> Result<()> {
    let mut samples = [Vec::new(), Vec::new()];
    let mut expected = None;
    for round in 0..args.warmup + args.iterations {
        let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        for index in order {
            let layout = &layouts[index];
            let (batch, sample) = layout.measure(columns).await?;
            let expected_rows = (args.fragments * args.rows_per_fragment) as usize;
            if batch.num_rows() != expected_rows || sample.fragments_read != args.fragments as usize
            {
                return Err(Error::internal(format!(
                    "{name}, {}: read {} rows across {} fragments, expected {expected_rows} rows across {} fragments",
                    layout.name,
                    batch.num_rows(),
                    sample.fragments_read,
                    args.fragments
                )));
            }
            let needs_cold = index == 0 || columns.contains(&"payload");
            if (sample.cold_read_bytes != 0) != needs_cold
                || (sample.cold_files_read != 0) != needs_cold
            {
                return Err(Error::internal(format!(
                    "{name}, {}: unexpected cold activity ({} files, {} bytes)",
                    layout.name, sample.cold_files_read, sample.cold_read_bytes
                )));
            }
            if let Some(expected) = &expected {
                if expected != &batch {
                    return Err(Error::internal(format!(
                        "{name}, {}: query results changed in round {round}",
                        layout.name
                    )));
                }
            } else {
                expected = Some(batch);
            }
            if round >= args.warmup {
                writeln!(
                    output,
                    "{}",
                    json!({
                        "kind": "sample", "projection": name, "layout": layout.name,
                        "iteration": round - args.warmup, "measurement": &sample,
                    })
                )?;
                samples[index].push(sample);
            }
        }
    }
    for (layout, trials) in layouts.iter().zip(samples) {
        writeln!(
            output,
            "{}",
            json!({
                "kind": "summary", "projection": name, "layout": layout.name, "results_equal": true,
                "candidate_fragments": args.fragments, "iterations": trials.len(),
                "fragments_read_p50": percentile(trials.iter().map(|s| s.fragments_read as u64), 50),
                "data_files_read_p50": percentile(trials.iter().map(|s| s.data_files_read as u64), 50),
                "read_requests_p50": percentile(trials.iter().map(|s| s.read_requests), 50),
                "read_bytes_p50": percentile(trials.iter().map(|s| s.read_bytes), 50),
                "cold_files_read_p50": percentile(trials.iter().map(|s| s.cold_files_read as u64), 50),
                "cold_read_requests_p50": percentile(trials.iter().map(|s| s.cold_read_requests), 50),
                "cold_read_bytes_p50": percentile(trials.iter().map(|s| s.cold_read_bytes), 50),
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
    let uri = |name| format!("file://{}", temp.path().join(name).display());
    let bases = [
        BasePath::new(HOT_BASE, uri("hot"), Some("hot".into()), true),
        BasePath::new(COLD_BASE, uri("cold"), Some("cold".into()), true),
    ];
    let schema = Arc::new(Schema::new(vec![
        Field::new("document_id", DataType::Int64, false),
        Field::new("score", DataType::Int64, false),
        Field::new("payload", DataType::Binary, false),
    ]));
    let mut rng = SmallRng::seed_from_u64(SEED);
    let rows_per_fragment = args.rows_per_fragment as usize;
    let batches = (0..args.fragments)
        .map(|fragment| {
            let start = i64::from(fragment) * i64::from(args.rows_per_fragment);
            let ids = start..start + i64::from(args.rows_per_fragment);
            let score = Int64Array::from_iter_values(ids.clone().map(|id| id % 128));
            let payload = BinaryArray::from_iter_values((0..rows_per_fragment).map(|_| {
                let mut value = vec![0; args.payload_bytes as usize];
                rng.fill(value.as_mut_slice());
                value
            }));
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from_iter_values(ids)),
                    Arc::new(score),
                    Arc::new(payload),
                ],
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let layouts = [
        write_layout(
            "colocated",
            &uri("colocated"),
            &bases,
            schema.clone(),
            batches.clone(),
            rows_per_fragment,
            false,
        )
        .await?,
        write_layout(
            "split",
            &uri("split"),
            &bases,
            schema,
            batches,
            rows_per_fragment,
            true,
        )
        .await?,
    ];
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(
        output,
        "{}",
        json!({
            "kind": "config", "fragments": args.fragments, "rows_per_fragment": args.rows_per_fragment,
            "rows": args.fragments * args.rows_per_fragment, "payload_bytes_per_row": args.payload_bytes,
            "seed": SEED, "warmup": args.warmup, "iterations": args.iterations,
        })
    )?;
    for &(name, columns) in PROJECTIONS {
        run_projection(&mut output, &layouts, name, columns, &args).await?;
    }
    output.flush()?;
    Ok(())
}
