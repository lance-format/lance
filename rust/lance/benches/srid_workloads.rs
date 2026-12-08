// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Paired native workloads for opt-in stable row IDs. Build with
//! cargo build -p lance --bench srid_workloads --profile release-with-debug.
//! Use prepare to materialize matching immutable fixtures. Serve one operation
//! per process so the caller can isolate memory, cache state, and run order.
//! See srid_workloads/README.md for a small end-to-end run.

#![allow(clippy::print_stdout)]

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use serde_json::{Value, json};

#[path = "srid_workloads/fixture.rs"]
mod fixture;
#[path = "srid_workloads/workload.rs"]
mod workload;

use fixture::Snapshot;
use workload::{Operation, Shape, Workload};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build on/off datasets from the same deterministic application rows.
    Prepare {
        root: PathBuf,
        #[arg(long, default_value_t = 100)]
        fragments: usize,
        #[arg(long, default_value_t = 100_000)]
        rows_per_fragment: usize,
        /// Include vector and text data and build matching segmented indices.
        #[arg(long)]
        search: bool,
    },
    /// Serve a pinned workload over loopback. Report native elapsed time only.
    Serve {
        dataset: PathBuf,
        snapshot: PathBuf,
        ready: PathBuf,
        #[arg(value_enum)]
        operation: Operation,
        #[arg(long)]
        hot: bool,
        /// Permit snapshot restore and writes to a dedicated disposable copy.
        #[arg(long)]
        writable_copy: bool,
        #[arg(long, default_value_t = 100)]
        selectivity: i64,
        #[arg(long, default_value_t = 100)]
        batch_size: usize,
        #[arg(long, default_value_t = fixture::PARTITIONS / 8)]
        nprobes: usize,
        #[arg(long)]
        refine: Option<u32>,
    },
}

async fn serve(mut workload: Workload, ready: PathBuf) -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    std::fs::write(&ready, port.to_string())?;
    let mut verified = 0;
    for connection in listener.incoming() {
        let mut stream = connection?;
        let mut command = String::new();
        BufReader::new(&stream).read_line(&mut command)?;
        let response = match command.trim() {
            "status" => json!({"verified": verified, "snapshot": workload.status()}),
            "run" => {
                let result = workload.run().await?;
                verified += 1;
                result
            }
            _ => Value::Null,
        };
        serde_json::to_writer(&mut stream, &response)?;
        stream.write_all(b"\n")?;
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    // cargo bench/test pass runner arguments to harness=false targets.
    // This benchmark needs an explicit fixture and operation.
    let mut args: Vec<_> = std::env::args_os().collect();
    if args.last().is_some_and(|arg| arg == "--bench") {
        args.pop();
    }
    if args.get(1).is_some_and(|arg| arg == "--bench") {
        args.remove(1);
    }
    if args.len() == 1 {
        return Ok(());
    }
    match Args::parse_from(args).command {
        Command::Prepare {
            root,
            fragments,
            rows_per_fragment,
            search,
        } => {
            fixture::prepare(&root, fragments, rows_per_fragment, search).await?;
        }
        Command::Serve {
            dataset,
            snapshot,
            ready,
            operation,
            hot,
            writable_copy,
            selectivity,
            batch_size,
            nprobes,
            refine,
        } => {
            let snapshot: Snapshot = serde_json::from_slice(&std::fs::read(snapshot)?)?;
            let shape = Shape {
                operation,
                selectivity,
                batch_size,
                nprobes,
                refine,
            };
            let workload = Workload::new(dataset, snapshot, shape, hot, !writable_copy).await?;
            serve(workload, ready).await?;
        }
    }
    Ok(())
}
