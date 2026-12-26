// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#![allow(clippy::print_stdout)]

//! Experiment: write N GiB of fixed-size buffers through the real `LocalWriter`.
//! usage: write_bench <dir> <total_gib> <chunk_mib>   (set LANCE_LOCAL_WRITER_THREAD=1 for the threaded sink)
use lance_io::storage::{Path, Storage};
use lance_io::traits::Writer;
use tokio::io::AsyncWriteExt;

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = &args[1];
    let total: u64 = args[2].parse::<u64>().unwrap() << 30;
    let chunk: usize = args[3].parse::<usize>().unwrap() << 20;
    let mode = std::env::var("MODE").unwrap_or_else(|_| "lance".into());
    if mode != "lance" {
        use std::io::Write;
        let file = format!("/{}/write_bench_raw.bin", dir.trim_start_matches('/'));
        let buf = vec![0x5au8; chunk];
        let start = std::time::Instant::now();
        let mut n = 0u64;
        match mode.as_str() {
            "std" => {
                let mut f = std::fs::File::create(&file).unwrap();
                while n < total {
                    f.write_all(&buf).unwrap();
                    n += chunk as u64;
                }
            }
            "tokio" => {
                let mut f = tokio::fs::File::create(&file).await.unwrap();
                while n < total {
                    f.write_all(&buf).await.unwrap();
                    n += chunk as u64;
                }
                f.flush().await.unwrap();
            }
            "tokiobuf" => {
                let f = tokio::fs::File::create(&file).await.unwrap();
                let mut f = tokio::io::BufWriter::with_capacity(256 * 1024, f);
                while n < total {
                    f.write_all(&buf).await.unwrap();
                    n += chunk as u64;
                }
                f.flush().await.unwrap();
            }
            _ => panic!("unknown MODE"),
        }
        let t = start.elapsed().as_secs_f64();
        println!(
            "mode={mode} chunk={}MiB {} GiB in {:.1}s = {:.2} GiB/s",
            chunk >> 20,
            total >> 30,
            t,
            (total >> 30) as f64 / t
        );
        let _ = std::fs::remove_file(&file);
        return;
    }
    let store = Storage::local();
    let path = Path::from(format!("{}/write_bench.bin", dir.trim_start_matches('/')));
    let mut w = store.create(&path).await.unwrap();
    let buf = vec![0x5au8; chunk];
    let start = std::time::Instant::now();
    let mut n = 0u64;
    while n < total {
        w.write_all(&buf).await.unwrap();
        n += chunk as u64;
    }
    let t_loop = start.elapsed();
    Writer::shutdown(&mut w).await.unwrap();
    let t = start.elapsed();
    println!(
        "threaded={} wrote {} GiB: loop {:.1}s ({:.2} GiB/s), with shutdown {:.1}s ({:.2} GiB/s)",
        std::env::var("LANCE_LOCAL_WRITER_THREAD").is_ok(),
        total >> 30,
        t_loop.as_secs_f64(),
        (total >> 30) as f64 / t_loop.as_secs_f64(),
        t.as_secs_f64(),
        (total >> 30) as f64 / t.as_secs_f64()
    );
    let _ = std::fs::remove_file(format!("/{}/write_bench.bin", dir.trim_start_matches('/')));
}
