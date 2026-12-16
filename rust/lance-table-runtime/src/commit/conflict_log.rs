// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Measurement only: appends one JSON line per commit conflict event to the
//! file named by `LANCE_CONFLICT_LOG`, when set.

use std::io::Write;
use std::sync::Mutex;

static SINK: Mutex<Option<Option<std::fs::File>>> = Mutex::new(None);

pub fn record(event: serde_json::Value) {
    let mut sink = SINK.lock().unwrap();
    let file = sink.get_or_insert_with(|| {
        std::env::var("LANCE_CONFLICT_LOG").ok().and_then(|path| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .ok()
        })
    });
    if let Some(file) = file {
        let mut event = event;
        event["unix"] = serde_json::json!(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or_default()
        );
        let _ = writeln!(file, "{event}");
    }
}

pub fn bloom_fill(filter: &lance_table::format::key_existence::KeyExistenceFilter) -> Option<f64> {
    match &filter.filter {
        lance_table::format::key_existence::FilterType::Bloom { bitmap, .. }
            if !bitmap.is_empty() =>
        {
            let ones: u64 = bitmap.iter().map(|b| b.count_ones() as u64).sum();
            Some(ones as f64 / (bitmap.len() as f64 * 8.0))
        }
        _ => None,
    }
}

pub fn exact_keys(
    filter: &lance_table::format::key_existence::KeyExistenceFilter,
) -> Option<usize> {
    match &filter.filter {
        lance_table::format::key_existence::FilterType::ExactSet(hashes)
        | lance_table::format::key_existence::FilterType::Xxh64Set(hashes) => Some(hashes.len()),
        _ => None,
    }
}
