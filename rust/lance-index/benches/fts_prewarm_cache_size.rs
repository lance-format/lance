// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#![allow(clippy::print_stdout, clippy::print_stderr)]

//! 10M-scale no-position FTS prewarm cache-size regression benchmark.
//!
//! Builds a deterministic local synthetic rare-token FTS index (default:
//! 10,000,000 unique `df = 1` tokens across 10 partitions, `with_position =
//! false`), prewarms it into a bounded [`LanceCache`] via the production
//! physical-cache loader ([`InvertedIndexPlugin::load_index_partitions`]), and
//! records exact on-disk bytes, accounted cache weights by entry type, and the
//! 10M `cache_bytes / on_disk_bytes` ratio.
//!
//! Scope note: this is a deterministic local synthetic cache-accounting check
//! intended for manual validation and `.github/workflows/rust-benchmark.yml`,
//! not an AWS S3 query-latency benchmark.
//!
//! See `benchmarks/fts-prewarm-cache/README.md` for reference baselines and
//! instructions on when and how to update thresholds after intentional layout
//! changes.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use lance_core::cache::{CacheDiagnostics, CacheSnapshotMode, LanceCache};
use lance_core::utils::address::RowAddress;
use lance_index::FtsPrewarmOptions;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::pbold::{InvertedIndexDetails, inverted_index_details::DocumentGranularity};
use lance_index::prefilter::NoFilter;
use lance_index::scalar::IndexStore;
use lance_index::scalar::inverted::builder::{InnerBuilder, PositionRecorder};
use lance_index::scalar::inverted::document_tokenizer::DocType;
use lance_index::scalar::inverted::query::{FtsSearchParams, Operator, Tokens};
use lance_index::scalar::inverted::{
    DocSet, FTS_FORMAT_VERSION_KEY, INVERTED_ROW_ADDR_DOMAIN_VERSION, InvertedIndexParams,
    InvertedIndexPlugin, InvertedListFormatVersion, METADATA_FILE, POSTING_BLOCK_SIZE_KEY,
    POSTING_TAIL_CODEC_KEY, PostingListBuilder, TOKEN_SET_FORMAT_KEY, TokenSet, TokenSetFormat,
};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_io::storage::{Path as ObjectPath, Storage};
use serde::Serialize;

const DEFAULT_TOKENS: usize = 10_000_000;
const DEFAULT_PARTITIONS: usize = 10;
const DEFAULT_CACHE_CAPACITY_MIB: usize = 4_096;

/// Default regression bounds for the 10M V3/V2 rare-token no-position
/// benchmark. Calibrated against adaptive dual-cap grouping (32 KiB retained /
/// 128 KiB logical source cap; measured: 0.348x ratio, 6.16 B/token
/// `PostingListGroup`, 4,430 groups / 10M tokens); see
/// `benchmarks/fts-prewarm-cache/README.md` before updating.
const DEFAULT_MAX_CACHE_TO_DISK_RATIO: f64 = 0.46;
const DEFAULT_MAX_POSTING_GROUP_BYTES_PER_TOKEN: f64 = 8.0;
const DEFAULT_MAX_POSTING_GROUP_ENTRIES_PER_MILLION: f64 = 650.0;

#[derive(Debug, Clone, Copy)]
enum FormatArg {
    V2,
    V3,
}

impl FormatArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::V2 => "v2",
            Self::V3 => "v3",
        }
    }

    fn to_format_version(self) -> InvertedListFormatVersion {
        match self {
            Self::V2 => InvertedListFormatVersion::V2,
            Self::V3 => InvertedListFormatVersion::V3,
        }
    }
}

#[derive(Debug, Clone)]
struct CliArgs {
    tokens: usize,
    partitions: usize,
    format: FormatArg,
    cache_capacity_mib: usize,
    check: bool,
    json_out: Option<PathBuf>,
    markdown_summary: Option<PathBuf>,
    max_cache_to_disk_ratio: f64,
    max_posting_group_bytes_per_token: f64,
    max_posting_group_entries: Option<u64>,
    has_custom_thresholds: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            tokens: DEFAULT_TOKENS,
            partitions: DEFAULT_PARTITIONS,
            format: FormatArg::V3,
            cache_capacity_mib: DEFAULT_CACHE_CAPACITY_MIB,
            check: false,
            json_out: None,
            markdown_summary: None,
            max_cache_to_disk_ratio: DEFAULT_MAX_CACHE_TO_DISK_RATIO,
            max_posting_group_bytes_per_token: DEFAULT_MAX_POSTING_GROUP_BYTES_PER_TOKEN,
            max_posting_group_entries: None,
            has_custom_thresholds: false,
        }
    }
}

fn print_usage() {
    eprintln!(
        "Usage: fts_prewarm_cache_size [OPTIONS]\n\
         \n\
         Options:\n\
           --tokens <N>                               Unique df=1 tokens to index (default: {DEFAULT_TOKENS})\n\
           --partitions <N>                           Partition count (default: {DEFAULT_PARTITIONS})\n\
           --format <v2|v3>                           FTS posting format version (default: v3)\n\
           --cache-capacity-mib <N>                   LanceCache capacity in MiB (default: {DEFAULT_CACHE_CAPACITY_MIB})\n\
           --check                                    Fail with non-zero exit if thresholds are exceeded\n\
           --json <PATH>                              Write structured JSON report (always written before exit)\n\
           --markdown-summary <PATH>                  Append Markdown summary table (e.g. $GITHUB_STEP_SUMMARY)\n\
           --max-cache-to-disk-ratio <FLOAT>          Override cache_bytes / on_disk_bytes threshold\n\
           --max-posting-group-bytes-per-token <F>    Override PostingListGroup bytes/token threshold\n\
           --max-posting-group-entries <N>            Override PostingListGroup entry count threshold\n\
           -h, --help                                 Show this help message"
    );
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let mut args = CliArgs::default();
    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            // Ignored flags passed automatically by `cargo bench`.
            "--bench" | "--nocapture" => {}
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--tokens" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--tokens requires a value".to_owned())?;
                args.tokens = raw
                    .parse::<usize>()
                    .map_err(|err| format!("invalid --tokens {raw:?}: {err}"))?;
            }
            "--partitions" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--partitions requires a value".to_owned())?;
                args.partitions = raw
                    .parse::<usize>()
                    .map_err(|err| format!("invalid --partitions {raw:?}: {err}"))?;
            }
            "--format" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--format requires v2 or v3".to_owned())?;
                args.format = match raw.to_ascii_lowercase().as_str() {
                    "v2" => FormatArg::V2,
                    "v3" => FormatArg::V3,
                    other => return Err(format!("invalid --format {other:?}: expected v2 or v3")),
                };
            }
            "--cache-capacity-mib" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--cache-capacity-mib requires a value".to_owned())?;
                args.cache_capacity_mib = raw
                    .parse::<usize>()
                    .map_err(|err| format!("invalid --cache-capacity-mib {raw:?}: {err}"))?;
            }
            "--check" => {
                args.check = true;
            }
            "--json" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--json requires a path".to_owned())?;
                args.json_out = Some(PathBuf::from(raw));
            }
            "--markdown-summary" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--markdown-summary requires a path".to_owned())?;
                args.markdown_summary = Some(PathBuf::from(raw));
            }
            "--max-cache-to-disk-ratio" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--max-cache-to-disk-ratio requires a value".to_owned())?;
                args.max_cache_to_disk_ratio = raw
                    .parse::<f64>()
                    .map_err(|err| format!("invalid --max-cache-to-disk-ratio {raw:?}: {err}"))?;
                args.has_custom_thresholds = true;
            }
            "--max-posting-group-bytes-per-token" => {
                let raw = iter.next().ok_or_else(|| {
                    "--max-posting-group-bytes-per-token requires a value".to_owned()
                })?;
                args.max_posting_group_bytes_per_token = raw.parse::<f64>().map_err(|err| {
                    format!("invalid --max-posting-group-bytes-per-token {raw:?}: {err}")
                })?;
                args.has_custom_thresholds = true;
            }
            "--max-posting-group-entries" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--max-posting-group-entries requires a value".to_owned())?;
                args.max_posting_group_entries = Some(raw.parse::<u64>().map_err(|err| {
                    format!("invalid --max-posting-group-entries {raw:?}: {err}")
                })?);
                args.has_custom_thresholds = true;
            }
            other => {
                return Err(format!("unrecognized argument: {other}"));
            }
        }
    }

    if args.tokens == 0 {
        return Err("--tokens must be > 0".to_owned());
    }
    if args.partitions == 0 || args.partitions > args.tokens {
        return Err(format!(
            "--partitions ({}) must be in 1..={}",
            args.partitions, args.tokens
        ));
    }
    if args.cache_capacity_mib == 0 {
        return Err("--cache-capacity-mib must be > 0".to_owned());
    }

    Ok(Some(args))
}

#[derive(Debug, Clone, Default, Serialize)]
struct DiskBreakdown {
    invert_bytes: u64,
    tokens_bytes: u64,
    docs_bytes: u64,
    metadata_bytes: u64,
    other_bytes: u64,
    total_writer_bytes: u64,
    total_filesystem_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
struct CacheTypeMetric {
    num_entries: u64,
    size_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
struct ProcessRssTelemetry {
    vm_rss_bytes: Option<u64>,
    rss_anon_bytes: Option<u64>,
    vm_hwm_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
struct ThresholdConfig {
    max_cache_to_disk_ratio: f64,
    max_posting_group_bytes_per_token: f64,
    max_posting_group_entries: u64,
    expected_partition_metadata_entries: u64,
    expected_group_boundaries_entries: u64,
}

#[derive(Debug, Clone, Serialize)]
struct BenchmarkReport {
    workload: String,
    tokens: usize,
    partitions: usize,
    format: String,
    with_position: bool,
    cache_capacity_bytes: u64,
    build_elapsed_ms: u64,
    load_elapsed_ms: u64,
    prewarm_elapsed_ms: u64,
    fully_resident: bool,
    prewarm_error: Option<String>,
    disk: DiskBreakdown,
    total_cache_entries: u64,
    total_cache_bytes: u64,
    untagged_cache_entries: u64,
    untagged_cache_bytes: u64,
    by_type: BTreeMap<String, CacheTypeMetric>,
    posting_group_entries: u64,
    posting_group_bytes: u64,
    posting_group_bytes_per_token: f64,
    total_cache_bytes_per_token: f64,
    cache_to_disk_ratio: f64,
    posting_cache_to_invert_disk_ratio: f64,
    spot_queries_checked: usize,
    write_attempts_before_queries: Option<u64>,
    write_attempts_after_queries: Option<u64>,
    rss_informational: ProcessRssTelemetry,
    thresholds: ThresholdConfig,
    check_enabled: bool,
    passed: bool,
    failures: Vec<String>,
}

fn rare_token(global_id: usize) -> String {
    format!("t{global_id:08x}")
}

fn sum_filesystem_bytes(root: &std::path::Path) -> std::io::Result<u64> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        let metadata = entry.metadata()?;
        if metadata.is_dir() {
            total += sum_filesystem_bytes(&entry.path())?;
        } else if metadata.is_file() {
            total += metadata.len();
        }
    }
    Ok(total)
}

fn read_process_rss_telemetry() -> ProcessRssTelemetry {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return ProcessRssTelemetry::default();
    };
    let parse_kib = |prefix: &str| -> Option<u64> {
        status.lines().find_map(|line| {
            let rest = line.strip_prefix(prefix)?;
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            Some(kib.saturating_mul(1024))
        })
    };
    ProcessRssTelemetry {
        vm_rss_bytes: parse_kib("VmRSS:"),
        rss_anon_bytes: parse_kib("RssAnon:"),
        vm_hwm_bytes: parse_kib("VmHWM:"),
    }
}

fn format_mib(bytes: u64) -> String {
    format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
}

fn render_markdown_summary(report: &BenchmarkReport) -> String {
    let status = if report.passed { "PASS" } else { "FAIL" };
    let mut out = String::new();
    out.push_str(&format!(
        "### FTS Prewarm Cache Size ({} tokens, {}, {status})\n\n",
        report.tokens, report.format
    ));
    out.push_str("| Metric | Measured | Threshold |\n");
    out.push_str("|---|---:|---:|\n");
    out.push_str(&format!(
        "| Cache-to-disk ratio (`total_cache_bytes / total_on_disk_bytes`) | `{:.3}x` | `<= {:.3}x` |\n",
        report.cache_to_disk_ratio, report.thresholds.max_cache_to_disk_ratio
    ));
    out.push_str(&format!(
        "| `PostingListGroup` accounted bytes/token | `{:.2} B` | `<= {:.2} B` |\n",
        report.posting_group_bytes_per_token, report.thresholds.max_posting_group_bytes_per_token
    ));
    out.push_str(&format!(
        "| `PostingListGroup` entries | `{}` | `1..={}` |\n",
        report.posting_group_entries, report.thresholds.max_posting_group_entries
    ));
    out.push_str(&format!(
        "| Total accounted `index_cache` bytes | `{} ({})` | capacity `{}` |\n",
        report.total_cache_bytes,
        format_mib(report.total_cache_bytes),
        format_mib(report.cache_capacity_bytes)
    ));
    out.push_str(&format!(
        "| Total on-disk index bytes (`invert.lance`) | `{} ({})` (`{}`) | — |\n",
        report.disk.total_writer_bytes,
        format_mib(report.disk.total_writer_bytes),
        format_mib(report.disk.invert_bytes)
    ));
    out.push_str(&format!(
        "| Fully resident | `{}` | `true` |\n",
        report.fully_resident
    ));
    out.push_str(&format!(
        "| Timings (build / load / prewarm) | `{} ms / {} ms / {} ms` | — |\n",
        report.build_elapsed_ms, report.load_elapsed_ms, report.prewarm_elapsed_ms
    ));
    if let (Some(vm_rss), Some(rss_anon)) = (
        report.rss_informational.vm_rss_bytes,
        report.rss_informational.rss_anon_bytes,
    ) {
        out.push_str(&format!(
            "| Process RSS (informational, non-gating) | `VmRSS={} / RssAnon={}` | — |\n",
            format_mib(vm_rss),
            format_mib(rss_anon)
        ));
    }

    out.push_str("\n#### Accounted Cache Breakdown by Type\n\n");
    out.push_str("| Cache Type | Entries | Accounted Bytes | Share |\n");
    out.push_str("|---|---:|---:|---:|\n");
    for (type_name, metric) in &report.by_type {
        let pct = if report.total_cache_bytes > 0 {
            100.0 * metric.size_bytes as f64 / report.total_cache_bytes as f64
        } else {
            0.0
        };
        out.push_str(&format!(
            "| `{type_name}` | `{}` | `{} ({})` | `{pct:.1}%` |\n",
            metric.num_entries,
            metric.size_bytes,
            format_mib(metric.size_bytes)
        ));
    }
    if report.untagged_cache_entries > 0 || report.untagged_cache_bytes > 0 {
        out.push_str(&format!(
            "| `(untagged)` | `{}` | `{} ({})` | — |\n",
            report.untagged_cache_entries,
            report.untagged_cache_bytes,
            format_mib(report.untagged_cache_bytes)
        ));
    }

    if !report.failures.is_empty() {
        out.push_str("\n#### Threshold / Invariant Failures\n\n");
        for failure in &report.failures {
            out.push_str(&format!("- {failure}\n"));
        }
        out.push_str(
            "\nSee `benchmarks/fts-prewarm-cache/README.md` for threshold update guidance.\n",
        );
    }
    out
}

async fn run_benchmark(args: CliArgs) -> Result<BenchmarkReport, String> {
    if args.check && !args.has_custom_thresholds {
        let custom_env = std::env::var_os("LANCE_FTS_POSTING_GROUP_MAX_BYTES").is_some()
            || std::env::var_os("LANCE_FTS_POSTING_GROUP_MAX_TOKENS").is_some();
        if custom_env {
            return Err(
                "refusing --check with default thresholds while LANCE_FTS_POSTING_GROUP_MAX_BYTES \
                 or LANCE_FTS_POSTING_GROUP_MAX_TOKENS is set; unset them or pass explicit \
                 --max-* overrides"
                    .to_owned(),
            );
        }
    }

    let format_version = args.format.to_format_version();
    let params = InvertedIndexParams::default()
        .with_position(false)
        .format_version(format_version);
    let block_size = params.posting_block_size();
    let tail_codec = format_version.posting_tail_codec();

    let tempdir = tempfile::tempdir().map_err(|err| format!("failed to create tempdir: {err}"))?;
    let object_dir = ObjectPath::from_filesystem_path(tempdir.path())
        .map_err(|err| format!("failed to map tempdir path: {err}"))?;

    let build_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        object_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let build_started = Instant::now();
    let mut disk = DiskBreakdown::default();
    let base_per_part = args.tokens / args.partitions;
    let remainder = args.tokens % args.partitions;
    let mut global_token_idx = 0usize;
    let mut sample_queries: Vec<(String, u64)> = Vec::with_capacity(args.partitions);

    for part_id in 0..args.partitions {
        let part_tokens = base_per_part + usize::from(part_id < remainder);
        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            part_id as u64,
            false,
            TokenSetFormat::default(),
            format_version,
            block_size,
        )
        .with_identity_column(InvertedIndexPlugin::identity_column_for_version(
            INVERTED_ROW_ADDR_DOMAIN_VERSION,
        ));

        let mut tokens = TokenSet::default();
        let mut docs = DocSet::default();
        let mut posting_lists = Vec::with_capacity(part_tokens);

        let sample_local = part_tokens / 2;
        for local_idx in 0..part_tokens {
            let token = rare_token(global_token_idx);
            let token_id = tokens.add(token.clone()) as usize;
            debug_assert_eq!(token_id, local_idx);
            let row_addr: u64 = RowAddress::new_from_parts(part_id as u32, local_idx as u32).into();
            let doc_id = docs.append(row_addr, 1);
            let mut posting = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                false, tail_codec, block_size,
            );
            posting.add(doc_id, PositionRecorder::Count(1));
            posting_lists.push(posting);

            if local_idx == sample_local {
                sample_queries.push((token, row_addr));
            }
            global_token_idx += 1;
        }

        builder.set_tokens(tokens);
        builder.set_docs(docs);
        builder.set_posting_lists(posting_lists);

        let files = builder
            .write(build_store.as_ref())
            .await
            .map_err(|err| format!("failed to write partition {part_id}: {err}"))?;
        for file in files {
            disk.total_writer_bytes += file.size_bytes;
            if file.path.ends_with("invert.lance") {
                disk.invert_bytes += file.size_bytes;
            } else if file.path.ends_with("tokens.lance") {
                disk.tokens_bytes += file.size_bytes;
            } else if file.path.ends_with("docs.lance") {
                disk.docs_bytes += file.size_bytes;
            } else {
                disk.other_bytes += file.size_bytes;
            }
        }
        // Drop partition builder immediately before allocating the next partition.
        drop(builder);
    }

    let partition_ids: Vec<u64> = (0..args.partitions as u64).collect();
    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&partition_ids).unwrap(),
        ),
        ("params".to_owned(), serde_json::to_string(&params).unwrap()),
        (
            TOKEN_SET_FORMAT_KEY.to_owned(),
            TokenSetFormat::default().to_string(),
        ),
        (
            POSTING_TAIL_CODEC_KEY.to_owned(),
            tail_codec.as_str().to_owned(),
        ),
        (
            FTS_FORMAT_VERSION_KEY.to_owned(),
            format_version.index_version().to_string(),
        ),
        (POSTING_BLOCK_SIZE_KEY.to_owned(), block_size.to_string()),
    ]);
    let mut writer = build_store
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
        .await
        .map_err(|err| format!("failed to create metadata.lance: {err}"))?;
    let meta_file = writer
        .finish_with_metadata(metadata)
        .await
        .map_err(|err| format!("failed to write metadata.lance: {err}"))?;
    disk.metadata_bytes += meta_file.size_bytes;
    disk.total_writer_bytes += meta_file.size_bytes;
    disk.total_filesystem_bytes = sum_filesystem_bytes(tempdir.path())
        .map_err(|err| format!("failed to sum index directory bytes: {err}"))?;
    let build_elapsed_ms = build_started.elapsed().as_millis() as u64;

    // Load via production physical-cache path into a fresh bounded LanceCache.
    let cache_capacity_bytes = (args.cache_capacity_mib as u64)
        .checked_mul(1024 * 1024)
        .ok_or_else(|| "cache capacity overflow".to_owned())?;
    let index_cache = LanceCache::with_capacity(
        usize::try_from(cache_capacity_bytes)
            .map_err(|_| "cache capacity exceeds usize".to_owned())?,
    );
    let read_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        object_dir,
        Arc::new(LanceCache::no_cache()),
    ));
    let details = prost_types::Any::from_msg(&InvertedIndexDetails {
        document_granularity: DocumentGranularity::Row as i32,
        ..Default::default()
    })
    .map_err(|err| format!("failed to encode InvertedIndexDetails: {err}"))?;

    let load_started = Instant::now();
    let index = InvertedIndexPlugin
        .load_index_partitions(
            read_store,
            &details,
            INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            None,
            Arc::from(partition_ids),
            &index_cache,
        )
        .await
        .map_err(|err| format!("failed to load index partitions: {err}"))?;
    let load_elapsed_ms = load_started.elapsed().as_millis() as u64;

    let prewarm_started = Instant::now();
    let prewarm_outcome = index
        .prewarm_with_options_result(&FtsPrewarmOptions::default())
        .await;
    let prewarm_elapsed_ms = prewarm_started.elapsed().as_millis() as u64;

    let (fully_resident, prewarm_error) = match prewarm_outcome {
        Ok(res) => {
            let err = res.diagnostics.map(|diag| diag.to_string());
            (res.fully_resident && err.is_none(), err)
        }
        Err(err) => (false, Some(err.to_string())),
    };

    // Always capture cache diagnostics even when strict prewarm fails so
    // capacity regressions preserve full diagnostic output.
    let total_cache_entries = index_cache.size().await as u64;
    let total_cache_bytes = index_cache.size_bytes().await as u64;
    let diag_before_queries: CacheDiagnostics = index_cache
        .diagnostics_by_type(CacheSnapshotMode::Refreshed)
        .await;
    let write_attempts_before_queries = diag_before_queries.backend.write_attempts;

    let mut by_type = BTreeMap::new();
    let mut untagged_cache_entries = 0u64;
    let mut untagged_cache_bytes = 0u64;
    if let Some(occupancy) = diag_before_queries
        .by_type
        .as_ref()
        .and_then(|bt| bt.occupancy.as_ref())
    {
        untagged_cache_entries = occupancy.untagged_num_entries;
        untagged_cache_bytes = occupancy.untagged_size_bytes;
        for row in &occupancy.types {
            by_type.insert(
                row.type_name.clone(),
                CacheTypeMetric {
                    num_entries: row.num_entries,
                    size_bytes: row.size_bytes,
                },
            );
        }
    }

    let mut failures = Vec::new();

    if disk.total_filesystem_bytes != disk.total_writer_bytes {
        failures.push(format!(
            "on-disk size mismatch: writer reported {} B vs filesystem {} B",
            disk.total_writer_bytes, disk.total_filesystem_bytes
        ));
    }

    let summed_entries: u64 = by_type
        .values()
        .map(|m| m.num_entries)
        .sum::<u64>()
        .saturating_add(untagged_cache_entries);
    let summed_bytes: u64 = by_type
        .values()
        .map(|m| m.size_bytes)
        .sum::<u64>()
        .saturating_add(untagged_cache_bytes);
    if summed_entries != total_cache_entries || summed_bytes != total_cache_bytes {
        failures.push(format!(
            "cache breakdown mismatch: types+untagged=({summed_entries} entries, {summed_bytes} B) \
             vs aggregate=({total_cache_entries} entries, {total_cache_bytes} B)"
        ));
    }

    if !fully_resident {
        failures.push(format!(
            "prewarm did not achieve full residency: {}",
            prewarm_error.as_deref().unwrap_or("partial residency")
        ));
    }

    // Spot-check 1 rare token per partition when prewarm succeeded.
    let mut spot_queries_checked = 0usize;
    let mut write_attempts_after_queries = write_attempts_before_queries;
    if fully_resident {
        for (token, expected_row) in &sample_queries {
            let (rows, scores) = index
                .bm25_search(
                    Arc::new(Tokens::new(vec![token.clone()], DocType::Text)),
                    Arc::new(FtsSearchParams::new().with_limit(Some(5))),
                    Operator::Or,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                )
                .await
                .map_err(|err| format!("spot query for {token} failed: {err}"))?;
            if rows != vec![*expected_row]
                || scores.len() != 1
                || !scores[0].is_finite()
                || scores[0] <= 0.0
            {
                failures.push(format!(
                    "spot query mismatch for {token}: expected [{expected_row}], got {rows:?}"
                ));
            }
            spot_queries_checked += 1;
        }
        let diag_after = index_cache
            .diagnostics_by_type(CacheSnapshotMode::Refreshed)
            .await;
        write_attempts_after_queries = diag_after.backend.write_attempts;
        if write_attempts_after_queries != write_attempts_before_queries {
            failures.push(format!(
                "prewarmed spot queries triggered cache writes: before={write_attempts_before_queries:?}, \
                 after={write_attempts_after_queries:?}"
            ));
        }
    }

    let entries_of = |name: &str| by_type.get(name).map(|m| m.num_entries).unwrap_or(0);
    let bytes_of = |name: &str| by_type.get(name).map(|m| m.size_bytes).unwrap_or(0);

    let posting_group_entries = entries_of("PostingListGroup");
    let posting_group_bytes = bytes_of("PostingListGroup");
    let posting_list_entries = entries_of("PostingList");
    let position_entries = entries_of("Position");
    let boundaries_entries = entries_of("PostingGroupBoundaries");
    let partition_meta_entries = entries_of("PartitionPostingMetadata");

    let posting_group_bytes_per_token = posting_group_bytes as f64 / args.tokens as f64;
    let total_cache_bytes_per_token = total_cache_bytes as f64 / args.tokens as f64;
    let cache_to_disk_ratio = if disk.total_writer_bytes > 0 {
        total_cache_bytes as f64 / disk.total_writer_bytes as f64
    } else {
        f64::INFINITY
    };
    let posting_cache_to_invert_disk_ratio = if disk.invert_bytes > 0 {
        posting_group_bytes as f64 / disk.invert_bytes as f64
    } else {
        f64::INFINITY
    };

    let default_max_groups = ((args.tokens as f64 / 1_000_000.0)
        * DEFAULT_MAX_POSTING_GROUP_ENTRIES_PER_MILLION)
        .ceil()
        .max(args.partitions as f64 * 16.0) as u64;
    let max_posting_group_entries = args.max_posting_group_entries.unwrap_or(default_max_groups);
    let thresholds = ThresholdConfig {
        max_cache_to_disk_ratio: args.max_cache_to_disk_ratio,
        max_posting_group_bytes_per_token: args.max_posting_group_bytes_per_token,
        max_posting_group_entries,
        expected_partition_metadata_entries: args.partitions as u64,
        expected_group_boundaries_entries: args.partitions as u64,
    };

    if posting_list_entries > 0 {
        failures.push(format!(
            "unexpected per-token PostingList cache entries: {posting_list_entries} (expected 0)"
        ));
    }
    if position_entries > 0 {
        failures.push(format!(
            "unexpected Position cache entries on no-position index: {position_entries} (expected 0)"
        ));
    }

    if args.check {
        if posting_group_entries == 0
            || posting_group_entries > thresholds.max_posting_group_entries
        {
            failures.push(format!(
                "PostingListGroup entries={posting_group_entries} outside 1..={}",
                thresholds.max_posting_group_entries
            ));
        }
        if boundaries_entries != thresholds.expected_group_boundaries_entries {
            failures.push(format!(
                "PostingGroupBoundaries entries={boundaries_entries} != expected {}",
                thresholds.expected_group_boundaries_entries
            ));
        }
        if partition_meta_entries != thresholds.expected_partition_metadata_entries {
            failures.push(format!(
                "PartitionPostingMetadata entries={partition_meta_entries} != expected {}",
                thresholds.expected_partition_metadata_entries
            ));
        }
        if posting_group_bytes_per_token > thresholds.max_posting_group_bytes_per_token {
            failures.push(format!(
                "PostingListGroup bytes/token={posting_group_bytes_per_token:.2} exceeded {:.2}",
                thresholds.max_posting_group_bytes_per_token
            ));
        }
        if cache_to_disk_ratio > thresholds.max_cache_to_disk_ratio {
            failures.push(format!(
                "cache_to_disk_ratio={cache_to_disk_ratio:.3}x exceeded {:.3}x",
                thresholds.max_cache_to_disk_ratio
            ));
        }
    }

    let rss_informational = read_process_rss_telemetry();
    let passed = failures.is_empty();

    Ok(BenchmarkReport {
        workload: "synthetic-rare-token-no-position".to_owned(),
        tokens: args.tokens,
        partitions: args.partitions,
        format: args.format.as_str().to_owned(),
        with_position: false,
        cache_capacity_bytes,
        build_elapsed_ms,
        load_elapsed_ms,
        prewarm_elapsed_ms,
        fully_resident,
        prewarm_error,
        disk,
        total_cache_entries,
        total_cache_bytes,
        untagged_cache_entries,
        untagged_cache_bytes,
        by_type,
        posting_group_entries,
        posting_group_bytes,
        posting_group_bytes_per_token,
        total_cache_bytes_per_token,
        cache_to_disk_ratio,
        posting_cache_to_invert_disk_ratio,
        spot_queries_checked,
        write_attempts_before_queries,
        write_attempts_after_queries,
        rss_informational,
        thresholds,
        check_enabled: args.check,
        passed,
        failures,
    })
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(Some(args)) => args,
        Ok(None) => return ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            print_usage();
            return ExitCode::from(2);
        }
    };

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("error: failed to start tokio runtime: {err}");
            return ExitCode::FAILURE;
        }
    };

    let report = match rt.block_on(run_benchmark(args.clone())) {
        Ok(report) => report,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!("=== FTS Prewarm Cache Size Benchmark ===");
    println!(
        "workload={} tokens={} partitions={} format={} with_position={} capacity={}",
        report.workload,
        report.tokens,
        report.partitions,
        report.format,
        report.with_position,
        format_mib(report.cache_capacity_bytes)
    );
    println!(
        "timings: build={} ms load={} ms prewarm={} ms fully_resident={}",
        report.build_elapsed_ms,
        report.load_elapsed_ms,
        report.prewarm_elapsed_ms,
        report.fully_resident
    );
    println!(
        "on_disk: total={} B ({}) invert={} B ({}) tokens={} B ({}) docs={} B ({}) metadata={} B",
        report.disk.total_writer_bytes,
        format_mib(report.disk.total_writer_bytes),
        report.disk.invert_bytes,
        format_mib(report.disk.invert_bytes),
        report.disk.tokens_bytes,
        format_mib(report.disk.tokens_bytes),
        report.disk.docs_bytes,
        format_mib(report.disk.docs_bytes),
        report.disk.metadata_bytes
    );
    println!(
        "accounted_cache: entries={} bytes={} B ({}) bytes_per_token={:.2} cache_to_disk_ratio={:.3}x",
        report.total_cache_entries,
        report.total_cache_bytes,
        format_mib(report.total_cache_bytes),
        report.total_cache_bytes_per_token,
        report.cache_to_disk_ratio
    );
    println!(
        "posting_group: entries={} bytes={} B ({}) bytes_per_token={:.2} posting_to_invert_ratio={:.3}x",
        report.posting_group_entries,
        report.posting_group_bytes,
        format_mib(report.posting_group_bytes),
        report.posting_group_bytes_per_token,
        report.posting_cache_to_invert_disk_ratio
    );
    for (type_name, metric) in &report.by_type {
        println!(
            "  type={type_name:<38} entries={:<8} bytes={} B ({})",
            metric.num_entries,
            metric.size_bytes,
            format_mib(metric.size_bytes)
        );
    }
    if report.untagged_cache_entries > 0 || report.untagged_cache_bytes > 0 {
        println!(
            "  type={:<38} entries={:<8} bytes={} B ({})",
            "(untagged)",
            report.untagged_cache_entries,
            report.untagged_cache_bytes,
            format_mib(report.untagged_cache_bytes)
        );
    }
    if let (Some(vm_rss), Some(rss_anon), Some(vm_hwm)) = (
        report.rss_informational.vm_rss_bytes,
        report.rss_informational.rss_anon_bytes,
        report.rss_informational.vm_hwm_bytes,
    ) {
        println!(
            "rss_informational (non-gating): VmRSS={} RssAnon={} VmHWM={}",
            format_mib(vm_rss),
            format_mib(rss_anon),
            format_mib(vm_hwm)
        );
    }

    // Write machine-readable JSON and Markdown summaries BEFORE checking exit
    // status so failed runs still emit full diagnostics.
    if let Some(json_path) = &args.json_out {
        if let Some(parent) = json_path.parent().filter(|p| !p.as_os_str().is_empty())
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            eprintln!("error: failed to create parent dir for {json_path:?}: {err}");
            return ExitCode::FAILURE;
        }
        match serde_json::to_string_pretty(&report) {
            Ok(serialized) => {
                if let Err(err) = std::fs::write(json_path, serialized) {
                    eprintln!("error: failed to write JSON report {json_path:?}: {err}");
                    return ExitCode::FAILURE;
                }
            }
            Err(err) => {
                eprintln!("error: failed to serialize JSON report: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    if let Some(summary_path) = &args.markdown_summary {
        use std::io::Write;
        let markdown = render_markdown_summary(&report);
        match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(summary_path)
        {
            Ok(mut file) => {
                if let Err(err) = writeln!(file, "{markdown}") {
                    eprintln!("error: failed to write markdown summary {summary_path:?}: {err}");
                    return ExitCode::FAILURE;
                }
            }
            Err(err) => {
                eprintln!("error: failed to open markdown summary {summary_path:?}: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    if !report.passed {
        eprintln!("\nFTS prewarm cache-size check FAILED:");
        for failure in &report.failures {
            eprintln!("  - {failure}");
        }
        eprintln!(
            "Review benchmarks/fts-prewarm-cache/README.md for diagnosis and threshold update rules."
        );
        return ExitCode::FAILURE;
    }

    println!("status=PASS");
    ExitCode::SUCCESS
}
