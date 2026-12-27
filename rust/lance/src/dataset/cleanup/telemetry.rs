// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Phase-level metrics for dataset cleanup.
//!
//! Every recorder here is a no-op unless the `metrics` feature is enabled.

use std::time::Instant;

use super::CleanupFileKind;
use super::RemovalStats;

/// Time spent in one cleanup phase, in seconds, labelled by `phase`.
#[cfg(feature = "metrics")]
pub(super) const METRIC_PHASE_DURATION: &str = "lance_cleanup_phase_duration_seconds";
/// Manifests handled by the sweep, labelled by `outcome` (`read` or `skipped`).
#[cfg(feature = "metrics")]
pub(super) const METRIC_MANIFESTS: &str = "lance_cleanup_manifests_total";
/// Managed blob column summary lookups.
#[cfg(feature = "metrics")]
pub(super) const METRIC_BLOB_SUMMARIES: &str = "lance_cleanup_blob_ref_summaries_total";
/// Inventory admission outcomes.
#[cfg(feature = "metrics")]
pub(super) const METRIC_INVENTORY: &str = "lance_cleanup_inventory_total";
/// Bytes written by completed cleanup merges.
#[cfg(feature = "metrics")]
pub(super) const METRIC_SPILL_BYTES: &str = "lance_cleanup_spill_bytes_total";
/// Hash partitions spilled by completed cleanup merges.
#[cfg(feature = "metrics")]
pub(super) const METRIC_SPILL_PARTITIONS: &str = "lance_cleanup_spill_partitions_total";
/// Data and payload files selected for deletion from expired manifests.
#[cfg(feature = "metrics")]
pub(super) const METRIC_FAST_PATH_CANDIDATES: &str = "lance_cleanup_fast_path_candidates_total";
/// Cleanup manifest read attempts.
#[cfg(feature = "metrics")]
pub(super) const METRIC_MANIFEST_OPENS: &str = "lance_cleanup_manifest_opens_total";
/// Blob cleanup skips due to unresolved local references.
#[cfg(feature = "metrics")]
pub(super) const METRIC_BLOB_SKIPS: &str = "lance_cleanup_unresolved_local_reference_skips_total";
/// Index metadata entries decoded while reading manifests.
#[cfg(feature = "metrics")]
pub(super) const METRIC_INDEXES: &str = "lance_cleanup_indexes_total";
/// Objects returned by the managed-subtree listings.
#[cfg(feature = "metrics")]
pub(super) const METRIC_LISTED_OBJECTS: &str = "lance_cleanup_listed_objects_total";
/// Files classified as cleanup candidates, labelled by `kind`.
#[cfg(feature = "metrics")]
pub(super) const METRIC_CANDIDATES: &str = "lance_cleanup_candidates_total";
/// Delete requests cleanup issued, one per single-file delete or bulk batch.
#[cfg(feature = "metrics")]
pub(super) const METRIC_DELETE_REQUESTS: &str = "lance_cleanup_delete_requests_total";
/// Paths handed to delete requests.
#[cfg(feature = "metrics")]
pub(super) const METRIC_DELETE_PATHS: &str = "lance_cleanup_delete_paths_total";
/// Files removed, labelled by `kind`.
#[cfg(feature = "metrics")]
pub(super) const METRIC_FILES_REMOVED: &str = "lance_cleanup_files_removed_total";
/// Files cleanup failed to delete.
#[cfg(feature = "metrics")]
pub(super) const METRIC_FAILED_DELETES: &str = "lance_cleanup_failed_deletes_total";
/// Bytes removed, including files excluded from the per-kind counts.
#[cfg(feature = "metrics")]
pub(super) const METRIC_BYTES_REMOVED: &str = "lance_cleanup_bytes_removed_total";

/// Register the descriptions of every cleanup metric with the installed recorder.
///
/// Called at the start of each run so the descriptions also reach a recorder
/// installed after an earlier run.
#[cfg(feature = "metrics")]
pub(super) fn describe_metrics() {
    use metrics::Unit;
    metrics::describe_histogram!(
        METRIC_PHASE_DURATION,
        Unit::Seconds,
        "Time spent in one cleanup phase, by phase."
    );
    metrics::describe_counter!(
        METRIC_MANIFESTS,
        Unit::Count,
        "Manifests handled by the cleanup sweep, by outcome."
    );
    metrics::describe_counter!(
        METRIC_BLOB_SUMMARIES,
        Unit::Count,
        "Managed blob column summary lookups, by outcome."
    );
    metrics::describe_counter!(
        METRIC_INVENTORY,
        Unit::Count,
        "Inventory admission outcomes, by outcome."
    );
    metrics::describe_counter!(
        METRIC_SPILL_BYTES,
        Unit::Bytes,
        "Bytes written by completed cleanup merges."
    );
    metrics::describe_counter!(
        METRIC_SPILL_PARTITIONS,
        Unit::Count,
        "Hash partitions spilled by completed cleanup merges."
    );
    metrics::describe_counter!(
        METRIC_FAST_PATH_CANDIDATES,
        Unit::Count,
        "Data and payload files selected for deletion from expired manifests."
    );
    metrics::describe_counter!(
        METRIC_MANIFEST_OPENS,
        Unit::Count,
        "Cleanup manifest read attempts."
    );
    metrics::describe_counter!(
        METRIC_BLOB_SKIPS,
        Unit::Count,
        "Blob cleanup skips due to unresolved local references."
    );
    metrics::describe_counter!(
        METRIC_INDEXES,
        Unit::Count,
        "Index metadata entries decoded while reading manifests."
    );
    metrics::describe_counter!(
        METRIC_LISTED_OBJECTS,
        Unit::Count,
        "Objects returned by the managed-subtree listings."
    );
    metrics::describe_counter!(
        METRIC_CANDIDATES,
        Unit::Count,
        "Files classified as cleanup candidates, by kind."
    );
    metrics::describe_counter!(
        METRIC_DELETE_REQUESTS,
        Unit::Count,
        "Delete requests cleanup issued, including bulk batches."
    );
    metrics::describe_counter!(
        METRIC_DELETE_PATHS,
        Unit::Count,
        "Paths handed to delete requests."
    );
    metrics::describe_counter!(METRIC_FILES_REMOVED, Unit::Count, "Files removed, by kind.");
    metrics::describe_counter!(
        METRIC_FAILED_DELETES,
        Unit::Count,
        "Files cleanup failed to delete."
    );
    metrics::describe_counter!(
        METRIC_BYTES_REMOVED,
        Unit::Bytes,
        "Bytes removed, including files excluded from the per-kind counts."
    );
}

/// Records one cleanup phase's duration when dropped.
///
/// The timer lives for the whole phase, so early returns and errors are
/// measured too.
pub(super) struct PhaseTimer {
    phase: &'static str,
    start: Instant,
}

impl PhaseTimer {
    pub(super) fn start(phase: &'static str) -> Self {
        Self {
            phase,
            start: Instant::now(),
        }
    }
}

impl Drop for PhaseTimer {
    fn drop(&mut self) {
        record_phase_duration(self.phase, self.start.elapsed().as_secs_f64());
    }
}

fn record_phase_duration(phase: &'static str, seconds: f64) {
    #[cfg(feature = "metrics")]
    metrics::histogram!(METRIC_PHASE_DURATION, "phase" => phase).record(seconds);
    #[cfg(not(feature = "metrics"))]
    let _ = (phase, seconds);
}

pub(super) fn record_manifest(outcome: &'static str) {
    #[cfg(feature = "metrics")]
    metrics::counter!(METRIC_MANIFESTS, "outcome" => outcome).increment(1);
    #[cfg(not(feature = "metrics"))]
    let _ = outcome;
}

pub(super) fn record_blob_summary(outcome: &'static str) {
    #[cfg(feature = "metrics")]
    metrics::counter!(METRIC_BLOB_SUMMARIES, "outcome" => outcome).increment(1);
    #[cfg(not(feature = "metrics"))]
    let _ = outcome;
}

pub(super) fn record_inventory(outcome: &'static str) {
    #[cfg(feature = "metrics")]
    metrics::counter!(METRIC_INVENTORY, "outcome" => outcome).increment(1);
    #[cfg(not(feature = "metrics"))]
    let _ = outcome;
}

pub(super) fn record_spill(bytes: u64, partitions: usize) {
    #[cfg(feature = "metrics")]
    {
        metrics::counter!(METRIC_SPILL_BYTES).increment(bytes);
        metrics::counter!(METRIC_SPILL_PARTITIONS).increment(partitions as u64);
    }
    #[cfg(not(feature = "metrics"))]
    let _ = (bytes, partitions);
}

pub(super) fn record_fast_path_candidate() {
    #[cfg(feature = "metrics")]
    metrics::counter!(METRIC_FAST_PATH_CANDIDATES).increment(1);
}

pub(super) fn record_manifest_open() {
    #[cfg(feature = "metrics")]
    metrics::counter!(METRIC_MANIFEST_OPENS).increment(1);
}

pub(super) fn record_blob_skip() {
    #[cfg(feature = "metrics")]
    metrics::counter!(METRIC_BLOB_SKIPS).increment(1);
}

pub(super) fn record_indexes(count: usize) {
    #[cfg(feature = "metrics")]
    if count > 0 {
        metrics::counter!(METRIC_INDEXES).increment(count as u64);
    }
    #[cfg(not(feature = "metrics"))]
    let _ = count;
}

pub(super) fn record_listed_object() {
    #[cfg(feature = "metrics")]
    metrics::counter!(METRIC_LISTED_OBJECTS).increment(1);
}

pub(super) fn record_candidate(kind: CleanupFileKind) {
    #[cfg(feature = "metrics")]
    metrics::counter!(METRIC_CANDIDATES, "kind" => kind_label(kind)).increment(1);
    #[cfg(not(feature = "metrics"))]
    let _ = kind;
}

pub(super) fn record_delete_request(paths: usize) {
    #[cfg(feature = "metrics")]
    {
        metrics::counter!(METRIC_DELETE_REQUESTS).increment(1);
        metrics::counter!(METRIC_DELETE_PATHS).increment(paths as u64);
    }
    #[cfg(not(feature = "metrics"))]
    let _ = paths;
}

pub(super) fn record_removals(stats: &RemovalStats) {
    #[cfg(feature = "metrics")]
    {
        for (kind, count) in [
            ("manifest", stats.old_versions),
            ("data", stats.data_files_removed),
            ("transaction", stats.transaction_files_removed),
            ("index", stats.index_files_removed),
            ("deletion", stats.deletion_files_removed),
        ] {
            if count > 0 {
                metrics::counter!(METRIC_FILES_REMOVED, "kind" => kind).increment(count);
            }
        }
        if stats.failed_deletes > 0 {
            metrics::counter!(METRIC_FAILED_DELETES).increment(stats.failed_deletes);
        }
        if stats.bytes_removed > 0 {
            metrics::counter!(METRIC_BYTES_REMOVED).increment(stats.bytes_removed);
        }
    }
    #[cfg(not(feature = "metrics"))]
    let _ = stats;
}

#[cfg(feature = "metrics")]
fn kind_label(kind: CleanupFileKind) -> &'static str {
    match kind {
        CleanupFileKind::Manifest => "manifest",
        CleanupFileKind::GroupManifest => "column_manifest",
        CleanupFileKind::Data => "data",
        CleanupFileKind::Transaction => "transaction",
        CleanupFileKind::Index => "index",
        CleanupFileKind::Deletion => "deletion",
        CleanupFileKind::TemporaryManifest => "temporary_manifest",
    }
}
