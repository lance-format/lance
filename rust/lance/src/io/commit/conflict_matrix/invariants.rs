// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Properties every committed manifest must hold, whatever it was rebased over.
//!
//! These are deliberately stated over *observable* dataset state — the manifest
//! a reader loads and the rows a scan returns — rather than over the conflict
//! resolver's internals. A rewrite of conflict detection may reshape
//! `TransactionRebase` freely; it may not make one of these false.
//!
//! The battery runs after every landing in the matrix, so a bug that only shows
//! up in one cell is caught by the same code that covers the other hundred and
//! thirty-nine.
//!
//! Each one earns its place by being able to fail. `Manifest::max_field_id` is
//! deliberately *not* asserted against the schema: it is defined as the maximum
//! over the schema and the fragments, so "every schema field id is within the
//! watermark" holds by construction.
//!
//! These are all *level-independent*: "the dataset does not corrupt itself"
//! holds whatever isolation level the commit ran under. The level-relative half
//! of the suite — which pairs conflict, and what content a rebase must produce —
//! lives in `cases` and `oracle`.

use std::collections::HashSet;

use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_table::feature_flags::FLAG_RETENTION_LEASES;
use lance_table::format::Fragment;
use lance_table::system_index::frag_reuse::leases::{LeaseRequirement, RecordLineage};

use super::scenarios::{Scenario, row_counts};
use crate::Dataset;
use lance_table_runtime::frag_reuse::{leased_fragments, record_lineages};

/// Check every invariant against a landing, panicking with `context` on the
/// first failure.
///
/// `before` is the dataset the losing transaction read; `after` is what it
/// produced. `ours` names the operation that just landed, which decides whether
/// the incremental invariants apply at all.
pub(super) async fn check_all(before: &Dataset, after: &Dataset, ours: Scenario, context: &str) {
    dataset_is_internally_consistent(after, context).await;
    overlays_reference_live_fragments(after, context);
    tombstones_stay_tombstoned(before, after, context);
    if !ours.replaces_state() {
        rows_are_not_resurrected(before, after, context);
        overlays_are_not_dropped(before, after, context);
    }
    manifest_round_trips(after, context);
    dataset_scans(after, context).await;
    lease_flag_matches_list(after, context);
    leases_carry_over(before, after, ours, context);
    lease_transitions_recorded(before, after, ours, context).await;
}

/// Delegate to [`Dataset::validate`], the production integrity check.
///
/// It subsumes what this module used to assert by hand as `no_orphaned_data_file`
/// — `FileFragment::validate` opens every base data file and fails with "did not
/// have any fields in common with the dataset schema" when a pruned file was
/// reinstated (`dataset/fragment.rs`), which is the observable form of #9217.
/// Delegating gets that check against real IO rather than against the manifest
/// alone, and adds several this suite never had: fragment ids unique and sorted,
/// every data file in a fragment agreeing on length and matching `physical_rows`,
/// and deletion-vector cardinality matching `num_deleted_rows`.
///
/// It also carries the stable row id invariants, including no duplicate live row
/// id. Those are a no-op unless the fixture enables stable row ids, since
/// `validate_stable_row_ids` early-returns on datasets that do not use them.
async fn dataset_is_internally_consistent(after: &Dataset, context: &str) {
    if let Err(e) = after.validate().await {
        panic!("{context}: the committed dataset is not internally consistent: {e}");
    }
}

/// An overlay must hang off a fragment that still exists, and supply fields the
/// schema still has. A dangling overlay is unreadable.
fn overlays_reference_live_fragments(after: &Dataset, context: &str) {
    let live_fields: HashSet<i32> = after
        .manifest
        .schema
        .fields_pre_order()
        .map(|field| field.id)
        .collect();
    for fragment in after.fragments().iter() {
        for overlay in fragment.overlays.iter() {
            assert!(
                overlay
                    .data_file
                    .fields
                    .iter()
                    .any(|id| live_fields.contains(id)),
                "{context}: fragment {} has an overlay supplying fields {:?}, none of which are \
                 in the schema {live_fields:?}",
                fragment.id,
                overlay.data_file.fields,
            );
        }
    }
}

/// A field tombstoned to `-2` must stay tombstoned: its data is gone, so
/// reinstating the id would resurrect a column the writer proved was dropped.
///
/// Legacy operations do not tombstone — only the action vocabulary does — so
/// this is vacuous today and is here to fail loudly the moment that changes.
fn tombstones_stay_tombstoned(before: &Dataset, after: &Dataset, context: &str) {
    const TOMBSTONE: i32 = -2;
    let tombstoned: HashSet<String> = before
        .manifest
        .schema
        .fields_pre_order()
        .filter(|field| field.id == TOMBSTONE)
        .map(|field| field.name.clone())
        .collect();
    if tombstoned.is_empty() {
        return;
    }
    for field in after.manifest.schema.fields_pre_order() {
        if tombstoned.contains(&field.name) {
            assert_eq!(
                field.id, TOMBSTONE,
                "{context}: field {} was tombstoned and came back with id {}",
                field.name, field.id,
            );
        }
    }
}

/// A fragment that survives a commit untouched must not gain rows.
///
/// Deletions are monotonic within a fragment: nothing short of a rewrite puts a
/// deleted row back. A fragment whose logical count went *up* means a stale
/// post-image overwrote a deletion file that had moved on.
fn rows_are_not_resurrected(before: &Dataset, after: &Dataset, context: &str) {
    let rewritten = rewritten_fragments(before, after);
    let was = row_counts(before);
    let now = row_counts(after);
    for (id, count) in now {
        if rewritten.contains(&id) {
            continue;
        }
        let Some(previous) = was.get(&id) else {
            // A newly minted fragment has nothing to compare against.
            continue;
        };
        assert!(
            count <= *previous,
            "{context}: fragment {id} went from {previous} live rows to {count} without being \
             rewritten — a concurrent delete was reverted",
        );
    }
}

/// A fragment that survives a commit untouched must not lose overlays.
///
/// An overlay supplies the current value of a cell. Dropping one silently
/// reverts that cell to its base value, which a reader cannot distinguish from
/// the write never having happened.
fn overlays_are_not_dropped(before: &Dataset, after: &Dataset, context: &str) {
    let rewritten = rewritten_fragments(before, after);
    let was = overlay_counts(before);
    for fragment in after.fragments().iter() {
        if rewritten.contains(&fragment.id) {
            continue;
        }
        let Some(previous) = was.get(&fragment.id) else {
            continue;
        };
        assert!(
            fragment.overlays.len() >= *previous,
            "{context}: fragment {} went from {previous} overlays to {} without being rewritten \
             — a concurrent overlay was dropped",
            fragment.id,
            fragment.overlays.len(),
        );
    }
}

/// Fragments whose data files changed identity, which is how a rewrite,
/// replacement or column update shows up. Those legitimately reset per-fragment
/// state, so the monotonic invariants skip them.
fn rewritten_fragments(before: &Dataset, after: &Dataset) -> HashSet<u64> {
    let paths = |fragment: &Fragment| {
        fragment
            .files
            .iter()
            .map(|file| file.path.clone())
            .collect::<HashSet<_>>()
    };
    let was: std::collections::HashMap<u64, HashSet<String>> = before
        .fragments()
        .iter()
        .map(|fragment| (fragment.id, paths(fragment)))
        .collect();
    after
        .fragments()
        .iter()
        .filter(|fragment| {
            was.get(&fragment.id)
                .is_none_or(|previous| *previous != paths(fragment))
        })
        .map(|fragment| fragment.id)
        .collect()
}

fn overlay_counts(dataset: &Dataset) -> std::collections::HashMap<u64, usize> {
    dataset
        .fragments()
        .iter()
        .map(|fragment| (fragment.id, fragment.overlays.len()))
        .collect()
}

/// The manifest must survive the protobuf encoding it is about to be written
/// in. A manifest that only exists in memory has not really been committed.
fn manifest_round_trips(after: &Dataset, context: &str) {
    let encoded = lance_table::format::pb::Manifest::from(after.manifest.as_ref());
    let decoded = lance_table::format::Manifest::try_from(encoded)
        .unwrap_or_else(|e| panic!("{context}: manifest failed to round-trip through pb: {e}"));
    assert_eq!(
        decoded.version, after.manifest.version,
        "{context}: manifest version changed across a pb round-trip",
    );
    assert_eq!(
        decoded.fragments.len(),
        after.manifest.fragments.len(),
        "{context}: fragment count changed across a pb round-trip",
    );
}

/// The whole point: the dataset still reads. Every invariant above is a
/// structural proxy for this one.
async fn dataset_scans(after: &Dataset, context: &str) {
    let batch = after
        .scan()
        .try_into_batch()
        .await
        .unwrap_or_else(|e| panic!("{context}: the committed dataset does not scan: {e}"));
    let expected: u64 = row_counts(after).values().sum();
    assert_eq!(
        batch.num_rows() as u64,
        expected,
        "{context}: scan returned {} rows but the manifest accounts for {expected}",
        batch.num_rows(),
    );
}

/// `FLAG_RETENTION_LEASES` must be set exactly when the lease list is nonempty, so
/// writers without lease support are fenced only while leases exist.
fn lease_flag_matches_list(after: &Dataset, context: &str) {
    let flagged = after.manifest.writer_feature_flags & FLAG_RETENTION_LEASES != 0;
    assert_eq!(
        flagged,
        !after.retention_leases().is_empty(),
        "{context}: FLAG_RETENTION_LEASES is {flagged} but the manifest lists {} leases",
        after.retention_leases().len(),
    );
}

/// The lease list a commit writes is its predecessor's with only its own lease
/// change applied. The matrix never moves the clock, so nothing expires.
///
/// Restore and overwrite remove every lease. Otherwise a listed lease survives
/// unless `ours` released it, keeping its version and creation time, and only
/// a renewal may push its expiry later. A lease absent from the predecessor can
/// only be one `ours` acquired, on the version its commit created.
fn leases_carry_over(before: &Dataset, after: &Dataset, ours: Scenario, context: &str) {
    let leases = after.retention_leases();
    let ids = leases
        .iter()
        .map(|lease| lease.id())
        .collect::<HashSet<_>>();
    assert_eq!(
        ids.len(),
        leases.len(),
        "{context}: duplicate lease IDs in {leases:?}"
    );
    if ours.replaces_state() {
        assert!(
            leases.is_empty(),
            "{context}: {} kept leases {leases:?}",
            ours.name()
        );
        return;
    }
    for previous in before.retention_leases() {
        let Some(lease) = leases.iter().find(|lease| lease.id() == previous.id()) else {
            assert_eq!(
                ours,
                Scenario::ReleaseLease,
                "{context}: lease {} was dropped by {}",
                previous.id(),
                ours.name(),
            );
            continue;
        };
        assert_eq!(lease.version(), previous.version(), "{context}");
        assert_eq!(lease.created_at(), previous.created_at(), "{context}");
        if ours == Scenario::RenewLease {
            assert!(
                lease.expires_at() >= previous.expires_at(),
                "{context}: renewing lease {} moved its expiry earlier",
                lease.id(),
            );
        } else {
            assert_eq!(lease.expires_at(), previous.expires_at(), "{context}");
        }
    }
    let previous_ids = before
        .retention_leases()
        .iter()
        .map(|lease| lease.id())
        .collect::<HashSet<_>>();
    for lease in leases.iter().filter(|l| !previous_ids.contains(&l.id())) {
        assert_eq!(
            ours,
            Scenario::AcquireLease,
            "{context}: lease {} appeared under {}",
            lease.id(),
            ours.name(),
        );
        assert_eq!(
            lease.version(),
            after.manifest.version,
            "{context}: an acquired lease must retain the version its commit created",
        );
    }
}

/// Every fragment reuse transition a lease listed after the commit requires
/// is still recorded, and a rewrite recorded a transition for every fragment
/// it replaced that such a lease requires.
async fn lease_transitions_recorded(
    before: &Dataset,
    after: &Dataset,
    ours: Scenario,
    context: &str,
) {
    if after.retention_leases().is_empty() {
        return;
    }
    let leased = leased_fragments(&after.table_view().to_table()).await;
    let before_records = fri_records(before).await;
    let required = LeaseRequirement::compute(&leased, &before_records);
    let recorded = fri_records(after)
        .await
        .iter()
        .flat_map(|record| record.sources().collect::<Vec<_>>())
        .collect::<HashSet<_>>();
    for (position, record) in before_records.iter().enumerate() {
        if required.requires_record(position) {
            for source in record.sources() {
                assert!(
                    recorded.contains(&source),
                    "{context}: {} dropped the lease-required transition from fragment {source}",
                    ours.name(),
                );
            }
        }
    }
    if ours != Scenario::Rewrite {
        return;
    }
    let live = after
        .fragments()
        .iter()
        .map(|fragment| fragment.id)
        .collect::<HashSet<_>>();
    for fragment in before.fragments().iter() {
        if !live.contains(&fragment.id) && required.requires_sources([fragment.id]) {
            assert!(
                recorded.contains(&fragment.id),
                "{context}: the rewrite replaced lease-required fragment {} without recording \
                 a transition",
                fragment.id,
            );
        }
    }
}

async fn fri_records(dataset: &Dataset) -> Vec<RecordLineage> {
    let indices = crate::index::loading::load_all_indices(dataset)
        .await
        .unwrap();
    match indices
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
    {
        Some(entry) => record_lineages(&dataset.table_view().to_table(), entry)
            .await
            .unwrap(),
        None => Vec::new(),
    }
}
