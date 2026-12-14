// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use crate::Dataset;
use crate::dataset::transaction::{Operation, Transaction, TransactionBuilder};
use crate::index::frag_reuse::{
    build_frag_reuse_index_metadata, decode_frag_reuse_ledger_from_content,
    load_frag_reuse_index_details, load_raw_frag_reuse_content,
};
use crate::index::loading::DatasetIndexInternalExt;
use lance_core::{Error, Result};
use lance_index::frag_reuse::{
    CompactFragReuseIndex, FRAG_REUSE_INDEX_NAME, FragReuseIndexDetails,
};
use lance_index::is_system_index;
use lance_index::metrics::NoOpMetricsCollector;
use lance_table::format::IndexMetadata;
#[cfg(test)]
use lance_table::io::manifest::read_manifest_indexes;
use lance_table::system_index::frag_reuse::retention::compute_v0_retention;
#[cfg(test)]
use lance_table::system_index::frag_reuse::retention::{
    is_index_remap_caught_up, reuse_chain_frag_bitmap,
};
use lance_table_runtime::frag_reuse::history::trimmable_versions;
use lance_table_runtime::frag_reuse::{
    SUPERSEDED_PRUNE_PROPERTY, SUPERSEDED_PRUNE_REBASED_TO_NOOP, TAGGED_TRIM_REBASED_TO_NOOP,
    TaggedTrimOutcome,
};
use roaring::RoaringBitmap;

impl Dataset {
    /// Opens the fragment reuse index (FRI) recorded in the dataset version this
    /// handle has loaded, or `None` if that version has none. The index is served
    /// from the session index cache, so repeated calls do not re-read it.
    ///
    /// The FRI records how physical row addresses moved in compactions run with
    /// [`CompactionOptions::defer_index_remap`]: one reuse version per compaction,
    /// applied oldest to newest. [`CompactFragReuseIndex::row_addr_remap`] gives
    /// the raw per-address result:
    ///
    /// * `None`: not mapped by any retained version. Helpers such as
    ///   [`CompactFragReuseIndex::remap_row_id`] return these unchanged.
    /// * `Some(None)`: deleted by a recorded compaction.
    /// * `Some(Some(addr))`: the last address reached through the retained
    ///   mappings, not a validated current location.
    ///
    /// # Limitations
    ///
    /// * Covers only the loaded version; check out a newer version to observe
    ///   later compactions.
    /// * Versions are trimmed by [`cleanup_frag_reuse_index`] once indices catch
    ///   up, so an unmapped address may still have moved.
    /// * Mapped destinations are not checked against the manifest and can be
    ///   stale, for example after every row of the destination fragment is deleted.
    /// * Not every compaction records an FRI: it requires `defer_index_remap`,
    ///   and fresh index-free tables without stable row ids do not receive one
    ///   automatically. Older releases refuse to open stable-row-ID snapshots
    ///   with a fragment reuse index.
    /// * Says nothing about deletion files, source-value changes, or whether an
    ///   address belongs to this table or branch.
    ///
    /// Prefer the remap methods over [`CompactFragReuseIndex::details`], which
    /// mirrors the persisted format and is not a long-term client contract.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # async fn example(dataset: &lance::Dataset) -> lance::Result<()> {
    /// let old_row_addr: u64 = 42;
    /// if let Some(frag_reuse_index) = dataset.frag_reuse_index().await? {
    ///     match frag_reuse_index.row_addr_remap().get(old_row_addr) {
    ///         None => println!("no recorded movement for {old_row_addr}"),
    ///         Some(None) => println!("row {old_row_addr} was deleted by compaction"),
    ///         Some(Some(new_row_addr)) => println!("row moved to {new_row_addr}"),
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [`CompactionOptions::defer_index_remap`]: crate::dataset::optimize::CompactionOptions::defer_index_remap
    pub async fn frag_reuse_index(&self) -> Result<Option<Arc<CompactFragReuseIndex>>> {
        self.open_frag_reuse_index(&NoOpMetricsCollector).await
    }
}

/// Cleanup a fragment reuse index based on the current condition of the indices.
///
/// An index is considered caught up against a specific reuse version if either:
/// 1. its coverage is disjoint from that version's reach (its old fragments plus
///    the forward closure of its new fragments through later rewrites), so it
///    holds nothing the version remaps (the common multi-index case: a
///    compaction rewrote a sibling index's fragments, not this one); or
/// 2. it is past the reuse version's dataset version and no old fragment in the
///    version is still in its bitmap. A missing bitmap counts as caught up, else
///    the version could never be cleaned up.
///
/// On a table without stable row ids, any retained v0 version also retains its
/// downstream producer-to-consumer hops so an index still holding raw
/// pre-compaction fragment IDs can translate all the way to live fragments,
/// while disjoint versions are removed.
///
/// Typically run after [`compact_files`] with deferred remap and per-index
/// [`remap_column_index`] have caught the indexes up.
///
/// On a table with stable row ids, cleanup removes only the oldest versions, up
/// to the first one an index of the manifest still needs, and keeps every later
/// version as it is, so an address a kept version maps still translates through
/// every later recorded move. It keeps the entry when it removes every version.
/// Nothing keeps a version for readers other than indices: once no index needs
/// it, it is removed even if an application still translates addresses through
/// it.
///
/// # Errors
///
/// Returns [`Error::RetryableCommitConflict`] if the fragment reuse index changed
/// after `dataset`'s version or if an index committed since then still needs a
/// version it removes; reload the latest version and run it again.
///
/// # Example
///
/// ```no_run
/// # use lance::dataset::index::frag_reuse::cleanup_frag_reuse_index;
/// # async fn example(dataset: &mut lance::Dataset) -> lance::Result<()> {
/// // Trim the fragment-reuse index to the versions still needed by some index.
/// cleanup_frag_reuse_index(dataset).await?;
/// # Ok(())
/// # }
/// ```
///
/// [`compact_files`]: crate::dataset::optimize::compact_files
/// [`remap_column_index`]: crate::dataset::optimize::remapping::remap_column_index
pub async fn cleanup_frag_reuse_index(dataset: &mut Dataset) -> lance_core::Result<()> {
    // check against index metadata before auto-remap
    let indices = dataset
        .table_state
        .read_index_metadata(&dataset.manifest)
        .await?;
    let Some(frag_reuse_index_meta) = indices.iter().find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
    else {
        return Ok(());
    };

    if dataset.manifest.uses_stable_row_ids() && frag_reuse_index_meta.index_version == 0 {
        return cleanup_stable_row_id_history(dataset, frag_reuse_index_meta, &indices).await;
    }

    // Hard fork by index_version: tagged histories trim per transition in
    // fresh code below, while the v0 path stays exactly as it was.
    if frag_reuse_index_meta.index_version != 0 {
        return cleanup_tagged_frag_reuse_index(dataset).await;
    }

    let frag_reuse_details = load_frag_reuse_index_details(dataset, frag_reuse_index_meta).await?;

    let retained = compute_v0_retention(&frag_reuse_details.versions, &indices);

    let mut retained_versions = Vec::with_capacity(frag_reuse_details.versions.len());
    let mut fragment_bitmaps = RoaringBitmap::new();
    for (version, keep) in frag_reuse_details.versions.iter().zip(retained) {
        if keep {
            fragment_bitmaps.extend(version.new_frag_bitmap());
            retained_versions.push(version.clone());
        }
    }

    // Return early if there is nothing to cleanup
    if retained_versions.len() == frag_reuse_details.versions.len() {
        return Ok(());
    }

    let frag_reuse_index_details = FragReuseIndexDetails {
        versions: retained_versions,
    };

    let new_index_meta = build_frag_reuse_index_metadata(
        dataset,
        Some(frag_reuse_index_meta),
        frag_reuse_index_details,
        fragment_bitmaps,
    )
    .await?;

    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![new_index_meta],
            removed_indices: vec![frag_reuse_index_meta.clone()],
        },
        None,
    );

    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await?;

    Ok(())
}

/// The stable-row-id cleanup: removes the versions [`trimmable_versions`] counts
/// from the front of the history and keeps the rest, the entry included, as is.
/// The commit validates the trim against the manifest it publishes.
async fn cleanup_stable_row_id_history(
    dataset: &mut Dataset,
    frag_reuse_index_meta: &IndexMetadata,
    indices: &[IndexMetadata],
) -> Result<()> {
    let details = load_frag_reuse_index_details(dataset, frag_reuse_index_meta).await?;
    let trimmed = trimmable_versions(&details.versions, indices);
    if trimmed == 0 {
        return Ok(());
    }
    let retained = FragReuseIndexDetails {
        versions: details.versions[trimmed..].to_vec(),
    };
    let fragment_bitmap = retained.new_frag_bitmap();
    let new_index_meta = build_frag_reuse_index_metadata(
        dataset,
        Some(frag_reuse_index_meta),
        retained,
        fragment_bitmap,
    )
    .await?;
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![new_index_meta],
            removed_indices: vec![frag_reuse_index_meta.clone()],
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await?;
    Ok(())
}

/// Segments of a logical index whose whole contribution is already served
/// directly by other retained segments of the same index.
///
/// A segment X is superseded when every fragment of its VALID COVERAGE --
/// (stored bitmap ∩ live fragments) ∪ (the destinations X reaches through the
/// transition chain, exactly as the reader derives them via `load_indices`) --
/// is directly covered by kept segments of the same logical index. Both
/// halves matter: a segment still directly covering a live fragment nobody
/// else covers is NOT superseded even if all its translated destinations are
/// taken over.
///
/// Safe by direct-coverage-wins: the reader already masks X's contribution
/// for every fragment another segment covers directly, so removing a
/// qualifying X cannot change any query result.
///
/// Refused outright when the derived listing could not verify every segment:
/// an unreadable index file leaves a healthy segment's translated coverage
/// invisible, which reads as superseded. This decision spans the whole table,
/// so any unverifiable logical index refuses it, not only the one that cannot
/// be verified.
///
/// Deterministic fixed point for mutual redundancy: segments are confirmed
/// newest-first (dataset_version, then uuid), and a segment is prunable only
/// against the direct coverage of segments already confirmed KEPT -- so of
/// two segments fully covering each other, the newest survives, and at least
/// one segment of every logical index always remains.
pub(crate) async fn derive_superseded_segments(
    dataset: &Dataset,
) -> lance_core::Result<Vec<IndexMetadata>> {
    let stored = dataset
        .table_state
        .read_index_metadata(&dataset.manifest)
        .await?;
    // The coverage derivation below flows through `load_indices`, the lenient
    // reader path: a segment whose coverage crosses an unsupported transition
    // (or an unknown envelope record) gets an empty translated bitmap, so its
    // valid coverage shrinks and the subset check could prune a segment a
    // newer client still serves. Validate the ledger strictly first, exactly
    // as `derive_tagged_trim` does. Living here (not in the caller's retry
    // loop) makes the refusal hold on every rebased re-derivation too.
    if let Some(entry) = stored
        .iter()
        .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME && idx.index_version != 0)
    {
        let content = load_raw_frag_reuse_content(dataset, entry).await?;
        let ledger = decode_frag_reuse_ledger_from_content(entry.index_version, &content).await?;
        if ledger.has_unsupported_transitions() {
            return Err(Error::not_supported(
                "the tagged FRI history carries transitions this client cannot interpret; \
                 upgrade to a newer version of Lance before pruning superseded index segments",
            ));
        }
    }
    // The reader's own coverage derivation (translated through the ledger,
    // direct-coverage-wins applied); not reimplemented here. Taken through
    // the listing that carries its own certainty: a segment the reader
    // dropped because its format marker could not be read is simply absent
    // from `load_indices`, so its translated coverage would look empty and
    // the subset check below would prune a healthy segment. The prune commits
    // one table-wide decision, so it stays fail-closed on any uncertain group.
    let listing = dataset.derived_index_listing(None).await?;
    if !listing.unverifiable.is_empty() {
        let names: Vec<&str> = listing.unverifiable.iter().map(String::as_str).collect();
        return Err(Error::index(format!(
            "could not verify the coverage of index segments before pruning superseded \
             segments: an index file of {} could not be read",
            names.join(", ")
        )));
    }
    let derived = listing.indices;
    let derived_by_uuid: HashMap<uuid::Uuid, &RoaringBitmap> = derived
        .iter()
        .filter_map(|idx| {
            idx.fragment_bitmap
                .as_ref()
                .map(|bitmap| (idx.uuid, bitmap))
        })
        .collect();
    let live = dataset.table_state.fragment_bitmap.as_ref();

    let mut groups: HashMap<&str, Vec<&IndexMetadata>> = HashMap::new();
    for index in stored.iter() {
        if is_system_index(index) {
            continue;
        }
        groups.entry(index.name.as_str()).or_default().push(index);
    }

    let mut removals = Vec::new();
    for segments in groups.into_values() {
        let mut segments = segments;
        // Newest first; uuid as a stable tie-break.
        segments.sort_by(|a, b| {
            b.dataset_version
                .cmp(&a.dataset_version)
                .then_with(|| b.uuid.cmp(&a.uuid))
        });
        let mut kept_direct = RoaringBitmap::new();
        let mut kept_any = false;
        for segment in segments {
            // A segment this build cannot serve (unknown type or newer index
            // version) is opaque: its translated coverage is invisible, so it
            // is never pruned, and it must not mask anyone -- the reader will
            // not answer queries from it, so its bitmap covers nothing.
            if !crate::index::segment::index_is_usable(segment) {
                kept_any = true;
                continue;
            }
            let Some(stored_bitmap) = segment.fragment_bitmap.as_ref() else {
                // Unknown coverage cannot be reasoned about; always keep.
                kept_any = true;
                continue;
            };
            let direct_live = stored_bitmap & live;
            let mut valid = direct_live;
            if let Some(translated) = derived_by_uuid.get(&segment.uuid) {
                valid |= *translated & live;
            }
            if kept_any && valid.is_subset(&kept_direct) {
                removals.push(segment.clone());
            } else {
                kept_any = true;
                kept_direct |= stored_bitmap & live;
            }
        }
    }
    Ok(removals)
}

/// Remove superseded segments, re-deriving on every attempt: a conflicting
/// concurrent commit (e.g. index maintenance under the same name) refreshes
/// the dataset and the removal set is recomputed against the new state.
async fn prune_superseded_segments(dataset: &mut Dataset) -> lance_core::Result<()> {
    const MAX_ATTEMPTS: usize = 5;
    let mut last_conflict = None;
    for _ in 0..MAX_ATTEMPTS {
        let removals = derive_superseded_segments(dataset).await?;
        if removals.is_empty() {
            return Ok(());
        }
        let transaction = TransactionBuilder::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![],
                removed_indices: removals,
            },
        )
        // The marker lets `finish_create_index` recognize this shape (which
        // is otherwise indistinguishable from `drop_index`) and re-derive
        // the removal set whenever the commit rebases over a concurrent
        // commit; see `SUPERSEDED_PRUNE_PROPERTY`.
        .transaction_properties(Some(Arc::new(HashMap::from([(
            SUPERSEDED_PRUNE_PROPERTY.to_string(),
            "true".to_string(),
        )]))))
        .build();
        match dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
        {
            Ok(()) => return Ok(()),
            Err(error @ Error::RetryableCommitConflict { .. })
                if error.to_string().contains(SUPERSEDED_PRUNE_REBASED_TO_NOOP) =>
            {
                // The rebase found nothing left to remove: a concurrent
                // commit changed the coverage the removal relied on, so this
                // maintenance run succeeds without writing a version.
                dataset.checkout_latest().await?;
                return Ok(());
            }
            Err(error @ Error::RetryableCommitConflict { .. }) => {
                dataset.checkout_latest().await?;
                last_conflict = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    Err(last_conflict.expect("loop only exits with a recorded conflict"))
}

/// Trim a tagged FRI entry, deriving what to keep from the CURRENT manifest.
///
/// The derivation runs again inside the commit path on every retry (see the
/// conflict resolver's `finish_create_index`), so a concurrent append lands in
/// the re-derived entry instead of being spliced away.
async fn cleanup_tagged_frag_reuse_index(dataset: &mut Dataset) -> lance_core::Result<()> {
    // Superseded segments go first, so the trim below derives against the
    // pruned world and can release transitions that only those segments
    // needed, in the same maintenance invocation.
    prune_superseded_segments(dataset).await?;

    let operation = match derive_tagged_trim(dataset).await? {
        TaggedTrimOutcome::NothingToTrim => return Ok(()),
        TaggedTrimOutcome::Replace {
            new_entry,
            current_entry,
        } => Operation::CreateIndex {
            new_indices: vec![*new_entry],
            removed_indices: vec![*current_entry],
        },
        TaggedTrimOutcome::Delete { current_entry } => Operation::CreateIndex {
            new_indices: vec![],
            removed_indices: vec![*current_entry],
        },
    };

    let transaction = Transaction::new(dataset.manifest.version, operation, None);
    match dataset.apply_tagged_frag_reuse_trim(transaction).await {
        Ok(()) => Ok(()),
        Err(error @ Error::RetryableCommitConflict { .. })
            if error.to_string().contains(TAGGED_TRIM_REBASED_TO_NOOP) =>
        {
            // The rebase found nothing left to trim: a concurrent commit
            // (e.g. an index catching up mid-trim) already satisfied this
            // maintenance run, so succeed without writing a version.
            dataset.checkout_latest().await?;
            Ok(())
        }
        Err(error) => Err(error),
    }
}

pub(crate) async fn derive_tagged_trim(dataset: &Dataset) -> Result<TaggedTrimOutcome> {
    let hook = crate::io::commit::LanceCommitHook::new(dataset.session.clone());
    lance_table_runtime::frag_reuse::derive_tagged_trim(
        &dataset.table_view().to_table(),
        Some(&hook),
    )
    .await
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::optimize::{CompactionOptions, compact_files, remapping};
    use crate::dataset::write::CommitBuilder;
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::index::frag_reuse::open_frag_reuse_index;
    use crate::index::frag_reuse_reader::tests as reader_tests;
    use crate::index::vector::details::vector_index_details_default;
    use crate::session::Session;
    use crate::session::index_caches::{
        DerivedIndexListingKey, IndexMetadataKey, QueryIndexListingKey,
    };
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
    use all_asserts::{assert_false, assert_true};
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Int32Type};
    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema};
    use futures::future::BoxFuture;
    use lance_core::ROW_ADDR;
    use lance_core::utils::address::RowAddress;
    use lance_datagen::Dimension;
    use lance_derive::async_trait;
    use lance_index::IndexType;
    use lance_index::frag_reuse::FragReuseVersion;
    use lance_index::scalar::ScalarIndexParams;
    use lance_io::object_store::ObjectStore;
    use lance_table::format::Manifest;
    use lance_table::format::pb;
    use lance_table::format::pb::transaction::Operation as PbOperation;
    use lance_table::io::commit::{
        CommitError, CommitHandler, ConditionalPutCommitHandler, ManifestLocation,
        ManifestNamingScheme, ManifestWriter,
    };
    use lance_table::transaction::action::{Action, CompositeOperation, TrimFragReuse, UserStep};
    use prost::Message;
    use std::collections::{HashMap, HashSet};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn frag_digest(id: u64) -> lance_index::frag_reuse::FragDigest {
        lance_index::frag_reuse::FragDigest {
            id,
            physical_rows: 100,
            num_deleted_rows: 0,
        }
    }

    pub fn reuse_version(dataset_version: u64, old: &[u64], new: &[u64]) -> FragReuseVersion {
        FragReuseVersion {
            dataset_version,
            groups: vec![lance_index::frag_reuse::FragReuseGroup {
                changed_row_addrs: Vec::new(),
                old_frags: old.iter().copied().map(frag_digest).collect(),
                new_frags: new.iter().copied().map(frag_digest).collect(),
            }],
        }
    }

    pub fn index_covering(dataset_version: u64, covered: &[u32]) -> IndexMetadata {
        IndexMetadata {
            uuid: uuid::Uuid::new_v4(),
            fields: vec![0],
            covering_fields: vec![],
            name: "test_idx".into(),
            dataset_version,
            fragment_bitmap: Some(RoaringBitmap::from_iter(covered.iter().copied())),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        }
    }

    fn reference_version_reaches(versions: &[FragReuseVersion]) -> Vec<RoaringBitmap> {
        let mut order: Vec<usize> = (0..versions.len()).collect();
        order.sort_by_key(|&i| versions[i].dataset_version);

        let mut reaches = vec![RoaringBitmap::new(); versions.len()];
        for (rank, &input_idx) in order.iter().enumerate() {
            let mut reachable = HashSet::new();
            let mut bitmap = RoaringBitmap::new();
            for group in &versions[input_idx].groups {
                for old_frag in &group.old_frags {
                    if let Ok(id) = u32::try_from(old_frag.id) {
                        bitmap.insert(id);
                    }
                }
                for new_frag in &group.new_frags {
                    reachable.insert(new_frag.id);
                    if let Ok(id) = u32::try_from(new_frag.id) {
                        bitmap.insert(id);
                    }
                }
            }
            for &later_idx in &order[rank + 1..] {
                for group in &versions[later_idx].groups {
                    if group.old_frags.iter().any(|f| reachable.contains(&f.id)) {
                        for new_frag in &group.new_frags {
                            reachable.insert(new_frag.id);
                            if let Ok(id) = u32::try_from(new_frag.id) {
                                bitmap.insert(id);
                            }
                        }
                    }
                }
            }
            reaches[input_idx] = bitmap;
        }
        reaches
    }

    /// The catch-up determination must not pin the FRI on an index that is
    /// simply unrelated to the compaction, while still retaining versions that a
    /// covering-but-not-yet-remapped index needs.
    #[test]
    fn test_caught_up_uses_fragment_coverage_not_only_version() {
        // A reuse version at dataset_version 10 rewrote fragments [4, 5] -> [6].
        let version = reuse_version(10, &[4, 5], &[6]);
        let reach = &reference_version_reaches(std::slice::from_ref(&version))[0];

        // Non-covering, stale version: touches none of the rewritten frags, so
        // caught up despite version 5 < 10 (the case the old gate got wrong).
        assert_true!(
            is_index_remap_caught_up(&version, &index_covering(5, &[1, 2, 3]), reach).unwrap()
        );

        // Still holds an old fragment: not caught up.
        assert_false!(
            is_index_remap_caught_up(&version, &index_covering(5, &[1, 4, 5]), reach).unwrap()
        );

        // Bitmap advanced onto the new fragment but data not yet remapped: not
        // caught up (why the reach must include new frags).
        assert_false!(
            is_index_remap_caught_up(&version, &index_covering(5, &[1, 6]), reach).unwrap()
        );

        // Built at version 10 itself: still pre-rewrite data, not caught up.
        assert_false!(
            is_index_remap_caught_up(&version, &index_covering(10, &[1, 6]), reach).unwrap()
        );

        // Built or remapped after version 10: caught up.
        assert_true!(
            is_index_remap_caught_up(&version, &index_covering(11, &[1, 6]), reach).unwrap()
        );
    }

    /// A version's reach follows chained later rewrites: a stale index touching
    /// only a *later* version's chained output must still fall to the version
    /// gate.
    #[test]
    fn test_caught_up_uses_whole_reuse_chain() {
        let v1 = reuse_version(10, &[4, 5], &[6]); // 4,5 -> 6
        let v2 = reuse_version(11, &[6], &[7]); // 6 -> 7
        let reaches = reference_version_reaches(&[v1.clone(), v2]);

        // Stale index (version 5) covering only v2's new fragment [7]: reachable
        // from v1 through v2, so not caught up on v1.
        assert_false!(
            is_index_remap_caught_up(&v1, &index_covering(5, &[1, 7]), &reaches[0]).unwrap()
        );
    }

    /// Disjoint versions are judged independently: an index rebuilt after v1
    /// over v1's output must not falsely pin an unrelated later version v2.
    #[test]
    fn test_caught_up_is_judged_per_version() {
        let v1 = reuse_version(10, &[4, 5], &[6]); // 4,5 -> 6
        let v2 = reuse_version(20, &[8, 9], &[10]); // 8,9 -> 10 (disjoint)
        let reaches = reference_version_reaches(&[v1.clone(), v2.clone()]);

        let rebuilt_after_v1 = index_covering(15, &[6]);
        assert_true!(is_index_remap_caught_up(&v1, &rebuilt_after_v1, &reaches[0]).unwrap());
        assert_true!(is_index_remap_caught_up(&v2, &rebuilt_after_v1, &reaches[1]).unwrap());
    }

    /// Whole-fragment removal (every row deleted, no replacement): an index
    /// emptied by the deletion has an empty bitmap and must count as caught up --
    /// it holds only dead rows -- else its stale version pins the removed-fragment
    /// version forever (remap hits the drop-everything path, never advancing it).
    #[test]
    fn test_caught_up_handles_fragment_removal() {
        // Reuse version 20 removed fragment [7] outright (no replacement).
        let version = reuse_version(20, &[7], &[]);
        let reach = &reference_version_reaches(std::slice::from_ref(&version))[0];

        // Index emptied by the deletion (empty bitmap): caught up.
        assert_true!(is_index_remap_caught_up(&version, &index_covering(5, &[]), reach).unwrap());

        // Bitmap still lists the removed fragment (not yet updated): retained.
        assert_false!(is_index_remap_caught_up(&version, &index_covering(5, &[7]), reach).unwrap());
    }

    #[tokio::test]
    async fn test_cleanup_frag_reuse_index() {
        let mut dataset = lance_datagen::gen_batch()
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(128)),
            )
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(6), FragmentRowCount::from(1000))
            .await
            .unwrap();

        // Create an index to be remapped
        let index_name = Some("scalar".into());
        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                index_name.clone(),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // Compact and check index not caught up
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 2_000,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let Some(frag_reuse_index_meta) = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
        else {
            panic!("Fragment reuse index must be available");
        };
        let frag_reuse_details = load_frag_reuse_index_details(&dataset, &frag_reuse_index_meta)
            .await
            .unwrap();
        assert_eq!(frag_reuse_details.versions.len(), 1);
        let indices = dataset.load_indices().await.unwrap();
        let scalar_index = indices.iter().find(|idx| idx.name == "scalar").unwrap();
        // Should not be considered caught up because index was created at an old dataset version
        assert_false!(
            is_index_remap_caught_up(
                &frag_reuse_details.versions[0],
                scalar_index,
                &reference_version_reaches(&frag_reuse_details.versions)[0],
            )
            .unwrap()
        );

        // Remap and check index is caught up
        remapping::remap_column_index(&mut dataset, &["i"], index_name.clone())
            .await
            .unwrap();
        let indices = dataset.load_indices().await.unwrap();
        let scalar_index = indices.iter().find(|idx| idx.name == "scalar").unwrap();
        assert_true!(
            is_index_remap_caught_up(
                &frag_reuse_details.versions[0],
                scalar_index,
                &reference_version_reaches(&frag_reuse_details.versions)[0],
            )
            .unwrap()
        );

        // Cleanup frag reuse index and check there is no reuse version
        let mut dataset_clone = dataset.clone();
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        let Some(frag_reuse_index_meta) = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
        else {
            panic!("Fragment reuse index must be available");
        };
        let frag_reuse_details = load_frag_reuse_index_details(&dataset, &frag_reuse_index_meta)
            .await
            .unwrap();
        assert_eq!(frag_reuse_details.versions.len(), 0);

        // Try doing a concurrent cleanup should fail with conflict
        assert!(matches!(
            cleanup_frag_reuse_index(&mut dataset_clone).await,
            Err(Error::RetryableCommitConflict { .. })
        ));
    }

    async fn collect_i32_column(
        dataset: &Dataset,
        col: &str,
        filter: &str,
        use_scalar_index: bool,
        expected_index_name: Option<&str>,
    ) -> Vec<i32> {
        let mut scanner = dataset.scan();
        scanner
            .project(&[col])
            .unwrap()
            .filter(filter)
            .unwrap()
            .use_scalar_index(use_scalar_index);
        if let Some(index_name) = expected_index_name {
            let plan = scanner.explain_plan(true).await.unwrap();
            let expected_target = format!("@{index_name}(");
            assert!(
                plan.lines().any(
                    |line| line.contains("ScalarIndexQuery") && line.contains(&expected_target)
                ),
                "expected query plan to have a ScalarIndexQuery hitting '{index_name}', got:\n{plan}"
            );
        }
        let batch = scanner.try_into_batch().await.unwrap();
        let mut values: Vec<i32> = batch
            .column_by_name(col)
            .unwrap()
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .collect();
        values.sort_unstable();
        values
    }

    #[tokio::test]
    async fn test_cleanup_v0_retains_chained_rewrites_for_stale_snapshot_index() {
        let test_dir = lance_core::utils::tempfile::TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new("j", DataType::Int32, false),
        ]));
        let make_batch = |range: std::ops::Range<i32>| {
            let vals: Vec<i32> = range.collect();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vals.clone())),
                    Arc::new(Int32Array::from(vals)),
                ],
            )
            .unwrap()
        };

        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(0..600))], schema.clone()),
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 100,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["j"],
                IndexType::Scalar,
                Some("existing".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // Snapshot taken before both chained compactions v1 and v2.
        let mut stale_ds = dataset.clone();
        let pre_v1_frags: RoaringBitmap = dataset.fragments().iter().map(|f| f.id as u32).collect();

        // v1: 6 fragments of 100 -> 3 fragments of 200.
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        // v2: 3 fragments of 200 -> 1 fragment of 600 (chains directly onto v1's output).
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 600,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        // Append 2 disjoint fragments of 100 rows and compact only them into v3.
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(600..800))], schema.clone()),
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 100,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.checkout_latest().await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        // Rebuild `existing` so it is caught up with v1, v2, and v3.
        dataset
            .create_index(
                &["j"],
                IndexType::Scalar,
                Some("existing".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        // Publish an index built on the pre-v1 snapshot; its raw manifest bitmap
        // still lists the pre-v1 source fragments.
        stale_ds
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("stale_scalar".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        dataset.checkout_latest().await.unwrap();

        let raw_indices = read_manifest_indexes(
            &dataset.table_state.object_store,
            &dataset.table_state.manifest_location,
            &dataset.manifest,
        )
        .await
        .unwrap();
        let raw_stale = raw_indices
            .iter()
            .find(|idx| idx.name == "stale_scalar")
            .unwrap();
        assert_eq!(raw_stale.fragment_bitmap.as_ref(), Some(&pre_v1_frags));

        let fri_before = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        let details_before = load_frag_reuse_index_details(&dataset, &fri_before)
            .await
            .unwrap();
        assert_eq!(details_before.versions.len(), 3);
        let expected_kept_stamps = [
            details_before.versions[0].dataset_version,
            details_before.versions[1].dataset_version,
        ];

        cleanup_frag_reuse_index(&mut dataset).await.unwrap();

        let fri_after = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        let details_after = load_frag_reuse_index_details(&dataset, &fri_after)
            .await
            .unwrap();
        let kept_stamps: Vec<u64> = details_after
            .versions
            .iter()
            .map(|v| v.dataset_version)
            .collect();
        assert_eq!(
            kept_stamps, expected_kept_stamps,
            "v1 and chained v2 must stay while disjoint v3 is dropped"
        );

        // Cold reopen: indexed query must hit `stale_scalar` and match full scan.
        let reopened = DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let indexed = collect_i32_column(
            &reopened,
            "i",
            "i >= 50 AND i < 350",
            true,
            Some("stale_scalar"),
        )
        .await;
        let full_scan =
            collect_i32_column(&reopened, "i", "i >= 50 AND i < 350", false, None).await;
        assert_eq!(indexed.len(), 300);
        assert_eq!(indexed, full_scan);
    }

    #[tokio::test]
    async fn test_cleanup_v0_conflicts_with_concurrent_create_index() {
        let test_dir = lance_core::utils::tempfile::TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new("j", DataType::Int32, false),
            Field::new("k", DataType::Int32, false),
        ]));
        let make_batch = |range: std::ops::Range<i32>| {
            let vals: Vec<i32> = range.collect();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vals.clone())),
                    Arc::new(Int32Array::from(vals.clone())),
                    Arc::new(Int32Array::from(vals)),
                ],
            )
            .unwrap()
        };

        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(0..400))], schema.clone()),
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 100,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("idx_a".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["j"],
                IndexType::Scalar,
                Some("idx_f".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // v1 compacts the first 4 fragments into 2 fragments of 200 rows.
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        // Rebuild idx_a so only idx_f pins v1.
        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("idx_a".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        // Append 2 disjoint fragments of 100 rows.
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(400..600))], schema.clone()),
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 100,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.checkout_latest().await.unwrap();

        // Independent session B reads before v2.
        let mut session_b = DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();

        // v2 compacts only the 2 appended fragments into 1 fragment of 200 rows.
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        // Independent session A reads after v2 (neither idx_a nor idx_f covers v2,
        // so session A plans to keep v1 and drop v2).
        let mut session_a = DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();

        // Session B wins first: commits idx_b (built before v2) without touching FRI.
        session_b
            .create_index(
                &["k"],
                IndexType::Scalar,
                Some("idx_b".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // Session A's stale cleanup must be refused with a retryable conflict instead
        // of dropping v2 out from under idx_b.
        let err = cleanup_frag_reuse_index(&mut session_a).await.unwrap_err();
        assert!(
            matches!(err, Error::RetryableCommitConflict { .. }),
            "expected RetryableCommitConflict, got {err}"
        );

        let mut reopened = DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let fri = reopened
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        let details = load_frag_reuse_index_details(&reopened, &fri)
            .await
            .unwrap();
        assert_eq!(details.versions.len(), 2, "v2 must still be present");

        // Re-running cleanup on the latest version succeeds as a no-op and keeps both versions.
        cleanup_frag_reuse_index(&mut reopened).await.unwrap();
        let fri_after = reopened
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        let details_after = load_frag_reuse_index_details(&reopened, &fri_after)
            .await
            .unwrap();
        assert_eq!(details_after.versions.len(), 2);

        let indexed =
            collect_i32_column(&reopened, "k", "k >= 420 AND k < 520", true, Some("idx_b")).await;
        let full_scan =
            collect_i32_column(&reopened, "k", "k >= 420 AND k < 520", false, None).await;
        assert_eq!(indexed.len(), 100);
        assert_eq!(indexed, full_scan);
    }

    #[rstest::rstest]
    #[case::shared_session(true)]
    #[case::independent_session(false)]
    #[tokio::test]
    async fn test_cleanup_v0_wins_first_conflicts_stale_create_index(#[case] shared_session: bool) {
        let test_dir = lance_core::utils::tempfile::TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new("j", DataType::Int32, false),
            Field::new("k", DataType::Int32, false),
        ]));
        let make_batch = |range: std::ops::Range<i32>| {
            let vals: Vec<i32> = range.collect();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vals.clone())),
                    Arc::new(Int32Array::from(vals.clone())),
                    Arc::new(Int32Array::from(vals)),
                ],
            )
            .unwrap()
        };

        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(0..400))], schema.clone()),
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 100,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("idx_a".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["j"],
                IndexType::Scalar,
                Some("idx_f".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // v1 compacts the first 4 fragments into 2 fragments of 200 rows.
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        // Rebuild idx_a so only idx_f pins v1.
        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("idx_a".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        // Append 2 disjoint fragments of 100 rows.
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(400..600))], schema.clone()),
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 100,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.checkout_latest().await.unwrap();

        // Stale builder reads BEFORE v2, using either the SAME session (so the
        // Rewrite transaction with in-memory `frag_reuse_index: Some(...)` is
        // in its session cache) or an independent session.
        let mut stale_builder = if shared_session {
            dataset.clone()
        } else {
            DatasetBuilder::from_uri(test_dir.as_str())
                .with_session(Arc::new(Session::default()))
                .load()
                .await
                .unwrap()
        };

        // v2 compacts only the 2 appended fragments into 1 fragment of 200 rows.
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        // Cleanup wins first and drops v2 (retaining only v1, which idx_f pins).
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        let fri = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        let details = load_frag_reuse_index_details(&dataset, &fri).await.unwrap();
        assert_eq!(details.versions.len(), 1, "cleanup should drop disjoint v2");

        // Now stale_builder tries to commit an index covering the retired v2
        // sources whose mapping was already dropped: must fail with a retryable
        // conflict rather than publishing dangling fragment addresses.
        let err = stale_builder
            .create_index(
                &["k"],
                IndexType::Scalar,
                Some("idx_b".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::RetryableCommitConflict { .. }),
            "shared_session={shared_session}: expected RetryableCommitConflict, got {err}"
        );

        let reopened = DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        assert!(
            reopened
                .load_index_by_name("idx_b")
                .await
                .unwrap()
                .is_none(),
            "conflicting stale index must not be committed"
        );
    }

    #[derive(Default)]
    struct BeforeFirstIndexCommit {
        hook: Mutex<Option<BoxFuture<'static, ()>>>,
        attempts: AtomicUsize,
    }

    impl std::fmt::Debug for BeforeFirstIndexCommit {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("BeforeFirstIndexCommit")
                .finish_non_exhaustive()
        }
    }

    #[async_trait]
    impl CommitHandler for BeforeFirstIndexCommit {
        async fn commit(
            &self,
            manifest: &mut Manifest,
            indices: Option<Vec<IndexMetadata>>,
            base_path: &object_store::path::Path,
            object_store: &ObjectStore,
            manifest_writer: ManifestWriter,
            naming_scheme: ManifestNamingScheme,
            transaction: Option<lance_table::format::Transaction>,
        ) -> std::result::Result<ManifestLocation, CommitError> {
            let is_index = transaction
                .as_ref()
                .and_then(|transaction| transaction.as_pb().operation.as_ref())
                .is_some_and(|operation| matches!(operation, PbOperation::CreateIndex(_)));
            if is_index {
                self.attempts.fetch_add(1, Ordering::SeqCst);
                let hook = self.hook.lock().unwrap().take();
                if let Some(hook) = hook {
                    hook.await;
                }
            }
            ConditionalPutCommitHandler
                .commit(
                    manifest,
                    indices,
                    base_path,
                    object_store,
                    manifest_writer,
                    naming_scheme,
                    transaction,
                )
                .await
        }
    }

    #[tokio::test]
    async fn test_cleanup_v0_slipping_between_index_check_and_write_preserves_query_correctness() {
        let test_dir = lance_core::utils::tempfile::TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new("j", DataType::Int32, false),
            Field::new("k", DataType::Int32, false),
        ]));
        let make_batch = |range: std::ops::Range<i32>| {
            let vals: Vec<i32> = range.collect();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vals.clone())),
                    Arc::new(Int32Array::from(vals.clone())),
                    Arc::new(Int32Array::from(vals)),
                ],
            )
            .unwrap()
        };

        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(0..400))], schema.clone()),
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 100,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("idx_a".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["j"],
                IndexType::Scalar,
                Some("idx_f".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("idx_a".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(400..600))], schema.clone()),
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 100,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.checkout_latest().await.unwrap();

        let uri = test_dir.as_str().to_string();
        let race = Arc::new(BeforeFirstIndexCommit {
            hook: Mutex::new(Some(Box::pin(async move {
                let mut cleaner = DatasetBuilder::from_uri(&uri)
                    .with_session(Arc::new(Session::default()))
                    .load()
                    .await
                    .unwrap();
                cleanup_frag_reuse_index(&mut cleaner).await.unwrap();
            }))),
            ..Default::default()
        });
        let mut stale_builder = DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .with_commit_handler(race.clone())
            .load()
            .await
            .unwrap();

        // v2 compacts only the 2 appended fragments into a new live output fragment;
        // attempt 1 of stale_builder checks v2 while it is still in the FRI, then
        // our commit hook runs cleanup (dropping v2) before attempt 1's write.
        // Per Lance's untagged-v0 concurrent-reindex contract, attempt 2 commits
        // with coverage disjoint from v2's live output (those rows fall back to
        // scan until reindex) and queries remain 100% accurate.
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let v2_output_frag = dataset.manifest.max_fragment_id.unwrap();

        stale_builder
            .create_index(
                &["k"],
                IndexType::Scalar,
                Some("idx_b".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        assert_eq!(race.attempts.load(Ordering::SeqCst), 2);

        let reopened = DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let idx_b = reopened.load_index_by_name("idx_b").await.unwrap().unwrap();
        assert!(
            !idx_b
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .contains(v2_output_frag),
            "trimmed v2 must not translate idx_b onto live fragment {v2_output_frag}"
        );
        let fri = reopened
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        let details = load_frag_reuse_index_details(&reopened, &fri)
            .await
            .unwrap();
        assert_eq!(details.versions.len(), 1);

        // Queries covering rows moved by trimmed v2 must match full scan exactly.
        let queried = collect_i32_column(&reopened, "k", "k >= 420 AND k < 520", true, None).await;
        let full_scan =
            collect_i32_column(&reopened, "k", "k >= 420 AND k < 520", false, None).await;
        assert_eq!(queried.len(), 100);
        assert_eq!(queried, full_scan);
    }

    #[tokio::test]
    async fn test_trim_frag_reuse_action_preserves_stable_v0_suffix() {
        let test_dir = lance_core::utils::tempfile::TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, false)]));
        let batch1 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..100))],
        )
        .unwrap();
        let batch2 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(100..200))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch1), Ok(batch2)], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 100,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("idx_a".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // First deferred compaction produces v0 FRI version v1; keep idx_a
        // un-remapped so it still depends on v1.
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        // Append disjoint fragments and compact only those into v0 FRI version v2.
        let batch3 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(200..300))],
        )
        .unwrap();
        let batch4 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(300..400))],
        )
        .unwrap();
        let append_reader = RecordBatchIterator::new(vec![Ok(batch3), Ok(batch4)], schema);
        dataset = Dataset::write(
            append_reader,
            test_dir.as_str(),
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: 100,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let fri_before = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .expect("v0 FRI entry must exist");
        assert_eq!(fri_before.index_version, 0);
        let details_before = load_frag_reuse_index_details(&dataset, &fri_before)
            .await
            .unwrap();
        assert_eq!(details_before.versions.len(), 2);
        let v1_frags: RoaringBitmap = details_before.versions[0]
            .old_frag_ids()
            .into_iter()
            .chain(details_before.versions[0].new_frag_ids())
            .map(|id| id as u32)
            .collect();
        let v2_frags: RoaringBitmap = details_before.versions[1]
            .old_frag_ids()
            .into_iter()
            .chain(details_before.versions[1].new_frag_ids())
            .map(|id| id as u32)
            .collect();
        assert!(v1_frags.is_disjoint(&v2_frags));

        // Submit TrimFragReuse via composite action commit: stable-v0 suffix
        // retention keeps both v1 and v2 instead of proposing to drop v2.
        let read_version = dataset.version().version;
        let trim_txn = Transaction::new(
            read_version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "trim_frag_reuse",
                vec![Action::TrimFragReuse(TrimFragReuse {})],
            )])),
            None,
        );
        let _trimmed = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_experimental_composite_operations(true)
            .execute(trim_txn)
            .await
            .unwrap();

        // Reopen cold and confirm both v0 versions remain and indexed queries
        // match a full scan.
        let reopened = DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let fri_after = reopened
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .expect("v0 FRI entry must remain");
        assert_eq!(fri_after.index_version, 0);
        let details_after = load_frag_reuse_index_details(&reopened, &fri_after)
            .await
            .unwrap();
        assert_eq!(details_after.versions.len(), 2);

        for predicate in ["i = 42", "i = 250", "i >= 50 AND i < 350"] {
            let indexed = collect_i32_column(&reopened, "i", predicate, true, Some("idx_a")).await;
            let scanned = collect_i32_column(&reopened, "i", predicate, false, None).await;
            assert_eq!(indexed, scanned, "mismatch for predicate: {predicate}");
        }
    }

    #[tokio::test]
    async fn test_trim_frag_reuse_action_trims_stable_v0_prefix_and_removes_empty_history() {
        let test_dir = lance_core::utils::tempfile::TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new("j", DataType::Int32, false),
        ]));
        let make_batch = |start: i32, end: i32| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(start..end)),
                    Arc::new(Int32Array::from_iter_values(start..end)),
                ],
            )
            .unwrap()
        };
        let reader = RecordBatchIterator::new(
            vec![Ok(make_batch(0, 100)), Ok(make_batch(100, 200))],
            schema.clone(),
        );
        let mut dataset = Dataset::write(
            reader,
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 100,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("idx_a".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // First deferred compaction -> v0 FRI version v1; remap idx_a so v1 is trimmable.
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        remapping::remap_column_index(&mut dataset, &["i"], Some("idx_a".into()))
            .await
            .unwrap();

        // Append disjoint fragments and build idx_b on j after v1 (caught up with v1)
        // before the second compaction (so idx_b still needs v2).
        let append_reader = RecordBatchIterator::new(
            vec![Ok(make_batch(200, 300)), Ok(make_batch(300, 400))],
            schema,
        );
        dataset = Dataset::write(
            append_reader,
            test_dir.as_str(),
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: 100,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["j"],
                IndexType::Scalar,
                Some("idx_b".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let fri_before = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .expect("v0 FRI entry must exist");
        assert_eq!(fri_before.index_version, 0);
        let details_before = load_frag_reuse_index_details(&dataset, &fri_before)
            .await
            .unwrap();
        assert_eq!(details_before.versions.len(), 2);
        let v2_stamp = details_before.versions[1].dataset_version;

        // TrimFragReuse trims the oldest prefix (v1) and keeps the suffix (v2).
        let trim_txn = Transaction::new(
            dataset.version().version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "trim_prefix",
                vec![Action::TrimFragReuse(TrimFragReuse {})],
            )])),
            None,
        );
        dataset = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_experimental_composite_operations(true)
            .execute(trim_txn)
            .await
            .unwrap();

        let reopened = DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let fri_mid = reopened
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .expect("v2 must remain in v0 FRI");
        assert_eq!(fri_mid.index_version, 0);
        let details_mid = load_frag_reuse_index_details(&reopened, &fri_mid)
            .await
            .unwrap();
        assert_eq!(details_mid.versions.len(), 1);
        assert_eq!(details_mid.versions[0].dataset_version, v2_stamp);

        for (col, idx, predicate) in [
            ("i", "idx_a", "i = 42"),
            ("i", "idx_a", "i >= 50 AND i < 350"),
            ("j", "idx_b", "j = 250"),
            ("j", "idx_b", "j >= 50 AND j < 350"),
        ] {
            let indexed = collect_i32_column(&reopened, col, predicate, true, Some(idx)).await;
            let scanned = collect_i32_column(&reopened, col, predicate, false, None).await;
            assert_eq!(indexed, scanned, "mismatch after prefix trim: {predicate}");
        }

        // Remap idx_b so no index needs v2; TrimFragReuse now removes the empty v0 entry.
        remapping::remap_column_index(&mut dataset, &["j"], Some("idx_b".into()))
            .await
            .unwrap();
        let trim_all_txn = Transaction::new(
            dataset.version().version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "trim_all",
                vec![Action::TrimFragReuse(TrimFragReuse {})],
            )])),
            None,
        );
        let _trimmed_all = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_experimental_composite_operations(true)
            .execute(trim_all_txn)
            .await
            .unwrap();

        let reopened_final = DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        assert!(
            reopened_final
                .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                .await
                .unwrap()
                .is_none(),
            "empty v0 FRI entry should be removed when all versions are trimmed"
        );
        for (col, idx, predicate) in [
            ("i", "idx_a", "i = 42"),
            ("j", "idx_b", "j = 250"),
            ("j", "idx_b", "j >= 50 AND j < 350"),
        ] {
            let indexed =
                collect_i32_column(&reopened_final, col, predicate, true, Some(idx)).await;
            let scanned = collect_i32_column(&reopened_final, col, predicate, false, None).await;
            assert_eq!(indexed, scanned, "mismatch after full trim: {predicate}");
        }
    }

    #[tokio::test]
    async fn test_cleanup_frag_reuse_index_retains_straddling_version() {
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(500))
            .await
            .unwrap();
        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("i_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1_000,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let raw_indices = read_manifest_indexes(
            &dataset.table_state.object_store,
            &dataset.table_state.manifest_location,
            &dataset.manifest,
        )
        .await
        .unwrap();
        let fri_before = raw_indices
            .iter()
            .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
            .expect("dataset must contain a fragment reuse index");
        let details_before = load_frag_reuse_index_details(&dataset, fri_before)
            .await
            .unwrap();
        assert_eq!(details_before.versions.len(), 1);
        assert!(details_before.versions[0].groups[0].old_frags.len() >= 2);

        let fri_stamp = details_before.versions[0].dataset_version;
        let partial_old_frag = details_before.versions[0].groups[0].old_frags[0].id as u32;
        let patched_indices: Vec<IndexMetadata> = raw_indices
            .into_iter()
            .map(|mut idx| {
                if idx.name == "i_idx" {
                    idx.dataset_version = fri_stamp + 1;
                    idx.fragment_bitmap = Some(RoaringBitmap::from_iter([partial_old_frag]));
                }
                idx
            })
            .collect();
        reader_tests::persist_fixture(&mut dataset, patched_indices).await;

        let persisted_indices = dataset
            .table_state
            .read_index_metadata(&dataset.manifest)
            .await
            .unwrap();
        let patched_user_idx = persisted_indices
            .iter()
            .find(|idx| idx.name == "i_idx")
            .unwrap();
        let chain_bitmap = reuse_chain_frag_bitmap(&details_before.versions);
        assert!(matches!(
            is_index_remap_caught_up(&details_before.versions[0], patched_user_idx, &chain_bitmap),
            Err(Error::InvalidInput { .. })
        ));

        let version_before = dataset.manifest.version;
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        assert_eq!(dataset.manifest.version, version_before);

        let fri_after = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .expect("fragment reuse index must still exist");
        let details_after = load_frag_reuse_index_details(&dataset, &fri_after)
            .await
            .unwrap();
        assert_eq!(details_after.versions.len(), 1);
    }

    #[tokio::test]
    async fn test_cleanup_frag_reuse_index_corrupt_metadata_errors() {
        async fn deferred_dataset_with_fri() -> (Dataset, Vec<IndexMetadata>, IndexMetadata) {
            let mut dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(500))
                .await
                .unwrap();
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 1_000,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();

            let indices = read_manifest_indexes(
                &dataset.table_state.object_store,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap();
            let fri_entry = indices
                .iter()
                .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
                .unwrap()
                .clone();
            (dataset, indices, fri_entry)
        }

        // Case 1: Malformed inner changed_row_addrs bytes must error cleanly, not panic.
        let (mut inner_dataset, _, inner_fri) = deferred_dataset_with_fri().await;
        let mut details = load_frag_reuse_index_details(&inner_dataset, &inner_fri)
            .await
            .unwrap()
            .as_ref()
            .clone();
        details.versions[0].groups[0].changed_row_addrs = vec![0xff];
        let open_err = open_frag_reuse_index(inner_fri.uuid, &details)
            .await
            .expect_err("corrupt changed_row_addrs must return an error");
        assert!(
            matches!(open_err, Error::Index { .. }),
            "expected Error::Index, got: {open_err}"
        );
        assert!(
            open_err
                .to_string()
                .contains("failed to deserialize changed row addresses"),
            "unexpected error message: {open_err}"
        );

        let corrupt_inner_proto = pb::FragmentReuseIndexDetails {
            content: Some(pb::fragment_reuse_index_details::Content::Inline(
                (&details).into(),
            )),
        };
        let corrupt_inner_entry = IndexMetadata {
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                value: corrupt_inner_proto.encode_to_vec(),
            })),
            ..inner_fri
        };
        let patched_inner = vec![corrupt_inner_entry];
        reader_tests::persist_fixture(&mut inner_dataset, patched_inner).await;
        let inner_err = cleanup_frag_reuse_index(&mut inner_dataset)
            .await
            .expect_err("corrupt changed_row_addrs must return an error during cleanup");
        assert!(
            matches!(inner_err, Error::Index { .. }),
            "expected Error::Index, got: {inner_err}"
        );
        assert!(
            inner_err
                .to_string()
                .contains("failed to deserialize changed row addresses"),
            "unexpected error message: {inner_err}"
        );

        // Case 2: Corrupt outer protobuf bytes must surface as an error from cleanup.
        let (mut dataset, indices, fri_entry) = deferred_dataset_with_fri().await;
        let corrupt_outer_entry = IndexMetadata {
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                value: vec![0xff],
            })),
            ..fri_entry
        };
        let patched_outer = indices
            .into_iter()
            .map(|idx| {
                if idx.name == FRAG_REUSE_INDEX_NAME {
                    corrupt_outer_entry.clone()
                } else {
                    idx
                }
            })
            .collect();
        reader_tests::persist_fixture(&mut dataset, patched_outer).await;

        let err = cleanup_frag_reuse_index(&mut dataset)
            .await
            .expect_err("corrupt FRI protobuf must return an error");
        assert!(
            matches!(err, Error::IO { .. }),
            "expected Error::IO, got: {err}"
        );
        assert!(
            err.to_string().contains("failed to decode"),
            "unexpected error message: {err}"
        );
    }

    #[tokio::test]
    async fn test_v0_index_listing_cannot_be_republished_after_trim() {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_dataset(
                dir.as_str(),
                FragmentCount::from(2),
                FragmentRowCount::from(8),
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["i"],
                IndexType::ZoneMap,
                Some("i_idx".into()),
                &ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::ZoneMap),
                false,
            )
            .await
            .unwrap();
        let source = dataset.fragment_bitmap().as_ref().clone();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 16,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        dataset.delete("false").await.unwrap();
        let metadata = dataset
            .table_view()
            .to_table()
            .load_index_metadata()
            .await
            .unwrap();
        let stored = metadata.iter().find(|index| index.name == "i_idx").unwrap();
        assert_eq!(stored.fragment_bitmap.as_ref(), Some(&source));
        let projected = dataset.load_index_by_name("i_idx").await.unwrap().unwrap();
        assert_eq!(
            projected.fragment_bitmap.as_ref(),
            Some(dataset.fragment_bitmap().as_ref())
        );
        assert_ne!(stored.fragment_bitmap, projected.fragment_bitmap);

        dataset.drop_index("i_idx").await.unwrap();
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        for detached in [false, true] {
            let transaction = Transaction::new(
                dataset.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![projected.clone()],
                    removed_indices: Vec::new(),
                },
                None,
            );
            let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
                .with_detached(detached)
                .execute(transaction.clone())
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("unverified coverage"), "{error}");
            let table = dataset.table_view().to_table();
            let error = lance_table_runtime::CommitBuilder::new(table)
                .with_detached(detached)
                .execute(transaction)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("unverified coverage"), "{error}");
        }
        dataset
            .commit_existing_index_segments("i_idx", "i", vec![projected])
            .await
            .unwrap();

        let dataset = Dataset::open(dir.as_str()).await.unwrap();
        let mut indexed = dataset.scan();
        indexed.filter("i = 3").unwrap();
        let mut flat = dataset.scan();
        flat.filter("i = 3").unwrap();
        flat.use_scalar_index(false);
        let found = indexed.try_into_batch().await.unwrap();
        assert_eq!(found.num_rows(), 1);
        assert_eq!(found, flat.try_into_batch().await.unwrap());

        let mut dataset = dataset;
        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::ZoneMap);
        let direct = crate::index::CreateIndexBuilder::new(
            &mut dataset,
            &["i"],
            IndexType::ZoneMap,
            &params,
        )
        .name("direct".into())
        .execute_uncommitted()
        .await
        .unwrap();
        dataset
            .update_config([("standalone_test", "true")])
            .await
            .unwrap();
        assert!(direct.dataset_version < dataset.version_id());
        for detached in [true, false] {
            let transaction = Transaction::new(
                dataset.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![direct.clone()],
                    removed_indices: Vec::new(),
                },
                None,
            );
            let table = lance_table_runtime::CommitBuilder::new(dataset.table_view().to_table())
                .with_detached(detached)
                .execute(transaction)
                .await
                .unwrap();
            let indices = table.load_index_metadata().await.unwrap();
            let index = indices.iter().find(|index| index.name == "direct").unwrap();
            assert_eq!(index.fragment_bitmap, direct.fragment_bitmap);
        }
    }

    #[tokio::test]
    async fn test_v0_remapped_listing_cached_per_snapshot() {
        let test_dir = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_dataset(
                test_dir.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(100),
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("scalar".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let open = |session: Arc<Session>| {
            DatasetBuilder::from_uri(test_dir.as_str())
                .with_session(session)
                .load()
        };
        let scalar = |listing: &[IndexMetadata]| {
            listing
                .iter()
                .find(|idx| idx.name == "scalar")
                .cloned()
                .unwrap()
        };
        let dataset = open(Arc::new(Session::default())).await.unwrap();
        let fri = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(fri.index_version, 0);
        let raw_key = IndexMetadataKey {
            version: dataset.manifest.version,
            store_identity: &dataset.table_state.object_store.store_prefix,
            e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
        };
        let remapped_key = DerivedIndexListingKey {
            version: raw_key.version,
            store_identity: raw_key.store_identity,
            e_tag: raw_key.e_tag,
        };

        let first = dataset.load_indices().await.unwrap();
        let raw = dataset.index_cache.get_with_key(&raw_key).await.unwrap();
        assert_ne!(
            scalar(&first).fragment_bitmap,
            scalar(&raw).fragment_bitmap,
            "the listing must be remapped"
        );
        assert!(Arc::ptr_eq(&first, &dataset.load_indices().await.unwrap()));

        let uncached_session = Arc::new(Session::with_index_cache_backend(
            Arc::new(lance_core::cache::MokaCacheBackend::no_cache()),
            0,
            Default::default(),
        ));
        let uncached = open(uncached_session).await.unwrap();
        assert_eq!(*first, *uncached.load_indices().await.unwrap());

        // The runtime can cache the bitmap translation while the query
        // listing still needs to retry vector-details inference.
        let dataset = open(Arc::new(Session::default())).await.unwrap();
        let mut legacy = scalar(&raw);
        legacy.uuid = uuid::Uuid::new_v4();
        legacy.name = "legacy_vec".into();
        legacy.index_details = Some(Arc::new(vector_index_details_default()));
        let mut with_legacy = raw.as_ref().clone();
        with_legacy.push(legacy);
        dataset
            .index_cache
            .insert_with_key(&raw_key, Arc::new(with_legacy))
            .await;
        let listing = dataset.load_indices().await.unwrap();
        assert_eq!(
            scalar(&listing).fragment_bitmap,
            scalar(&first).fragment_bitmap
        );
        let remapped = dataset
            .index_cache
            .get_with_key(&remapped_key)
            .await
            .unwrap();
        assert_eq!(
            scalar(&remapped).fragment_bitmap,
            scalar(&first).fragment_bitmap
        );
        let query = dataset
            .index_cache
            .get_with_key(&QueryIndexListingKey(remapped_key))
            .await
            .unwrap();
        assert!(query.retry_derivation);
    }

    /// With more than one index on the table, remapping every index must catch
    /// all of them up so the reuse index can be trimmed.
    ///
    /// Regression: `remap_column_index` used to decide whether to remap an
    /// index's data from the presence of the old fragments in its fragment
    /// bitmap. But `load_indices` coverage-remaps the bitmap onto the new
    /// fragments in memory, and remapping the *first* index commits a manifest
    /// that persists that cleaned bitmap for the others — so remapping the
    /// remaining indexes became a silent no-op (their data was never remapped
    /// and their `dataset_version` never advanced), and the reuse index could
    /// never be trimmed.
    #[tokio::test]
    async fn test_cleanup_frag_reuse_index_multiple_indices() {
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .col("j", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(6), FragmentRowCount::from(1000))
            .await
            .unwrap();

        for col in ["i", "j"] {
            dataset
                .create_index(
                    &[col],
                    IndexType::Scalar,
                    Some(format!("{col}_idx")),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
        }

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 2_000,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let frag_reuse_index_meta = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .expect("Fragment reuse index must be available");
        let frag_reuse_details = load_frag_reuse_index_details(&dataset, &frag_reuse_index_meta)
            .await
            .unwrap();
        assert_eq!(frag_reuse_details.versions.len(), 1);

        for col in ["i", "j"] {
            remapping::remap_column_index(&mut dataset, &[col], Some(format!("{col}_idx")))
                .await
                .unwrap();
        }

        // Every index must now be caught up (data remapped, version advanced).
        let indices = dataset.load_indices().await.unwrap();
        for col in ["i", "j"] {
            let index = indices
                .iter()
                .find(|idx| idx.name == format!("{col}_idx"))
                .unwrap();
            assert!(
                is_index_remap_caught_up(
                    &frag_reuse_details.versions[0],
                    index,
                    &reference_version_reaches(&frag_reuse_details.versions)[0],
                )
                .unwrap(),
                "index {col}_idx was not caught up after remap"
            );
        }

        // ... so the reuse index trims down to zero versions.
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        let frag_reuse_index_meta = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .expect("Fragment reuse index must be available");
        let frag_reuse_details = load_frag_reuse_index_details(&dataset, &frag_reuse_index_meta)
            .await
            .unwrap();
        assert_eq!(frag_reuse_details.versions.len(), 0);

        // Data correctness, not just version bookkeeping: with the reuse index
        // trimmed there is no auto-remap safety net, so each index must resolve
        // to LIVE rows. An index whose data was not actually remapped (e.g. one
        // whose bitmap was coverage-remapped by a sibling's commit before its
        // own data remap) points at compacted-away fragments and errors on take.
        use futures::TryStreamExt;
        for col in ["i", "j"] {
            let rows: usize = dataset
                .scan()
                .filter(&format!("{col} >= 2000 AND {col} < 3000"))
                .unwrap()
                .try_into_stream()
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
                .iter()
                .map(|b| b.num_rows())
                .sum();
            assert_eq!(
                rows, 1000,
                "index {col}_idx must resolve to live rows after remap+trim"
            );
        }
    }

    /// When the reuse index has accumulated several versions, a single remap
    /// must compose them and rebuild + commit the index exactly ONCE, not once
    /// per version.
    #[tokio::test]
    async fn test_remap_index_batches_multiple_reuse_versions() {
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(8), FragmentRowCount::from(1000))
            .await
            .unwrap();
        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("i_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // Accumulate multiple reuse versions: each round deletes a prefix, which
        // shrinks fragments below target and forces another deferred compaction.
        let options = CompactionOptions {
            target_rows_per_fragment: 4_000,
            defer_index_remap: true,
            ..Default::default()
        };
        for round in 0..4 {
            dataset
                .delete(&format!("i < {}", 1_000 * (round + 1)))
                .await
                .unwrap();
            compact_files(&mut dataset, options.clone(), None)
                .await
                .unwrap();
        }

        let frag_reuse_index_meta = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .expect("Fragment reuse index must be available");
        let num_versions = load_frag_reuse_index_details(&dataset, &frag_reuse_index_meta)
            .await
            .unwrap()
            .versions
            .len();
        assert!(
            num_versions >= 2,
            "test needs multiple reuse versions to exercise batching, got {num_versions}"
        );

        // A single remap must commit exactly once, regardless of version count.
        let version_before = dataset.manifest.version;
        remapping::remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
            .await
            .unwrap();
        let commits = dataset.manifest.version - version_before;
        assert_eq!(
            commits, 1,
            "batched remap must commit once, not once per reuse version ({num_versions})"
        );

        // ... and the reuse index then trims to zero.
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        let frag_reuse_index_meta = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .expect("Fragment reuse index must be available");
        assert_eq!(
            load_frag_reuse_index_details(&dataset, &frag_reuse_index_meta)
                .await
                .unwrap()
                .versions
                .len(),
            0
        );
    }

    mod tagged_trim {
        use super::super::*;
        use crate::dataset::WriteParams;
        use crate::dataset::optimize::{CompactionOptions, compact_files};
        use crate::dataset::write::CommitBuilder;
        use crate::index::DatasetIndexExt;
        use crate::index::frag_reuse::{
            decode_frag_reuse_ledger, load_frag_reuse_records, load_raw_frag_reuse_content,
        };
        use crate::index::frag_reuse_reader::tests as reader_tests;
        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int32Type;
        use lance_index::IndexType;
        use lance_index::scalar::ScalarIndexParams;
        use lance_table::format::Fragment;
        use lance_table::format::pb::fragment_reuse_index_details as pb_fri;
        use lance_table::system_index::frag_reuse::ledger::Mapping;
        use lance_table::system_index::frag_reuse::retention::{
            TrimElement, TrimRecord, compute_tagged_retention, split_trim_elements,
        };
        use lance_table::transaction::RewriteGroup;
        use uuid::Uuid;

        fn digest(id: u64) -> pb_fri::FragmentDigest {
            pb_fri::FragmentDigest {
                id,
                physical_rows: 4,
                num_deleted_rows: 0,
            }
        }

        fn transition_element(sources: &[u64], destinations: &[u64]) -> TrimElement {
            TrimElement {
                raw: Vec::new(),
                record: TrimRecord::Transition(pb_fri::Transition {
                    sources: sources.iter().copied().map(digest).collect(),
                    destinations: destinations.iter().copied().map(digest).collect(),
                    mapping: Some(pb_fri::transition::Mapping::StablePartition(
                        pb_fri::StablePartition {
                            map_id: Uuid::new_v4().to_string(),
                            map_size_bytes: 1,
                            base_id: None,
                        },
                    )),
                }),
            }
        }

        fn legacy_element(dataset_version: u64, old: &[u64], new: &[u64]) -> TrimElement {
            TrimElement {
                raw: Vec::new(),
                record: TrimRecord::LegacyVersion(super::reuse_version(dataset_version, old, new)),
            }
        }

        fn named_index(name: &str, dataset_version: u64, covered: &[u32]) -> IndexMetadata {
            let mut index = super::index_covering(dataset_version, covered);
            index.name = name.into();
            index
        }

        fn live(fragments: &[u32]) -> RoaringBitmap {
            fragments.iter().copied().collect()
        }

        /// The per-transition retention rule (B1-B5, B7-B9): retain iff some
        /// logical index still derives coverage from the transition's sources
        /// while not directly covering every destination.
        #[test]
        fn transition_retention_rules() {
            let elements = vec![transition_element(&[1, 2], &[5, 6])];
            let retain = |indices: &[IndexMetadata]| {
                compute_tagged_retention(
                    &elements,
                    indices,
                    &live(&[3, 4, 5, 6]),
                    crate::index::segment::index_is_usable,
                )[0]
            };

            // B1: a disjoint index does not block the trim.
            assert!(!retain(&[named_index("a_idx", 1, &[3, 4])]));
            // B2: still deriving from the sources, destinations uncovered.
            assert!(retain(&[named_index("a_idx", 1, &[1, 2])]));
            // B3: partial drain (one destination still uncovered) retains.
            assert!(retain(&[named_index("a_idx", 1, &[1, 5])]));
            // B4: full direct coverage across the index's segments trims,
            // even while another segment still lists the sources.
            assert!(!retain(&[
                named_index("a_idx", 1, &[1, 2]),
                named_index("a_idx", 2, &[5, 6]),
            ]));
            // B5: segments rebuilt onto the destinations (sources gone) trim.
            assert!(!retain(&[named_index("a_idx", 2, &[5, 6])]));
            // B7: one index caught up, another still hanging off the sources.
            assert!(retain(&[
                named_index("a_idx", 2, &[5, 6]),
                named_index("b_idx", 1, &[1]),
            ]));
            // B8/B9: no indices left, nothing pins the record.
            assert!(!retain(&[]));
            // A missing bitmap imposes no constraint (v0 leniency).
            let mut no_bitmap = named_index("a_idx", 1, &[]);
            no_bitmap.fragment_bitmap = None;
            assert!(!retain(std::slice::from_ref(&no_bitmap)));
            // ... but a sibling segment with a bitmap still pins it.
            assert!(retain(&[no_bitmap, named_index("a_idx", 1, &[1])]));
            // System indices are exempt.
            assert!(!retain(&[named_index(FRAG_REUSE_INDEX_NAME, 1, &[1, 2])]));
        }

        /// B6: chain retention. A segment hanging off the head of a chain
        /// pins every downstream hop its translation path traverses; hops
        /// upstream of where the segment enters are not needed.
        #[test]
        fn chain_retention_closes_forward() {
            let elements = vec![
                transition_element(&[1], &[2]),
                transition_element(&[2], &[3]),
            ];
            // Enters at the head: both hops retained.
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[named_index("a_idx", 1, &[1])],
                    &live(&[3]),
                    crate::index::segment::index_is_usable
                ),
                vec![true, true]
            );
            // Enters mid-chain: only the downstream hop retained.
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[named_index("a_idx", 1, &[2])],
                    &live(&[3]),
                    crate::index::segment::index_is_usable
                ),
                vec![false, true]
            );
            // Fully retired: both trim together.
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[named_index("a_idx", 2, &[3])],
                    &live(&[3]),
                    crate::index::segment::index_is_usable
                ),
                vec![false, false]
            );
        }

        /// Chain retention traverses lifted legacy groups too, and a legacy
        /// version retains at whole-version granularity.
        #[test]
        fn chain_retention_spans_legacy_versions() {
            let elements = vec![
                legacy_element(10, &[1], &[2]),
                transition_element(&[2], &[3]),
            ];
            // A stale index over the legacy sources pins the version (exact
            // v0 predicate) and, transitively, the downstream transition.
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[named_index("a_idx", 5, &[1])],
                    &live(&[3]),
                    crate::index::segment::index_is_usable
                ),
                vec![true, true]
            );
            // Caught up past the legacy version and rebuilt onto the final
            // fragments: everything trims.
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[named_index("a_idx", 11, &[3])],
                    &live(&[3]),
                    crate::index::segment::index_is_usable
                ),
                vec![false, false]
            );

            // Whole-version granularity: a version with two groups where a
            // transition consumes the second group's output. An index pinning
            // the FIRST group pins the version, whose second group then pins
            // the downstream transition.
            let elements = vec![
                legacy_element(10, &[1, 5], &[2, 6]),
                transition_element(&[6], &[7]),
            ];
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[named_index("a_idx", 5, &[1])],
                    &live(&[2, 7]),
                    crate::index::segment::index_is_usable
                ),
                vec![true, true]
            );
        }

        /// A retired destination is settled for an index once every
        /// destination of the record consuming it is settled, so a stable
        /// partition followed by a compaction onto a directly covered fragment
        /// releases both. Settlement is per index and counts only usable
        /// segments.
        #[rstest::rstest]
        #[case::chain_settled_by_direct_coverage(
            vec![
                named_index("a_idx", 1, &[1, 3]),
                named_index("a_idx", 1, &[2, 4]),
                named_index("a_idx", 3, &[30]),
            ],
            &[3, 4, 30],
            vec![false, false]
        )]
        #[case::other_index_lacks_final_coverage(
            vec![
                named_index("a_idx", 1, &[1, 3]),
                named_index("a_idx", 1, &[2, 4]),
                named_index("a_idx", 3, &[30]),
                named_index("b_idx", 1, &[1, 2]),
            ],
            &[3, 4, 30],
            vec![true, true]
        )]
        #[case::final_coverage_unusable(
            vec![
                named_index("a_idx", 1, &[1, 3]),
                named_index("a_idx", 1, &[2, 4]),
                {
                    let mut unusable = named_index("a_idx", 3, &[30]);
                    unusable.index_details = unusable_details();
                    unusable
                },
            ],
            &[3, 4, 30],
            vec![true, true]
        )]
        #[case::final_destination_live_and_uncovered(
            vec![named_index("a_idx", 1, &[1, 3]), named_index("a_idx", 1, &[2, 4])],
            &[3, 4, 30],
            vec![true, true]
        )]
        fn chain_retention_settles_retired_destinations(
            #[case] indices: Vec<IndexMetadata>,
            #[case] live_fragments: &[u32],
            #[case] expected: Vec<bool>,
        ) {
            let elements = vec![
                transition_element(&[1, 2], &[10]),
                transition_element(&[10], &[30]),
            ];
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &indices,
                    &live(live_fragments),
                    crate::index::segment::index_is_usable
                ),
                expected
            );
        }

        /// A sibling destination that is live and not directly covered keeps
        /// the transition, and the forward closure keeps the settled branch's
        /// consumer with it.
        #[test]
        fn live_uncovered_sibling_destination_retains_chain() {
            let elements = vec![
                transition_element(&[1, 2], &[10, 11]),
                transition_element(&[10], &[30]),
            ];
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[
                        named_index("a_idx", 1, &[1, 3]),
                        named_index("a_idx", 1, &[2, 4]),
                        named_index("a_idx", 3, &[30]),
                    ],
                    &live(&[3, 4, 11, 30]),
                    crate::index::segment::index_is_usable
                ),
                vec![true, true]
            );
        }

        /// A retired destination that no record consumes had its rows
        /// deleted, so it leads to no live fragment and the transition is
        /// released.
        #[test]
        fn retired_destination_without_consumer_is_released() {
            let elements = vec![transition_element(&[1, 2], &[10])];
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[
                        named_index("a_idx", 1, &[1, 3]),
                        named_index("a_idx", 1, &[2, 4]),
                    ],
                    &live(&[3, 4]),
                    crate::index::segment::index_is_usable
                ),
                vec![false]
            );
        }

        /// The settledness walk treats a lifted legacy group like any other
        /// consumer, while the legacy version itself keeps the v0 predicate.
        #[test]
        fn settled_chain_passes_through_legacy_group() {
            let elements = vec![
                transition_element(&[1], &[2]),
                legacy_element(10, &[2], &[3]),
            ];
            // Rebuilt past the legacy version onto its output: settled.
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[named_index("a_idx", 11, &[1, 3])],
                    &live(&[3]),
                    crate::index::segment::index_is_usable
                ),
                vec![false, false]
            );
            // The legacy output is live and uncovered: the transition stays
            // and the forward closure keeps the legacy version it feeds.
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[named_index("a_idx", 11, &[1])],
                    &live(&[3]),
                    crate::index::segment::index_is_usable
                ),
                vec![true, true]
            );
        }

        /// Three hops fanning out to two leaves: every hop is released once
        /// both leaves are covered, and one live uncovered leaf retains all of
        /// them (the settled branch through the forward closure).
        #[test]
        fn three_hop_chain_settles_only_when_every_leaf_is_covered() {
            let elements = vec![
                transition_element(&[1], &[2]),
                transition_element(&[2], &[3, 4]),
                transition_element(&[3], &[5]),
            ];
            let retain = |covered_leaves: &[u32]| {
                compute_tagged_retention(
                    &elements,
                    &[
                        named_index("a_idx", 1, &[1]),
                        named_index("a_idx", 2, covered_leaves),
                    ],
                    &live(&[4, 5]),
                    crate::index::segment::index_is_usable,
                )
            };
            assert_eq!(retain(&[4, 5]), vec![false, false, false]);
            assert_eq!(retain(&[5]), vec![true, true, true]);
        }

        /// A consumer whose rows were all deleted has no destinations and is
        /// settled, so it does not pin the transition producing its source.
        #[test]
        fn consumer_without_destinations_is_settled() {
            let elements = vec![
                transition_element(&[1, 2], &[10, 11]),
                transition_element(&[11], &[]),
                transition_element(&[10], &[30]),
            ];
            let retain = |indices: &[IndexMetadata]| {
                compute_tagged_retention(
                    &elements,
                    indices,
                    &live(&[30]),
                    crate::index::segment::index_is_usable,
                )
            };
            assert_eq!(
                retain(&[
                    named_index("a_idx", 1, &[1, 2]),
                    named_index("a_idx", 3, &[30]),
                ]),
                vec![false, false, false]
            );
            assert_eq!(
                retain(&[named_index("a_idx", 1, &[1, 2])]),
                vec![true, true, true]
            );
        }

        /// A segment storing only fragment 1 forces transition `1 -> 2` to walk
        /// the retired descendants through all hops to the live leaf, on the
        /// heap rather than the call stack. With a second segment storing the
        /// leaf every transition is released; without it the first transition
        /// is needed and its forward closure retains all of them.
        #[test]
        fn long_chain_settles_without_deep_recursion() {
            const HOPS: u64 = 5_000;
            let elements: Vec<TrimElement> = (1..=HOPS)
                .map(|hop| transition_element(&[hop], &[hop + 1]))
                .collect();
            let leaf = (HOPS + 1) as u32;
            let pinner = named_index("a_idx", 1, &[1]);
            let retain = |indices: &[IndexMetadata]| {
                compute_tagged_retention(
                    &elements,
                    indices,
                    &live(&[leaf]),
                    crate::index::segment::index_is_usable,
                )
            };
            assert!(
                retain(&[pinner.clone(), named_index("a_idx", 2, &[leaf])])
                    .iter()
                    .all(|kept| !kept)
            );
            assert!(retain(&[pinner]).iter().all(|kept| *kept));
        }

        /// A destination deleted outright releases its transition, while a
        /// live sibling destination outside direct coverage keeps it.
        #[test]
        fn deleted_destination_releases_unless_sibling_is_live() {
            let elements = vec![transition_element(&[1, 2], &[10, 11])];
            let indices = [named_index("a_idx", 1, &[1]), named_index("a_idx", 1, &[2])];
            let retain = |live_fragments: &[u32]| {
                compute_tagged_retention(
                    &elements,
                    &indices,
                    &live(live_fragments),
                    crate::index::segment::index_is_usable,
                )
            };
            assert_eq!(retain(&[]), vec![false]);
            assert_eq!(retain(&[11]), vec![true]);
        }

        /// A fan-in with only some sources in provenance stays retained: a
        /// later segment over the other sources may complete it.
        #[test]
        fn fan_in_with_partial_provenance_retains() {
            let elements = vec![transition_element(&[1, 2], &[3])];
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[named_index("a_idx", 1, &[1])],
                    &live(&[3]),
                    crate::index::segment::index_is_usable
                ),
                vec![true]
            );
        }

        /// The walk stops at a usable segment's retired fragment, so the hop
        /// upstream of it is released; an unusable segment does not stop it.
        #[test]
        fn walk_stops_at_directly_covered_retired_fragment() {
            let elements = vec![
                transition_element(&[1], &[2]),
                transition_element(&[2], &[3]),
            ];
            let mut unusable = named_index("a_idx", 2, &[2]);
            unusable.index_details = unusable_details();
            let retain = |indices: &[IndexMetadata]| {
                compute_tagged_retention(
                    &elements,
                    indices,
                    &live(&[3]),
                    crate::index::segment::index_is_usable,
                )
            };
            assert_eq!(
                retain(&[named_index("a_idx", 1, &[1]), named_index("a_idx", 2, &[2])]),
                vec![false, true]
            );
            assert_eq!(
                retain(&[named_index("a_idx", 1, &[1]), unusable]),
                vec![true, true]
            );
        }

        /// A pin several hops upstream of the live fragment retains every hop
        /// between them; direct coverage of the live fragment releases all.
        #[test]
        fn upstream_pin_retains_every_hop_to_the_live_fragment() {
            let elements = vec![
                transition_element(&[1], &[2]),
                transition_element(&[2], &[3]),
                transition_element(&[3], &[4]),
            ];
            let retain = |indices: &[IndexMetadata]| {
                compute_tagged_retention(
                    &elements,
                    indices,
                    &live(&[4]),
                    crate::index::segment::index_is_usable,
                )
            };
            assert_eq!(
                retain(&[named_index("a_idx", 1, &[1])]),
                vec![true, true, true]
            );
            assert_eq!(
                retain(&[named_index("a_idx", 1, &[1]), named_index("a_idx", 2, &[4])]),
                vec![false, false, false]
            );
        }

        /// A wide transition whose destinations are all live and directly
        /// covered is released; one uncovered destination retains it.
        #[test]
        fn wide_transition_releases_only_when_every_destination_is_covered() {
            const WIDTH: u64 = 32_768;
            let sources: Vec<u64> = (1..=WIDTH).collect();
            let destinations: Vec<u64> = (WIDTH + 1..=2 * WIDTH).collect();
            let elements = vec![transition_element(&sources, &destinations)];
            let source_ids: Vec<u32> = sources.iter().map(|&id| id as u32).collect();
            let destination_ids: Vec<u32> = destinations.iter().map(|&id| id as u32).collect();
            let live_fragments = live(&destination_ids);
            let retain = |covered: &[u32]| {
                compute_tagged_retention(
                    &elements,
                    &[
                        named_index("a_idx", 1, &source_ids),
                        named_index("a_idx", 2, covered),
                    ],
                    &live_fragments,
                    crate::index::segment::index_is_usable,
                )
            };
            assert_eq!(retain(&destination_ids), vec![false]);
            assert_eq!(
                retain(&destination_ids[..destination_ids.len() - 1]),
                vec![true]
            );
        }

        /// Two records naming the same destination are both walked; only the
        /// one with a pin behind it is retained.
        #[test]
        fn duplicate_producers_are_both_walked() {
            let elements = vec![
                transition_element(&[1], &[5]),
                transition_element(&[2], &[5]),
            ];
            let retain = |covered: &[u32]| {
                compute_tagged_retention(
                    &elements,
                    &[named_index("a_idx", 1, covered)],
                    &live(&[5]),
                    crate::index::segment::index_is_usable,
                )
            };
            assert_eq!(retain(&[1]), vec![true, false]);
            assert_eq!(retain(&[2]), vec![false, true]);
            assert_eq!(retain(&[1, 2]), vec![true, true]);
        }

        /// Deterministic linear congruential generator for generated histories.
        struct Lcg(u64);

        impl Lcg {
            fn below(&mut self, bound: u64) -> u64 {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (self.0 >> 33) % bound
            }

            fn chance(&mut self, numerator: u64, denominator: u64) -> bool {
                self.below(denominator) < numerator
            }
        }

        struct GeneratedHistory {
            elements: Vec<TrimElement>,
            indices: Vec<IndexMetadata>,
            live: RoaringBitmap,
        }

        /// A valid history: acyclic, each fragment produced at most once and
        /// consumed at most once, ids never reused. Lifted legacy versions
        /// come first; segments are random subsets of every fragment ever
        /// named (so fan-ins get partial provenance), some unusable, some
        /// without a bitmap.
        fn generate_history(rng: &mut Lcg) -> GeneratedHistory {
            let originals = 2 + rng.below(4);
            let mut next_id = originals + 1;
            let mut available: Vec<u64> = (1..next_id).collect();
            let mut elements = Vec::new();
            let mut tagged = false;
            for position in 0..1 + rng.below(6) {
                if available.is_empty() {
                    break;
                }
                let source_count = 1 + rng.below(available.len().min(3) as u64);
                let sources: Vec<u64> = (0..source_count)
                    .map(|_| available.swap_remove(rng.below(available.len() as u64) as usize))
                    .collect();
                let destination_count = if rng.chance(1, 8) {
                    0
                } else {
                    1 + rng.below(3)
                };
                let destinations: Vec<u64> = (next_id..next_id + destination_count).collect();
                next_id += destination_count;
                available.extend(&destinations);
                tagged |= rng.chance(3, 4);
                elements.push(if tagged {
                    transition_element(&sources, &destinations)
                } else {
                    legacy_element(10 * (position + 1), &sources, &destinations)
                });
            }
            let live = available
                .iter()
                .filter(|_| rng.chance(3, 4))
                .map(|&id| id as u32)
                .collect();
            let indices = (0..rng.below(5))
                .map(|_| {
                    let name = if rng.chance(1, 3) { "b_idx" } else { "a_idx" };
                    let covered: Vec<u32> = (1..next_id)
                        .filter(|_| rng.chance(1, 3))
                        .map(|id| id as u32)
                        .collect();
                    let mut index = named_index(name, 1 + rng.below(80), &covered);
                    if rng.chance(1, 4) {
                        index.index_details = unusable_details();
                    }
                    if rng.chance(1, 10) {
                        index.fragment_bitmap = None;
                    }
                    index
                })
                .collect();
            GeneratedHistory {
                elements,
                indices,
                live,
            }
        }

        /// The retention rule written independently of the production walk:
        /// a record reaches a live fragment when one of its destinations
        /// outside direct coverage is live or consumed by a reaching record;
        /// it is pinned when a source is in provenance or a source outside
        /// direct coverage has a pinned producer. Seeds are the legacy
        /// versions failing the v0 predicate and the reaching, pinned
        /// transitions; retention is their forward closure at element
        /// granularity.
        fn reference_retention(
            elements: &[TrimElement],
            indices: &[IndexMetadata],
            live_fragments: &RoaringBitmap,
        ) -> Vec<bool> {
            struct Record {
                element: usize,
                tagged: bool,
                sources: Vec<u64>,
                destinations: Vec<u64>,
            }
            let mut records = Vec::new();
            let mut legacy_versions = Vec::new();
            for (element, trim_element) in elements.iter().enumerate() {
                match &trim_element.record {
                    TrimRecord::LegacyVersion(version) => {
                        legacy_versions.push((element, version.clone()));
                        for group in &version.groups {
                            records.push(Record {
                                element,
                                tagged: false,
                                sources: group.old_frags.iter().map(|f| f.id).collect(),
                                destinations: group.new_frags.iter().map(|f| f.id).collect(),
                            });
                        }
                    }
                    TrimRecord::Transition(transition) => records.push(Record {
                        element,
                        tagged: true,
                        sources: transition.sources.iter().map(|d| d.id).collect(),
                        destinations: transition.destinations.iter().map(|d| d.id).collect(),
                    }),
                }
            }
            let contains = |bitmap: &RoaringBitmap, id: u64| {
                u32::try_from(id).is_ok_and(|id| bitmap.contains(id))
            };

            let mut retained = vec![false; elements.len()];
            // Independent oracle for legacy seeds: sort legacy versions stably by
            // dataset_version, compute each version's reach via direct set closure,
            // and evaluate the caught-up rule without calling production helpers.
            let mut legacy_order: Vec<usize> = (0..legacy_versions.len()).collect();
            legacy_order.sort_by_key(|&i| legacy_versions[i].1.dataset_version);
            for (pos, &i) in legacy_order.iter().enumerate() {
                let (element, version) = &legacy_versions[i];
                let mut frontier: std::collections::HashSet<u64> =
                    version.new_frag_ids().into_iter().collect();
                let mut reach: std::collections::HashSet<u64> =
                    version.old_frag_ids().into_iter().collect();
                reach.extend(frontier.iter().copied());
                for &later_i in &legacy_order[pos + 1..] {
                    for group in &legacy_versions[later_i].1.groups {
                        if group.old_frags.iter().any(|f| frontier.contains(&f.id)) {
                            for f in &group.new_frags {
                                frontier.insert(f.id);
                                reach.insert(f.id);
                            }
                        }
                    }
                }

                let mut needs_version = false;
                for index in indices {
                    if is_system_index(index) {
                        continue;
                    }
                    if let Some(bitmap) = &index.fragment_bitmap
                        && reach.iter().all(|&id| !contains(bitmap, id))
                    {
                        continue;
                    }
                    if index.dataset_version <= version.dataset_version {
                        needs_version = true;
                        break;
                    }
                    let Some(bitmap) = &index.fragment_bitmap else {
                        continue;
                    };
                    // Both full and straddling old-fragment overlap retain the
                    // legacy version (the load path tolerates and heals
                    // straddling groups).
                    if version
                        .groups
                        .iter()
                        .any(|group| group.old_frags.iter().any(|f| contains(bitmap, f.id)))
                    {
                        needs_version = true;
                        break;
                    }
                }
                if needs_version {
                    retained[*element] = true;
                }
            }

            let mut groups: HashMap<&str, (RoaringBitmap, RoaringBitmap)> = HashMap::new();
            for index in indices {
                let group = groups.entry(index.name.as_str()).or_default();
                if let Some(bitmap) = &index.fragment_bitmap {
                    group.0 |= bitmap;
                    if crate::index::segment::index_is_usable(index) {
                        group.1 |= bitmap;
                    }
                }
            }
            fn reaches(
                record: usize,
                records: &[Record],
                direct: &RoaringBitmap,
                live: &RoaringBitmap,
                contains: &dyn Fn(&RoaringBitmap, u64) -> bool,
            ) -> bool {
                records[record].destinations.iter().any(|&d| {
                    !contains(direct, d)
                        && (contains(live, d)
                            || (0..records.len()).any(|other| {
                                records[other].sources.contains(&d)
                                    && reaches(other, records, direct, live, contains)
                            }))
                })
            }
            fn pinned(
                record: usize,
                records: &[Record],
                provenance: &RoaringBitmap,
                direct: &RoaringBitmap,
                contains: &dyn Fn(&RoaringBitmap, u64) -> bool,
            ) -> bool {
                records[record].sources.iter().any(|&s| {
                    contains(provenance, s)
                        || (!contains(direct, s)
                            && (0..records.len()).any(|other| {
                                records[other].destinations.contains(&s)
                                    && pinned(other, records, provenance, direct, contains)
                            }))
                })
            }
            for (provenance, direct) in groups.values() {
                for (index, record) in records.iter().enumerate() {
                    if record.tagged
                        && reaches(index, &records, direct, live_fragments, &contains)
                        && pinned(index, &records, provenance, direct, &contains)
                    {
                        retained[record.element] = true;
                    }
                }
            }

            loop {
                let mut changed = false;
                for record in &records {
                    if !retained[record.element] {
                        continue;
                    }
                    for consumer in &records {
                        if !retained[consumer.element]
                            && consumer
                                .sources
                                .iter()
                                .any(|s| record.destinations.contains(s))
                        {
                            retained[consumer.element] = true;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    return retained;
                }
            }
        }

        /// The production walk agrees with the independent reference on
        /// generated valid histories.
        #[test]
        fn retention_matches_reference_on_generated_histories() {
            let mut rng = Lcg(0x5eed_f00d);
            for case in 0..400 {
                let history = generate_history(&mut rng);
                assert_eq!(
                    compute_tagged_retention(
                        &history.elements,
                        &history.indices,
                        &history.live,
                        crate::index::segment::index_is_usable
                    ),
                    reference_retention(&history.elements, &history.indices, &history.live),
                    "case {case}"
                );
            }
        }

        async fn reserve_fragments(dataset: &mut Dataset, num_fragments: u32) {
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::ReserveFragments { num_fragments },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
        }

        async fn commit_stable_partition(
            dataset: Dataset,
            source_ids: &[u64],
            dest_base_id: u64,
        ) -> Dataset {
            let old_fragments: Vec<Fragment> = source_ids
                .iter()
                .map(|id| {
                    dataset
                        .fragments()
                        .iter()
                        .find(|f| f.id == *id)
                        .unwrap()
                        .clone()
                })
                .collect();
            let (transition, destinations) =
                reader_tests::prepare_partition(&dataset, source_ids, dest_base_id).await;
            let read_version = dataset.manifest.version;
            let frag_reuse_index = Some(
                crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
                    .await
                    .unwrap(),
            );
            CommitBuilder::new(Arc::new(dataset))
                .execute(Transaction::new(
                    read_version,
                    Operation::Rewrite {
                        groups: vec![RewriteGroup {
                            old_fragments,
                            new_fragments: destinations,
                        }],
                        rewritten_indices: vec![],
                        frag_reuse_index,
                    },
                    None,
                ))
                .await
                .unwrap()
        }

        async fn fri_entry(dataset: &Dataset) -> Option<IndexMetadata> {
            crate::index::loading::load_all_indices(dataset)
                .await
                .unwrap()
                .iter()
                .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
                .cloned()
        }

        async fn sorted_values(dataset: &Dataset) -> Vec<i32> {
            let batch = dataset.scan().try_into_batch().await.unwrap();
            let mut values: Vec<i32> = batch["i"]
                .as_primitive::<Int32Type>()
                .iter()
                .map(|value| value.unwrap())
                .collect();
            values.sort_unstable();
            values
        }

        /// The full trim lifecycle on a tagged table: retained while the
        /// index still derives from the sources, deleted outright once the
        /// index is rebuilt over the destinations (C3), with the sticky
        /// feature flags left set and the table still fully usable.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn trim_lifecycle_retains_then_deletes() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 20).await;
            let before = sorted_values(&dataset).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let entry = fri_entry(&dataset).await.unwrap();
            assert_eq!(entry.index_version, 1);

            // Still deriving: the trim must be a no-op (no commit at all).
            let version_before = dataset.manifest.version;
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(dataset.manifest.version, version_before);
            assert_eq!(fri_entry(&dataset).await.unwrap().uuid, entry.uuid);

            // Drain: rebuild the index over the destinations (the gate must
            // admit user index maintenance on a tagged table).
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();

            // Fully drained: the entry is deleted outright.
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(fri_entry(&dataset).await.is_none());
            let flag = lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
            assert_eq!(dataset.manifest.reader_feature_flags & flag, flag);
            assert_eq!(dataset.manifest.writer_feature_flags & flag, flag);

            // The (still-flagged) table keeps working: reads, filtered reads,
            // and new writes.
            assert_eq!(sorted_values(&dataset).await, before);
            assert_eq!(dataset.count_rows(Some("i >= 4".into())).await.unwrap(), 4);
            let batch = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step_custom::<Int32Type>(100, 1))
                .into_batch_rows(lance_datagen::RowCount::from(4))
                .unwrap();
            let dataset = crate::dataset::InsertBuilder::new(Arc::new(dataset))
                .with_params(&WriteParams {
                    mode: crate::dataset::WriteMode::Append,
                    ..Default::default()
                })
                .execute(vec![batch])
                .await
                .unwrap();
            assert_eq!(dataset.count_rows(None).await.unwrap(), 12);
        }

        /// Commit an `i_idx` BTree segment built over exactly `fragments`.
        async fn commit_segment_over_fragments(dataset: &mut Dataset, fragments: &[u32]) -> Uuid {
            let params = ScalarIndexParams::default();
            let mut segment =
                crate::index::CreateIndexBuilder::new(dataset, &["i"], IndexType::BTree, &params)
                    .name("i_idx_segment".into())
                    .fragments(fragments.to_vec())
                    .execute_uncommitted()
                    .await
                    .unwrap();
            segment.name = "i_idx".into();
            let uuid = segment.uuid;
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![segment],
                            removed_indices: vec![],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
            uuid
        }

        /// A stable partition whose destinations were compacted away is
        /// released once the compacted fragment is covered directly, even
        /// though its own destinations are in no segment's bitmap: the
        /// retired destinations are settled through their consumer. Both
        /// older segments keep live fragments of their own, so they stay, and
        /// every row is still served by the index exactly once.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn trim_releases_chain_settled_by_direct_coverage() {
            // Fragments 0 and 1 hold four rows each, 2 and 3 hold eight, so
            // the compaction below merges only the partition's destinations.
            let dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
                .await
                .unwrap();
            let batch = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step_custom::<Int32Type>(8, 1))
                .into_batch_rows(lance_datagen::RowCount::from(16))
                .unwrap();
            let mut dataset = crate::dataset::InsertBuilder::new(Arc::new(dataset))
                .with_params(&WriteParams {
                    mode: crate::dataset::WriteMode::Append,
                    max_rows_per_file: 8,
                    ..Default::default()
                })
                .execute(vec![batch])
                .await
                .unwrap();
            assert_eq!(
                dataset.fragments().iter().map(|f| f.id).collect::<Vec<_>>(),
                vec![0, 1, 2, 3]
            );
            let segment_a = commit_segment_over_fragments(&mut dataset, &[0, 2]).await;
            let segment_b = commit_segment_over_fragments(&mut dataset, &[1, 3]).await;
            reserve_fragments(&mut dataset, 20).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 8,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            let ledger = decode_frag_reuse_ledger(&dataset, &fri_entry(&dataset).await.unwrap())
                .await
                .unwrap();
            assert_eq!(ledger.transitions().len(), 2);
            let compaction = &ledger.transitions()[1];
            assert!(matches!(
                compaction.mapping(),
                Mapping::OrderedCompaction(_)
            ));
            assert_eq!(
                compaction
                    .sources()
                    .iter()
                    .map(|d| d.id)
                    .collect::<Vec<_>>(),
                vec![10, 11]
            );
            let [compacted] = compaction.destinations() else {
                panic!("the compaction must produce one fragment");
            };
            let compacted = compacted.id as u32;
            let segment_c = commit_segment_over_fragments(&mut dataset, &[compacted]).await;

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();

            assert!(fri_entry(&dataset).await.is_none());
            let mut segments: Vec<Uuid> = stored_segments(&dataset, "i_idx")
                .await
                .iter()
                .map(|segment| segment.uuid)
                .collect();
            segments.sort();
            let mut expected = vec![segment_a, segment_b, segment_c];
            expected.sort();
            assert_eq!(segments, expected);
            for value in 0..24 {
                let mut scan = dataset.scan();
                scan.filter(&format!("i = {value}")).unwrap();
                let plan = scan.explain_plan(false).await.unwrap();
                assert!(plan.contains("ScalarIndexQuery"), "{plan}");
                assert_eq!(
                    scan.try_into_batch().await.unwrap().num_rows(),
                    1,
                    "value {value}"
                );
            }
        }

        /// Deletes after tagging (rows of one destination, then the other
        /// destination entirely) leave the history and the segment's stored
        /// provenance alone: the segment keeps translating, trim retains the
        /// transition it translates through, indexed queries equal the
        /// index-disabled scan, and draining afterwards still trims.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deletes_after_tagging_keep_translation_and_trim_honest() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let entry = fri_entry(&dataset).await.unwrap();

            // A delta segment over an appended fragment sits next to the
            // translating segment, so index retention has a sibling with live
            // coverage to compare against.
            let batch = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step_custom::<Int32Type>(100, 1))
                .into_batch_rows(lance_datagen::RowCount::from(4))
                .unwrap();
            let mut dataset = crate::dataset::InsertBuilder::new(Arc::new(dataset))
                .with_params(&WriteParams {
                    mode: crate::dataset::WriteMode::Append,
                    ..Default::default()
                })
                .execute(vec![batch])
                .await
                .unwrap();
            let appended = dataset.fragments().iter().map(|f| f.id).max().unwrap();
            let mut delta = crate::index::CreateIndexBuilder::new(
                &mut dataset,
                &["i"],
                IndexType::BTree,
                &ScalarIndexParams::default(),
            )
            .name("i_idx_delta".into())
            .fragments(vec![appended as u32])
            .execute_uncommitted()
            .await
            .unwrap();
            delta.name = "i_idx".into();
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![delta],
                            removed_indices: vec![],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
            assert_eq!(stored_segments(&dataset, "i_idx").await.len(), 2);

            // A row of F11 (odds), then every even value: all of F10 goes
            // (the fragment is dropped) and two rows of the appended fragment.
            dataset.delete("i = 5").await.unwrap();
            dataset.delete("i % 2 = 0").await.unwrap();
            assert_eq!(
                dataset.fragments().iter().map(|f| f.id).collect::<Vec<_>>(),
                vec![11, appended]
            );
            // The translating segment (provenance {0, 1}, empty against the
            // live fragments) is kept next to its delta sibling.
            let segments = stored_segments(&dataset, "i_idx").await;
            assert_eq!(segments.len(), 2, "{segments:?}");
            assert!(segments.iter().any(|segment| segment.fragment_bitmap
                == Some(roaring::RoaringBitmap::from_iter([0u32, 1]))));
            let expected = vec![1, 3, 7, 101, 103];
            assert_eq!(sorted_values(&dataset).await, expected);
            for value in [0, 1, 2, 3, 4, 5, 6, 7, 100, 101, 102, 103] {
                let mut scan = dataset.scan();
                scan.filter(&format!("i = {value}")).unwrap();
                let plan = scan.explain_plan(false).await.unwrap();
                assert!(plan.contains("ScalarIndexQuery"), "{plan}");
                assert_eq!(
                    scan.try_into_batch().await.unwrap().num_rows(),
                    usize::from(expected.contains(&value)),
                    "value {value}"
                );
            }

            // Still translating through the transition: the trim is a no-op.
            let version_before = dataset.manifest.version;
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(dataset.manifest.version, version_before);
            assert_eq!(fri_entry(&dataset).await.unwrap().uuid, entry.uuid);
            assert_eq!(sorted_values(&dataset).await, expected);

            // Draining after the deletes trims the entry away as usual.
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(fri_entry(&dataset).await.is_none());
            assert_eq!(sorted_values(&dataset).await, expected);
            assert_eq!(dataset.count_rows(Some("i = 3".into())).await.unwrap(), 1);
            assert_eq!(dataset.count_rows(Some("i = 4".into())).await.unwrap(), 0);
            assert_eq!(dataset.count_rows(Some("i = 101".into())).await.unwrap(), 1);
        }

        /// A real stable partition of an indexed table (evens to fragment 10,
        /// odds to 11), then a delete of every even row, which drops fragment
        /// 10 outright. With `cover_sibling` a segment then covers 11
        /// directly. Trims twice and returns, from a fresh session, whether
        /// the FRI entry survived the first trim; asserts the second trim
        /// changes nothing and every remaining row is answered through the
        /// index exactly once.
        async fn trim_after_destination_deleted(cover_sibling: bool) -> bool {
            let dir = lance_core::utils::tempfile::TempStrDir::default();
            let mut dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_dataset(
                    dir.as_str(),
                    FragmentCount::from(2),
                    FragmentRowCount::from(4),
                )
                .await
                .unwrap();
            dataset
                .create_index(
                    &["i"],
                    IndexType::BTree,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            reserve_fragments(&mut dataset, 20).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            let entry = fri_entry(&dataset).await.unwrap();
            dataset.delete("i % 2 = 0").await.unwrap();
            assert_eq!(
                dataset.fragments().iter().map(|f| f.id).collect::<Vec<_>>(),
                vec![11]
            );
            if cover_sibling {
                commit_segment_over_fragments(&mut dataset, &[11]).await;
            }

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            let after_first = fri_entry(&dataset).await.map(|index| index.uuid);
            let version = dataset.manifest.version;
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(
                dataset.manifest.version, version,
                "the second trim is a no-op"
            );
            assert_eq!(
                fri_entry(&dataset).await.map(|index| index.uuid),
                after_first
            );

            let dataset = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
                .with_session(Arc::new(crate::session::Session::default()))
                .load()
                .await
                .unwrap();
            assert_eq!(
                fri_entry(&dataset).await.map(|index| index.uuid),
                after_first
            );
            for value in 0..8 {
                let predicate = format!("i = {value}");
                let plan = dataset
                    .scan()
                    .filter(&predicate)
                    .unwrap()
                    .use_scalar_index(true)
                    .explain_plan(false)
                    .await
                    .unwrap();
                assert!(plan.contains("ScalarIndexQuery"), "{predicate}: {plan}");
                let indexed = filtered_values(&dataset, &predicate, true).await;
                assert_eq!(indexed, filtered_values(&dataset, &predicate, false).await);
                let expected = if value % 2 == 1 { vec![value] } else { vec![] };
                assert_eq!(indexed, expected, "{predicate}");
            }
            if let Some(uuid) = after_first {
                assert_eq!(uuid, entry.uuid, "a retained entry is left untouched");
            }
            after_first.is_some()
        }

        /// The live sibling destination is only translated, so the
        /// transition stays.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deleted_destination_with_translated_sibling_retains() {
            assert!(trim_after_destination_deleted(false).await);
        }

        /// The deleted destination pins nothing: once the sibling is covered
        /// directly the transition is released.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deleted_destination_with_covered_sibling_releases() {
            assert!(!trim_after_destination_deleted(true).await);
        }

        /// A trim committed from a stale read must re-derive at commit time:
        /// a stable-partition rewrite that landed in between keeps its
        /// transition while the drained one is still released.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn trim_rebases_over_concurrent_stable_partition() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 40).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            // Drain the index onto the destinations.
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();

            // A second stable-partition rewrite lands after the trim's read.
            let mut stale = dataset.clone();
            let dataset = commit_stable_partition(dataset, &[10, 11], 20).await;
            let current_entry = fri_entry(&dataset).await.unwrap();

            // The stale trim would have deleted the entry; the rebase must
            // keep the new transition instead.
            cleanup_frag_reuse_index(&mut stale).await.unwrap();
            let trimmed_entry = fri_entry(&stale).await.unwrap();
            assert_ne!(trimmed_entry.uuid, current_entry.uuid);
            let ledger = decode_frag_reuse_ledger(&stale, &trimmed_entry)
                .await
                .unwrap();
            assert_eq!(ledger.transitions().len(), 1);
            let kept = &ledger.transitions()[0];
            assert_eq!(
                kept.sources().iter().map(|d| d.id).collect::<Vec<_>>(),
                vec![10, 11]
            );
            assert!(matches!(kept.mapping(), Mapping::StablePartition(_)));
            // The drained transition's raw bytes are gone; the kept one's
            // content is a verbatim suffix of the previous entry.
            let previous = load_raw_frag_reuse_content(&stale, &current_entry)
                .await
                .unwrap();
            let trimmed = load_raw_frag_reuse_content(&stale, &trimmed_entry)
                .await
                .unwrap();
            assert!(previous.ends_with(&trimmed));
            assert!(trimmed.len() < previous.len());
        }

        /// Trim vs. trim mirrors the v0 cleanup-vs-cleanup conflict.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn concurrent_trims_conflict() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();

            let mut stale = dataset.clone();
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(fri_entry(&dataset).await.is_none());
            assert!(matches!(
                cleanup_frag_reuse_index(&mut stale).await,
                Err(Error::RetryableCommitConflict { .. })
            ));
        }

        /// Trim vs. tagged compaction: the freshly appended
        /// ordered-compaction transition survives the rebased trim.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn trim_rebases_over_concurrent_tagged_compaction() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 40).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();

            let mut stale = dataset.clone();
            // A tagged compaction appends an ordered-compaction transition.
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 100,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            let ledger = decode_frag_reuse_ledger(&dataset, &fri_entry(&dataset).await.unwrap())
                .await
                .unwrap();
            assert_eq!(ledger.transitions().len(), 2);

            cleanup_frag_reuse_index(&mut stale).await.unwrap();
            let trimmed_entry = fri_entry(&stale).await.unwrap();
            let ledger = decode_frag_reuse_ledger(&stale, &trimmed_entry)
                .await
                .unwrap();
            assert_eq!(ledger.transitions().len(), 1);
            assert!(matches!(
                ledger.transitions()[0].mapping(),
                Mapping::OrderedCompaction(_)
            ));
            assert_eq!(
                ledger.transitions()[0]
                    .sources()
                    .iter()
                    .map(|d| d.id)
                    .collect::<Vec<_>>(),
                vec![10, 11]
            );
        }

        /// The rebased trim settles destinations against the live fragments
        /// of the version it rebases onto: the stale read still sees the
        /// second partition's destinations live, but a concurrent compaction
        /// retires them onto a fragment a new segment covers directly, so the
        /// rebase releases every record.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn trim_rebase_settles_against_rebased_live_fragments() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 40).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            let mut dataset = commit_stable_partition(dataset, &[10, 11], 20).await;

            // The trim's read: the first partition is releasable, the second
            // is still needed because 20 and 21 are live and only translated.
            let mut stale = dataset.clone();
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 100,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            commit_delta_segment(&mut dataset, None).await;

            cleanup_frag_reuse_index(&mut stale).await.unwrap();
            assert!(
                fri_entry(&stale).await.is_none(),
                "the rebase must settle the retired destinations of the second partition"
            );
        }

        /// Commit a fresh `i_idx` delta segment built over the current
        /// (translated) table state. `covered` narrows the committed bitmap
        /// to an under-claim, standing in for a segment that directly covers
        /// only part of the destinations.
        async fn commit_delta_segment(
            dataset: &mut Dataset,
            covered: Option<&[u32]>,
        ) -> uuid::Uuid {
            let params = ScalarIndexParams::default();
            let mut delta =
                crate::index::CreateIndexBuilder::new(dataset, &["i"], IndexType::BTree, &params)
                    .name("i_idx_delta".into())
                    .execute_uncommitted()
                    .await
                    .unwrap();
            delta.name = "i_idx".into();
            if let Some(covered) = covered {
                delta.fragment_bitmap = Some(covered.iter().copied().collect());
            }
            let uuid = delta.uuid;
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![delta],
                            removed_indices: vec![],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
            uuid
        }

        async fn stored_segments(dataset: &Dataset, name: &str) -> Vec<IndexMetadata> {
            read_manifest_indexes(
                &dataset.table_state.object_store,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap()
            .into_iter()
            .filter(|idx| idx.name == name)
            .collect()
        }

        /// Full takeover: a delta directly covering everything the old
        /// segment reaches through the chain supersedes it. The prune runs
        /// in the same maintenance invocation as the trim, which then
        /// releases the transition only the pruned segment needed -- and
        /// query results are identical before and after (direct-coverage-wins
        /// already masked the pruned segment's contribution).
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn superseded_segment_pruned_then_transition_released() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let old_segment = &stored_segments(&dataset, "i_idx").await[0].clone();
            let delta = commit_delta_segment(&mut dataset, None).await;
            assert_eq!(stored_segments(&dataset, "i_idx").await.len(), 2);

            let before_all = sorted_values(&dataset).await;
            let before_filtered = dataset.count_rows(Some("i >= 4".into())).await.unwrap();

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();

            // The old segment is pruned, the delta survives...
            let segments = stored_segments(&dataset, "i_idx").await;
            assert_eq!(
                segments.iter().map(|s| s.uuid).collect::<Vec<_>>(),
                vec![delta]
            );
            assert_ne!(segments[0].uuid, old_segment.uuid);
            // ... and the same invocation's trim released the transition
            // only the pruned segment needed (the entry is fully drained).
            assert!(fri_entry(&dataset).await.is_none());
            // Safety: pruning changed no query result.
            assert_eq!(sorted_values(&dataset).await, before_all);
            assert_eq!(
                dataset.count_rows(Some("i >= 4".into())).await.unwrap(),
                before_filtered
            );
        }

        /// Union of the coverage the reader attributes to the usable
        /// segments of `name`, restricted to live fragments.
        async fn covered_fragments(dataset: &Dataset, name: &str) -> roaring::RoaringBitmap {
            let live = dataset.table_state.fragment_bitmap.as_ref();
            let mut covered = roaring::RoaringBitmap::new();
            for index in dataset.load_indices().await.unwrap().iter() {
                if index.name == name
                    && let Some(bitmap) = index.fragment_bitmap.as_ref()
                {
                    covered |= bitmap & live;
                }
            }
            covered
        }

        /// Replace the segment `uuid` of `name` with an identical one whose
        /// stored coverage narrows to `covered` -- the shape a tagged remap
        /// swap commits when the reader attributes less coverage to the
        /// segment than its stored bitmap claimed.
        async fn narrow_segment_bitmap(
            dataset: &mut Dataset,
            name: &str,
            uuid: Uuid,
            covered: &[u32],
        ) {
            let original = stored_segments(dataset, name)
                .await
                .into_iter()
                .find(|segment| segment.uuid == uuid)
                .unwrap();
            let mut narrowed = original.clone();
            narrowed.fragment_bitmap = Some(covered.iter().copied().collect());
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![narrowed],
                            removed_indices: vec![original],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
        }

        /// Residual race: the prune removes the old segment because the kept
        /// delta's coverage justifies it, and a concurrent commit replaces
        /// the delta with a narrower-coverage segment (the shape a tagged
        /// remap swap commits). Neither side removes the other's UUID, so no
        /// conflict predicate fires and the prune's commit rebases over the
        /// replacement; re-committing the stale removal would drop the old
        /// segment while its justification was withdrawn, silently losing
        /// all index coverage of destination 11. The rebase must re-derive:
        /// nothing is prunable against the narrowed delta, so the old
        /// segment survives and the prune writes no version.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn prune_rederives_over_concurrent_coverage_narrowing() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let old_segment = stored_segments(&dataset, "i_idx").await[0].clone();
            let delta = commit_delta_segment(&mut dataset, None).await;

            // The prune's read: the old segment is superseded by the delta.
            assert_eq!(
                derive_superseded_segments(&dataset)
                    .await
                    .unwrap()
                    .iter()
                    .map(|segment| segment.uuid)
                    .collect::<Vec<_>>(),
                vec![old_segment.uuid]
            );
            let covered_before = covered_fragments(&dataset, "i_idx").await;

            let mut stale = dataset.clone();
            // Concurrent replacement: the delta's coverage narrows to
            // destination 10, withdrawing the justification for pruning the
            // old segment (which alone still reaches destination 11 through
            // the transition chain).
            narrow_segment_bitmap(&mut dataset, "i_idx", delta, &[10]).await;
            let expected_version = dataset.manifest.version;

            prune_superseded_segments(&mut stale).await.unwrap();

            stale.checkout_latest().await.unwrap();
            assert_eq!(
                stale.manifest.version, expected_version,
                "the rebased no-op prune must not write a version"
            );
            let segments = stored_segments(&stale, "i_idx").await;
            assert!(
                segments.iter().any(|s| s.uuid == old_segment.uuid),
                "the rebased prune must keep the segment whose justifying coverage was withdrawn"
            );
            let covered_after = covered_fragments(&stale, "i_idx").await;
            assert!(
                covered_before.is_subset(&covered_after),
                "every fragment covered before the race must stay covered: \
                 before {covered_before:?}, after {covered_after:?}"
            );
        }

        /// A segment still directly covering a live fragment nobody else
        /// covers is NOT superseded, even with all its translated
        /// destinations taken over.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn live_direct_coverage_prevents_pruning() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 20).await;
            // Only fragment 1 is repartitioned; the old segment keeps live
            // direct coverage of fragment 0.
            let mut dataset = commit_stable_partition(dataset, &[1], 10).await;
            commit_delta_segment(&mut dataset, Some(&[10, 11])).await;

            assert!(
                derive_superseded_segments(&dataset)
                    .await
                    .unwrap()
                    .is_empty(),
                "a segment with exclusive live direct coverage must be kept"
            );
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(stored_segments(&dataset, "i_idx").await.len(), 2);
        }

        /// Partial takeover: one destination still lacks direct coverage, so
        /// the old segment stays (and so does the transition).
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn partial_takeover_keeps_segment_and_transition() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            commit_delta_segment(&mut dataset, Some(&[10])).await;

            assert!(
                derive_superseded_segments(&dataset)
                    .await
                    .unwrap()
                    .is_empty()
            );
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(stored_segments(&dataset, "i_idx").await.len(), 2);
            assert!(
                fri_entry(&dataset).await.is_some(),
                "destination 11 lacks direct coverage, so the transition stays"
            );
        }

        /// Mutual redundancy: of segments fully covering each other, exactly
        /// one survives, deterministically the newest.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn mutual_redundancy_keeps_single_newest_segment() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let _delta1 = commit_delta_segment(&mut dataset, None).await;
            let delta2 = commit_delta_segment(&mut dataset, None).await;
            assert_eq!(stored_segments(&dataset, "i_idx").await.len(), 3);

            let before = sorted_values(&dataset).await;
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            let segments = stored_segments(&dataset, "i_idx").await;
            assert_eq!(
                segments.iter().map(|s| s.uuid).collect::<Vec<_>>(),
                vec![delta2],
                "exactly the newest of the mutually redundant segments survives"
            );
            assert_eq!(sorted_values(&dataset).await, before);
        }

        /// An unknown envelope-level record may carry lineage this build
        /// cannot see: both the splice parser and the ledger refuse, so the
        /// trim never rewrites such a history.
        #[tokio::test]
        async fn unknown_envelope_record_refuses_trim() {
            use prost::Message;
            let transition = pb_fri::Transition {
                sources: vec![digest(1)],
                destinations: vec![digest(2)],
                mapping: Some(pb_fri::transition::Mapping::StablePartition(
                    pb_fri::StablePartition {
                        map_id: Uuid::new_v4().to_string(),
                        map_size_bytes: 1,
                        base_id: None,
                    },
                )),
            };
            let mut content = pb_fri::InlineContent {
                legacy_versions: vec![],
                transitions: vec![transition],
            }
            .encode_to_vec();
            prost::encoding::encode_key(
                9,
                prost::encoding::WireType::LengthDelimited,
                &mut content,
            );
            prost::encoding::encode_varint(6, &mut content);
            content.extend_from_slice(b"future");

            let Err(error) = split_trim_elements(&content) else {
                panic!("an unknown envelope record must refuse the splice")
            };
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
            let ledger =
                crate::index::frag_reuse::decode_frag_reuse_ledger_from_content(1, &content)
                    .await
                    .unwrap();
            assert!(
                ledger.has_unsupported_transitions(),
                "the ledger must report envelope-level unknowns so every \
                 maintenance path (and _fri GC) refuses consistently"
            );
        }

        /// Superseded-segment pruning derives its removal set through the
        /// lenient reader path, where coverage crossing an unknown record
        /// translates to nothing -- so a history this build cannot fully
        /// interpret must refuse the prune BEFORE any removal commit, not
        /// prune a segment a newer client still serves.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn unknown_envelope_record_refuses_pruning() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let old_segment = stored_segments(&dataset, "i_idx").await[0].clone();
            // A delta fully covering the destinations: without the unknown
            // record the old segment would be pruned (see
            // `superseded_segment_pruned_then_transition_released`).
            let delta = commit_delta_segment(&mut dataset, None).await;

            // Splice an unknown envelope-level record into the committed
            // entry, standing in for a record written by a newer Lance.
            let entry = fri_entry(&dataset).await.unwrap();
            let mut content = load_raw_frag_reuse_content(&dataset, &entry).await.unwrap();
            content.extend(reader_tests::field(9, b"future envelope record"));
            let unknown_entry = IndexMetadata {
                index_details: Some(Arc::new(prost_types::Any {
                    type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                    value: reader_tests::field(1, &content),
                })),
                ..entry.clone()
            };
            let indices = read_manifest_indexes(
                &dataset.table_state.object_store,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap()
            .into_iter()
            .map(|idx| {
                if idx.uuid == entry.uuid {
                    unknown_entry.clone()
                } else {
                    idx
                }
            })
            .collect();
            reader_tests::persist_fixture(&mut dataset, indices).await;

            let version = dataset.manifest.version;
            let error = cleanup_frag_reuse_index(&mut dataset).await.unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
            assert!(error.to_string().contains("upgrade"), "{error}");
            // The refusal fired before the removal-only commit: no new
            // version was written and the otherwise-superseded segment is
            // still present.
            assert_eq!(dataset.manifest.version, version);
            let segments = stored_segments(&dataset, "i_idx").await;
            let mut uuids: Vec<_> = segments.iter().map(|s| s.uuid).collect();
            uuids.sort();
            let mut expected = vec![old_segment.uuid, delta];
            expected.sort();
            assert_eq!(uuids, expected);
        }

        fn unusable_details() -> Option<Arc<prost_types::Any>> {
            Some(Arc::new(prost_types::Any {
                type_url: "/lance.index.FutureIndexDetails".into(),
                value: vec![],
            }))
        }

        /// Direct coverage from a segment this build cannot serve must not
        /// mask a transition: only usable segments count as taking over a
        /// destination, while any segment's provenance still pins.
        #[test]
        fn unusable_segments_do_not_mask_transition_coverage() {
            let elements = vec![transition_element(&[1, 2], &[5, 6])];
            let pinner = named_index("a_idx", 1, &[1, 2]);
            let mut unusable_taker = named_index("a_idx", 2, &[5, 6]);
            unusable_taker.index_details = unusable_details();
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[pinner.clone(), unusable_taker],
                    &live(&[5, 6]),
                    crate::index::segment::index_is_usable
                ),
                vec![true],
                "an unusable segment's bitmap must not stand in as direct coverage"
            );
            // The same takeover by a usable segment releases the transition.
            assert_eq!(
                compute_tagged_retention(
                    &elements,
                    &[pinner, named_index("a_idx", 2, &[5, 6])],
                    &live(&[5, 6]),
                    crate::index::segment::index_is_usable
                ),
                vec![false]
            );
        }

        /// Integration: an unusable segment claiming the destinations
        /// neither prunes the usable old segment nor releases the
        /// transition.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn unusable_segment_neither_masks_nor_prunes() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let old_segment = stored_segments(&dataset, "i_idx").await[0].clone();

            // A segment of a type this build has no reader for, claiming the
            // destinations directly (e.g. written by a newer Lance).
            let unusable = IndexMetadata {
                uuid: Uuid::new_v4(),
                fields: old_segment.fields.clone(),
                covering_fields: vec![],
                name: "i_idx".into(),
                dataset_version: dataset.manifest.version,
                fragment_bitmap: Some([10u32, 11].into_iter().collect()),
                index_details: unusable_details(),
                index_version: 0,
                created_at: None,
                base_id: None,
                files: None,
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
            };
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![unusable],
                            removed_indices: vec![],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            let segments = stored_segments(&dataset, "i_idx").await;
            assert!(
                segments.iter().any(|s| s.uuid == old_segment.uuid),
                "the only segment this build can serve must not be pruned"
            );
            assert_eq!(segments.len(), 2, "the unusable segment is kept too");
            assert!(
                fri_entry(&dataset).await.is_some(),
                "a destination covered only by an unusable segment keeps its transition"
            );
        }

        async fn narrow_index_bitmap(dataset: &mut Dataset, name: &str, covered: &[u32]) {
            let original = stored_segments(dataset, name).await[0].clone();
            let mut narrowed = original.clone();
            narrowed.fragment_bitmap = Some(covered.iter().copied().collect());
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![narrowed],
                            removed_indices: vec![original],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
        }

        /// A trim whose rebase finds nothing left to trim (a concurrent
        /// commit re-pinned the history mid-trim) must abort instead of
        /// writing an empty no-op version.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn rebased_noop_trim_commits_no_version() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            // Drain: the trim would delete the entry.
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();

            let mut stale = dataset.clone();
            // Concurrent commit re-pins the history: the segment's coverage
            // returns to the sources, so nothing is trimmable anymore.
            narrow_index_bitmap(&mut dataset, "i_idx", &[0, 1]).await;
            let expected_version = dataset.manifest.version;

            cleanup_frag_reuse_index(&mut stale).await.unwrap();
            assert_eq!(
                stale.manifest.version, expected_version,
                "the rebased no-op trim must not write a version"
            );
            assert!(
                fri_entry(&stale).await.is_some(),
                "the re-pinned history stays"
            );
        }

        /// v0 guard: pruning only runs in the tagged branch; a v0 cleanup
        /// leaves redundant segments alone.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn v0_cleanup_never_prunes_segments() {
            let mut dataset = reader_tests::fixture().await;
            commit_delta_segment(&mut dataset, None).await;
            assert_eq!(stored_segments(&dataset, "i_idx").await.len(), 2);

            // A v0 FRI entry via deferred compaction on the untagged table.
            dataset.delete("i < 2").await.unwrap();
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 100,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            let entry = fri_entry(&dataset).await.unwrap();
            assert_eq!(entry.index_version, 0);

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(
                stored_segments(&dataset, "i_idx").await.len(),
                2,
                "the v0 path must not prune segments"
            );
        }

        /// Append `rows` rows of `i` counting up from `start` as one fragment.
        async fn append_rows(dataset: Dataset, start: i32, rows: u64) -> Dataset {
            let batch = lance_datagen::gen_batch()
                .col(
                    "i",
                    lance_datagen::array::step_custom::<Int32Type>(start, 1),
                )
                .into_batch_rows(lance_datagen::RowCount::from(rows))
                .unwrap();
            crate::dataset::InsertBuilder::new(Arc::new(dataset))
                .with_params(&WriteParams {
                    mode: crate::dataset::WriteMode::Append,
                    ..Default::default()
                })
                .execute(vec![batch])
                .await
                .unwrap()
        }

        /// Sorted `i` under `predicate`, with or without the scalar index.
        async fn filtered_values(dataset: &Dataset, predicate: &str, use_index: bool) -> Vec<i32> {
            let mut scan = dataset.scan();
            scan.filter(predicate).unwrap();
            scan.use_scalar_index(use_index);
            let batch = scan.try_into_batch().await.unwrap();
            let mut values: Vec<i32> = batch["i"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .collect();
            values.sort_unstable();
            values
        }

        /// (T7, trim half) A v0 deferred compaction (index file left holding
        /// the source addresses), lifted into a tagged history by a stable
        /// partition of fragments outside the index's lineage. The first
        /// tagged trim drops the partition's transition (nothing derives
        /// through it) but keeps the legacy version the stale segment pins,
        /// and the rebuilt entry bitmap names the legacy SOURCE ids as well
        /// as the destination. The table keeps answering from a fresh session.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn first_tagged_trim_records_legacy_sources_in_the_entry_bitmap() {
            use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

            let dir = lance_core::utils::tempfile::TempStrDir::default();
            let dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_dataset(
                    dir.as_str(),
                    FragmentCount::from(2),
                    FragmentRowCount::from(4),
                )
                .await
                .unwrap();
            let dataset = append_rows(dataset, 100, 2).await;
            let mut dataset = append_rows(dataset, 102, 2).await;
            dataset
                .create_index(
                    &["i"],
                    IndexType::BTree,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            let built = stored_segments(&dataset, "i_idx").await[0].clone();
            // Real v0 deferred compaction of the two small fragments.
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 4,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            let ids: Vec<u32> = dataset.fragments().iter().map(|f| f.id as u32).collect();
            assert_eq!(ids.len(), 3, "{ids:?}");
            let destination = ids[2];
            assert!(destination > 3);
            let entry = fri_entry(&dataset).await.unwrap();
            assert_eq!(entry.index_version, 0);
            let records = load_frag_reuse_records(&dataset, &entry).await.unwrap();
            assert_eq!(records.legacy_versions.len(), 1);
            assert!(records.transitions.is_empty());
            let legacy_version = records.legacy_versions[0].dataset_version;
            let listed = crate::index::loading::load_all_indices(&dataset)
                .await
                .unwrap()
                .iter()
                .find(|idx| idx.name == "i_idx")
                .cloned()
                .unwrap();
            assert_eq!(listed.uuid, built.uuid);
            assert!(
                listed
                    .fragment_bitmap
                    .as_ref()
                    .unwrap()
                    .contains(destination),
                "{:?}",
                listed.fragment_bitmap
            );
            assert!(listed.dataset_version < legacy_version);

            // Upgrade: a stable partition of two fresh, unindexed fragments.
            let dataset = append_rows(dataset, 300, 2).await;
            let mut dataset = append_rows(dataset, 302, 2).await;
            let ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let sources = vec![ids[ids.len() - 2], ids[ids.len() - 1]];
            let dest_base = ids.iter().max().unwrap() + 1;
            reserve_fragments(&mut dataset, 20).await;
            let mut dataset = commit_stable_partition(dataset, &sources, dest_base).await;
            let lifted = fri_entry(&dataset).await.unwrap();
            assert_eq!(lifted.index_version, 1);
            let records = load_frag_reuse_records(&dataset, &lifted).await.unwrap();
            assert_eq!(records.legacy_versions.len(), 1);
            assert_eq!(records.transitions.len(), 1);
            // The lift keeps the v0 bitmap (destinations only) plus the
            // partition's fragments; the legacy sources are not named yet.
            let lifted_bitmap = lifted.fragment_bitmap.clone().unwrap();
            assert!(lifted_bitmap.contains(destination), "{lifted_bitmap:?}");
            assert!(!lifted_bitmap.contains(2), "{lifted_bitmap:?}");
            assert!(!lifted_bitmap.contains(3), "{lifted_bitmap:?}");

            // The first tagged trim: the transition goes (no index derives
            // through it), the legacy version stays (the segment is stale
            // against it) and the entry bitmap is rebuilt from what remains.
            let version_before = dataset.manifest.version;
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(
                dataset.manifest.version > version_before,
                "the trim commits"
            );
            let trimmed = fri_entry(&dataset).await.expect("the entry is retained");
            assert_ne!(trimmed.uuid, lifted.uuid);
            assert_eq!(trimmed.index_version, 1);
            let records = load_frag_reuse_records(&dataset, &trimmed).await.unwrap();
            assert_eq!(records.legacy_versions.len(), 1);
            assert_eq!(records.legacy_versions[0].dataset_version, legacy_version);
            assert!(records.transitions.is_empty());
            assert_eq!(
                trimmed.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([2u32, 3, destination]),
                "the rebuilt bitmap names the legacy sources and destination"
            );
            // The segment is untouched by the trim.
            let segments = stored_segments(&dataset, "i_idx").await;
            assert_eq!(segments.len(), 1);
            assert_eq!(segments[0].uuid, built.uuid);
            assert_eq!(segments[0].dataset_version, built.dataset_version);

            // A fresh session answers the compacted rows through the index.
            let dataset = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
                .with_session(Arc::new(crate::session::Session::default()))
                .load()
                .await
                .unwrap();
            assert_eq!(fri_entry(&dataset).await.unwrap().uuid, trimmed.uuid);
            for value in [0, 5, 100, 101, 102, 103, 300, 303] {
                let predicate = format!("i = {value}");
                let plan = dataset
                    .scan()
                    .filter(&predicate)
                    .unwrap()
                    .use_scalar_index(true)
                    .explain_plan(false)
                    .await
                    .unwrap();
                let indexed = filtered_values(&dataset, &predicate, true).await;
                assert_eq!(indexed, filtered_values(&dataset, &predicate, false).await);
                if value < 300 {
                    assert!(plan.contains("ScalarIndexQuery"), "{predicate}: {plan}");
                    assert_eq!(indexed, vec![value]);
                }
            }
        }
    }

    async fn row_addrs_by_i(dataset: &Dataset) -> HashMap<i32, u64> {
        let batch = dataset
            .scan()
            .project(&["i"])
            .unwrap()
            .with_row_address()
            .try_into_batch()
            .await
            .unwrap();
        let ids = batch["i"].as_primitive::<Int32Type>();
        let addrs = batch[ROW_ADDR].as_primitive::<arrow_array::types::UInt64Type>();
        ids.values()
            .iter()
            .copied()
            .zip(addrs.values().iter().copied())
            .collect()
    }

    #[tokio::test]
    async fn test_frag_reuse_index_accessor() {
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(6), FragmentRowCount::from(1000))
            .await
            .unwrap();

        assert!(dataset.frag_reuse_index().await.unwrap().is_none());

        // Non-deferred compaction of fragment 0 (deletions above the threshold) records no FRI.
        dataset.delete("i < 200").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1_000,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(dataset.frag_reuse_index().await.unwrap().is_none());
        let num_fragments = dataset.fragments().len();
        assert_eq!(num_fragments, 6);

        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("i_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // Deletions above the threshold make exactly these two fragments candidates.
        dataset.delete("i >= 1000 AND i < 1250").await.unwrap();
        dataset.delete("i >= 2000 AND i < 2250").await.unwrap();
        let before = row_addrs_by_i(&dataset).await;
        let pre_compaction_version = dataset.version().version;
        let rewritten_frags = [
            RowAddress::from(before[&1250]).fragment_id(),
            RowAddress::from(before[&2250]).fragment_id(),
        ];
        let untouched_addr = before[&5000];
        // Offset 0 of the first rewritten fragment is i=1000, deleted above.
        let deleted_addr = u64::from(RowAddress::new_from_parts(rewritten_frags[0], 0));

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1_000,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let after = row_addrs_by_i(&dataset).await;
        for frag in rewritten_frags {
            assert!(
                dataset.fragments().iter().all(|f| f.id != u64::from(frag)),
                "fragment {frag} should have been rewritten"
            );
        }

        let frag_reuse_index = dataset
            .frag_reuse_index()
            .await
            .unwrap()
            .expect("deferred compaction must record an FRI");
        let frag_reuse_index_meta = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .expect("FRI must be in the manifest");
        assert_eq!(frag_reuse_index.uuid, frag_reuse_index_meta.uuid);
        assert_eq!(frag_reuse_index.details.versions.len(), 1);
        assert_false!(frag_reuse_index.is_empty());

        // Cache reuse, not an API guarantee.
        let again = dataset.frag_reuse_index().await.unwrap().unwrap();
        assert!(Arc::ptr_eq(&frag_reuse_index, &again));

        let remap = frag_reuse_index.row_addr_remap();
        for i in [1250, 1999, 2250, 2999] {
            assert_eq!(
                remap.get(before[&i]),
                Some(Some(after[&i])),
                "row i={i} should have moved"
            );
            assert_eq!(frag_reuse_index.remap_row_id(before[&i]), Some(after[&i]));
        }
        assert_eq!(remap.get(deleted_addr), Some(None));
        assert_eq!(frag_reuse_index.remap_row_id(deleted_addr), None);
        assert_eq!(remap.get(untouched_addr), None);
        assert_eq!(after[&5000], untouched_addr);
        assert_eq!(
            frag_reuse_index.remap_row_id(untouched_addr),
            Some(untouched_addr)
        );

        let pre_compaction = dataset
            .checkout_version(pre_compaction_version)
            .await
            .unwrap();
        assert!(pre_compaction.frag_reuse_index().await.unwrap().is_none());

        remapping::remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
            .await
            .unwrap();
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        let trimmed = dataset
            .frag_reuse_index()
            .await
            .unwrap()
            .expect("trimmed FRI keeps an (empty) manifest entry");
        assert_true!(trimmed.is_empty());
        assert_eq!(trimmed.details.versions.len(), 0);
        assert_ne!(trimmed.uuid, frag_reuse_index.uuid);
        assert_eq!(trimmed.row_addr_remap().get(before[&1250]), None);
        assert_eq!(
            trimmed.remap_row_id(before[&1250]),
            Some(before[&1250]),
            "trimmed history passes a moved address through unchanged"
        );
    }

    /// Deleting every row of a destination fragment removes it from the manifest,
    /// but the FRI still maps into it.
    #[tokio::test]
    async fn test_frag_reuse_index_mapped_destination_can_be_removed() {
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(1000))
            .await
            .unwrap();
        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("i_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // Target equals fragment size, so only the two deletion-heavy fragments are candidates.
        dataset.delete("i < 250").await.unwrap();
        dataset.delete("i >= 1000 AND i < 1250").await.unwrap();
        let before = row_addrs_by_i(&dataset).await;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1_000,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let after = row_addrs_by_i(&dataset).await;
        let moved_rows = [250, 999, 1250, 1999];
        let destination_frags: Vec<u32> = moved_rows
            .iter()
            .map(|i| RowAddress::from(after[i]).fragment_id())
            .collect();
        for i in moved_rows {
            assert_ne!(before[&i], after[&i], "row i={i} should have moved");
        }

        dataset.delete("i < 2000").await.unwrap();
        let remaining_frag_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
        for frag in &destination_frags {
            assert!(
                !remaining_frag_ids.contains(&u64::from(*frag)),
                "destination fragment {frag} should be removed; remaining: {remaining_frag_ids:?}"
            );
        }

        let frag_reuse_index = dataset.frag_reuse_index().await.unwrap().unwrap();
        assert_eq!(frag_reuse_index.details.versions.len(), 1);
        for i in moved_rows {
            assert_eq!(
                frag_reuse_index.row_addr_remap().get(before[&i]),
                Some(Some(after[&i])),
                "row i={i} still maps into a removed fragment"
            );
            assert_eq!(frag_reuse_index.remap_row_id(before[&i]), Some(after[&i]));
        }
    }

    #[test]
    fn test_compact_open_agrees_with_direct_transposition_on_ascending_old_frags() {
        // Compaction under `IndexRemapMode::Direct` transposes the same payload into a
        // per-row map with `transpose_row_ids_from_digest`, so the two must resolve every
        // real address identically. Ascending old fragments are compaction's scan order,
        // the only case where the positional and address-ordered pairings have to agree.
        fn addr(frag: u32, offset: u32) -> u64 {
            u64::from(RowAddress::new_from_parts(frag, offset))
        }
        fn digest(id: u64, physical_rows: usize) -> lance_index::frag_reuse::FragDigest {
            lance_index::frag_reuse::FragDigest {
                id,
                physical_rows,
                num_deleted_rows: 0,
            }
        }

        let old = vec![digest(0, 5), digest(1, 4), digest(3, 3)];
        let new = vec![digest(10, 4), digest(11, 5)];
        let rewritten = [
            (0, 1),
            (0, 2),
            (0, 4),
            (1, 0),
            (1, 1),
            (1, 3),
            (3, 0),
            (3, 1),
            (3, 2),
        ];
        let changed =
            roaring::RoaringTreemap::from_iter(rewritten.iter().map(|&(f, o)| addr(f, o)));
        let mut changed_row_addrs = Vec::with_capacity(changed.serialized_size());
        changed.serialize_into(&mut changed_row_addrs).unwrap();
        let details = FragReuseIndexDetails {
            versions: vec![FragReuseVersion {
                dataset_version: 1,
                groups: vec![lance_index::frag_reuse::FragReuseGroup {
                    changed_row_addrs,
                    old_frags: old.clone(),
                    new_frags: new.clone(),
                }],
            }],
        };
        let index = CompactFragReuseIndex::try_new(uuid::Uuid::new_v4(), details).unwrap();

        let expected = remapping::transpose_row_ids_from_digest(changed, &old, &new);
        for frag in &old {
            for offset in 0..frag.physical_rows as u32 {
                let a = addr(frag.id as u32, offset);
                assert_eq!(
                    index.remap_row_id(a),
                    // `remap_row_id` passes untouched addresses through; the map omits them.
                    expected.get(&a).copied().unwrap_or(Some(a)),
                    "mismatch at ({}, {offset})",
                    frag.id
                );
            }
        }
    }
}
