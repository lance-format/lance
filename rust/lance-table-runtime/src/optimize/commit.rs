// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compaction commit coordination, index remapping, and fragment publication.
//!
//! Committing any subset of completed tasks is valid. Once the rewrite commit
//! is attempted, failures of `commit_compaction_inner` leave staged files
//! for dataset GC because a replayed result may already be referenced by an
//! earlier, ambiguous commit. `commit_fresh_compaction` is the exception for
//! results produced by the same call. Tests live in
//! `optimize/tests/commit.rs` and `optimize/tests/frag_reuse.rs`.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Cursor;

use super::execution::{CompactionMetrics, RewriteResult};
use super::planning::{
    CompactionOptions, IndexRemapMode, ensure_frag_reuse_recording_allowed, needs_row_addrs,
    reject_eager_remap_over_undrained_fri, reject_unremappable_rewrite,
    validate_fragment_groups_preserve_index_boundaries,
};
use super::{CompactionHooks, remapping};
use crate::blob::BlobPayloadInventory;
use crate::commit::conflict_resolver::RewriteRowMapping;
use crate::commit::{ManifestPublication, ReclaimOnLoss};
use crate::frag_reuse::{
    build_new_frag_reuse_index, frag_reuse_entry_appending, live_source_row_addrs,
    normalize_source_fragments,
};
use crate::write::{TargetBaseInfo, cleanup_data_fragments};
use crate::{CommitBuilder, Table};
use lance_core::memory::{ObservedOperation, OperationScope, StageReporter};
use lance_core::utils::row_addr_remap::{GroupInput, RowAddrRemap};
use lance_core::{Error, Result};
use lance_table::format::{Fragment, pb::fragment_reuse_index_details as pb_fri};
use lance_table::system_index::frag_reuse::{
    FRAG_REUSE_INDEX_NAME, FragDigest, FragReuseGroup,
    metadata::{is_tagged, uses_tagged_fri},
};
use lance_table::transaction::{
    Operation, RewriteGroup, RewrittenIndex, Transaction, TransactionBuilder,
};
use roaring::{RoaringBitmap, RoaringTreemap};

/// Evidence about a single data phase of this commit invocation. It excludes
/// fragment ID reservations and says nothing about previous invocations.
#[derive(Debug, Default, PartialEq, Eq)]
pub enum CompactionPhaseOutcome {
    /// No data manifest from this phase was published by this call.
    #[default]
    NotPublished,
    /// An attempted manifest write could still have landed.
    Unknown,
    /// The phase published these changes at this version.
    Published {
        /// Version of the rewrite or repack, even if another writer advanced the table.
        version: u64,
        /// Changes introduced by this phase alone.
        metrics: CompactionMetrics,
    },
}

/// Failure of a distributed compaction commit, with the evidence available for each phase.
#[derive(Debug)]
pub struct CompactionCommitError {
    /// Original commit failure.
    pub source: Error,
    /// Publication of the fragment rewrites.
    pub rewrite: CompactionPhaseOutcome,
    /// Publication of the column repacks.
    pub repack: CompactionPhaseOutcome,
}

#[derive(Default)]
pub(super) struct CompactionPublication {
    rewrite: CompactionPhaseOutcome,
    repack: CompactionPhaseOutcome,
}

impl std::fmt::Display for CompactionCommitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.source, f)
    }
}

impl std::error::Error for CompactionCommitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

pub(super) async fn publish_compaction(
    table: &Table,
    transaction: Transaction,
    hooks: &CompactionHooks<'_>,
    reclaim_on_loss: ReclaimOnLoss,
    phase: Option<(&mut CompactionPhaseOutcome, &CompactionMetrics)>,
) -> Result<Table> {
    let mut builder = CommitBuilder::new(table)
        .with_rewrite_row_mapping(RewriteRowMapping::OrderedCompaction)
        .with_timeout(None)
        .with_reclaim_on_loss(reclaim_on_loss);
    if let Some(hook) = &hooks.commit_index {
        builder = builder.with_index_hook(hook.clone());
    }
    let mut publication = ManifestPublication::NotPublished;
    let result = builder
        .execute_with_publication(transaction, hooks.commit_lifecycle, Some(&mut publication))
        .await;
    if let Some((outcome, metrics)) = phase {
        *outcome = match publication {
            ManifestPublication::NotPublished => CompactionPhaseOutcome::NotPublished,
            ManifestPublication::Unknown => CompactionPhaseOutcome::Unknown,
            ManifestPublication::Published(version) => CompactionPhaseOutcome::Published {
                version,
                metrics: metrics.clone(),
            },
        };
    }
    result
}

/// Reserve IDs without advancing the supplied snapshot. Returns the reservation version.
#[doc(hidden)]
pub async fn reserve_fragment_ids(
    dataset: &Table,
    fragments: impl ExactSizeIterator<Item = &mut Fragment>,
    hooks: &CompactionHooks<'_>,
) -> Result<u64> {
    let num_fragments = u32::try_from(fragments.len()).map_err(|_| {
        Error::invalid_input(format!("Cannot reserve {} fragment IDs", fragments.len()))
    })?;
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::ReserveFragments { num_fragments },
        None,
    );
    let committed =
        publish_compaction(dataset, transaction, hooks, Default::default(), None).await?;
    let manifest = &committed.manifest;

    // Need +1 since max_fragment_id is inclusive in this case and ranges are exclusive
    let new_max_exclusive = u64::from(manifest.max_fragment_id.unwrap_or(0)) + 1;
    let reserved_ids = (new_max_exclusive - u64::from(num_fragments))..new_max_exclusive;

    for (fragment, new_id) in fragments.zip(reserved_ids) {
        fragment.id = new_id;
    }

    Ok(manifest.version)
}

/// The tasks carry the recording intent, so those that recorded moves keep them even
/// when the commit options omit `defer_index_remap`.
///
/// `remapping_eagerly` is true when this commit is about to remap an
/// address-domain index immediately with these recorded addresses (no
/// deferral, no FRI). That consumption never writes or extends a fragment
/// reuse index, so it is kept out of the FRI-with-stable-row-ids gate, and
/// the caller never folds it into a fragment-reuse record.
async fn records_stable_row_id_moves(
    dataset: &Table,
    completed_tasks: &[RewriteResult],
    options: &CompactionOptions,
    remapping_eagerly: bool,
    hooks: &CompactionHooks<'_>,
) -> Result<bool> {
    let recorded = completed_tasks
        .iter()
        .filter(|task| task.row_addrs.is_some())
        .count();
    if recorded != 0 && recorded != completed_tasks.len() {
        return Err(Error::invalid_input(format!(
            "Cannot commit compaction tasks of which {recorded} of {} recorded row-address \
             moves: run every task with the same defer_index_remap",
            completed_tasks.len()
        )));
    }
    if remapping_eagerly {
        return Ok(false);
    }
    if !options.defer_index_remap && recorded == 0 {
        return Ok(false);
    }
    if recorded == 0 {
        return Err(Error::invalid_input(
            "Cannot commit with defer_index_remap: the tasks ran without recording row-address \
             moves; run the compaction with defer_index_remap",
        ));
    }
    ensure_frag_reuse_recording_allowed(dataset, hooks).await?;
    Ok(true)
}

/// Commit the results of file compaction.
///
/// It is not required that all tasks are passed to this method. If some failed,
/// they can be omitted and the successful tasks can be committed. However, once
/// some of the tasks have been committed, the remainder of the tasks will not
/// be able to be committed and should be considered cancelled.
///
/// Fragment rewrites commit as one `Operation::Rewrite`, then column repacks
/// as one `Operation::DataReplacement` that moves values without changing
/// them. A fragment in both kinds of result is rejected before either commit.
/// If the repack commit fails, the rewrite stays committed and `dataset` is
/// left at its version; plan again rather than passing the same results back,
/// since their rewrites would conflict with the commit that landed.
///
/// With stable row IDs, tasks that recorded their row-address moves (see
/// [`CompactionOptions::defer_index_remap`]) commit them even if `options` does not
/// set `defer_index_remap`; either all rewrite results or none must have
/// recorded them. Results that did not record commit without recording, also
/// on a table that has a fragment reuse index.
pub async fn commit_compaction(
    dataset: &mut Table,
    completed_tasks: Vec<RewriteResult>,
    options: &CompactionOptions,
) -> Result<CompactionMetrics> {
    commit_compaction_with_hooks(
        dataset,
        completed_tasks,
        options,
        &CompactionHooks::default(),
    )
    .await
}

/// Commit rewrite and repack results with the coordinator's index bindings.
pub async fn commit_compaction_with_hooks(
    dataset: &mut Table,
    completed_tasks: Vec<RewriteResult>,
    options: &CompactionOptions,
    hooks: &CompactionHooks<'_>,
) -> Result<CompactionMetrics> {
    commit_compaction_with_outcome(dataset, completed_tasks, options, hooks)
        .await
        .map_err(|error| error.source)
}

/// Commit distributed results, preserving the publication evidence if a phase fails.
///
/// When publication is unknown, reopen the table and replan. A rejected replay
/// of serialized tasks cannot establish whether an earlier invocation published.
pub async fn commit_compaction_with_outcome(
    dataset: &mut Table,
    completed_tasks: Vec<RewriteResult>,
    options: &CompactionOptions,
    hooks: &CompactionHooks<'_>,
) -> std::result::Result<CompactionMetrics, Box<CompactionCommitError>> {
    let mut publication = CompactionPublication::default();
    let result = async {
        let scope = OperationScope::start(ObservedOperation::Compaction, || None)?;
        let metrics = commit_compaction_inner(
            dataset,
            completed_tasks,
            options,
            hooks,
            &scope.stages(),
            &mut publication,
        )
        .await?;
        scope.finish();
        Ok(metrics)
    }
    .await;
    result.map_err(|source| {
        Box::new(CompactionCommitError {
            source,
            rewrite: publication.rewrite,
            repack: publication.repack,
        })
    })
}

/// Commit results that the caller produced in this same call, and delete
/// their data files and the managed blob payloads they created when the
/// commit is verified not to have landed.
///
/// Unlike a serialized [`RewriteResult`] replayed through
/// [`commit_compaction_with_outcome`], these files have fresh paths that no
/// earlier commit can reference, so `NotPublished` proves they are orphans.
/// Each phase is judged on its own: a landed rewrite keeps its files even if
/// the repack that followed it was lost. Any other outcome leaves the files
/// for dataset GC. `created_blob_payloads` holds only payloads the rewrite
/// tasks wrote, never reused ones, and repack tasks write none.
pub(super) async fn commit_fresh_compaction(
    dataset: &mut Table,
    completed_tasks: Vec<RewriteResult>,
    options: &CompactionOptions,
    hooks: &CompactionHooks<'_>,
    stages: &StageReporter,
    created_blob_payloads: &BlobPayloadInventory,
    target_bases: &HashMap<u32, TargetBaseInfo>,
) -> Result<CompactionMetrics> {
    // The commit consumes the results, so keep only what cleanup needs.
    let staged = |files: &[lance_table::format::DataFile], id: u64| Fragment {
        files: files.to_vec(),
        ..Fragment::new(id)
    };
    let rewritten: Vec<Fragment> = completed_tasks
        .iter()
        .flat_map(|task| &task.new_fragments)
        .map(|fragment| staged(&fragment.files, fragment.id))
        .collect();
    let repacked: Vec<Fragment> = completed_tasks
        .iter()
        .filter_map(|task| task.repacked_files.as_ref())
        .map(|repack| staged(&repack.files, repack.fragment_id))
        .collect();
    let store = dataset.state.storage.clone();
    let base = dataset.state.base.clone();

    let mut publication = CompactionPublication::default();
    let result = commit_compaction_inner(
        dataset,
        completed_tasks,
        options,
        hooks,
        stages,
        &mut publication,
    )
    .await;
    if result.is_err() {
        let cleanup_bases = target_bases.values().cloned().collect::<Vec<_>>();
        let cleanup_ref = (!cleanup_bases.is_empty()).then_some(cleanup_bases.as_slice());
        if publication.rewrite == CompactionPhaseOutcome::NotPublished {
            // These are the resources used to write the files on the read snapshot.
            cleanup_data_fragments(&store, &base, cleanup_ref, &rewritten).await;
            created_blob_payloads.delete_all().await;
        }
        if publication.repack == CompactionPhaseOutcome::NotPublished {
            cleanup_data_fragments(&store, &base, cleanup_ref, &repacked).await;
        }
    }
    result
}

pub(super) async fn commit_compaction_inner(
    dataset: &mut Table,
    completed_tasks: Vec<RewriteResult>,
    options: &CompactionOptions,
    hooks: &CompactionHooks<'_>,
    stages: &StageReporter,
    publication: &mut CompactionPublication,
) -> Result<CompactionMetrics> {
    let (repacks, rewrites): (Vec<_>, Vec<_>) = completed_tasks
        .into_iter()
        .partition(|task| task.repacked_files.is_some());
    // Otherwise the rewrite commits and the repack then conflicts with it.
    let rewritten: HashSet<u64> = rewrites
        .iter()
        .flat_map(|task| task.original_fragments.iter().map(|fragment| fragment.id))
        .collect();
    if let Some(fragment_id) = repacks
        .iter()
        .filter_map(|task| task.repacked_files.as_ref())
        .map(|repacked| repacked.fragment_id)
        .find(|id| rewritten.contains(id))
    {
        return Err(Error::invalid_input(format!(
            "fragment {fragment_id} is both rewritten and repacked by this compaction; \
             a plan may put a fragment in one kind of task only"
        )));
    }
    // Commit the repacks from the handle as passed in, as the rewrites are.
    // The one the rewrite commit moved on is past the planned version, so
    // committing from it would load that version's manifest back, and it may
    // have been expired since.
    let repack_base = dataset.clone();
    let mut metrics = Box::pin(commit_rewrites(
        dataset,
        rewrites,
        options,
        hooks,
        stages,
        &mut publication.rewrite,
    ))
    .await?;
    metrics += super::repack::commit_repacked_files(
        dataset,
        repack_base,
        repacks,
        options,
        hooks,
        stages,
        &mut publication.repack,
    )
    .await?;
    Ok(metrics)
}

/// Recover scan-time live row addresses for a task in a mixed batch that did not
/// capture `row_addrs`. Unlike `live_row_addrs` (used for FRI recording), eager
/// remapping supports non-ascending source fragment order and only requires
/// unique source IDs and row-count conservation.
async fn recover_live_row_addrs(
    dataset: &Table,
    old_fragments: &[Fragment],
    new_fragments: &[Fragment],
) -> Result<RoaringTreemap> {
    let mut seen = HashSet::with_capacity(old_fragments.len());
    for fragment in old_fragments {
        if !seen.insert(fragment.id) {
            return Err(Error::invalid_input(format!(
                "Cannot recover row-address moves for duplicate source fragment {}",
                fragment.id
            )));
        }
    }
    let normalized = if old_fragments.iter().any(|f| f.physical_rows.is_none()) {
        Cow::Owned(normalize_source_fragments(dataset, old_fragments).await?)
    } else {
        Cow::Borrowed(old_fragments)
    };
    let addrs = live_source_row_addrs(dataset, normalized.as_ref()).await?;
    let rewritten_rows = new_fragments
        .iter()
        .map(|fragment| fragment.physical_rows.unwrap_or_default() as u64)
        .sum::<u64>();
    if addrs.len() != rewritten_rows {
        return Err(Error::internal(format!(
            "Cannot recover row-address moves of compacting fragments {:?}: their metadata \
             and deletion files leave {} live rows, but the rewrite wrote {rewritten_rows}",
            old_fragments
                .iter()
                .map(|fragment| fragment.id)
                .collect::<Vec<_>>(),
            addrs.len(),
        )));
    }
    Ok(addrs)
}

async fn commit_rewrites(
    dataset: &mut Table,
    completed_tasks: Vec<RewriteResult>,
    options: &CompactionOptions,
    hooks: &CompactionHooks<'_>,
    stages: &StageReporter,
    outcome: &mut CompactionPhaseOutcome,
) -> Result<CompactionMetrics> {
    if completed_tasks.is_empty() {
        return Ok(CompactionMetrics::default());
    }

    let uses_stable_row_ids = dataset.manifest.uses_stable_row_ids();
    if !options.defer_index_remap {
        reject_eager_remap_on_tagged_fri(dataset).await?;
        reject_unremappable_rewrite(dataset, &completed_tasks, hooks).await?;
    }

    let has_address_style = completed_tasks.iter().any(|t| t.row_addrs.is_some());
    // Address-style results require immediate index remapping unless it is
    // deferred. On a stable-row-id table, only an index whose type actually
    // supports eager remap makes this worth attempting. Otherwise the move
    // map would use memory proportional to the rewrite without being used.
    // `rewrite_files`'s capture decision already applies this same test
    // (`has_eager_remappable_index`), so this mostly re-confirms it; it
    // matters on its own in distributed mode, where a task can record moves
    // under `defer_index_remap` at plan time and then commit under
    // different, eager options with no remappable index at all -- there
    // `needs_remapping` must stay false so the recorded moves fall through
    // to the fragment-reuse index below instead of being silently discarded.
    let needs_remapping = !options.defer_index_remap
        && has_address_style
        && (!uses_stable_row_ids || needs_row_addrs(dataset, hooks).await?);

    if needs_remapping {
        reject_eager_remap_over_undrained_fri(dataset).await?;
    }

    let records_row_addrs = if uses_stable_row_ids {
        records_stable_row_id_moves(dataset, &completed_tasks, options, needs_remapping, hooks)
            .await?
    } else {
        options.defer_index_remap
    };

    // Confirm there is a remapper before materializing the potentially very large row address map.
    let index_remapper = if needs_remapping && let Some(factory) = hooks.remapper {
        factory.create_remapper(dataset).await?
    } else {
        None
    };
    // Remapped segments are the only index IDs a caller can supply here, so a
    // call without a remapper mints every directory it commits.
    let reclaim_on_loss = if index_remapper
        .as_ref()
        .is_none_or(|remapper| remapper.creates_fresh_index_ids())
    {
        ReclaimOnLoss::MintedIndexDirs
    } else {
        ReclaimOnLoss::None
    };
    // Determine the earliest version at which compaction tasks were planned/executed.
    //
    // In distributed mode (e.g. Spark) the caller opens *two separate* Table
    // handles: one for `plan_compaction` (at version V) and a fresh one for
    // `commit_compaction` (at the latest version V+N).  Using `dataset.manifest.version`
    // (= V+N) as the transaction's `read_version` would cause the conflict checker to
    // scan only versions after V+N — finding nothing — and therefore silently skip any
    // concurrent DELETE/UPDATE that landed between V and V+N, resurrecting deleted rows.
    //
    // By anchoring `read_version` to the minimum version carried in the RewriteResults
    // we ensure the conflict checker covers the full range [V, V+N] and can fold
    // concurrent deletions or reject incompatible writes to those fragments.
    let tasks_read_version = completed_tasks
        .iter()
        .map(|t| t.read_version)
        .min()
        .unwrap_or(dataset.manifest.version);

    if index_remapper.is_none()
        || !hooks
            .remapper
            .is_some_and(|factory| factory.supports_vector_segment_replacement())
    {
        let read_snapshot = if dataset.manifest.version == tasks_read_version {
            Cow::Borrowed(&*dataset)
        } else {
            Cow::Owned(dataset.checkout_version(tasks_read_version).await?)
        };
        validate_fragment_groups_preserve_index_boundaries(
            read_snapshot.as_ref(),
            completed_tasks
                .iter()
                .map(|task| task.original_fragments.as_slice()),
            hooks,
        )
        .await?;
    }

    let mut completed_tasks = completed_tasks;

    let new_fragment_count: usize = completed_tasks.iter().map(|t| t.new_fragments.len()).sum();

    // Reserve the entire batch together. Even a task that did not capture row
    // addresses needs stable destination IDs before folding concurrent deletions.
    let mut reserved_version = None;
    if has_address_style {
        let frags: Vec<&mut Fragment> = completed_tasks
            .iter_mut()
            .flat_map(|t| t.new_fragments.iter_mut())
            .collect();
        // A replayed result shares file paths with its earlier commit, so a failed
        // reservation cannot prove the files are unreferenced. Leave them for GC.
        let reserve_stage = stages.start("reserve_fragments");
        reserved_version = Some(reserve_fragment_ids(dataset, frags.into_iter(), hooks).await?);
        reserve_stage.complete();
    }

    let mut rewrite_groups = Vec::with_capacity(completed_tasks.len());
    let mut metrics = CompactionMetrics::default();

    let mut remap_group_inputs: Vec<GroupInput> = Vec::new();
    let mut direct_row_id_map: HashMap<u64, Option<u64>> = HashMap::default();
    let mut frag_reuse_groups: Vec<FragReuseGroup> = Vec::new();
    let mut new_fragment_bitmap: RoaringBitmap = RoaringBitmap::new();

    // A deferred compaction records every group, including groups no committed
    // index covers: an index build in flight may have staged a segment over
    // those fragments, and only a recorded group lets that segment commit
    // past this rewrite (a bare rewrite of a covered fragment preempts it).
    // Trim reclaims such records once every index is disjoint from the chain
    // or postdates the rewrite.

    // Building the row map is part of the memory needed for an eager remap.
    let remap_stage = index_remapper
        .as_ref()
        .map(|_| stages.start("remap_indices"));
    for task in completed_tasks {
        metrics += task.metrics;
        // One source of truth: the deferred branch normalizes the source
        // metadata (materialized physical and deleted row counts) and BOTH
        // the rewrite group and the reuse digests are built from it, so the
        // commit-side binding validation compares like with like.
        let old_fragments = if index_remapper.is_none() && records_row_addrs {
            normalize_source_fragments(dataset, &task.original_fragments).await?
        } else {
            task.original_fragments.clone()
        };
        let rewrite_group = RewriteGroup {
            old_fragments: old_fragments.clone(),
            new_fragments: task.new_fragments.clone(),
        };

        if index_remapper.is_some() {
            let row_addrs = match task.row_addrs {
                Some(bytes) => RoaringTreemap::deserialize_from(&mut Cursor::new(bytes))?,
                // A mixed batch still remaps every rewritten source. Recover any
                // uncaptured moves from that task's scan-time fragment metadata.
                None => {
                    recover_live_row_addrs(dataset, &old_fragments, &task.new_fragments).await?
                }
            };
            match options.index_remap_mode {
                IndexRemapMode::Direct => {
                    let transposed = remapping::transpose_row_addrs(
                        row_addrs,
                        &task.original_fragments,
                        &task.new_fragments,
                    );
                    direct_row_id_map.extend(transposed);
                }
                IndexRemapMode::Compact => {
                    let new_frags = task
                        .new_fragments
                        .iter()
                        .map(|f| {
                            let physical_rows = f.physical_rows.ok_or_else(|| {
                                Error::invalid_input(format!(
                                    "compacted fragment {} is missing physical_rows",
                                    f.id
                                ))
                            })?;
                            let fragment_id = u32::try_from(f.id).map_err(|_| {
                                Error::invalid_input(format!(
                                    "compacted fragment id {} is outside the row-address range",
                                    f.id
                                ))
                            })?;
                            let physical_rows = u32::try_from(physical_rows).map_err(|_| {
                                Error::invalid_input(format!(
                                    "compacted fragment {} has physical_rows={} outside the row-address range",
                                    f.id, physical_rows
                                ))
                            })?;
                            Ok((fragment_id, physical_rows))
                        })
                        .collect::<Result<Vec<_>>>()?;

                    remap_group_inputs.push(GroupInput {
                        rewritten_old_row_addrs: row_addrs,
                        old_frag_ids: task
                            .original_fragments
                            .iter()
                            .map(|f| {
                                u32::try_from(f.id).map_err(|_| {
                                    Error::invalid_input(format!(
                                        "compacted source fragment id {} is outside the row-address range",
                                        f.id
                                    ))
                                })
                            })
                            .collect::<Result<Vec<_>>>()?,
                        new_frags,
                    });
                }
            }
        } else if records_row_addrs {
            let changed_row_addrs = task.row_addrs.ok_or_else(|| {
                Error::internal(
                    "defer_index_remap requires row_addrs but none were provided".to_string(),
                )
            })?;
            // Digest construction must not panic on incomplete metadata (the
            // tasks may be replayed results planned elsewhere); the counts
            // were materialized by `normalize_source_fragments` above, from
            // the same list the rewrite group carries.
            let digest = |frag: &Fragment| -> Result<FragDigest> {
                Ok(FragDigest {
                        id: frag.id,
                        physical_rows: frag.physical_rows.ok_or_else(|| {
                            Error::invalid_input(format!(
                                "fragment {} has no physical row count for the fragment reuse record",
                                frag.id
                            ))
                        })?,
                        num_deleted_rows: frag
                            .deletion_file
                            .as_ref()
                            .map(|deletion| {
                                deletion.num_deleted_rows.ok_or_else(|| {
                                    Error::invalid_input(format!(
                                        "fragment {} has a deletion file without a materialized row count",
                                        frag.id
                                    ))
                                })
                            })
                            .transpose()?
                            .unwrap_or(0),
                    })
            };
            frag_reuse_groups.push(FragReuseGroup {
                changed_row_addrs,
                old_frags: old_fragments.iter().map(digest).collect::<Result<_>>()?,
                new_frags: task
                    .new_fragments
                    .iter()
                    .map(digest)
                    .collect::<Result<_>>()?,
            });
            for frag in task.new_fragments.iter() {
                new_fragment_bitmap.insert(u32::try_from(frag.id).map_err(|_| {
                    Error::invalid_input(format!(
                        "compacted fragment id {} is outside the row-address range",
                        frag.id
                    ))
                })?);
            }
        }
        rewrite_groups.push(rewrite_group);
    }

    let rewritten_indices = if let Some(index_remapper) = index_remapper {
        let affected_ids = rewrite_groups
            .iter()
            .flat_map(|group| group.old_fragments.iter().map(|frag| frag.id))
            .collect::<Vec<_>>();

        let remap = match options.index_remap_mode {
            IndexRemapMode::Direct => RowAddrRemap::direct(direct_row_id_map),
            IndexRemapMode::Compact => RowAddrRemap::compact(remap_group_inputs)?,
        };
        let remapped_indices = index_remapper
            .remap_indices_with_context(remap, &affected_ids, &rewrite_groups)
            .await?;
        remapped_indices
            .into_iter()
            .map(|rewritten| RewrittenIndex {
                old_id: rewritten.old_id,
                new_id: rewritten.new_id,
                new_index_details: rewritten.index_details,
                new_index_version: rewritten.index_version,
                new_index_files: rewritten.files,
                new_minor_version: Some(rewritten.minor_version),
            })
            .collect()
    } else if !options.defer_index_remap && !has_address_style {
        // Without captured addresses the batch still needs reserved IDs for
        // index bitmaps and for any deletions folded at commit time.
        let new_fragments = rewrite_groups
            .iter_mut()
            .flat_map(|group| group.new_fragments.iter_mut())
            .collect::<Vec<_>>();
        // As above, reservation failure does not make replayed files safe to delete.
        let reserve_stage = stages.start("reserve_fragments");
        reserve_fragment_ids(dataset, new_fragments.into_iter(), hooks).await?;
        reserve_stage.complete();
        Vec::new()
    } else {
        Vec::new()
    };

    if let Some(stage) = remap_stage {
        stage.complete();
    }

    let commit_stage = stages.start("commit");
    // A stable-row-id table always keeps a v0 record: recording is refused
    // before any rewrite where the table requires a tagged history.
    //
    // The record's FORM -- a v0 entry, or tagged
    // transitions riding the in-memory rewrite intent that
    // `build_frag_reuse_rewrite_entry` assembles onto the entry at every
    // commit attempt -- is decided HERE, at commit time, from the freshest
    // state this handle has (the id reservations above do not advance it), not
    // from a sample taken when the compaction started: another writer may
    // have tagged the table in between. The record's BASE, however, is the
    // snapshot at `tasks_read_version`: the commit path works out what the
    // entry adds by diffing it against the entry at the transaction's read
    // version, so an entry built from this later handle would fold every
    // transition other writers appended in between into this rewrite's own
    // additions and fail the commit for good instead of merging the
    // histories (`rewrite_reuse_state` refuses such an entry outright). The
    // read version itself stays at V: raising it to the latest version would
    // skip the concurrency checks against the writes that landed in between.
    // The remaining race onto the manifest CAS itself is handled by the
    // rebase, which converts a v0-shaped intent into tagged transitions when
    // the current entry turns out tagged (see `finish_rewrite`); the commit
    // gate still rejects a v0 entry spliced by a writer without that
    // conversion.
    let frag_reuse_index = if records_row_addrs {
        // Once a table is v1, it stays v1: the sticky
        // FLAG_FRAGMENT_REUSE_INDEX is the final authority
        // (`uses_tagged_fri`), never the entry's own index_version. With NO
        // entry -- for example a fully drained history whose entry a trim
        // deleted -- the flag alone decides, so a tagged table never
        // restarts its history in the v0 format; with a v0 entry UNDER the
        // flag (a legacy entry a concurrent upgrade left pending) the
        // tagged assembly lifts that entry byte-verbatim instead of
        // extending it in place. A table that never was tagged has neither
        // flag nor tagged entry, and keeps creating the v0 entry byte
        // identically.
        let stored = dataset.load_index_metadata().await?;
        let tagged_at_commit = uses_tagged_fri(
            &dataset.manifest,
            stored.iter().find(|idx| idx.name == FRAG_REUSE_INDEX_NAME),
        );
        if tagged_at_commit {
            // Materializing a data overlay breaks the reuse premise that a
            // rewrite moves addresses, never values; on a tagged table the
            // stale-index handling that v0 applies (dropping destination
            // ids from swapped bitmaps) is a no-op because provenance never
            // contains the destinations. Refuse rather than record a
            // transition; see `build_frag_reuse_rewrite_entry` for the same
            // rule on the stable-partition path.
            if let Some(overlaid) = rewrite_groups
                .iter()
                .flat_map(|group| group.old_fragments.iter())
                .find(|frag| !frag.overlays.is_empty())
            {
                return Err(Error::not_supported(format!(
                    "source fragment {} carries data overlay files; deferred compaction on a \
                     tagged fragment reuse table would materialize the overlaid values while \
                     indices keep translated coverage over the old addresses. Compact the \
                     overlays away or rebuild the covering indices eagerly first",
                    overlaid.id
                )));
            }
            let transitions = frag_reuse_groups
                .into_iter()
                .map(|group| pb_fri::Transition {
                    sources: group
                        .old_frags
                        .iter()
                        .map(pb_fri::FragmentDigest::from)
                        .collect(),
                    destinations: group
                        .new_frags
                        .iter()
                        .map(pb_fri::FragmentDigest::from)
                        .collect(),
                    mapping: Some(pb_fri::transition::Mapping::OrderedCompaction(
                        pb_fri::OrderedCompaction {
                            changed_row_addrs: group.changed_row_addrs,
                        },
                    )),
                })
                .collect();
            // The complete entry: the history at the read version plus this
            // compaction's own transitions, built from the same snapshot the
            // commit path diffs it against (see above). The commit path
            // merges the additions onto the entry current at commit.
            let read_snapshot = if dataset.manifest.version == tasks_read_version {
                Cow::Borrowed(&*dataset)
            } else {
                // A cleaned-up read version fails here, explicitly, rather
                // than guessing the base from a later snapshot.
                Cow::Owned(dataset.checkout_version(tasks_read_version).await?)
            };
            Some(frag_reuse_entry_appending(&read_snapshot, transitions).await?)
        } else {
            // The rewrite publishes right after the reservation unless another commit
            // lands in between, in which case `finish_rewrite` restamps it.
            let dataset_version = reserved_version.unwrap_or(dataset.manifest.version);
            Some(
                build_new_frag_reuse_index(
                    dataset,
                    frag_reuse_groups,
                    new_fragment_bitmap,
                    dataset_version,
                )
                .await?,
            )
        }
    } else {
        if records_row_addrs {
            log::debug!(
                "skipping fragment reuse record: no rewritten fragments are covered by an index or the reuse lineage"
            );
        }
        None
    };

    let transaction = TransactionBuilder::new(
        // Use the version at which the compaction tasks were *planned*, not the
        // version of the dataset handle passed to this function.  In distributed
        // mode the caller may open a fresh dataset at a later version (V+N), but
        // the tasks were executed against an older snapshot (V).  Anchoring the
        // transaction to V ensures the OCC conflict checker scans all writes that
        // landed between V and the commit point, detecting concurrent DELETE
        // transactions that would otherwise cause deleted rows to reappear.
        tasks_read_version,
        Operation::Rewrite {
            groups: rewrite_groups,
            rewritten_indices,
            frag_reuse_index,
        },
    )
    .transaction_properties(options.transaction_properties.clone())
    .build();

    match publish_compaction(
        dataset,
        transaction,
        hooks,
        reclaim_on_loss,
        Some((outcome, &metrics)),
    )
    .await
    {
        Ok(committed) => *dataset = committed,
        Err(e) => {
            // RewriteResult is serializable and may be retried after an earlier
            // ambiguous success. A conflict on this call therefore does not prove
            // that the rewritten files are unreferenced, so this layer leaves them
            // for dataset GC. `commit_fresh_compaction` reclaims them for results
            // produced by the same call.
            log::warn!(
                "Compaction commit failed for {} rewritten fragment(s): {}",
                new_fragment_count,
                e
            );
            return Err(e);
        }
    }

    commit_stage.complete();
    Ok(metrics)
}

/// An eager rewrite cannot maintain an existing tagged fragment reuse history.
pub(super) async fn reject_eager_remap_on_tagged_fri(dataset: &Table) -> Result<()> {
    if dataset.load_index_metadata().await?.iter().any(is_tagged) {
        return Err(Error::not_supported(
            "Compacting a table with a tagged fragment reuse history requires \
             defer_index_remap; set defer_index_remap, or upgrade to a writer that \
             remaps tagged histories eagerly",
        ));
    }
    Ok(())
}
