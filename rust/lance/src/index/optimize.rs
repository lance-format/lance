// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Index optimization as plan, execute, merge and commit.
//!
//! [`DatasetIndexExt::optimize_indices`] runs these four stages in one
//! process. A distributed engine runs the same stages across workers, in the
//! shape of compaction's plan / execute / commit:
//!
//! ```text
//! driver   plan_optimize_indices(dataset, options) -> OptimizeIndicesPlan { tasks, merges }
//! workers  task.execute(dataset)                   -> Option<IndexSegmentResult>   (one per task)
//! workers  merge.execute(dataset, &task_results)   -> Option<IndexSegmentResult>   (one per merge)
//! driver   commit_optimize_indices(dataset, merged_results, options)
//! ```
//!
//! Without `max_rows_per_task` and `max_rows_per_segment` every index is one
//! task: the single-process optimize over all of its segments and all of its
//! unindexed fragments, with the caller's options, and a merge that passes the
//! result through. That is `optimize_indices` itself, which is why the two
//! paths cannot drift apart.
//!
//! With a bound set, an index whose kind can merge segments (vector, BTree,
//! Bitmap, BloomFilter, FMIndex, NGram, MinHash LSH, RTree, Inverted, LabelList,
//! ZoneMap, and JSON over BTree, Bitmap, or NGram) is split. Tasks build one
//! uncommitted segment each over a group of fragments, encoded
//! against the model of a reference segment; merges combine the task results
//! that carry their `group` with the committed segments they list into one
//! segment. A task that is the only input of its merge folds those old
//! segments in itself, in one pass. Separately, a scalar kind that moved to the
//! row-address domain while a committed segment still stores row ids (an
//! RTree segment written by a release before the move, say) stays unsplit:
//! the split plan would rebuild only the segments it absorbs, leaving a
//! row-id-domain sibling that the commit then rejects, so such a cohort is
//! left to the single-process migration that folds every such segment into
//! one rebuild. For a vector index `num_indices_to_merge` unset means append
//! only: the single-process optimize appends a delta too, unless the
//! partitions need rebalancing, which a split build does not do (set
//! `retrain` for that). The other kinds are rebuilt whole by the
//! single-process optimize, so they stay one task, as does a BloomFilter
//! index whose segments do not merge by their zones.
//!
//! Split ZoneMap optimize merges compatible v1 segments. Selected v0 or
//! incompatible segments stay in one task so the single-process optimize can
//! rebuild them.
//!
//! [`OptimizeOptions::consolidate`] instead selects a suffix of complete vector
//! segments within a physical-row budget, leaving unindexed fragments alone.
//! Shared models merge directly; differing models are re-encoded in tasks under
//! the newest selected model, then merged into one output. A segment selection
//! ([`OptimizeOptions::consolidate_selected`]) instead trains a model on its own
//! rows when the models differ, and may pack its output into several segments
//! of at most `max_rows_per_segment` live rows. All selected coverage
//! must be present before committing. A caller may retry the same results on a
//! refreshed dataset after a concurrent append or delete; a changed source owner
//! or restored source rows require replanning. Tagged fragment reuse is not
//! supported in this mode.
//!
//! [`OptimizeOptions::upgrade`] rebuilds the segments of any index type that
//! are behind the current minor version, each alone and from its source
//! rows: a vector segment as a one-segment selection, any other as `rebuild`
//! tasks over the fragments the segment covers. It commits as a consolidation
//! does. A segment whose recorded coverage is not current (see
//! [`OptimizeOptions::upgrade`]) is instead rebuilt by a task running the
//! single-process optimize of that segment, and the pass commits as an
//! ordinary one.
//!
//! Planning is not always cheap: a split vector index that has to be rebuilt
//! (`retrain`, every segment's fragments gone, or nothing but a definition so
//! far) is trained by the planner, which writes the model as a segment outside
//! the manifest for the tasks to encode against; cleanup reclaims it like any
//! unreferenced index directory.
//!
//! The commit publishes every merged segment in one `CreateIndex` transaction
//! anchored at the plan's `read_version`, and removes the segments the results
//! replace. Consolidation may reanchor to the caller's refreshed version after
//! checking that the source data and ownership still permit reusing the output.
//! Outside consolidation, results may be partial: whatever they do not cover
//! stays unindexed for the next optimize.
//!
//! An engine like Spark drives it as two map stages:
//!
//! ```text
//! val plan   = planOptimizeIndices(ds, opts)
//! val built  = sc.parallelize(plan.tasks).flatMap(_.execute(ds)).collect()
//! val merged = sc.parallelize(plan.merges).flatMap(_.execute(ds, built)).collect()
//! commitOptimizeIndices(ds, merged, opts)
//! ```
//!
//! A split build skips, with a warning, what its merge cannot handle: a table
//! with a tagged fragment reuse history, a legacy (v1) vector index, new rows
//! for a vector index with a segment search cannot read, and a scalar index
//! that must be rebuilt from the whole column. Naming such an index in
//! `OptimizeOptions::index_names` refuses instead.
//!
//! An unfiltered pass also skips an entire index when a segment cannot be
//! translated through tagged fragment reuse, or its rebuilt coverage would need
//! translation its type cannot provide. A single-process pass additionally
//! skips indices whose FTS tokenizer cannot be built locally. Naming such an
//! index refuses instead. Storage failures opening supported segments still
//! fail the optimization.

mod consolidate;
mod zonemap;

pub use zonemap::ZoneMapMaintenance;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use arrow_schema::DataType;
use chrono::Utc;
use futures::FutureExt;
use itertools::Itertools;
use lance_core::memory::{ObservedOperation, OperationScope, StageReporter};
use lance_index::is_system_index;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::pbold::InvertedIndexDetails;
use lance_index::progress::{IndexBuildProgress, noop_progress};
use lance_index::scalar::InvertedIndexParams;
use lance_index::scalar::label_list::{
    LABEL_LIST_ROW_ADDR_DOMAIN_VERSION, LABEL_LIST_ROW_ID_DOMAIN_VERSION,
};
use lance_table::format::{Fragment, IndexMetadata};
use lance_table::io::commit::CommitConfig;
use prost::Message;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[cfg(any(test, doc))]
use super::DatasetIndexExt;
use super::append::{
    append_vector_segment, expects_definition_only, fragment_reuse_affects_segments,
    index_field_path, is_definition_only_segment, merge_indices_with_unindexed_frags,
    partition_dormant_vector_segments, rebuild_scalar_segment_from_rows,
    select_scalar_segments_to_optimize, select_segments_to_merge, tagged_segment_coverage,
};
use super::frag_reuse::{
    MissingCoverageReason, OpenPurpose, SegmentRemappingPlan, segment_coverage_reason,
};
use super::frag_reuse_reader::FragmentReuseIndex;
use super::loading::{DatasetIndexInternalExt, load_all_indices};
use super::memory_progress::observing_progress;
use super::provenance::{
    plain_fts_coverage_requires_verification, plain_fts_merge_source_coverage,
};
use super::scalar;
use super::segment::{
    index_is_usable, index_type_is_known, merged_minor_version, needs_deletion_cleanup,
    rebuild_changes_index_version, segment_has_bloomfilter_details, segment_has_inverted_details,
    segment_has_label_list_details, segment_has_merge_primitive, segment_has_minhashlsh_details,
    segment_has_vector_details, segment_has_zonemap_details, segment_is_behind,
    unsupported_index_version, validate_segment_metadata,
};
use super::vector::details::{vector_index_details, vector_params_from_details};
use super::vector::ivf::{
    IVFIndex as LegacyIvfIndex, VectorSegmentCompatibility, check_legacy_segment_readable,
    optimize_vector_indices, select_steady_state_rebalance, vector_segment_compatibility,
};
use super::vector::vector_index_version_for;
use super::vector::{
    LogicalVectorIndex, VectorIndexParams, build_vector_model_segment, fresh_vector_segment_params,
};
use crate::dataset::Dataset;
use crate::dataset::transaction::{Operation, TransactionBuilder};
use crate::{Error, Result};

/// The indices an optimize pass may rewrite: each entry is one index name
/// with all of its segments, in name order.
///
/// An index this build cannot rewrite is skipped with a warning: an index type
/// it does not recognize, a segment newer than it reads, a covered index, an
/// externally maintained index, or a scalar index with nothing to do. A covered
/// or externally maintained index named in `index_names` is refused instead.
pub(crate) fn optimizable_indices<'a>(
    dataset: &Dataset,
    indices: impl IntoIterator<Item = &'a IndexMetadata>,
    options: &OptimizeOptions,
) -> Result<Vec<(String, Vec<&'a IndexMetadata>)>> {
    let indices_to_optimize = options
        .index_names
        .as_ref()
        .map(|names| names.iter().collect::<HashSet<_>>());
    let name_to_indices = indices
        .into_iter()
        .filter(|idx| {
            indices_to_optimize
                .as_ref()
                .is_none_or(|names| names.contains(&idx.name))
                && !is_system_index(idx)
        })
        .map(|idx| (idx.name.clone(), idx))
        .into_group_map();

    let mut optimizable = Vec::with_capacity(name_to_indices.len());
    for (name, deltas) in name_to_indices {
        if let Some(index) = deltas.iter().find(|idx| !index_type_is_known(idx)) {
            let type_url = index
                .index_details
                .as_ref()
                .map(|details| details.type_url.as_str())
                .unwrap_or("<legacy>");
            log::warn!(
                "Skipping optimization of index '{}' because this build does not recognize index type '{}'",
                index.name,
                type_url
            );
            continue;
        }

        if let Some(index) = deltas.iter().find(|index| {
            index.index_details.as_ref().is_some_and(|details| {
                scalar::SCALAR_INDEX_PLUGIN_REGISTRY
                    .get_plugin_by_details(details)
                    .is_ok_and(|plugin| !plugin.supports_optimization())
            })
        }) {
            if options.index_names.is_some() {
                return Err(Error::not_supported(format!(
                    "Index '{}' is maintained externally and does not support optimize_indices",
                    index.name
                )));
            }
            continue;
        }

        // Optimizing a covered index would republish its declaration on a
        // segment rebuilt without the carried values: `scan_vector_fragments`
        // projects the keyed field and `_rowid` only, and the scalar merges
        // reconstruct value plus row id.
        //
        // What decides is the caller's intent, not whether this group is
        // stale. An unfiltered `optimize_indices()` is a table-wide
        // maintenance request, and erroring aborts the loop before the
        // replacements accumulated for the other groups are committed -- so
        // one index this build cannot rebuild would leave every other index
        // on the table stale. Skip it with a warning instead.
        //
        // A caller that listed this index in `index_names` asked for it
        // specifically, so refuse out loud. The loop is already filtered by
        // that list, so reaching here with it set means this group was named.
        if let Some(covered) = deltas.iter().find(|index| {
            !index.covering_fields.is_empty() && super::fts_covering::stored_fields(index).is_none()
        }) {
            if options.index_names.is_none() {
                log::warn!(
                    "Skipping index '{}': it declares covering fields {:?}, \
                     which no index builder writes or preserves yet.",
                    covered.name,
                    covered.covering_fields,
                );
                continue;
            }
            return Err(Error::index(format!(
                "Optimizing index '{}' is not supported: it declares \
                 covering fields {:?}, which no index builder writes or \
                 preserves yet",
                covered.name, covered.covering_fields,
            )));
        }

        // Optimizing a name means replacing its segments with one that
        // covers their union, which this build cannot compute when it
        // cannot read one of them: the merged segment would overlap the
        // segment left behind, and `Dataset::validate` calls that
        // corruption. Leave the whole name to a build that can read it.
        if let Some(max_supported_version) =
            deltas.iter().find_map(|idx| unsupported_index_version(idx))
        {
            log::warn!(
                "Index {} has a segment newer than version {}, which this build cannot read; \
                 skipping its optimization",
                name,
                max_supported_version,
            );
            continue;
        }
        if let Some(index) = deltas.iter().find(|index| !index_is_usable(index)) {
            log::warn!(
                "Index {} has a segment with unsupported field dependencies {:?}; \
                 skipping its optimization",
                name,
                index.dependency_fields(),
            );
            continue;
        }
        // Scalar indices have no rebalance concept, so skip them entirely
        // when every fragment is already covered and the caller hasn't
        // asked for retrain, an upgrade or an explicit delta merge. Vector
        // indices fall through and use a rebalance-aware no-op check inside
        // merge_indices_with_unindexed_frags.
        if !options.retrain
            && options.max_rows_to_upgrade.is_none()
            && options.num_indices_to_merge.is_none_or(|n| n == 0)
            && index_group_is_scalar(dataset, &deltas)
            && !deltas
                .iter()
                .any(|index| dataset.legacy_json_requires_query_verification(index))
            && !deltas
                .iter()
                .any(|s| super::fts_covering::needs_rescan(dataset, s))
            && !(dataset.manifest.uses_stable_row_ids()
                && deltas
                    .iter()
                    .any(|index| plain_fts_coverage_requires_verification(index)))
            && index_group_has_no_unindexed(dataset, &deltas)
        {
            continue;
        }
        optimizable.push((name, deltas));
    }
    optimizable.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(optimizable)
}

fn index_group_is_scalar(dataset: &Dataset, deltas: &[&IndexMetadata]) -> bool {
    let Some(field_id) = deltas.first().and_then(|d| d.fields.first()) else {
        return false;
    };
    match dataset.schema().field_by_id(*field_id) {
        Some(field) => !is_vector_field(field.data_type()),
        None => false,
    }
}

fn index_group_has_no_unindexed(dataset: &Dataset, deltas: &[&IndexMetadata]) -> bool {
    let mut indexed = RoaringBitmap::new();
    for idx in deltas {
        if let Some(bitmap) = idx.fragment_bitmap.as_ref() {
            indexed |= bitmap;
        } else {
            // Pre-0.8 indices have no fragment bitmap; treat as needing optimize.
            return false;
        }
    }
    dataset
        .fragments()
        .iter()
        .all(|frag| indexed.contains(frag.id as u32))
}

fn is_vector_field(data_type: DataType) -> bool {
    match data_type {
        DataType::FixedSizeList(_, _) => true,
        DataType::List(inner) => {
            // A list of fixed-size lists is a multivector field.
            matches!(inner.data_type(), DataType::FixedSizeList(_, _))
        }
        _ => false,
    }
}

/// Whether this segment stores row ids because it predates its index type's
/// move to the row-address domain.
///
/// MinHash LSH reads legacy row-id segments and writes only the row-address
/// layout, so it has no `row_id_domain_version` for new writes. Vector
/// segments keep their own identifiers across a merge and stay split-capable.
pub(crate) fn stores_legacy_row_ids(segment: &IndexMetadata) -> bool {
    if segment.results_are_row_addrs() {
        return false;
    }
    if segment_has_minhashlsh_details(segment) {
        return true;
    }
    let Some(details) = segment.index_details.as_ref() else {
        return false;
    };
    lance_index::scalar::json::wraps_row_addr_domain_target(details)
        || scalar::IndexDetails(details.clone())
            .get_plugin()
            .is_ok_and(|plugin| scalar::row_id_domain_version(plugin.name()).is_some())
}

/// A plan to optimize the indices of a dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeIndicesPlan {
    /// Identifies the plan. Every unit and result carries it, and a merge
    /// takes only the results of its own plan.
    pub plan_id: Uuid,
    /// The dataset version the plan was made from.
    pub read_version: u64,
    /// The build units. Each writes one new segment.
    pub tasks: Vec<OptimizeIndexTask>,
    /// The merge units. Each yields one segment the commit publishes.
    pub merges: Vec<OptimizeIndexMerge>,
}

/// Build one new, uncommitted segment over a group of fragments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeIndexTask {
    pub plan_id: Uuid,
    pub read_version: u64,
    /// The merge this task's result feeds.
    pub group: u32,
    /// The fragments to index, by id in the dataset at `read_version`.
    pub fragments: Vec<u32>,
    /// The segment whose model and parameters the new segment copies: the
    /// index's newest committed segment, or, for a split rebuild, a
    /// model-only segment the plan trained that lives outside the manifest.
    #[serde(with = "index_metadata_hex")]
    pub reference: IndexMetadata,
    /// The committed segments this task may fold into its output. For an
    /// unsplit index these are all of its segments; for a split one, the
    /// segments its merge absorbs when this task is the merge's only input.
    #[serde(with = "index_metadata_hex::vec")]
    pub old_segments: Vec<IndexMetadata>,
    /// How many of `old_segments` to fold in, as
    /// [`OptimizeOptions::num_indices_to_merge`] counts them.
    pub num_indices_to_merge: Option<usize>,
    /// Allow IVF partition splitting and joining within the task's merge window.
    /// Split builds keep this disabled so their results share the reference model.
    pub enable_partition_rebalancing: bool,
    /// Rebuild the index from a freshly trained model.
    pub retrain: bool,
    /// Build from source rows alone. Without `old_segments`: a scalar segment
    /// over `fragments` with the parameters of `reference`, whatever covers
    /// them now. With them: every one of them and `fragments`, as one index.
    #[serde(default)]
    pub rebuild: bool,
}

/// Combine the results of one merge group into the segment to commit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeIndexMerge {
    pub plan_id: Uuid,
    pub read_version: u64,
    /// The key task results of the same plan carry to reach this merge.
    pub group: u32,
    /// Committed segments merged into the output, which the commit then
    /// removes.
    #[serde(with = "index_metadata_hex::vec")]
    pub old_segments: Vec<IndexMetadata>,
    /// Committed segments the output supersedes without merging them: a
    /// rebuild replaces every old segment, and a segment whose fragments are
    /// all gone goes with whatever the index writes.
    pub replaces: Vec<Uuid>,
}

/// A segment produced by a task or a merge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexSegmentResult {
    pub plan_id: Uuid,
    pub read_version: u64,
    pub group: u32,
    /// The segment's metadata; its index name is `segment.name`.
    #[serde(with = "index_metadata_hex")]
    pub segment: IndexMetadata,
    /// The committed segments this segment supersedes; the commit removes them.
    pub replaces: Vec<Uuid>,
}

/// `IndexMetadata` as the hex of its manifest protobuf, which round-trips
/// every field (`created_at` at millisecond precision).
mod index_metadata_hex {
    use lance_table::format::{IndexMetadata, pb};
    use prost::Message;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    fn encode(metadata: &IndexMetadata) -> String {
        hex::encode(pb::IndexMetadata::from(metadata).encode_to_vec())
    }

    fn decode<E: serde::de::Error>(encoded: &str) -> Result<IndexMetadata, E> {
        let bytes = hex::decode(encoded).map_err(E::custom)?;
        let proto = pb::IndexMetadata::decode(bytes.as_slice()).map_err(E::custom)?;
        IndexMetadata::try_from(proto).map_err(E::custom)
    }

    pub fn serialize<S: Serializer>(
        metadata: &IndexMetadata,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        encode(metadata).serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<IndexMetadata, D::Error> {
        decode(&String::deserialize(deserializer)?)
    }

    pub mod vec {
        use super::*;

        pub fn serialize<S: Serializer>(
            metadata: &[IndexMetadata],
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            metadata
                .iter()
                .map(encode)
                .collect::<Vec<_>>()
                .serialize(serializer)
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Vec<IndexMetadata>, D::Error> {
            Vec::<String>::deserialize(deserializer)?
                .iter()
                .map(|encoded| decode(encoded))
                .collect()
        }
    }
}

/// The dataset at `version`: the handle itself when it is already there.
async fn dataset_at_version(dataset: &Dataset, version: u64) -> Result<Dataset> {
    if dataset.manifest.version == version {
        Ok(dataset.clone())
    } else {
        dataset.checkout_version(version).await
    }
}

/// The field an index is keyed on.
fn keyed_field<'a>(
    dataset: &'a Dataset,
    metadata: &IndexMetadata,
) -> Result<&'a lance_core::datatypes::Field> {
    let field_id = *metadata
        .fields
        .first()
        .ok_or_else(|| Error::index(format!("segment {} is missing field ids", metadata.uuid)))?;
    dataset
        .schema()
        .field_by_id(field_id)
        .ok_or_else(|| Error::index(format!("column {field_id} does not exist")))
}

/// Whether a scalar segment may need a standalone rewrite to clean up deletions.
fn may_hold_stale_postings(dataset: &Dataset, segment: &IndexMetadata) -> bool {
    // BloomFilter and ZoneMap keep whole zones when merging a live fragment.
    if !dataset.manifest.uses_stable_row_ids()
        || !needs_deletion_cleanup(segment)
        || segment_has_vector_details(segment)
        || segment_has_bloomfilter_details(segment)
        || segment_has_zonemap_details(segment)
    {
        return false;
    }
    let Some(covered) = segment.effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
    else {
        return false;
    };
    dataset
        .fragments()
        .iter()
        .any(|fragment| fragment.deletion_file.is_some() && covered.contains(fragment.id as u32))
}

async fn fragment_row_count(dataset: &Dataset, fragment: &Fragment) -> Result<u64> {
    match fragment.num_rows() {
        Some(rows) => Ok(rows as u64),
        None => Ok(dataset
            .count_rows_in_fragments(&[fragment.id as u32])
            .await? as u64),
    }
}

/// Next-fit bin packing: each item joins the last bin while it has room, or
/// opens a new one, so an item over the limit fills a bin alone and an item
/// never goes back to an earlier bin. Without a limit everything shares one
/// bin. Over items in fragment order every bin is a contiguous run of
/// fragments, which compaction needs to bin neighbors together.
pub(super) fn pack_next_fit<T>(items: Vec<(T, u64)>, limit: Option<u64>) -> Vec<Vec<T>> {
    let limit = limit.unwrap_or(u64::MAX);
    // (items, rows used)
    let mut bins: Vec<(Vec<T>, u64)> = Vec::new();
    for (item, rows) in items {
        match bins.last_mut() {
            Some((bin, used)) if used.saturating_add(rows) <= limit => {
                bin.push(item);
                *used = used.saturating_add(rows);
            }
            _ => bins.push((vec![item], rows)),
        }
    }
    bins.into_iter().map(|(items, _)| items).collect()
}

/// What a split build decided for one index.
struct SplitInputs {
    /// The segment every new segment of this index is modeled on.
    reference: IndexMetadata,
    /// The fragments to index.
    fragments: Vec<Fragment>,
    /// The committed segments to absorb into the outputs.
    absorbed: Vec<IndexMetadata>,
    /// The committed segments the outputs supersede without absorbing them.
    replaces: Vec<Uuid>,
}

/// Skip an index a split build cannot rewrite, or refuse it when the caller
/// asked for it by name.
fn skip_unless_named(name: &str, named: bool, reason: &str) -> Result<Option<SplitInputs>> {
    if named {
        return Err(Error::not_supported(format!(
            "Cannot optimize index '{name}' as a split build: {reason}"
        )));
    }
    log::warn!("Skipping index '{name}' in the split optimize plan: {reason}");
    Ok(None)
}

fn validate_partition_rebalancing_options(options: &OptimizeOptions) -> Result<()> {
    if !options.enable_partition_rebalancing {
        return Ok(());
    }
    if options.max_rows_per_task.is_some() || options.max_rows_per_segment.is_some() {
        return Err(Error::invalid_input(format!(
            "enable_partition_rebalancing cannot be combined with max_rows_per_task={:?} or max_rows_per_segment={:?}; partition rebalancing requires an unbounded merge task",
            options.max_rows_per_task, options.max_rows_per_segment,
        )));
    }
    Ok(())
}

/// Plan the optimization of the dataset's indices.
///
/// See the module documentation for what the plan contains and which indices
/// it leaves alone. Unbounded tasks load FTS tokenizers on workers; the driver
/// does not need their resources. Split scalar plans open a reference index
/// during planning and may still require those resources on the driver.
pub async fn plan_optimize_indices(
    dataset: &Dataset,
    options: &OptimizeOptions,
) -> Result<OptimizeIndicesPlan> {
    let scope = OperationScope::start(ObservedOperation::OptimizeIndices, || None)?;
    let stages = scope.stages();
    // A split rebuild, and a `consolidate_selected` over segments with
    // different models, train a model while planning.
    let options = observing_options(&stages, options);
    let plan_stage = stages.start("plan");
    let indices = load_all_indices(dataset).await?;
    let plan =
        plan_optimize_indices_or_skip(dataset, &indices, &options, OptimizeExecution::Distributed)
            .await?
            .unwrap_or_else(|| OptimizeIndicesPlan {
                plan_id: Uuid::new_v4(),
                read_version: dataset.manifest.version,
                tasks: Vec::new(),
                merges: Vec::new(),
            });
    plan_stage.complete();
    scope.finish();
    Ok(plan)
}

/// `options`, with a progress that also reports the stages of the builders an
/// optimization runs into the operation of `stages`; `options` itself when
/// that operation is not observed.
pub(crate) fn observing_options<'a>(
    stages: &StageReporter,
    options: &'a OptimizeOptions,
) -> Cow<'a, OptimizeOptions> {
    if !stages.is_observed() {
        return Cow::Borrowed(options);
    }
    Cow::Owned(
        options
            .clone()
            .progress(observing_progress(stages, options.progress.clone())),
    )
}

/// Whether the table carries a tagged fragment reuse history this build
/// cannot interpret. Under such a history the reader lists no user segment,
/// so every fragment looks unindexed and each optimize would rebuild the
/// whole table only to have the result excluded again. Trim, superseded
/// pruning and remap refuse such a history; optimize leaves the table alone
/// the same way.
async fn has_unsupported_frag_reuse_history(
    dataset: &Dataset,
    indices: &[IndexMetadata],
) -> Result<bool> {
    let Some(entry) = indices
        .iter()
        .find(|index| lance_table::system_index::frag_reuse::metadata::is_tagged(index))
    else {
        return Ok(false);
    };
    Ok(super::frag_reuse::decode_frag_reuse_ledger(dataset, entry)
        .await?
        .has_unsupported_transitions())
}

/// Where optimization tasks execute. Split planning also opens reference indices
/// on the driver.
#[derive(Clone, Copy)]
pub(crate) enum OptimizeExecution {
    Local,
    Distributed,
}

/// Capability checks must precede segment opens: an unavailable translator or
/// process-local tokenizer must not prevent maintenance of the other indices.
/// Check every sibling, since optimizing only part of a name can overlap the
/// segment left behind. Metadata and storage errors still propagate.
async fn optimization_unavailable_reason(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    tagged_history: Option<&IndexMetadata>,
    requires_local_tokenizer: bool,
) -> Result<Option<String>> {
    for segment in segments {
        if let Some(history) = tagged_history {
            let cannot_translate = match segment_coverage_reason(dataset, segment).await? {
                Some(MissingCoverageReason::Unsupported) => true,
                // Scalar maintenance requires the plugin's batch remapping entry
                // point even for an empty remapper. Vector definitions instead
                // proceed to training without opening an existing index file.
                Some(MissingCoverageReason::Withdrawn) if !segment_has_vector_details(segment) => {
                    super::frag_reuse_reader::segment_supports_batch_remapping(dataset, segment)
                        .await?
                        == Some(false)
                }
                _ => false,
            };
            if cannot_translate {
                return Ok(Some(format!(
                    "segment {} cannot be translated by this build under the tagged fragment reuse history",
                    segment.uuid
                )));
            }
            // The tagged reader cannot distinguish freshly built destination
            // addresses from pre-rewrite addresses (#10715). Preserve a directly
            // readable scalar segment if its rebuild would become unreadable.
            // Vector and inverted capabilities depend on their input file format;
            // a rebuild may upgrade those files to a translatable format.
            if !segment_has_vector_details(segment)
                && !segment_has_inverted_details(segment)
                && super::frag_reuse_reader::segment_supports_batch_remapping(dataset, segment)
                    .await?
                    == Some(false)
                && FragmentReuseIndex::open(dataset, history)
                    .await?
                    .may_need_translation(Some(dataset.table_state.fragment_bitmap.as_ref()))
            {
                return Ok(Some(format!(
                    "optimizing segment {} would create coverage that cannot be translated by this build under the tagged fragment reuse history",
                    segment.uuid
                )));
            }
        }
        if requires_local_tokenizer
            && let Some(details) = &segment.index_details
            && segment_has_inverted_details(segment)
        {
            // The registry also accepts historical type URLs for this payload.
            let mut details = InvertedIndexDetails::decode(details.value.as_slice())?;
            if details.base_tokenizer.is_none() {
                let params = scalar::load_segment_params(dataset, segment).await?;
                details = InvertedIndexDetails::try_from(&params)?;
            }
            let tokenizer = details.base_tokenizer.as_deref().unwrap_or("simple");
            // Manifest details omit custom filters such as stop words. Only
            // probe the base tokenizer's local resources, not those filters.
            if let Err(error) = InvertedIndexParams::default()
                .base_tokenizer(tokenizer.to_string())
                .build()
            {
                return Ok(Some(format!(
                    "segment {} requires tokenizer '{tokenizer}', which this process cannot build: {error}",
                    segment.uuid
                )));
            }
        }
    }
    Ok(None)
}

/// The plan over `indices` (every entry of the manifest), or `None` when the
/// table is to be left alone.
pub(crate) async fn plan_optimize_indices_or_skip(
    dataset: &Dataset,
    indices: &[IndexMetadata],
    options: &OptimizeOptions,
    execution: OptimizeExecution,
) -> Result<Option<OptimizeIndicesPlan>> {
    validate_partition_rebalancing_options(options)?;
    consolidate::validate_options(options)?;
    if has_unsupported_frag_reuse_history(dataset, indices).await? {
        log::warn!(
            "Skipping index optimization: the tagged fragment reuse history carries \
             transitions this build cannot interpret; upgrade to a newer version of Lance"
        );
        return Ok(None);
    }
    let tagged_history = indices
        .iter()
        .find(|index| lance_table::system_index::frag_reuse::metadata::is_tagged(index));
    let tagged = tagged_history.is_some();
    let named = options.index_names.is_some();
    let bounded = options.max_rows_per_task.is_some() || options.max_rows_per_segment.is_some();
    let mut plan = OptimizeIndicesPlan {
        plan_id: Uuid::new_v4(),
        read_version: dataset.manifest.version,
        tasks: Vec::new(),
        merges: Vec::new(),
    };
    for (name, segments) in optimizable_indices(dataset, indices, options)? {
        let last = *segments.last().expect("an index has at least one segment");
        // Split tasks write the dataset's current LabelList domain. Keep an
        // incompatible group unsplit so the existing append path can rebuild
        // it, rather than independently migrating the old data in each task.
        let label_list_version = if dataset.manifest.uses_stable_row_ids() {
            LABEL_LIST_ROW_ADDR_DOMAIN_VERSION
        } else {
            LABEL_LIST_ROW_ID_DOMAIN_VERSION
        } as i32;
        let label_list_compatible = !segment_has_label_list_details(last)
            || segments
                .iter()
                .all(|segment| segment.index_version == label_list_version);
        // Without an N:1 merge the single-process optimize rebuilds the
        // absorbed segments from scratch, and the only split that reproduces
        // it is none. Inverted stays unsplit under stable row ids until its
        // merge drops stale postings (issue #8085).
        let split = bounded
            && !segments.iter().any(|s| super::fts_covering::needs_rescan(dataset, s))
            && !consolidate::is_consolidation(options)
            && segment_has_merge_primitive(last)
            && label_list_compatible
            && !(segment_has_inverted_details(last) && dataset.manifest.uses_stable_row_ids())
            // A split task rebuilds what it absorbs in the row-address domain
            // but absorbs only the segments it selects. A row-id-domain segment
            // of a migrated scalar type left beside that result would mix
            // result domains, which the commit rejects. The unsplit plan folds
            // every such segment into one rebuild, so let it run instead.
            && !(dataset.manifest.uses_stable_row_ids()
                && segments
                    .iter()
                    .any(|segment| stores_legacy_row_ids(segment)));
        // Split scalar planning needs the tokenizer on the driver before it
        // can dispatch tasks. Tagged histories are refused before that open.
        let requires_local_tokenizer =
            matches!(execution, OptimizeExecution::Local) || (split && !tagged);
        if let Some(reason) = optimization_unavailable_reason(
            dataset,
            &segments,
            tagged_history,
            requires_local_tokenizer,
        )
        .await?
        {
            if named {
                return Err(Error::not_supported(format!(
                    "Cannot optimize index '{name}': {reason}"
                )));
            }
            log::warn!("Skipping optimization of index '{name}': {reason}");
            continue;
        }
        if consolidate::is_consolidation(options) {
            consolidate::plan_index(&mut plan, dataset, &segments, options, tagged).await?;
            continue;
        }
        // Query coverage can still include a fragment whose overlaid rows
        // are masked. Maintenance needs to schedule those fragments even if
        // no rows were appended and no segment merge was requested.
        let unindexed = if !tagged
            && dataset.manifest.uses_stable_row_ids()
            && segment_has_inverted_details(last)
            && dataset
                .fragments()
                .iter()
                .any(|fragment| !fragment.overlays.is_empty())
            && let Some(coverage) = plain_fts_merge_source_coverage(dataset, &segments).await?
        {
            coverage.missing_fragments(dataset)
        } else {
            dataset.unindexed_fragments(&name).await?
        };
        // BloomFilter splits only where its segments merge by their zones.
        // That reads their metadata, so it waits until the index is known to
        // be available.
        let split = split
            && (!segment_has_bloomfilter_details(last)
                || bloomfilter_split_merges(dataset, tagged, &segments, options).await?);
        if !split {
            if bounded {
                log::warn!("Index '{name}' is not split, so it is optimized in one task");
            }
            plan_unsplit_index(&mut plan, dataset, &name, &segments, unindexed, options).await?;
            continue;
        }
        if tagged {
            skip_unless_named(
                &name,
                named,
                "the table has a tagged fragment reuse history, which the split merge cannot \
                 translate; optimize without max_rows_per_task and max_rows_per_segment",
            )?;
            continue;
        }
        if segment_has_zonemap_details(last)
            && zonemap_needs_unsplit(dataset, last, &segments, &unindexed, options).await?
        {
            plan_unsplit_index(&mut plan, dataset, &name, &segments, unindexed, options).await?;
            continue;
        }
        let (field_path, _) = index_field_path(dataset, last).await?;
        let inputs = if segment_has_vector_details(last) {
            plan_split_vector_index(
                dataset,
                &name,
                &field_path,
                &segments,
                unindexed,
                options,
                named,
            )
            .await?
        } else {
            plan_split_scalar_index(
                dataset,
                &name,
                &field_path,
                &segments,
                unindexed,
                options,
                named,
            )
            .await?
        };
        let Some(inputs) = inputs else { continue };
        if inputs.fragments.is_empty() && inputs.absorbed.len() <= 1 {
            continue;
        }
        pack_split_index(&mut plan, dataset, inputs, options).await?;
    }
    Ok(Some(plan))
}

/// One index as one task: the single-process optimize over every segment and
/// every unindexed fragment, with the caller's options, and a merge that
/// passes the result through.
async fn plan_unsplit_index(
    plan: &mut OptimizeIndicesPlan,
    dataset: &Dataset,
    name: &str,
    segments: &[&IndexMetadata],
    unindexed: Vec<Fragment>,
    options: &OptimizeOptions,
) -> Result<()> {
    if !unsplit_index_needs_rewrite(dataset, name, segments, &unindexed, options).await? {
        return Ok(());
    }
    let (plan_id, read_version) = (plan.plan_id, plan.read_version);
    let group = plan.merges.len() as u32;
    let last = *segments.last().expect("an index has at least one segment");
    plan.tasks.push(OptimizeIndexTask {
        plan_id,
        read_version,
        group,
        fragments: unindexed
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect(),
        reference: last.clone(),
        old_segments: segments.iter().map(|segment| (*segment).clone()).collect(),
        num_indices_to_merge: options.num_indices_to_merge,
        enable_partition_rebalancing: options.enable_partition_rebalancing,
        retrain: options.retrain,
        rebuild: false,
    });
    plan.merges.push(OptimizeIndexMerge {
        plan_id,
        read_version,
        group,
        old_segments: Vec::new(),
        replaces: Vec::new(),
    });
    Ok(())
}

/// Whether the single-process optimize would do anything for this index.
///
/// With unindexed fragments it always does. Without, this mirrors the early
/// returns of `merge_indices_with_unindexed_frags`, so a steady-state table
/// yields an empty plan rather than tasks that produce nothing.
async fn unsplit_index_needs_rewrite(
    dataset: &Dataset,
    name: &str,
    segments: &[&IndexMetadata],
    unindexed: &[Fragment],
    options: &OptimizeOptions,
) -> Result<bool> {
    if !unindexed.is_empty()
        || segments
            .iter()
            .any(|s| super::fts_covering::needs_rescan(dataset, s))
    {
        return Ok(true);
    }
    let last = *segments.last().expect("an index has at least one segment");
    if !segment_has_vector_details(last) {
        return Ok(
            select_scalar_segments_to_optimize(dataset, segments, unindexed, options).is_some(),
        );
    }
    if segments
        .iter()
        .any(|segment| is_definition_only_segment(segment))
    {
        return Ok(false);
    }
    let tagged_coverage = tagged_segment_coverage(dataset, segments, None).await?;
    let (live, _) = partition_dormant_vector_segments(dataset, segments, tagged_coverage.as_ref());
    if live.is_empty() {
        return Ok(false);
    }
    if options.retrain {
        return Ok(true);
    }
    match options.num_indices_to_merge {
        Some(0) => return Ok(false),
        Some(_) => return Ok(true),
        None => {}
    }
    // Steady state: only a partition rebalance is worth a rewrite.
    let (field_path, _) = index_field_path(dataset, last).await?;
    let logical_index = dataset
        .open_logical_vector_index_for_maintenance(&field_path, name)
        .await?;
    let live_index = LogicalVectorIndex::try_new(
        name.to_string(),
        field_path,
        logical_index
            .iter()
            .filter(|(metadata, _)| live.iter().any(|segment| segment.uuid == metadata.uuid))
            .map(|(metadata, index)| (metadata.clone(), index.clone()))
            .collect(),
    )?;
    let view = live_index.as_ivf()?;
    let compatibility = vector_segment_compatibility(&view, "optimizing logical vector index")?;
    Ok(select_steady_state_rebalance(&view, compatibility)?.is_some())
}

#[allow(clippy::too_many_arguments)]
async fn plan_split_vector_index(
    dataset: &Dataset,
    name: &str,
    field_path: &str,
    segments: &[&IndexMetadata],
    fragments: Vec<Fragment>,
    options: &OptimizeOptions,
    named: bool,
) -> Result<Option<SplitInputs>> {
    let last = *segments.last().expect("an index has at least one segment");
    // A definition has no file to open and nothing to append to: train it,
    // from the parameters the definition carries.
    if segments
        .iter()
        .any(|segment| is_definition_only_segment(segment))
    {
        let params = last
            .index_details
            .as_deref()
            .and_then(vector_params_from_details)
            .ok_or_else(|| {
                Error::index(format!(
                    "index '{name}' awaits training but carries no parameters"
                ))
            })?;
        return plan_split_rebuild(dataset, name, field_path, segments, params, options, named)
            .await;
    }

    let logical_index = dataset
        .open_logical_vector_index_for_maintenance(field_path, name)
        .await?;
    // A dormant segment (its fragments all gone) holds nothing to append to,
    // and the single-process optimize drops it along the way. The newest live
    // segment is the reference; with none, the index is rebuilt as a retrain
    // is.
    let (live, dormant) = partition_dormant_vector_segments(dataset, segments, None);
    let reference = match live.last() {
        Some(reference) if !options.retrain => *reference,
        _ => {
            let (metadata, index) = logical_index.iter().last().ok_or_else(|| {
                Error::index(format!(
                    "logical vector index '{name}' has no physical segments"
                ))
            })?;
            let params = fresh_vector_segment_params(metadata, index.as_ref())?;
            return plan_split_rebuild(dataset, name, field_path, segments, params, options, named)
                .await;
        }
    };
    if logical_index.iter().any(|(metadata, index)| {
        metadata.uuid == reference.uuid && index.as_any().is::<LegacyIvfIndex>()
    }) {
        return skip_unless_named(
            name,
            named,
            "the index uses the legacy v1 file format, which the split merge cannot read; \
             set retrain to rebuild it in the current format",
        );
    }
    // New rows would be indexed next to every live segment, and the index
    // cannot be searched while one of them is unreadable.
    if !fragments.is_empty() {
        for (metadata, index) in logical_index.iter() {
            if !live.iter().any(|segment| segment.uuid == metadata.uuid) {
                continue;
            }
            match check_legacy_segment_readable(index.as_ref()) {
                Err(Error::NotSupported { source, .. }) => {
                    return skip_unless_named(name, named, &source.to_string());
                }
                other => other?,
            }
        }
    }

    // Unset, `num_indices_to_merge` appends a delta, as the single-process
    // optimize does when no partition needs rebalancing.
    let num_to_merge = options
        .num_indices_to_merge
        .unwrap_or(0)
        .min(segments.len());
    let absorbed = segments[segments.len() - num_to_merge..]
        .iter()
        .map(|segment| (*segment).clone())
        .collect();
    let absorbed = absorbable(dataset, name, reference, absorbed).await?;
    if !absorbed.is_empty() {
        // Segments merge physically only when they share one model.
        let pairs = logical_index
            .iter()
            .filter(|(metadata, _)| {
                metadata.uuid == reference.uuid
                    || absorbed.iter().any(|segment| segment.uuid == metadata.uuid)
            })
            .map(|(metadata, index)| (metadata.clone(), index.clone()))
            .collect();
        let candidates =
            LogicalVectorIndex::try_new(name.to_string(), field_path.to_string(), pairs)?;
        let compatibility =
            vector_segment_compatibility(&candidates.as_ivf()?, "planning distributed optimize")?;
        if compatibility != VectorSegmentCompatibility::SharedModel {
            return Err(Error::index(format!(
                "Optimize index '{name}': the segments absorbed by num_indices_to_merge do \
                 not share one IVF model; leave num_indices_to_merge unset to append only, \
                 or set retrain to rebuild them"
            )));
        }
    }
    Ok(Some(SplitInputs {
        reference: reference.clone(),
        fragments,
        absorbed,
        replaces: dormant.iter().map(|segment| segment.uuid).collect(),
    }))
}

#[allow(clippy::too_many_arguments)]
async fn plan_split_scalar_index(
    dataset: &Dataset,
    name: &str,
    field_path: &str,
    segments: &[&IndexMetadata],
    fragments: Vec<Fragment>,
    options: &OptimizeOptions,
    named: bool,
) -> Result<Option<SplitInputs>> {
    let last = *segments.last().expect("an index has at least one segment");
    let reference_index = dataset
        .open_scalar_index_for_maintenance(field_path, &last.uuid, &NoOpMetricsCollector)
        .await?;
    if reference_index.update_criteria().requires_old_data {
        return skip_unless_named(
            name,
            named,
            "the index can only be rebuilt from the whole column; optimize without \
             max_rows_per_task and max_rows_per_segment, which also rebuilds it in the \
             current format",
        );
    }
    let Some(selected) = select_scalar_segments_to_optimize(dataset, segments, &fragments, options)
    else {
        return Ok(None);
    };
    let selected: Vec<_> = selected.into_iter().cloned().collect();
    // The single-process merge removes a selected segment whose fragments are
    // all gone along with the rest; the split merge cannot absorb it.
    let dead = selected
        .iter()
        .filter(|segment| {
            segment
                .effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
                .is_some_and(|bitmap| bitmap.is_empty())
        })
        .map(|segment| segment.uuid)
        .collect();
    let absorbed = absorbable(dataset, name, last, selected).await?;
    Ok(Some(SplitInputs {
        reference: last.clone(),
        fragments,
        absorbed,
        replaces: dead,
    }))
}

/// Whether the ZoneMap segments that a split plan can absorb need a rebuild.
async fn zonemap_needs_unsplit(
    dataset: &Dataset,
    reference: &IndexMetadata,
    segments: &[&IndexMetadata],
    unindexed: &[Fragment],
    options: &OptimizeOptions,
) -> Result<bool> {
    let Some(mut candidates) =
        select_scalar_segments_to_optimize(dataset, segments, unindexed, options)
    else {
        return Ok(false);
    };
    candidates.retain(|segment| has_live_coverage(dataset, segment));
    if candidates.is_empty()
        || split_maintenance_blocker(dataset, candidates.iter().copied())
            .await?
            .is_some()
    {
        return Ok(false);
    }
    scalar::zonemap::requires_rebuild_from_metadata(dataset, reference, &candidates).await
}

/// Whether a split build can merge the bloom filter segments it would absorb
/// by their zones. Where it cannot, the index stays one task, as before: a
/// tagged history is beyond the split merge, only a rebuild catches up a
/// pending compaction remap, and a segment must record
/// its null rows and share the parameters of the newest segment, which the
/// build tasks use. Nor may a segment hold zones of a fragment that a column
/// rewrite took out of it: a task would keep them through `update`, and a
/// segment left alone in its bin keeps answering from them once another task
/// indexes the fragment.
async fn bloomfilter_split_merges(
    dataset: &Dataset,
    tagged: bool,
    segments: &[&IndexMetadata],
    options: &OptimizeOptions,
) -> Result<bool> {
    if tagged {
        return Ok(false);
    }
    let reference = *segments.last().expect("an index has at least one segment");
    let absorbed = select_segments_to_merge(dataset, segments, options)
        .into_iter()
        .filter(|segment| {
            segment
                .effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
                .is_some_and(|bitmap| !bitmap.is_empty())
        })
        .collect::<Vec<_>>();
    if absorbed.is_empty() {
        return Ok(true);
    }
    let frag_reuse_index = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
    if let Some(frag_reuse_index) = &frag_reuse_index
        && fragment_reuse_affects_segments(frag_reuse_index, absorbed.iter().copied())
    {
        return Ok(false);
    }
    if !scalar::bloomfilter::segments_merge_by_zones(dataset, reference, &absorbed).await? {
        return Ok(false);
    }
    Ok(!scalar::bloomfilter::segments_hold_rewritten_fragments(
        dataset,
        frag_reuse_index.as_deref(),
        &absorbed,
    )
    .await?)
}

/// Train a fresh model over the whole table and plan every live fragment
/// against it; the commit then replaces every old segment.
#[allow(clippy::too_many_arguments)]
async fn plan_split_rebuild(
    dataset: &Dataset,
    name: &str,
    field_path: &str,
    segments: &[&IndexMetadata],
    params: VectorIndexParams,
    options: &OptimizeOptions,
    named: bool,
) -> Result<Option<SplitInputs>> {
    let last = *segments.last().expect("an index has at least one segment");
    if expects_definition_only(dataset, field_path, &params).await? {
        return skip_unless_named(
            name,
            named,
            "the column has too few rows to train the index",
        );
    }
    let reference = train_model_segment(
        dataset,
        field_path,
        last,
        &params,
        None,
        options.progress.clone(),
    )
    .await?;
    Ok(Some(SplitInputs {
        reference,
        fragments: dataset.fragments().as_ref().clone(),
        absorbed: Vec::new(),
        replaces: segments.iter().map(|segment| segment.uuid).collect(),
    }))
}

/// Train a model for `segment`'s index, from `fragment_ids` or the whole
/// table, and describe it as a segment outside the manifest that build tasks
/// encode against.
async fn train_model_segment(
    dataset: &Dataset,
    field_path: &str,
    segment: &IndexMetadata,
    params: &VectorIndexParams,
    fragment_ids: Option<&[u32]>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<IndexMetadata> {
    let uuid = Uuid::new_v4();
    let frag_reuse_index = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
    let built = build_vector_model_segment(
        dataset,
        field_path,
        &segment.name,
        uuid,
        params,
        frag_reuse_index,
        fragment_ids,
        progress,
    )
    .await?;
    Ok(IndexMetadata {
        uuid,
        name: segment.name.clone(),
        fields: segment.fields.clone(),
        covering_fields: Vec::new(),
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(RoaringBitmap::new()),
        index_details: Some(Arc::new(vector_index_details(
            params,
            built.target_partition_size,
        ))),
        // A freshly trained model segment is built from the dataset the way
        // any new index is, so it is labelled the same way.
        index_version: vector_index_version_for(dataset, params.index_type(), params) as i32,
        created_at: Some(Utc::now()),
        base_id: None,
        files: Some(built.files),
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    })
}

fn has_live_coverage(dataset: &Dataset, segment: &IndexMetadata) -> bool {
    segment
        .effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
        .is_some_and(|bitmap| !bitmap.is_empty())
}

/// Drop the candidates a split merge cannot absorb. A segment with no live
/// coverage has nothing to contribute; any other problem means the index only
/// gets its new data appended, with a warning.
async fn absorbable(
    dataset: &Dataset,
    name: &str,
    reference: &IndexMetadata,
    mut absorbed: Vec<IndexMetadata>,
) -> Result<Vec<IndexMetadata>> {
    absorbed.retain(|segment| has_live_coverage(dataset, segment));
    let reason = if absorbed
        .iter()
        .any(|segment| segment.index_version != reference.index_version)
    {
        Some("their on-disk index versions differ")
    } else {
        split_maintenance_blocker(dataset, absorbed.iter()).await?
    };
    if let Some(reason) = reason {
        log::warn!(
            "Index '{name}': appending new segments without merging existing ones because {reason}"
        );
        return Ok(Vec::new());
    }
    Ok(absorbed)
}

/// Split merges open each segment at its own base, but cannot remap its postings.
async fn split_maintenance_blocker<'a>(
    dataset: &Dataset,
    segments: impl IntoIterator<Item = &'a IndexMetadata>,
) -> Result<Option<&'static str>> {
    if let Some(frag_reuse_index) = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?
        && fragment_reuse_affects_segments(&frag_reuse_index, segments)
    {
        return Ok(Some("a segment has a pending compaction remap"));
    }
    Ok(None)
}

/// Pack one split index's inputs into tasks and merges and append them to
/// the plan.
async fn pack_split_index(
    plan: &mut OptimizeIndicesPlan,
    dataset: &Dataset,
    inputs: SplitInputs,
    options: &OptimizeOptions,
) -> Result<()> {
    let SplitInputs {
        reference,
        fragments,
        absorbed,
        replaces,
    } = inputs;
    // A scalar segment absorbed to shed stale postings is rewritten even
    // alone, but only alongside new data, as the single-process optimize
    // does: the deletion files outlive the rewrite, so a segment too large to
    // join a merge would otherwise be rewritten every time.
    let needs_lone_rewrite = |segment: &IndexMetadata| {
        !fragments.is_empty() && may_hold_stale_postings(dataset, segment)
    };
    let mut rows_by_fragment = HashMap::new();
    for fragment in dataset.fragments().iter() {
        rows_by_fragment.insert(
            fragment.id as u32,
            fragment_row_count(dataset, fragment).await?,
        );
    }

    let mut build_inputs: Vec<(u32, u64)> = fragments
        .iter()
        .map(|fragment| {
            let id = fragment.id as u32;
            (id, rows_by_fragment.get(&id).copied().unwrap_or(0))
        })
        .collect();
    build_inputs.sort_by_key(|(id, _)| *id);
    // A task's output is never split, so it holds no more than a segment may.
    let task_limit = [options.max_rows_per_task, options.max_rows_per_segment]
        .into_iter()
        .flatten()
        .min();
    let fragment_groups = pack_next_fit(build_inputs, task_limit);

    enum MergeInput {
        Absorbed(Box<IndexMetadata>),
        Build(Vec<u32>),
    }
    let mut merge_inputs = Vec::with_capacity(absorbed.len() + fragment_groups.len());
    for segment in absorbed {
        let rows = segment
            .effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
            .unwrap_or_default()
            .iter()
            .map(|id| rows_by_fragment.get(&id).copied().unwrap_or(0))
            .sum();
        merge_inputs.push((MergeInput::Absorbed(Box::new(segment)), rows));
    }
    for group in fragment_groups {
        let rows = group
            .iter()
            .map(|id| rows_by_fragment.get(id).copied().unwrap_or(0))
            .sum();
        merge_inputs.push((MergeInput::Build(group), rows));
    }
    // In fragment order, so an output segment covers a contiguous run too.
    merge_inputs.sort_by_cached_key(|(input, _)| match input {
        MergeInput::Absorbed(segment) => segment
            .effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
            .and_then(|bitmap| bitmap.min()),
        MergeInput::Build(fragments) => fragments.first().copied(),
    });

    for bin in pack_next_fit(merge_inputs, options.max_rows_per_segment) {
        let mut absorbed = Vec::new();
        let mut builds = Vec::new();
        for input in bin {
            match input {
                MergeInput::Absorbed(segment) => absorbed.push(*segment),
                MergeInput::Build(fragments) => builds.push(fragments),
            }
        }
        // One old segment and nothing to add to it: leave it as it is.
        if builds.is_empty()
            && absorbed.len() <= 1
            && !absorbed.first().is_some_and(needs_lone_rewrite)
        {
            continue;
        }
        let (plan_id, read_version) = (plan.plan_id, plan.read_version);
        let group = plan.merges.len() as u32;
        // A single task folds the old segments in itself, in one pass.
        let (absorbed_by_task, absorbed_by_merge) = if builds.len() == 1 {
            (absorbed, Vec::new())
        } else {
            (Vec::new(), absorbed)
        };
        for fragments in builds {
            plan.tasks.push(OptimizeIndexTask {
                plan_id,
                read_version,
                group,
                fragments,
                reference: reference.clone(),
                num_indices_to_merge: Some(absorbed_by_task.len()),
                enable_partition_rebalancing: false,
                old_segments: absorbed_by_task.clone(),
                retrain: false,
                rebuild: false,
            });
        }
        plan.merges.push(OptimizeIndexMerge {
            plan_id,
            read_version,
            group,
            old_segments: absorbed_by_merge,
            replaces: replaces.clone(),
        });
    }
    Ok(())
}

impl OptimizeIndexTask {
    /// Build this task's segment. `dataset` may be at any version; the task
    /// reads the version it was planned from. `None` when there was nothing
    /// to do after all (a steady-state table, say).
    pub async fn execute(&self, dataset: &Dataset) -> Result<Option<IndexSegmentResult>> {
        let scope = OperationScope::start(ObservedOperation::OptimizeIndices, || None)?;
        let stages = scope.stages();
        let build_stage = stages.start("build_segments");
        let result = self
            .execute_with_progress(dataset, observing_progress(&stages, noop_progress()))
            .await?;
        build_stage.complete();
        scope.finish();
        Ok(result)
    }

    /// [`Self::execute`], reporting the build's stages to `progress`.
    pub(crate) async fn execute_with_progress(
        &self,
        dataset: &Dataset,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<Option<IndexSegmentResult>> {
        let mut options = OptimizeOptions::default().progress(progress);
        options.num_indices_to_merge = self.num_indices_to_merge;
        options.enable_partition_rebalancing = self.enable_partition_rebalancing;
        options.retrain = self.retrain;
        validate_partition_rebalancing_options(&options)?;
        let dataset = Arc::new(dataset_at_version(dataset, self.read_version).await?);
        let fragments = dataset
            .get_fragments_from_ids(&self.fragments)?
            .into_iter()
            .map(|fragment| fragment.metadata().clone())
            .collect::<Vec<_>>();
        // With old segments a rebuild is the single-process optimize, told
        // to build every one of them again.
        if self.rebuild && !self.old_segments.is_empty() {
            options.max_rows_to_upgrade = Some(u64::MAX);
        }
        let mut source_segments;
        let results = if self.rebuild && self.old_segments.is_empty() {
            Some(
                rebuild_scalar_segment_from_rows(
                    &dataset,
                    &self.reference,
                    self.fragments.clone(),
                    options.progress.clone(),
                )
                .await?,
            )
        } else if self.old_segments.is_empty() && segment_has_vector_details(&self.reference) {
            let field = keyed_field(&dataset, &self.reference)?;
            let field_path = dataset.schema().field_path(field.id)?;
            let index = dataset
                .open_vector_index_from_metadata_with_plan(
                    &field_path,
                    &self.reference,
                    Some(&SegmentRemappingPlan::Identity),
                    OpenPurpose::Maintenance,
                    &NoOpMetricsCollector,
                )
                .await?;
            Some(
                append_vector_segment(
                    &dataset,
                    &field_path,
                    field.nullable,
                    &self.reference,
                    &index,
                    &fragments,
                    &options,
                )
                .await?,
            )
        } else {
            // The single-process optimize over this task's fragments.
            source_segments = if self.old_segments.is_empty() {
                vec![self.reference.clone()]
            } else {
                self.old_segments.clone()
            };
            super::provenance::normalize_optimize_source_coverage(&dataset, &mut source_segments)
                .await?;
            let candidates: Vec<_> = source_segments.iter().collect();
            // A delta containing a withdrawn live fragment can reuse stable or physical
            // row IDs still present in its former owner's posting lists. Rebuild those
            // owners from this snapshot before publishing another segment for the rows.
            let stale: Vec<_> = candidates
                .iter()
                .copied()
                .filter(|s| super::fts_covering::needs_rescan(&dataset, s))
                .collect();
            if !self.old_segments.is_empty() && !stale.is_empty() {
                let tagged = tagged_segment_coverage(&dataset, &candidates, None)
                    .await?
                    .is_some();
                // Rebuilding writes addresses for stable-row-id tables, so any
                // older row-id candidates must be replaced in the same commit.
                let migrate = dataset.manifest.uses_stable_row_ids()
                    && candidates
                        .iter()
                        .any(|segment| !segment.results_are_row_addrs());
                let selected = if tagged || migrate {
                    candidates
                } else {
                    let mut selected = select_segments_to_merge(&dataset, &candidates, &options);
                    for old in stale {
                        if !selected.iter().any(|s| s.uuid == old.uuid) {
                            selected.push(old);
                        }
                    }
                    selected
                };
                let mut bitmap: RoaringBitmap = self.fragments.iter().copied().collect();
                if tagged {
                    // Several source fragments can map into one destination. A tagged
                    // rebuild reads the current live fragments exactly once.
                    bitmap = dataset.fragment_bitmap().as_ref().clone();
                } else {
                    for old in &selected {
                        bitmap |= old.fragment_bitmap.as_ref().ok_or_else(|| {
                            Error::index("covered FTS segment missing fragment coverage")
                        })?;
                    }
                    bitmap &= dataset.fragment_bitmap().as_ref();
                }
                let segment = super::fts_covering::rebuild_segment(
                    &dataset,
                    &self.reference,
                    bitmap,
                    options.progress.clone(),
                )
                .await?;
                return Ok(Some(IndexSegmentResult {
                    plan_id: self.plan_id,
                    read_version: self.read_version,
                    group: self.group,
                    replaces: selected.into_iter().map(|segment| segment.uuid).collect(),
                    segment,
                }));
            }
            merge_indices_with_unindexed_frags(dataset.clone(), &candidates, &fragments, &options)
                .await?
        };
        let Some(results) = results else {
            return Ok(None);
        };
        let replaces = results
            .removed_indices
            .iter()
            .map(|segment| segment.uuid)
            .collect();
        let mut segment = results.into_metadata(&self.reference);
        super::fts_covering::record_population(&mut segment, &dataset);
        super::provenance::record_written_coverage(&dataset, &segment).await?;
        Ok(Some(IndexSegmentResult {
            plan_id: self.plan_id,
            read_version: self.read_version,
            group: self.group,
            replaces,
            segment,
        }))
    }
}

impl OptimizeIndexMerge {
    /// Merge this group's inputs: the old segments it lists plus the task
    /// results that carry its `group`. A lone task result passes through
    /// unchanged, and a lone old segment is rewritten only if it may hold
    /// stale postings; with no inputs (every task of the group produced
    /// nothing) there is no result.
    pub async fn execute(
        &self,
        dataset: &Dataset,
        task_results: &[IndexSegmentResult],
    ) -> Result<Option<IndexSegmentResult>> {
        let scope = OperationScope::start(ObservedOperation::OptimizeIndices, || None)?;
        let stages = scope.stages();
        let merge_stage = stages.start("merge_segments");
        let result = self
            .execute_with_progress(
                dataset,
                task_results,
                observing_progress(&stages, noop_progress()),
            )
            .await?;
        merge_stage.complete();
        scope.finish();
        Ok(result)
    }

    /// [`Self::execute`], reporting the merge's stages to `progress`.
    pub(crate) async fn execute_with_progress(
        &self,
        dataset: &Dataset,
        task_results: &[IndexSegmentResult],
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<Option<IndexSegmentResult>> {
        let mut inputs = self.old_segments.clone();
        let mut from_tasks = 0;
        let mut replaces: Vec<Uuid> = self
            .old_segments
            .iter()
            .map(|segment| segment.uuid)
            .chain(self.replaces.iter().copied())
            .collect();
        for result in task_results {
            // `group` is unique within a plan only.
            if result.plan_id != self.plan_id {
                return Err(Error::invalid_input(format!(
                    "task result for group {} belongs to plan {}, not to this merge's plan {}",
                    result.group, result.plan_id, self.plan_id
                )));
            }
            if result.group != self.group {
                continue;
            }
            from_tasks += 1;
            inputs.push(result.segment.clone());
            replaces.extend(result.replaces.iter().copied());
        }
        let segment = match inputs.len() {
            0 => return Ok(None),
            // A lone task result needs no work. A lone old segment (planned
            // alone, or its tasks produced nothing) is rewritten only to shed
            // stale postings; otherwise it stays as it is, since passing it
            // through would have the commit remove it.
            1 if from_tasks == 1 => inputs.pop().expect("one input"),
            1 if segment_has_vector_details(&inputs[0]) => return Ok(None),
            _ => {
                let dataset = dataset_at_version(dataset, self.read_version).await?;
                if inputs.len() == 1 && !may_hold_stale_postings(&dataset, &inputs[0]) {
                    return Ok(None);
                }
                let task_built: Vec<IndexMetadata> = task_results
                    .iter()
                    .filter(|result| result.group == self.group)
                    .map(|result| result.segment.clone())
                    .collect();
                if segment_has_vector_details(&inputs[0]) {
                    super::provenance::normalize_staged_coverage_with_built(
                        &dataset,
                        &mut inputs,
                        &task_built,
                    )
                    .await?;
                    let field = keyed_field(&dataset, &inputs[0])?;
                    let merged =
                        merge_vector_segments(&dataset, field.id, inputs, progress).await?;
                    super::provenance::record_written_coverage(&dataset, &merged).await?;
                    merged
                } else {
                    dataset
                        .merge_existing_index_segments_with_built(inputs, &task_built)
                        .await?
                }
            }
        };
        Ok(Some(IndexSegmentResult {
            plan_id: self.plan_id,
            read_version: self.read_version,
            group: self.group,
            segment,
            replaces,
        }))
    }
}

/// Merge vector segments the way the single-process optimize does: the index
/// builder copies every input's partitions into one new segment, keeping only
/// rows whose fragments are still live. The inputs are opened from their
/// metadata, so uncommitted task output merges like a committed segment.
async fn merge_vector_segments(
    dataset: &Dataset,
    field_id: i32,
    inputs: Vec<IndexMetadata>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<IndexMetadata> {
    let last = inputs.last().expect("at least two inputs");
    // A task result passed twice (a retried task, say) would index its rows
    // twice; the scalar merge refuses overlapping inputs the same way.
    let covered_fragments = validate_segment_metadata(&last.name, &inputs)?;
    let field_path = dataset.schema().field_path(field_id)?;
    let mut pairs = Vec::with_capacity(inputs.len());
    for metadata in &inputs {
        let index = dataset
            .open_vector_index_from_metadata_with_plan(
                &field_path,
                metadata,
                Some(&SegmentRemappingPlan::Identity),
                OpenPurpose::Maintenance,
                &NoOpMetricsCollector,
            )
            .await?;
        pairs.push((metadata.clone(), index));
    }
    let logical_index = LogicalVectorIndex::try_new(last.name.clone(), field_path.clone(), pairs)?;
    let (uuid, merged_count, files) = optimize_vector_indices(
        dataset.clone(),
        Option::<
            lance_io::stream::RecordBatchStreamAdapter<
                futures::stream::Empty<Result<arrow_array::RecordBatch>>,
            >,
        >::None,
        &field_path,
        &logical_index.as_ivf()?,
        &OptimizeOptions::merge(inputs.len()).progress(progress),
    )
    .boxed()
    .await?;
    if merged_count != inputs.len() {
        return Err(Error::internal(format!(
            "optimize merge combined {merged_count} segments, expected {}",
            inputs.len()
        )));
    }
    let mut merged = IndexMetadata {
        uuid,
        name: last.name.clone(),
        fields: last.fields.clone(),
        covering_fields: last.covering_fields.clone(),
        dataset_version: inputs
            .iter()
            .map(|metadata| metadata.dataset_version)
            .min()
            .unwrap_or(dataset.manifest.version),
        // Split plans exclude legacy writers and tagged histories. The writer
        // drops postings from fragments retired at the plan's read version.
        fragment_bitmap: Some(covered_fragments & dataset.table_state.fragment_bitmap.as_ref()),
        index_details: last.index_details.clone().or_else(|| {
            Some(Arc::new(
                super::vector::details::vector_index_details_default(),
            ))
        }),
        index_version: last.index_version,
        created_at: Some(Utc::now()),
        base_id: None,
        files: Some(files),
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    merged.minor_version = merged_minor_version(&inputs);
    Ok(merged)
}

/// Commit the merged segments in one `CreateIndex` transaction.
///
/// The segments the results claim to replace are removed, exactly as the
/// single-process optimize removes what its merge reports. Fragments those
/// segments covered that no result covers (a rebuild missing results) go back
/// to unindexed, and the next optimize indexes them. Consolidation instead
/// requires complete surviving coverage for every replaced source. When called
/// on a refreshed dataset, it reuses staged output after concurrent append or
/// delete, but rejects sources that have been replaced since planning.
///
/// Without results nothing is committed, unless the table requires MemWAL
/// catch-up: coverage is derived at commit time, so an index that already
/// spans the table records its position only if there is a commit to record
/// it on -- the ordinary case after a remap or a compaction that advanced a
/// generation without changing fragments. Returning early there would leave
/// the position missing forever and the repair rescheduling itself.
pub async fn commit_optimize_indices(
    dataset: &mut Dataset,
    results: Vec<IndexSegmentResult>,
    options: &OptimizeOptions,
) -> Result<()> {
    commit_optimize_indices_with_config(dataset, results, options, &CommitConfig::default()).await
}

async fn commit_optimize_indices_with_config(
    dataset: &mut Dataset,
    results: Vec<IndexSegmentResult>,
    options: &OptimizeOptions,
    commit_config: &CommitConfig,
) -> Result<()> {
    if results.is_empty() {
        let indices = load_all_indices(dataset).await?;
        if !dataset.mem_wal_catch_up_would_advance(&indices)?
            || has_unsupported_frag_reuse_history(dataset, &indices).await?
        {
            return Ok(());
        }
        let transaction = TransactionBuilder::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![],
                removed_indices: vec![],
            },
        )
        .transaction_properties(options.transaction_properties.clone())
        .build();
        return dataset
            .apply_commit(transaction, &Default::default(), commit_config)
            .await;
    }
    let read_version = results[0].read_version;
    if results
        .iter()
        .any(|result| result.read_version != read_version)
    {
        return Err(Error::invalid_input(
            "results to commit were planned from different dataset versions".to_string(),
        ));
    }
    let planned = dataset_at_version(dataset, read_version).await?;
    let mut results = results;
    for result in &mut results {
        super::provenance::normalize_staged_coverage(
            &planned,
            std::slice::from_mut(&mut result.segment),
        )
        .await?;
    }
    if options.max_rows_to_upgrade.is_some() {
        // An upgrade rebuilds a segment within its index version; a raise
        // would hide the segment from readers that do not support the new one.
        let sources = load_all_indices(&planned).await?;
        for result in &results {
            if let Some(source) = sources.iter().find(|source| {
                result.replaces.contains(&source.uuid)
                    && source.index_version != result.segment.index_version
            }) {
                return Err(Error::invalid_input(format!(
                    "the upgrade of segment {} would change its index version from {} to {}",
                    source.uuid, source.index_version, result.segment.index_version
                )));
            }
        }
    }
    let mut consolidation = consolidate::is_consolidation(options);
    if consolidation && options.max_rows_to_upgrade.is_some() {
        let (ordinary, alone) = executed_upgrade_units(&planned, &results).await?;
        // An upgrade that ran the ordinary optimize for an output commits as
        // one; outputs rebuilt alone are still checked as a consolidation.
        if ordinary {
            consolidation = false;
            let mut rebuilt_alone = results
                .iter()
                .filter(|result| result.replaces.iter().any(|uuid| alone.contains(uuid)))
                .cloned()
                .collect::<Vec<_>>();
            if !rebuilt_alone.is_empty() {
                consolidate::validate_commit(&planned, &planned, &mut rebuilt_alone).await?;
            }
        }
    }
    let read_version = if consolidation {
        consolidate::validate_commit(dataset, &planned, &mut results).await?;
        if results.is_empty() {
            return Ok(());
        }
        dataset.manifest.version
    } else {
        read_version
    };
    let committed_segments = if consolidation {
        load_all_indices(dataset).await?
    } else {
        load_all_indices(&planned).await?
    };

    let mut replaced: HashSet<Uuid> = HashSet::new();
    let mut by_name: BTreeMap<String, Vec<IndexMetadata>> = BTreeMap::new();
    for result in results {
        // A result only ever replaces segments of its own index.
        let name = &result.segment.name;
        if let Some(uuid) = result.replaces.iter().find(|uuid| {
            !committed_segments
                .iter()
                .any(|segment| segment.uuid == **uuid && segment.name == *name)
        }) {
            return Err(Error::invalid_input(format!(
                "result for index '{name}' replaces segment {uuid}, which that index does not \
                 have at dataset version {read_version}"
            )));
        }
        replaced.extend(result.replaces);
        by_name
            .entry(result.segment.name.clone())
            .or_default()
            .push(result.segment);
    }

    let mut new_indices = Vec::new();
    for (name, segments) in by_name {
        let incoming = validate_segment_metadata(&name, &segments)?;
        // A retained segment and a new one must not both answer for a fragment.
        for old in committed_segments
            .iter()
            .filter(|segment| segment.name == name && !replaced.contains(&segment.uuid))
        {
            let effective = old
                .effective_fragment_bitmap(&planned.table_state.fragment_bitmap)
                .unwrap_or_default();
            if !effective.is_disjoint(&incoming) {
                return Err(Error::internal(format!(
                    "optimize of index '{name}' produced a segment overlapping segment {}, \
                     which it does not replace",
                    old.uuid
                )));
            }
        }
        new_indices.extend(segments);
    }
    let removed_indices = committed_segments
        .iter()
        .filter(|segment| replaced.contains(&segment.uuid))
        .cloned()
        .collect();

    let transaction = TransactionBuilder::new(
        read_version,
        Operation::CreateIndex {
            new_indices,
            removed_indices,
        },
    )
    .transaction_properties(options.transaction_properties.clone())
    .build();
    dataset
        .apply_commit(transaction, &Default::default(), commit_config)
        .await?;
    Ok(())
}

/// The upgrade units `results` replace: whether any ran the single-process
/// optimize, and the segments of those rebuilt alone. A unit no result
/// replaces, such as one the budget left for a later pass, is not counted.
async fn executed_upgrade_units(
    planned: &Dataset,
    results: &[IndexSegmentResult],
) -> Result<(bool, HashSet<Uuid>)> {
    let indices = load_all_indices(planned).await?;
    let tagged = indices
        .iter()
        .any(lance_table::system_index::frag_reuse::metadata::is_tagged);
    let replaced = results
        .iter()
        .flat_map(|result| &result.replaces)
        .collect::<HashSet<_>>();
    let names = results
        .iter()
        .map(|result| result.segment.name.as_str())
        .collect::<BTreeSet<_>>();
    let mut ordinary = false;
    let mut alone = HashSet::new();
    for name in names {
        let segments = indices
            .iter()
            .filter(|segment| segment.name == name)
            .collect::<Vec<_>>();
        for unit in consolidate::upgrade_units(planned, &segments, tagged).await? {
            if !unit
                .segments
                .iter()
                .any(|segment| replaced.contains(&segment.uuid))
            {
                continue;
            }
            if unit.alone {
                alone.extend(unit.segments.iter().map(|segment| segment.uuid));
            } else {
                ordinary = true;
            }
        }
    }
    Ok((ordinary, alone))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::test_util::optimize::*;

    use lance_core::utils::tempfile::TempStrDir;
    use lance_index::IndexType;

    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::transaction::Transaction;
    use crate::dataset::write::CommitBuilder;

    #[rstest::rstest]
    #[case::attached_restore(false, false, false)]
    #[case::attached_restore_with_receipt(false, true, false)]
    #[case::detached_rewrite(true, false, false)]
    #[case::detached_rewrite_via_intermediate_merge(true, false, true)]
    #[tokio::test]
    async fn test_srid_fri_mixed_btree_merge_checks_live_source_origin(
        #[case] detached: bool,
        #[case] with_receipt: bool,
        #[case] intermediate_merge: bool,
    ) {
        use datafusion::scalar::ScalarValue;
        use lance_core::utils::address::RowAddress;
        use lance_index::scalar::{SargableQuery, SearchResult};

        let dir = TempStrDir::default();
        let mut restored = write_srid_dataset(dir.as_str(), 200).await;
        let index_type = IndexType::BTree;
        restored
            .create_index(
                &["id"],
                index_type,
                Some("sibling".into()),
                &srid_test_index_params(index_type),
                false,
            )
            .await
            .unwrap();
        let first = staged_value_index(&mut restored, index_type, vec![0]).await;
        let mut updated = if detached {
            let rewrite = rewrite_values_operation(&restored, 1, &[3], &[Some(555)]).await;
            CommitBuilder::new(Arc::new(restored.clone()))
                .with_detached(true)
                .execute(Transaction::new(restored.version_id(), rewrite, None))
                .await
                .unwrap()
        } else {
            rewrite_values(restored.clone(), dir.as_str(), 1, &[3], &[Some(555)]).await
        };
        let second = staged_value_index(&mut updated, index_type, vec![1]).await;
        let stale = updated
            .merge_existing_index_segments(vec![first, second])
            .await
            .unwrap();
        assert_eq!(stale.dataset_version, restored.version_id());
        let kept_live = RoaringBitmap::from_iter([0, 1]);
        let actual_coverage = if detached {
            // The attached history cannot prove fragment 0 on the detached
            // target. Fragment 1 still holds the detached value rewrite.
            RoaringBitmap::from_iter([1])
        } else {
            kept_live.clone()
        };
        assert_eq!(stale.fragment_bitmap.as_ref(), Some(&actual_coverage));
        let index = crate::index::scalar::open_scalar_index_with_plan(
            &updated,
            "value",
            &stale,
            None,
            crate::index::frag_reuse::OpenPurpose::Maintenance,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let SearchResult::Exact(matches) = index
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(555))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected an exact BTree match");
        };
        assert_eq!(
            matches.true_rows().row_addrs().unwrap().collect::<Vec<_>>(),
            [RowAddress::new_from_parts(1, 3)]
        );
        if !with_receipt {
            remove_staged_coverage_receipt(&updated, &stale).await;
        }

        if !detached {
            restored.restore().await.unwrap();
        }
        let fresh = staged_value_index(&mut restored, index_type, vec![2, 3]).await;
        compact_files(
            &mut restored,
            CompactionOptions {
                target_rows_per_fragment: 100,
                excluded_fragment_ids: [0, 1].into_iter().collect(),
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let live = restored.fragment_bitmap().as_ref();
        let compacted = live - &kept_live;
        assert_eq!(compacted.len(), 1);
        assert!(kept_live.is_subset(live));
        assert!(live.is_disjoint(fresh.fragment_bitmap.as_ref().unwrap()));
        let stale = if intermediate_merge {
            let merged = restored
                .merge_existing_index_segments(vec![stale])
                .await
                .unwrap();
            assert_eq!(merged.fragment_bitmap.as_ref(), Some(&RoaringBitmap::new()));
            merged
        } else {
            stale
        };
        let merged = restored
            .merge_existing_index_segments(vec![stale, fresh])
            .await
            .unwrap();
        let mut expected = compacted;
        if with_receipt {
            expected.insert(0);
        }
        assert_eq!(merged.fragment_bitmap.as_ref(), Some(&expected));
        let published = CommitBuilder::new(Arc::new(restored.clone()))
            .execute(Transaction::new(
                restored.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![merged],
                    removed_indices: vec![],
                },
                None,
            ))
            .await
            .unwrap();
        assert_eq!(
            coverage(&segments(&published, SCALAR_INDEX).await),
            expected
        );
        assert_srid_index_ids(&published, index_type, "value = 53", &[53]).await;
        assert_srid_index_ids(&published, index_type, "value = 555", &[]).await;
        assert_srid_index_ids(&published, index_type, "value = 103", &[103]).await;
    }
}
