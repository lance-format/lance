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
//! ZoneMap, and JSON over BTree, Bitmap, NGram, ZoneMap, or BloomFilter) is split.
//! Each task builds one uncommitted segment over a group of fragments, encoded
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
//! A default optimize also refreshes covered scalar segments whose indexed
//! fields have newer overlay rows. A split plan with only such owners can have
//! merge groups and no build tasks. A partly retired NGram owner instead
//! rebuilds from its live fragments in bounded tasks. An explicit delta count or
//! size ratio keeps its merge window. Plain stable-row-ID FTS verifies coverage independently.
//!
//! Split ZoneMap optimize merges compatible v1 segments. Selected v0 or
//! incompatible segments stay in one task so the single-process optimize can
//! rebuild them. JSON targets rebuild incompatible layouts within each output
//! group. A change of key type instead requires one atomic migration.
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
//! with a tagged fragment reuse history (except JSON summaries whose merge
//! inputs need no translation), a legacy (v1) vector index, new rows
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
mod size_tiers;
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
use lance_table::format::{Fragment, IndexDetailsType, IndexMetadata};
use lance_table::io::commit::CommitConfig;
use prost::Message;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[cfg(any(test, doc))]
use super::DatasetIndexExt;
use super::append::{
    append_vector_segment, expects_definition_only, fragment_reuse_affects_segments,
    index_field_path, is_definition_only_segment, merge_index_task,
    partition_dormant_vector_segments, rebuild_scalar_segment_from_rows,
    select_scalar_segments_to_optimize, select_segments_to_merge, tagged_segment_coverage,
};
use super::frag_reuse::{
    MissingCoverageReason, OpenPurpose, SegmentRemappingPlan, segment_coverage_reason,
};
use super::frag_reuse_reader::FragmentReuseIndex;
use super::frag_reuse_with_stable_row_ids::ensure_vector_build_allowed_with_frag_reuse_for_dataset;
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
    segment_may_be_vector, unsupported_index_version, validate_segment_metadata,
};
use super::vector::details::{vector_index_details, vector_params_from_details};
use super::vector::ivf::descriptor::{
    PhysicalVectorSegmentDescriptor, check_vector_descriptors_compatibility,
    fresh_vector_segment_params_from_descriptor, probe_vector_segment_descriptor,
    select_steady_state_rebalance_from_descriptors, selection_params_from_descriptor,
};
#[cfg(test)]
use super::vector::ivf::vector_segment_compatibility;
use super::vector::ivf::{VectorSegmentCompatibility, optimize_vector_indices};
use super::vector::{
    LogicalVectorIndex, VectorIndexParams, build_vector_model_segment, vector_index_version_for,
    vector_segments_are_address_domain,
};
use crate::dataset::Dataset;
use crate::dataset::transaction::{Operation, TransactionBuilder};
use crate::{Error, Result};

/// The indices an optimize pass may rewrite: each entry is one index name
/// with all of its segments, in name order.
///
/// Skip groups this build cannot rewrite, including unrecognized or newer
/// segments, unsupported covering fields, and externally maintained indices.
/// Report an error for a named index with an unsupported JSON wrapper,
/// external maintenance or unsupported covering fields.
pub(crate) fn optimizable_indices<'a>(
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
        if let Some((segment, max_supported_version)) = deltas
            .iter()
            .find_map(|&idx| unsupported_index_version(idx).map(|version| (idx, version)))
        {
            if options.index_names.is_some() && scalar::json::is_json(segment) {
                return Err(Error::not_supported(format!(
                    "Cannot optimize index '{name}': JSON segment {} has unsupported wrapper version {}",
                    segment.uuid, segment.index_version
                )));
            }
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
        optimizable.push((name, deltas));
    }
    optimizable.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(optimizable)
}

fn field_rules_out_vector_index(dataset: &Dataset, deltas: &[&IndexMetadata]) -> bool {
    let Some(field_id) = deltas.first().and_then(|d| d.fields.first()) else {
        return false;
    };
    match dataset.schema().field_by_id(*field_id) {
        Some(field) => !is_vector_field(field.data_type()),
        None => false,
    }
}

/// A covered scalar group whose source bitmaps are sufficient for the usual
/// no-op decision. Plain stable-ID FTS and historical JSON verify coverage
/// separately; carried FTS fields also have their own rescan decision.
pub(super) fn covered_scalar_without_merge(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    options: &OptimizeOptions,
) -> bool {
    needs_no_rewrite_if_covered(dataset, segments, options)
        && index_group_has_no_unindexed(dataset, segments)
}

fn needs_no_rewrite_if_covered(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    options: &OptimizeOptions,
) -> bool {
    !options.retrain
        && options.max_rows_to_upgrade.is_none()
        && options.num_indices_to_merge.is_none_or(|count| count == 0)
        && options.segment_size_ratio.is_none()
        && !segments.iter().any(|s| {
            dataset.legacy_json_requires_query_verification(s)
                || super::fts_covering::needs_rescan(dataset, s)
                || (dataset.manifest.uses_stable_row_ids()
                    && plain_fts_coverage_requires_verification(s))
        })
}

/// The fragments that the index files of a zone index cover, from the verified
/// query listing. `None` for an index whose manifest coverage needs no such check,
/// so that a zone index does not change how its siblings are optimized, and for one
/// with a segment that has no fragment bitmap, which the listing can leave out.
fn verified_zone_coverage(
    name: &str,
    segments: &[&IndexMetadata],
    verified: Option<&[IndexMetadata]>,
) -> Option<RoaringBitmap> {
    let verified = verified?;
    if !segments
        .iter()
        .any(|segment| segment.zone_coverage_requires_verification())
        || segments
            .iter()
            .any(|segment| segment.fragment_bitmap.is_none())
    {
        return None;
    }
    let mut covered = RoaringBitmap::new();
    for segment in verified.iter().filter(|segment| segment.name == name) {
        covered |= segment.fragment_bitmap.as_ref()?;
    }
    Some(covered)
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
    dataset.fragment_bitmap().is_subset(&indexed)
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
    /// The model and parameters for this build, including the resolved
    /// value type for JSON. A split vector rebuild may use a model-only segment.
    #[serde(with = "index_metadata_hex")]
    pub reference: IndexMetadata,
    /// The committed segments this task may fold into its output.
    #[serde(with = "index_metadata_hex::vec")]
    pub old_segments: Vec<IndexMetadata>,
    /// How many of `old_segments` to fold in, as
    /// [`OptimizeOptions::num_indices_to_merge`] counts them.
    pub num_indices_to_merge: Option<usize>,
    /// The [`OptimizeOptions::segment_size_ratio`] that `num_indices_to_merge`
    /// was derived from. No other segment is then folded in to drop its
    /// deleted rows.
    #[serde(default)]
    pub segment_size_ratio: Option<f32>,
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
    let Some(covered) = segment.effective_fragment_bitmap(dataset.fragment_bitmap()) else {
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

async fn rows_by_fragment(dataset: &Dataset) -> Result<HashMap<u32, u64>> {
    let mut rows = HashMap::with_capacity(dataset.fragments().len());
    for fragment in dataset.fragments().iter() {
        rows.insert(
            fragment.id as u32,
            fragment_row_count(dataset, fragment).await?,
        );
    }
    Ok(rows)
}

/// Next-fit bin packing: each item joins the last bin while it has room, or
/// opens a new one, so an item over the limit fills a bin alone and an item
/// never goes back to an earlier bin. Without a limit everything shares one
/// bin. Over items in fragment order every bin is a contiguous run of
/// fragments, which compaction needs to bin neighbors together.
fn pack_next_fit<T>(items: Vec<(T, u64)>, limit: Option<u64>) -> Vec<Vec<T>> {
    pack_next_fit_with_rows(items, limit)
        .into_iter()
        .map(|(bin, _)| bin)
        .collect()
}

fn pack_next_fit_with_rows<T>(items: Vec<(T, u64)>, limit: Option<u64>) -> Vec<(Vec<T>, u64)> {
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
    bins
}

/// What a split build decided for one index.
struct SplitInputs {
    /// The training reference for new data without a local source.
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

pub(super) fn check_build_resources(options: &OptimizeOptions) -> Result<()> {
    options.index_build_options.validate()?;
    let coordinator = lance_index::resources::admission::process_index_build_coordinator();
    lance_index::resources::admission::resolve_index_build_options(
        options.index_build_options.clone(),
        coordinator.as_deref(),
    )?
    .require_unbounded("optimize indices")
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
    check_build_resources(options)?;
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

/// An unavailable translator or tokenizer must not prevent maintenance of other indices.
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
                    .may_need_translation(Some(dataset.fragment_bitmap().as_ref()))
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
    indices: &Arc<Vec<IndexMetadata>>,
    options: &OptimizeOptions,
    execution: OptimizeExecution,
) -> Result<Option<OptimizeIndicesPlan>> {
    validate_partition_rebalancing_options(options)?;
    consolidate::validate_options(options)?;
    size_tiers::validate_options(options)?;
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
    let fragment_rows = match options.segment_size_ratio {
        Some(_) => Some(rows_by_fragment(dataset).await?),
        None => None,
    };
    let verified = if dataset.manifest.uses_stable_row_ids()
        && indices.iter().any(|idx| {
            idx.zone_coverage_requires_verification()
                && options
                    .index_names
                    .as_ref()
                    .is_none_or(|names| names.contains(&idx.name))
        }) {
        Some(dataset.load_verified_index_listing(indices).await?)
    } else {
        None
    };
    let v_slice = verified.as_ref().map(|(v, _)| v.as_slice());
    let has_overlays = scalar::merge::has_overlay_files(dataset);
    let can_refresh = has_overlays
        && !tagged
        && options.num_indices_to_merge.is_none()
        && !consolidate::is_consolidation(options);
    let overlays = std::cell::LazyCell::new(|| {
        crate::dataset::overlay::overlaid_fragments(dataset.fragments())
    });
    for (name, segments) in optimizable_indices(indices.as_slice(), options)? {
        let last = *segments.last().expect("an index has at least one segment");
        let verified_coverage = verified_zone_coverage(&name, &segments, v_slice);
        let zone_unverifiable = segments
            .iter()
            .any(|segment| segment.zone_coverage_requires_verification())
            && verified
                .as_ref()
                .is_some_and(|(_, unverifiable)| unverifiable.contains(&name));
        let covered = std::cell::LazyCell::new(|| {
            !zone_unverifiable
                && needs_no_rewrite_if_covered(dataset, &segments, options)
                && match &verified_coverage {
                    Some(verified) => dataset.fragment_bitmap().is_subset(verified),
                    None => index_group_has_no_unindexed(dataset, &segments),
                }
        });
        // A vector-shaped field can have both a ZoneMap and a vector index.
        // Only the group with declared scalar segments can claim overlay owners.
        let refresh =
            if can_refresh && !segments.iter().any(|s| segment_may_be_vector(s)) && *covered {
                scalar::merge::overlay_owners(dataset, &segments, Some(&overlays))?
            } else {
                Vec::new()
            };
        // Keep the existing no-op shortcut for scalar-only fields. On a vector
        // field the normal planner still checks coverage and rebalance policy
        // when there are no owners, including for pre-details and tagged indices.
        if refresh.is_empty() && field_rules_out_vector_index(dataset, &segments) && *covered {
            continue;
        }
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
        let needs_rescan = segments
            .iter()
            .any(|s| super::fts_covering::needs_rescan(dataset, s));
        // Without an N:1 merge the single-process optimize rebuilds the
        // absorbed segments from scratch, and the only split that reproduces
        // it is none. Inverted stays unsplit under stable row ids until its
        // merge drops stale postings (issue #8085).
        let split = bounded
            && !needs_rescan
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
        let reason = if zone_unverifiable {
            Some("could not verify segment coverage".to_string())
        } else {
            optimization_unavailable_reason(
                dataset,
                &segments,
                tagged_history,
                requires_local_tokenizer,
            )
            .await?
        };
        if let Some(reason) = reason {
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
        let unindexed = if !refresh.is_empty() {
            Vec::new()
        } else if !tagged
            && dataset.manifest.uses_stable_row_ids()
            && segment_has_inverted_details(last)
            && has_overlays
            && let Some(coverage) = plain_fts_merge_source_coverage(dataset, &segments).await?
        {
            super::scalar::merge::refresh_fragments(
                dataset,
                &segments,
                &coverage.copyable,
                coverage.missing,
            )?
        } else if let Some(covered) = &verified_coverage {
            // Reading the index files again could fail this time, and would then
            // make a healthy index look stale.
            let mut fragments = dataset.fragments().as_ref().clone();
            fragments.retain(|fragment| !covered.contains(fragment.id as u32));
            fragments
        } else {
            dataset.unindexed_fragments(&name).await?
        };
        let options = match &fragment_rows {
            Some(rows) => Cow::Owned(
                size_tiers::resolve_merge_count(dataset, &segments, &unindexed, rows, options)
                    .await?,
            ),
            None => Cow::Borrowed(options),
        };
        let options = options.as_ref();
        let has_stale_zone_claim = dataset.manifest.uses_stable_row_ids()
            && segments.iter().any(|s| {
                s.zone_coverage_requires_verification()
                    && s.fragment_bitmap
                        .as_ref()
                        .is_some_and(|b| unindexed.iter().any(|f| b.contains(f.id as u32)))
            });
        let vector = segment_has_vector_details(last);
        let selected = if vector {
            Vec::new()
        } else {
            match select_scalar_segments_to_optimize(
                dataset, &segments, &unindexed, options, &refresh,
            ) {
                Some(selected) => selected,
                None if needs_rescan => Vec::new(),
                None => continue,
            }
        };
        // Decide whether the requested work is allowed before a layout
        // fallback or a key migration can turn it into a single task.
        let split = if !split || has_stale_zone_claim {
            false
        } else if !tagged {
            can_split_scalar_merge(dataset, last, &selected).await?
        } else if segment_has_bloomfilter_details(last) {
            // Native BloomFilter supports a single rebuild under tagged history.
            false
        } else if scalar::json::summary_target_type(last).is_some()
            && !super::frag_reuse::tagged_history_affects_segments(dataset, &selected).await?
        {
            // JSON summaries copy zones only from the selected segments.
            true
        } else {
            skip_unless_named(
                &name,
                named,
                "the table has a tagged fragment reuse history, which the split merge cannot \
                 translate; optimize without max_rows_per_task and max_rows_per_segment",
            )?;
            continue;
        };
        // Selection is only a candidate window. Packing can leave every
        // source alone, in which case this index has no work to validate.
        let inputs;
        let (unindexed, groups) = if split {
            inputs = if vector {
                let (field_path, _) = index_field_path(dataset, last).await?;
                let Some(candidates) = plan_split_vector_index(
                    dataset,
                    &name,
                    &field_path,
                    &segments,
                    unindexed,
                    options,
                    named,
                )
                .await?
                else {
                    continue;
                };
                candidates
            } else {
                plan_split_scalar_index(dataset, last, unindexed, &selected).await?
            };
            let groups = pack_split_index(dataset, &inputs, options, !refresh.is_empty()).await?;
            if groups.is_empty() {
                continue;
            }
            (&inputs.fragments, Some(groups))
        } else {
            if vector
                && !unsplit_vector_needs_rewrite(dataset, &name, &segments, &unindexed, options)
                    .await?
            {
                continue;
            }
            (&unindexed, None)
        };

        let type_plan = if segments.iter().copied().any(scalar::json::is_json) {
            let Some(types) = plan_json_type(
                dataset,
                &segments,
                scalar::json::TypeInputs::Optimize(unindexed),
                named,
            )
            .await?
            else {
                continue;
            };
            Some(types)
        } else {
            None
        };
        if groups.is_some() && !vector {
            let (field_path, _) = index_field_path(dataset, last).await?;
            let index = dataset
                .open_scalar_index_for_maintenance(&field_path, &last.uuid, &NoOpMetricsCollector)
                .await?;
            if index.update_criteria().requires_old_data {
                skip_unless_named(
                    &name,
                    named,
                    "the index can only be rebuilt from the whole column; optimize without \
                     max_rows_per_task and max_rows_per_segment, which also rebuilds it in the \
                     current format",
                )?;
                continue;
            }
        }
        let first_task = plan.tasks.len();
        if let Some(types) = type_plan.as_ref().filter(|t| !t.must_replace.is_empty()) {
            // A key migration must publish atomically. Fold in active work,
            // keeping compatible idle owners outside the migration.
            let mut replace = types.must_replace.clone();
            if let Some(groups) = &groups {
                for group in groups {
                    replace.extend(group.absorbed.iter().map(|s| s.uuid));
                    replace.extend(group.replaces.iter().copied());
                }
            } else {
                replace.extend(selected.iter().map(|s| s.uuid));
            }
            let sources = segments
                .iter()
                .copied()
                .filter(|segment| {
                    replace.contains(&segment.uuid)
                        || tagged
                        || (dataset.manifest.uses_stable_row_ids()
                            && stores_legacy_row_ids(segment))
                })
                .collect::<Vec<_>>();
            plan_unsplit_index(&mut plan, sources[0], &sources, unindexed, options, true);
        } else if let Some(groups) = groups {
            for group in groups {
                let group = if let Some(types) = &type_plan
                    && !scalar::json::can_merge(dataset, types.target_type, &group.absorbed).await?
                {
                    group
                        .into_rebuild(dataset, options.max_rows_per_task)
                        .await?
                } else {
                    group
                };
                plan_split_group(&mut plan, group);
            }
        } else {
            if bounded {
                log::warn!("Index '{name}' is not split, so it is optimized in one task");
            }
            let reference = training_reference(last, &selected);
            plan_unsplit_index(&mut plan, reference, &segments, unindexed, options, false);
        }
        if let Some(types) = type_plan {
            for task in &mut plan.tasks[first_task..] {
                types.bind(&mut task.reference)?;
            }
        }
    }
    Ok(Some(plan))
}

async fn plan_json_type(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    inputs: scalar::json::TypeInputs<'_>,
    named: bool,
) -> Result<Option<scalar::json::TypePlan>> {
    match scalar::json::plan_type(dataset, segments, inputs).await {
        Err(Error::NotSupported { source, .. }) => {
            let name = &segments[0].name;
            if named {
                return Err(Error::not_supported(format!(
                    "Cannot optimize index '{name}': {source}"
                )));
            }
            log::warn!("Skipping optimization of index '{name}': {source}");
            Ok(None)
        }
        result => result,
    }
}

/// A JSON rebuild uses the same target settings as an incremental merge
/// of these sources. Only a pure append needs the index-wide template.
fn training_reference<'a>(
    template: &'a IndexMetadata,
    sources: &[&'a IndexMetadata],
) -> &'a IndexMetadata {
    if let Some(first) = sources.first()
        && scalar::json::is_json(template)
    {
        first
    } else {
        template
    }
}

/// Run the single-process optimize over the given sources as one task,
/// with a merge that passes the result through.
fn plan_unsplit_index(
    plan: &mut OptimizeIndicesPlan,
    reference: &IndexMetadata,
    segments: &[&IndexMetadata],
    unindexed: &[Fragment],
    options: &OptimizeOptions,
    rebuild: bool,
) {
    let (plan_id, read_version) = (plan.plan_id, plan.read_version);
    let group = plan.merges.len() as u32;
    plan.tasks.push(OptimizeIndexTask {
        plan_id,
        read_version,
        group,
        fragments: unindexed
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect(),
        reference: reference.clone(),
        old_segments: segments.iter().map(|segment| (*segment).clone()).collect(),
        num_indices_to_merge: options.num_indices_to_merge,
        segment_size_ratio: options.segment_size_ratio,
        enable_partition_rebalancing: options.enable_partition_rebalancing,
        retrain: options.retrain,
        rebuild,
    });
    plan.merges.push(OptimizeIndexMerge {
        plan_id,
        read_version,
        group,
        old_segments: Vec::new(),
        replaces: Vec::new(),
    });
}

/// Whether the single-process optimize would do anything for this vector index.
///
/// With unindexed fragments it always does. Without, this mirrors the early
/// returns of `merge_index_task`, so a steady-state table
/// yields an empty plan rather than tasks that produce nothing.
async fn unsplit_vector_needs_rewrite(
    dataset: &Dataset,
    name: &str,
    segments: &[&IndexMetadata],
    unindexed: &[Fragment],
    options: &OptimizeOptions,
) -> Result<bool> {
    if !unindexed.is_empty() {
        return Ok(true);
    }
    let last = *segments.last().expect("an index has at least one segment");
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
    let descriptors = dataset
        .probe_logical_vector_descriptors_for_maintenance(&field_path, name)
        .await?;
    let live_pairs: Vec<(&IndexMetadata, &PhysicalVectorSegmentDescriptor)> = descriptors
        .iter()
        .filter(|(metadata, _)| live.iter().any(|segment| segment.uuid == metadata.uuid))
        .map(|(metadata, desc)| (metadata, desc))
        .collect();
    if live_pairs.is_empty() {
        return Err(Error::invalid_input(format!(
            "Logical vector index '{}' must contain at least one segment",
            name
        )));
    }
    Ok(select_steady_state_rebalance_from_descriptors(
        dataset,
        &live_pairs,
        "optimizing logical vector index",
    )
    .await?
    .is_some())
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

    let descriptors = dataset
        .probe_logical_vector_descriptors_for_maintenance(field_path, name)
        .await?;
    // A dormant segment (its fragments all gone) holds nothing to append to,
    // and the single-process optimize drops it along the way. The newest live
    // segment is the reference; with none, the index is rebuilt as a retrain
    // is.
    let (live, dormant) = partition_dormant_vector_segments(dataset, segments, None);
    let reference = match live.last() {
        Some(reference) if !options.retrain => *reference,
        _ => {
            let params = {
                let (metadata, desc) = descriptors.last().ok_or_else(|| {
                    Error::index(format!(
                        "logical vector index '{name}' has no physical segments"
                    ))
                })?;
                fresh_vector_segment_params_from_descriptor(metadata, desc)?
            };
            drop(descriptors);
            return plan_split_rebuild(dataset, name, field_path, segments, params, options, named)
                .await;
        }
    };
    if descriptors
        .iter()
        .any(|(metadata, desc)| metadata.uuid == reference.uuid && desc.is_legacy())
    {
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
        for (metadata, desc) in &descriptors {
            if !live.iter().any(|segment| segment.uuid == metadata.uuid) {
                continue;
            }
            match desc.check_legacy_readable() {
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
        let candidate_descs: Vec<&PhysicalVectorSegmentDescriptor> = descriptors
            .iter()
            .filter(|(metadata, _)| {
                metadata.uuid == reference.uuid
                    || absorbed.iter().any(|segment| segment.uuid == metadata.uuid)
            })
            .map(|(_, desc)| desc)
            .collect();
        let compatibility = check_vector_descriptors_compatibility(
            dataset,
            &candidate_descs,
            "planning distributed optimize",
        )
        .await?;
        if compatibility != VectorSegmentCompatibility::SharedModel {
            return Err(Error::index(format!(
                "Optimize index '{name}': the segments absorbed by num_indices_to_merge do \
                 not share one IVF model; leave num_indices_to_merge unset to append only, \
                 or set retrain to rebuild them"
            )));
        }
    }
    drop(descriptors);
    Ok(Some(SplitInputs {
        reference: reference.clone(),
        fragments,
        absorbed,
        replaces: dormant.iter().map(|segment| segment.uuid).collect(),
    }))
}

/// Incompatible segments stay together so execution can rebuild the selected
/// coverage with the same parameters that split builds would have used.
async fn can_split_scalar_merge(
    dataset: &Dataset,
    reference: &IndexMetadata,
    selected: &[&IndexMetadata],
) -> Result<bool> {
    if segment_has_bloomfilter_details(reference) {
        return bloomfilter_split_merges(dataset, reference, selected).await;
    }
    if segment_has_zonemap_details(reference) {
        return Ok(!zonemap_needs_unsplit(dataset, reference, selected).await?);
    }
    if scalar::json::summary_target_type(reference).is_some() {
        return Ok(split_maintenance_blocker(dataset, selected.iter().copied())
            .await?
            .is_none());
    }
    Ok(true)
}

async fn plan_split_scalar_index(
    dataset: &Dataset,
    reference: &IndexMetadata,
    fragments: Vec<Fragment>,
    selected: &[&IndexMetadata],
) -> Result<SplitInputs> {
    let name = &reference.name;
    // The single-process merge removes a selected segment whose fragments are
    // all gone along with the rest; the split merge cannot absorb it.
    let dead = selected
        .iter()
        .filter(|segment| {
            segment
                .effective_fragment_bitmap(dataset.fragment_bitmap())
                .is_some_and(|bitmap| bitmap.is_empty())
        })
        .map(|segment| segment.uuid)
        .collect();
    let absorbed = absorbable(
        dataset,
        name,
        reference,
        selected.iter().copied().cloned().collect(),
    )
    .await?;
    Ok(SplitInputs {
        reference: reference.clone(),
        fragments,
        absorbed,
        replaces: dead,
    })
}

/// Whether the ZoneMap segments that a split plan can absorb need a rebuild.
async fn zonemap_needs_unsplit(
    dataset: &Dataset,
    reference: &IndexMetadata,
    selected: &[&IndexMetadata],
) -> Result<bool> {
    let mut candidates = selected.to_vec();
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
/// by their zones. Only a rebuild catches up a pending compaction remap.
/// A segment must record its null rows and share the parameters of the
/// newest segment, which the build tasks use. A segment must also have
/// dropped zones for rewritten fragments. Otherwise `update` or a segment
/// left alone in its bin would retain stale zones for the same fragment.
async fn bloomfilter_split_merges(
    dataset: &Dataset,
    reference: &IndexMetadata,
    selected: &[&IndexMetadata],
) -> Result<bool> {
    let absorbed = selected
        .iter()
        .copied()
        .filter(|segment| {
            segment
                .effective_fragment_bitmap(dataset.fragment_bitmap())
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
    ensure_vector_build_allowed_with_frag_reuse_for_dataset(dataset, params, field_path).await?;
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
        .effective_fragment_bitmap(dataset.fragment_bitmap())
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

/// One non-idle output after applying task and segment size limits.
struct SplitGroup<'a> {
    reference: &'a IndexMetadata,
    absorbed: Vec<&'a IndexMetadata>,
    builds: Vec<(Vec<u32>, Option<&'a IndexMetadata>)>,
    replaces: Vec<Uuid>,
}

impl<'a> SplitGroup<'a> {
    fn rebuild(
        reference: &'a IndexMetadata,
        inputs: Vec<(u32, u64)>,
        replaces: Vec<Uuid>,
        task_limit: Option<u64>,
    ) -> Self {
        let builds = pack_next_fit(inputs, task_limit)
            .into_iter()
            .map(|fragments| (fragments, Some(reference)))
            .collect();
        Self {
            reference,
            absorbed: Vec::new(),
            builds,
            replaces,
        }
    }

    /// Replace only this output's inputs. Repack their live fragments into
    /// build tasks, all using the same local layout for the final merge.
    async fn into_rebuild(self, dataset: &Dataset, task_limit: Option<u64>) -> Result<Self> {
        let reference = training_reference(self.reference, &self.absorbed);
        let mut coverage =
            super::append::split_segment_coverage(dataset, self.absorbed.iter().copied()).0;
        for (fragments, _) in self.builds {
            coverage.extend(fragments);
        }
        let mut inputs = Vec::with_capacity(coverage.len() as usize);
        for id in coverage {
            let fragment = dataset.find_fragment(u64::from(id)).ok_or_else(|| {
                Error::internal(format!(
                    "missing live fragment {id} while planning an index rebuild"
                ))
            })?;
            inputs.push((id, fragment_row_count(dataset, fragment).await?));
        }
        let mut replaces = self.replaces;
        replaces.extend(self.absorbed.iter().map(|s| s.uuid));
        Ok(Self::rebuild(reference, inputs, replaces, task_limit))
    }
}

async fn pack_split_index<'a>(
    dataset: &Dataset,
    inputs: &'a SplitInputs,
    options: &OptimizeOptions,
    refresh: bool,
) -> Result<Vec<SplitGroup<'a>>> {
    let SplitInputs {
        reference,
        fragments,
        absorbed,
        replaces,
    } = inputs;
    // An overlay advances the owner's build watermark, making its next pass
    // idle. Deletion files persist, so deletion cleanup still needs new data.
    let needs_lone_rewrite = |segment: &IndexMetadata| {
        refresh || (!fragments.is_empty() && may_hold_stale_postings(dataset, segment))
    };
    let mut build_inputs = Vec::with_capacity(fragments.len());
    for fragment in fragments {
        build_inputs.push((
            fragment.id as u32,
            fragment_row_count(dataset, fragment).await?,
        ));
    }
    build_inputs.sort_by_key(|(id, _)| *id);
    // A task's output is never split, so it holds no more than a segment may.
    let task_limit = [options.max_rows_per_task, options.max_rows_per_segment]
        .into_iter()
        .flatten()
        .min();
    let fragment_groups = pack_next_fit_with_rows(build_inputs, task_limit);

    enum MergeInput<'a> {
        Absorbed(&'a IndexMetadata),
        Build(Vec<u32>, Option<&'a IndexMetadata>),
    }
    let mut merge_inputs = Vec::with_capacity(absorbed.len() + fragment_groups.len());
    for segment in absorbed {
        // The NGram merge reads stored postings and cannot drop retired coverage
        // without a reuse mapping. Pending remaps have been excluded by absorbable.
        let rebuild = refresh
            && segment
                .index_details
                .as_deref()
                .and_then(IndexDetailsType::backing_type)
                == Some(IndexDetailsType::NGram)
            && segment
                .fragment_bitmap
                .as_ref()
                .is_some_and(|coverage| !coverage.is_subset(dataset.fragment_bitmap()));
        let mut rows = 0;
        let mut rebuild_inputs = Vec::new();
        if (rebuild || options.max_rows_per_segment.is_some())
            && let Some(coverage) = segment.effective_fragment_bitmap(dataset.fragment_bitmap())
        {
            for id in coverage {
                let fragment = dataset.find_fragment(u64::from(id)).ok_or_else(|| {
                    Error::internal(format!(
                        "missing live fragment {id} while packing an optimize merge"
                    ))
                })?;
                let count = fragment_row_count(dataset, fragment).await?;
                if rebuild {
                    rebuild_inputs.push((id, count));
                } else {
                    rows += count;
                }
            }
        }
        if rebuild {
            for (fragments, rows) in pack_next_fit_with_rows(rebuild_inputs, task_limit) {
                merge_inputs.push((MergeInput::Build(fragments, Some(segment)), rows));
            }
        } else {
            merge_inputs.push((MergeInput::Absorbed(segment), rows));
        }
    }
    for (group, rows) in fragment_groups {
        merge_inputs.push((MergeInput::Build(group, None), rows));
    }
    // In fragment order, so an output segment covers a contiguous run too.
    merge_inputs.sort_by_cached_key(|(input, _)| match input {
        MergeInput::Absorbed(segment) => segment
            .effective_fragment_bitmap(dataset.fragment_bitmap())
            .and_then(|bitmap| bitmap.min()),
        MergeInput::Build(fragments, _) => fragments.first().copied(),
    });

    let mut groups = Vec::new();
    for bin in pack_next_fit(merge_inputs, options.max_rows_per_segment) {
        let mut absorbed = Vec::new();
        let mut builds = Vec::new();
        let mut rebuilt = BTreeSet::new();
        for input in bin {
            match input {
                MergeInput::Absorbed(segment) => absorbed.push(segment),
                MergeInput::Build(fragments, source) => {
                    rebuilt.extend(source.map(|segment| segment.uuid));
                    builds.push((fragments, source));
                }
            }
        }
        // One old segment and nothing to add to it: leave it as it is.
        if builds.is_empty()
            && absorbed.len() <= 1
            && !absorbed.first().copied().is_some_and(needs_lone_rewrite)
        {
            continue;
        }
        groups.push(SplitGroup {
            reference,
            absorbed,
            builds,
            replaces: replaces.iter().copied().chain(rebuilt).collect(),
        });
    }
    Ok(groups)
}

fn plan_split_group(plan: &mut OptimizeIndicesPlan, work: SplitGroup<'_>) {
    let SplitGroup {
        reference,
        absorbed,
        builds,
        replaces,
    } = work;
    let reference = training_reference(reference, &absorbed);
    let absorbed: Vec<_> = absorbed.into_iter().cloned().collect();
    let (plan_id, read_version) = (plan.plan_id, plan.read_version);
    let group = plan.merges.len() as u32;
    // A fresh rebuild reads only its assigned rows. Merge any other
    // live owners with its output through the incremental merge.
    let (mut absorbed_by_task, absorbed_by_merge) = if matches!(builds.as_slice(), [(_, None)]) {
        (absorbed, Vec::new())
    } else {
        (Vec::new(), absorbed)
    };
    for (fragments, source) in builds {
        plan.tasks.push(OptimizeIndexTask {
            plan_id,
            read_version,
            group,
            fragments,
            reference: source.unwrap_or(reference).clone(),
            num_indices_to_merge: Some(absorbed_by_task.len()),
            segment_size_ratio: None,
            enable_partition_rebalancing: false,
            old_segments: std::mem::take(&mut absorbed_by_task),
            retrain: false,
            rebuild: source.is_some(),
        });
    }
    plan.merges.push(OptimizeIndexMerge {
        plan_id,
        read_version,
        group,
        old_segments: absorbed_by_merge,
        replaces,
    });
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

    fn fts_task_declaration_is_valid(
        &self,
        segment: &IndexMetadata,
        sources: &[IndexMetadata],
        is_row_rebuild: bool,
    ) -> bool {
        if self.reference.keyed_fields().len() != 1
            || self.reference.validate_covering_fields().is_err()
            || !self.reference.local_fragment_aliases.is_empty()
            || !segment.local_fragment_aliases.is_empty()
        {
            return false;
        }
        if is_row_rebuild {
            self.reference.covering_fields.is_empty()
        } else {
            sources.iter().all(|source| {
                source.name == self.reference.name
                    && source.fields == self.reference.fields
                    && source.covering_fields == self.reference.covering_fields
            })
        }
    }

    async fn record_task_coverage(
        dataset: &Dataset,
        segment: &IndexMetadata,
        can_record_fts_build: bool,
    ) -> Result<()> {
        if can_record_fts_build {
            super::provenance::record_built_coverage(dataset, segment).await
        } else {
            super::provenance::record_written_coverage(dataset, segment).await
        }
    }

    /// [`Self::execute`], reporting the build's stages to `progress`.
    pub(crate) async fn execute_with_progress(
        &self,
        dataset: &Dataset,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<Option<IndexSegmentResult>> {
        lance_index::resources::admission::check_unscoped_index_build("optimize build task")?;
        let mut options = OptimizeOptions::default().progress(progress);
        options.num_indices_to_merge = self.num_indices_to_merge;
        options.segment_size_ratio = self.segment_size_ratio;
        options.enable_partition_rebalancing = self.enable_partition_rebalancing;
        options.retrain = self.retrain;
        validate_partition_rebalancing_options(&options)?;
        let dataset = Arc::new(dataset_at_version(dataset, self.read_version).await?);
        let fragments = dataset
            .get_fragments_from_ids(&self.fragments)?
            .into_iter()
            .map(|fragment| fragment.metadata().clone())
            .collect::<Vec<_>>();
        let is_row_rebuild = self.rebuild && self.old_segments.is_empty();
        let mut source_segments = Vec::new();
        let results = if is_row_rebuild {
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
                    &selected,
                    bitmap,
                    options.progress.clone(),
                )
                .await?;
                let can_record_fts_build = segment_has_inverted_details(&segment)
                    && segment.dataset_version == dataset.manifest.version
                    && !super::provenance::in_local_optimize_scope()
                    && self.fts_task_declaration_is_valid(&segment, &source_segments, false);
                Self::record_task_coverage(&dataset, &segment, can_record_fts_build).await?;
                return Ok(Some(IndexSegmentResult {
                    plan_id: self.plan_id,
                    read_version: self.read_version,
                    group: self.group,
                    replaces: selected.into_iter().map(|segment| segment.uuid).collect(),
                    segment,
                }));
            }
            // Keep the combined scalar and vector merge state out of the JVM caller's stack.
            merge_index_task(
                dataset.clone(),
                &self.reference,
                self.rebuild,
                &candidates,
                &fragments,
                &options,
            )
            .boxed()
            .await?
        };
        let Some(results) = results else {
            return Ok(None);
        };
        let removed_indices = results.removed_indices.clone();
        let replaces = removed_indices.iter().map(|segment| segment.uuid).collect();
        let mut segment = results.into_metadata(&self.reference);
        super::fts_covering::record_population(&mut segment, &dataset);
        let can_record_fts_build = segment_has_inverted_details(&segment)
            && segment.dataset_version == dataset.manifest.version
            && !super::provenance::in_local_optimize_scope()
            && self.fts_task_declaration_is_valid(&segment, &source_segments, is_row_rebuild)
            && (removed_indices.is_empty()
                || super::provenance::optimize_task_sources_have_build_proof(
                    &dataset,
                    &removed_indices,
                )
                .await?);
        Self::record_task_coverage(&dataset, &segment, can_record_fts_build).await?;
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
        lance_index::resources::admission::check_unscoped_index_build("optimize merge task")?;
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
            // alone, or its tasks produced nothing) can have stale postings
            // or overlaid rows to replace; otherwise it stays as it is, since passing it
            // through would have the commit remove it.
            1 if from_tasks == 1 => inputs.pop().expect("one input"),
            1 if segment_has_vector_details(&inputs[0]) => return Ok(None),
            _ => {
                let dataset = dataset_at_version(dataset, self.read_version).await?;
                if let [source] = inputs.as_slice()
                    && !may_hold_stale_postings(&dataset, source)
                    && scalar::merge::overlay_owners(&dataset, &[source], None)?.is_empty()
                {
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
        // A partial group can return a sibling's output without any build for
        // a retired NGram owner. Keep that owner available for the next pass.
        if !self.replaces.is_empty()
            && (self.replaces.len() > 1 || !self.old_segments.is_empty())
            && segment
                .index_details
                .as_deref()
                .and_then(IndexDetailsType::backing_type)
                == Some(IndexDetailsType::NGram)
            && let Some(written) = &segment.fragment_bitmap
        {
            let snapshot = dataset_at_version(dataset, self.read_version).await?;
            let live = snapshot.fragment_bitmap();
            let planned: HashSet<_> = self.replaces.iter().collect();
            let owners = load_all_indices(&snapshot).await?;
            let missing: HashSet<_> = owners
                .iter()
                .filter(|owner| {
                    owner.name == segment.name
                        && planned.contains(&owner.uuid)
                        && owner.fragment_bitmap.as_ref().is_some_and(|stored| {
                            !stored.is_subset(live)
                                && !stored.is_disjoint(live)
                                && stored.is_disjoint(written)
                        })
                })
                .map(|owner| owner.uuid)
                .collect();
            replaces.retain(|uuid| !missing.contains(uuid));
        }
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
    let live_coverage = &covered_fragments & dataset.fragment_bitmap().as_ref();
    if let Some(merged) = super::vector::merge::refresh_merge(
        dataset,
        &inputs,
        &live_coverage,
        &OptimizeOptions::merge(inputs.len()).progress(progress.clone()),
    )
    .await?
    {
        return Ok(merged);
    }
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
    let super::vector::ivf::VectorIndexOptimizeResult {
        uuid,
        indices_merged: merged_count,
        files,
        refreshed_at,
    } = optimize_vector_indices(
        dataset.clone(),
        Option::<
            super::vector::ivf::VectorIndexInput<
                lance_io::stream::RecordBatchStreamAdapter<
                    futures::stream::Empty<Result<arrow_array::RecordBatch>>,
                >,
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
        dataset_version: refreshed_at.unwrap_or_else(|| {
            inputs
                .iter()
                .map(|metadata| metadata.dataset_version)
                .min()
                .unwrap_or(dataset.manifest.version)
        }),
        // Split plans exclude legacy writers and tagged histories. The writer
        // drops postings from fragments retired at the plan's read version.
        fragment_bitmap: Some(covered_fragments & dataset.fragment_bitmap().as_ref()),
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
    options.index_build_options.validate()?;
    options
        .index_build_options
        .require_unbounded("commit optimize indices")?;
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
    let commit_base = if consolidation { &*dataset } else { &planned };
    let committed_segments = load_all_indices(commit_base).await?;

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
        let retained = committed_segments
            .iter()
            .filter(|segment| segment.name == name && !replaced.contains(&segment.uuid));
        if options.max_rows_to_upgrade.is_some() {
            scalar::json::validate_upgrade(commit_base, &segments, retained.clone()).await?;
        }
        // A retained segment and a new one must not both answer for a fragment.
        for old in retained {
            let effective = old
                .effective_fragment_bitmap(planned.fragment_bitmap())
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

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int32Type, UInt32Type, UInt64Type};
    use arrow_array::{
        FixedSizeListArray, Int32Array, RecordBatch, RecordBatchIterator, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::scalar::ScalarValue;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_arrow::json::{JsonArray, json_field};
    use lance_core::ROW_ADDR;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_index::IndexType;
    use lance_index::pb::JsonTargetDataType;
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use lance_index::vector::{
        bq::RQBuildParams, hnsw::builder::HnswBuildParams, ivf::IvfBuildParams, pq::PQBuildParams,
    };
    use lance_linalg::distance::MetricType;
    use lance_table::format::pb::fragment_reuse_index_details::InlineContent;
    use lance_testing::datagen::generate_random_array;

    use prost::Message;

    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::index::{
        DatasetIndexRemapperOptions, frag_reuse::cleanup_frag_reuse_index,
    };
    use crate::dataset::optimize::{
        CompactionOptions, CompactionTask, TaskData, commit_compaction, compact_files,
    };
    use crate::dataset::transaction::{Transaction, UpdateMode, UpdatedFragmentOffsets};
    use crate::dataset::write::CommitBuilder;
    use crate::dataset::{
        ColumnAlteration, InsertBuilder, NewColumnTransform, UpdateBuilder, WriteMode, WriteParams,
    };
    use crate::index::CreateIndexBuilder;
    use crate::index::frag_reuse_reader::tests::{
        fixture_with_index, install, persist_fixture, prepare,
    };
    use crate::index::provenance::STAGED_COVERAGE_FILE;
    use crate::index::scalar::zonemap::SEED_REUSE_REPORTS;
    use crate::session::Session;

    #[rstest::rstest]
    #[case::worker_merge(8)]
    #[case::coordinator_merge(4)]
    #[tokio::test]
    async fn test_fmindex_split_optimize(
        #[case] task_rows: u64,
        #[values(false, true)] stable_row_ids: bool,
    ) {
        let batch = arrow_array::record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
            (
                "text",
                Utf8,
                [
                    Some("alpha needle"),
                    Some("deleted needle"),
                    Some(""),
                    None,
                    Some("beta needle"),
                    Some("other"),
                    None,
                    None
                ]
            )
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let index_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm)
            .with_params(&serde_json::json!({"num_segments": 2}));
        dataset
            .create_index(
                &["text"],
                IndexType::Fm,
                Some("text_idx".into()),
                &index_params,
                false,
            )
            .await
            .unwrap();
        assert_eq!(segments(&dataset, "text_idx").await.len(), 2);
        dataset.delete("id = 1").await.unwrap();
        // Two more fragments, including one containing only nulls.
        let appended = arrow_array::record_batch!(
            ("id", Int32, [8, 9, 10, 11, 12, 13, 14, 15]),
            (
                "text",
                Utf8,
                [
                    Some("gamma needle"),
                    Some(""),
                    None,
                    Some("delta needle"),
                    None,
                    None,
                    None,
                    None
                ]
            )
        )
        .unwrap();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
                Some(params(4)),
            )
            .await
            .unwrap();
        let mut options = OptimizeOptions::default();
        options.num_indices_to_merge = Some(2);
        options.max_rows_per_task = Some(task_rows);
        options.max_rows_per_segment = Some(16);
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        let worker_merges = task_rows == 8;
        assert_eq!(plan.tasks.len(), if worker_merges { 1 } else { 2 });
        assert_eq!(plan.merges.len(), 1);
        assert_eq!(
            plan.tasks[0].old_segments.len(),
            if worker_merges { 2 } else { 0 }
        );
        assert_eq!(
            plan.merges[0].old_segments.len(),
            if worker_merges { 0 } else { 2 }
        );
        let indexed = coverage(&segments(&dataset, "text_idx").await);
        let files = dataset
            .get_fragments()
            .iter()
            .flat_map(|fragment| {
                let was_indexed = indexed.contains(fragment.id() as u32);
                fragment
                    .metadata()
                    .files
                    .iter()
                    .map(move |file| (was_indexed, file.path.clone()))
            })
            .collect::<Vec<_>>();
        dataset.table_state.storage.io_stats_incremental();
        let results = execute_plan(&dataset, &plan).await;
        let io = dataset.table_state.storage.io_stats_incremental();
        let was_read = |file: &str| {
            io.requests
                .iter()
                .any(|req| req.path.as_ref().ends_with(file))
        };
        assert!(
            files
                .iter()
                .any(|(was_indexed, file)| !was_indexed && was_read(file))
        );
        assert!(
            files
                .iter()
                .all(|(was_indexed, file)| !was_indexed || !was_read(file))
        );
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();
        let committed = segments(&dataset, "text_idx").await;
        assert_eq!(committed.len(), 1);
        assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..4));
        let mut indexed = dataset.scan();
        indexed.filter("contains(text, 'needle')").unwrap();
        assert!(
            indexed
                .explain_plan(false)
                .await
                .unwrap()
                .contains("ScalarIndexQuery")
        );
        for predicate in ["contains(text, 'needle')", "contains(text, '')"] {
            let mut indexed = dataset.scan();
            indexed.filter(predicate).unwrap();
            let mut scan = dataset.scan();
            scan.filter(predicate).unwrap().use_scalar_index(false);
            assert_eq!(
                indexed.try_into_batch().await.unwrap(),
                scan.try_into_batch().await.unwrap(),
                "{predicate}"
            );
        }
        assert!(
            plan_optimize_indices(&dataset, &options)
                .await
                .unwrap()
                .tasks
                .is_empty()
        );
    }

    const DIM: usize = 64;
    const VECTOR_INDEX: &str = "vector_idx";
    const SCALAR_INDEX: &str = "id_idx";
    const BLOOM_INDEX: &str = "value_idx";

    /// `rows` rows of `id` (from `first_id`), a random `vector`, and `value`,
    /// which is the id, or null where `value_is_null` says so.
    fn batch(first_id: i32, rows: usize) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIM as i32,
                ),
                true,
            ),
            Field::new("value", DataType::Int32, true),
        ]));
        let ids = first_id..first_id + rows as i32;
        let values =
            Int32Array::from_iter(ids.clone().map(|id| (!value_is_null(id)).then_some(id)));
        let vectors =
            FixedSizeListArray::try_new_from_values(generate_random_array(rows * DIM), DIM as i32)
                .unwrap();
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(ids)),
                Arc::new(vectors),
                Arc::new(values),
            ],
        )
        .unwrap()
    }

    fn value_is_null(id: i32) -> bool {
        id % 7 == 3
    }

    fn params(rows_per_fragment: usize) -> WriteParams {
        WriteParams {
            max_rows_per_file: rows_per_fragment,
            ..Default::default()
        }
    }

    /// A dataset of `rows` rows in fragments of `rows_per_fragment`.
    async fn write_dataset(uri: &str, rows: usize, rows_per_fragment: usize) -> Dataset {
        let batch = batch(0, rows);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        Dataset::write(reader, uri, Some(params(rows_per_fragment)))
            .await
            .unwrap()
    }

    /// Append `rows` rows in fragments of `rows_per_fragment`.
    async fn append(dataset: &mut Dataset, rows: usize, rows_per_fragment: usize) {
        let first_id = dataset.count_rows(None).await.unwrap() as i32;
        let batch = batch(first_id, rows);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        dataset
            .append(reader, Some(params(rows_per_fragment)))
            .await
            .unwrap();
    }

    async fn create_vector_index(dataset: &mut Dataset) {
        let params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            IvfBuildParams::new(2),
            PQBuildParams {
                num_sub_vectors: 2,
                ..Default::default()
            },
        );
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some(VECTOR_INDEX.to_string()),
                &params,
                true,
            )
            .await
            .unwrap();
    }

    async fn create_btree_index(dataset: &mut Dataset) {
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some(SCALAR_INDEX.to_string()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                true,
            )
            .await
            .unwrap();
    }

    fn bloom_params(number_of_items: u64) -> ScalarIndexParams {
        ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter).with_params(
            &serde_json::json!({"number_of_items": number_of_items, "probability": 0.01}),
        )
    }

    async fn create_bloom_index(dataset: &mut Dataset) {
        dataset
            .create_index(
                &["value"],
                IndexType::BloomFilter,
                Some(BLOOM_INDEX.to_string()),
                &bloom_params(64),
                true,
            )
            .await
            .unwrap();
    }

    /// Two committed bloom filter segments, over fragments 0, 1 and 2, 3, then
    /// `added` rows in unindexed fragments of 25 rows, and the row with id 1
    /// deleted.
    async fn bloom_dataset(uri: &str, added: usize) -> Dataset {
        let mut dataset = write_dataset(uri, 100, 50).await;
        create_bloom_index(&mut dataset).await;
        append(&mut dataset, 100, 50).await;
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(segments(&dataset, BLOOM_INDEX).await.len(), 2);
        if added > 0 {
            append(&mut dataset, added, 25).await;
        }
        dataset.delete("id = 1").await.unwrap();
        dataset
    }

    fn data_files(dataset: &Dataset, fragment_ids: std::ops::Range<u64>) -> Vec<String> {
        dataset
            .fragments()
            .iter()
            .filter(|fragment| fragment_ids.contains(&fragment.id))
            .flat_map(|fragment| fragment.files.iter().map(|file| file.path.clone()))
            .collect()
    }

    /// The paths the store read since the last call.
    fn read_paths(dataset: &Dataset) -> Vec<String> {
        dataset
            .table_state
            .storage
            .io_stats_incremental()
            .requests
            .iter()
            .map(|request| request.path.to_string())
            .collect()
    }

    fn read_any(paths: &[String], files: &[String]) -> bool {
        paths
            .iter()
            .any(|path| files.iter().any(|file| path.ends_with(file.as_str())))
    }

    async fn ids_where(dataset: &Dataset, filter: &str) -> Vec<i32> {
        let mut scan = dataset.scan();
        scan.filter(filter).unwrap();
        scan.project(&["id"]).unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        ids
    }

    /// The bloom filter index answers for `ids`, whose `value` is the id or
    /// null, as the data does.
    async fn assert_bloom_answers(dataset: &Dataset, ids: &[i32]) {
        let mut scan = dataset.scan();
        scan.filter("value IS NULL").unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("@value_idx(BloomFilter)"), "{plan}");
        let nulls = ids
            .iter()
            .copied()
            .filter(|id| value_is_null(*id))
            .collect::<Vec<_>>();
        assert_eq!(ids_where(dataset, "value IS NULL").await, nulls);
        for id in ids
            .iter()
            .copied()
            .filter(|id| !value_is_null(*id))
            .step_by(16)
        {
            assert_eq!(ids_where(dataset, &format!("value = {id}")).await, vec![id]);
        }
    }

    /// Execute every task, then every merge, as a driver would.
    async fn execute_plan(
        dataset: &Dataset,
        plan: &OptimizeIndicesPlan,
    ) -> Vec<IndexSegmentResult> {
        let mut built = Vec::new();
        for task in &plan.tasks {
            built.extend(task.execute(dataset).await.unwrap());
        }
        let mut merged = Vec::new();
        for merge in &plan.merges {
            merged.extend(merge.execute(dataset, &built).await.unwrap());
        }
        merged
    }

    async fn segments(dataset: &Dataset, name: &str) -> Vec<IndexMetadata> {
        dataset.load_indices_by_name(name).await.unwrap()
    }

    #[rstest::rstest]
    #[case::local(false, None)]
    #[case::distributed(true, None)]
    #[case::bounded(true, Some(4))]
    #[tokio::test]
    async fn test_fixed_size_list_zonemap_overlay_refresh(
        #[case] distributed: bool,
        #[case] task_limit: Option<u64>,
        #[values(false, true)] stable: bool,
        #[values(false, true)] with_vector_index: bool,
    ) -> Result<()> {
        let data = batch(0, 8);
        let null = arrow_array::new_null_array(data["vector"].data_type(), 1);
        let schema = data.schema();
        let reader = RecordBatchIterator::new([Ok(data)], schema);
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: stable,
                ..params(4)
            }),
        )
        .await?;
        if with_vector_index {
            dataset
                .create_index(
                    &["vector"],
                    IndexType::Vector,
                    Some(VECTOR_INDEX.into()),
                    &VectorIndexParams::ivf_flat(1, MetricType::L2),
                    false,
                )
                .await?;
        }
        let vectors = segments(&dataset, VECTOR_INDEX).await;
        let name = "vector_zonemap";
        let zone_params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
        // The co-indexed case also has a clean sibling in the same ZoneMap.
        let groups = if with_vector_index {
            vec![vec![0], vec![1]]
        } else {
            vec![vec![0, 1]]
        };
        let mut sources = Vec::new();
        for fragments in groups {
            sources.push(
                dataset
                    .create_index_builder(&["vector"], IndexType::ZoneMap, &zone_params)
                    .name(name.into())
                    .fragments(fragments)
                    .execute_uncommitted()
                    .await?,
            );
        }
        dataset
            .commit_existing_index_segments(name, "vector", sources)
            .await?;
        let mut siblings = segments(&dataset, name).await;
        let owner = siblings
            .iter()
            .position(|s| s.fragment_bitmap.as_ref().unwrap().contains(1))
            .unwrap();
        let source = siblings.swap_remove(owner);
        let addr = u64::from(lance_core::utils::address::RowAddress::new_from_parts(1, 1));
        let mut overlay = dataset
            .get_fragment(1)
            .unwrap()
            .write_overlay(&dataset.schema().project(&["vector"])?)
            .await?;
        overlay
            .write_batch(&RecordBatch::try_from_iter([
                (
                    ROW_ADDR,
                    Arc::new(UInt64Array::from(vec![addr])) as arrow_array::ArrayRef,
                ),
                ("vector", null),
            ])?)
            .await?;
        let tx = Transaction::new_from_version(
            dataset.version_id(),
            Operation::DataOverlay {
                groups: vec![overlay.finish().await?.unwrap()],
            },
        );
        dataset = CommitBuilder::new(Arc::new(dataset)).execute(tx).await?;
        let snapshot = dataset.version_id();
        let options = OptimizeOptions::default().max_rows_per_task(task_limit);
        let stats = crate::index::IndexScanStatisticsOptions::default().with_segment_stats(true);
        let before = dataset
            .index_scan_statistics(name, stats)
            .await?
            .coverage
            .unwrap();
        assert_eq!(before.overlay_stale_row_slots, 1);
        assert!(before.uncovered_fragment_ids.is_empty());
        let plan = plan_optimize_indices(&dataset, &options).await?;
        for use_index in [false, true] {
            let mut scan = dataset.scan();
            scan.use_scalar_index(use_index)
                .filter("vector IS NULL")?
                .project(&["id"])?;
            assert_eq!(
                scan.try_into_batch().await?["id"]
                    .as_primitive::<Int32Type>()
                    .values()
                    .as_ref(),
                [5]
            );
        }
        if distributed {
            let results = execute_plan(&dataset, &plan).await;
            commit_optimize_indices(&mut dataset, results, &options).await?;
        } else {
            dataset.optimize_indices(&options).await?;
        }
        let committed = segments(&dataset, name).await;
        assert_eq!(committed.len(), siblings.len() + 1);
        for clean in &siblings {
            assert!(committed.contains(clean));
        }
        let refreshed = committed
            .iter()
            .find(|s| s.fragment_bitmap == source.fragment_bitmap)
            .unwrap();
        let after = dataset
            .index_scan_statistics(name, stats)
            .await?
            .coverage
            .unwrap();
        assert_eq!(
            after.overlay_stale_row_slots,
            0,
            "snapshot={snapshot} committed={} tasks={} merges={} source={} result={}",
            dataset.version_id(),
            plan.tasks.len(),
            plan.merges.len(),
            source.uuid,
            refreshed.uuid
        );
        assert_ne!(refreshed.uuid, source.uuid);
        assert_eq!(refreshed.dataset_version, snapshot);
        assert_eq!(dataset.version_id(), snapshot + 1);
        assert_eq!(plan.merges.len(), 1);
        assert_eq!(plan.tasks.len(), usize::from(task_limit.is_none()));
        assert_eq!(segments(&dataset, VECTOR_INDEX).await, vectors);
        assert_eq!(
            dataset
                .statistics()
                .zone_null_rows(name)
                .await?
                .unwrap()
                .values()
                .as_ref(),
            [if stable { 5 } else { addr }]
        );
        assert_eq!(ids_where(&dataset, "vector IS NULL").await, [5]);
        assert_scalar_query_matches_scan(&dataset, "vector IS NULL").await;
        assert_eq!(
            ids_where(&dataset, "vector IS NOT NULL").await,
            [0, 1, 2, 3, 4, 6, 7]
        );
        let version = dataset.version_id();
        dataset.optimize_indices(&options).await?;
        assert_eq!(dataset.version_id(), version);
        Ok(())
    }

    fn coverage(segments: &[IndexMetadata]) -> RoaringBitmap {
        segments
            .iter()
            .filter_map(|segment| segment.fragment_bitmap.clone())
            .fold(RoaringBitmap::new(), |acc, bitmap| acc | bitmap)
    }

    fn task_groups(plan: &OptimizeIndicesPlan) -> Vec<(u32, Vec<u32>)> {
        plan.tasks
            .iter()
            .map(|task| (task.group, task.fragments.clone()))
            .collect()
    }

    async fn indexed_rows(dataset: &Dataset, segments: &[IndexMetadata]) -> u64 {
        let mut rows = 0;
        for segment in segments {
            let index = dataset
                .open_vector_index("vector", &segment.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            rows += index.num_rows();
        }
        rows
    }

    /// The value survives serialization: decoding it and encoding it again
    /// yields the same JSON.
    fn assert_round_trip<T: Serialize + for<'de> Deserialize<'de>>(value: &T) {
        let json = serde_json::to_string(value).unwrap();
        let decoded: T = serde_json::from_str(&json).unwrap();
        assert_eq!(serde_json::to_string(&decoded).unwrap(), json);
    }

    #[test]
    fn test_pack_next_fit() {
        // Over the limit: a bin of its own. Otherwise the last bin while it
        // has room; "d" does not go back to "a", keeping bins contiguous.
        let bins = pack_next_fit(
            vec![("a", 300), ("b", 5000), ("c", 400), ("d", 200), ("e", 900)],
            Some(1000),
        );
        assert_eq!(bins, vec![vec!["a"], vec!["b"], vec!["c", "d"], vec!["e"]]);
        assert_eq!(
            pack_next_fit(vec![("a", 1), ("b", 2)], None),
            vec![vec!["a", "b"]]
        );
        assert!(pack_next_fit::<&str>(vec![], None).is_empty());
    }

    #[tokio::test]
    async fn test_vector_append_then_merge() {
        let test_dir = TempStrDir::default();
        let mut dataset = write_dataset(&test_dir, 1000, 500).await;
        create_vector_index(&mut dataset).await;
        let original = segments(&dataset, VECTOR_INDEX).await[0].uuid;
        append(&mut dataset, 1000, 250).await; // fragments 2..=5

        // A task's output is never split, so the segment bound bounds tasks too.
        let options = OptimizeOptions::append().max_rows_per_segment(Some(500));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(task_groups(&plan), vec![(0, vec![2, 3]), (1, vec![4, 5])]);

        let options = options.max_rows_per_task(Some(250));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(
            task_groups(&plan),
            vec![(0, vec![2]), (0, vec![3]), (1, vec![4]), (1, vec![5])]
        );
        assert!(
            plan.tasks
                .iter()
                .all(|task| task.reference.uuid == original && task.old_segments.is_empty())
        );
        assert_round_trip(&plan);

        // The workers see a newer version than the plan was made from.
        append(&mut dataset, 250, 250).await; // fragment 6
        let before_commit = dataset.manifest.version;
        let mut built = Vec::new();
        for task in &plan.tasks {
            let result = task.execute(&dataset).await.unwrap().unwrap();
            assert_round_trip(&result);
            assert_eq!(
                (result.plan_id, result.read_version),
                (plan.plan_id, plan.read_version)
            );
            built.push(result);
        }
        // A merge takes only the results of its own plan.
        let mut foreign = built[0].clone();
        foreign.plan_id = Uuid::new_v4();
        assert!(plan.merges[0].execute(&dataset, &[foreign]).await.is_err());
        let mut merged = Vec::new();
        for merge in &plan.merges {
            merged.push(merge.execute(&dataset, &built).await.unwrap().unwrap());
        }
        assert_eq!(
            merged
                .iter()
                .map(|result| result.segment.fragment_bitmap.clone().unwrap())
                .collect::<Vec<_>>(),
            vec![
                RoaringBitmap::from_iter([2u32, 3]),
                RoaringBitmap::from_iter([4u32, 5])
            ]
        );

        commit_optimize_indices(&mut dataset, merged, &options)
            .await
            .unwrap();
        assert_eq!(dataset.manifest.version, before_commit + 1);
        let segments = segments(&dataset, VECTOR_INDEX).await;
        assert_eq!(segments.len(), 3);
        assert_eq!(coverage(&segments), RoaringBitmap::from_iter(0u32..=5));
        assert_eq!(indexed_rows(&dataset, &segments).await, 2000);

        // Only the fragment appended after the plan is left to index.
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(task_groups(&plan), vec![(0, vec![6])]);
    }

    #[tokio::test]
    async fn test_vector_folds_old_segments_in_merge() {
        let test_dir = TempStrDir::default();
        let mut dataset = write_dataset(&test_dir, 1000, 500).await;
        create_vector_index(&mut dataset).await;
        append(&mut dataset, 250, 250).await; // fragment 2
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let old_uuids: HashSet<Uuid> = segments(&dataset, VECTOR_INDEX)
            .await
            .iter()
            .map(|segment| segment.uuid)
            .collect();
        assert_eq!(old_uuids.len(), 2);
        // Retire fragment 1 entirely: the first segment's stored coverage now
        // names a fragment that no longer exists.
        dataset.delete("id >= 500 AND id < 1000").await.unwrap();
        append(&mut dataset, 500, 250).await; // fragments 3, 4

        // With one task for the new fragments, that task folds the old
        // segments in itself and its merge only passes the result through.
        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(500));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(task_groups(&plan), vec![(0, vec![3, 4])]);
        assert_eq!(plan.tasks[0].old_segments.len(), 2);
        assert!(plan.merges[0].old_segments.is_empty());

        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(250));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), 2);
        assert!(plan.tasks.iter().all(|task| task.old_segments.is_empty()));
        assert_eq!(plan.merges.len(), 1);
        assert_eq!(plan.merges[0].old_segments.len(), 2);

        let merged = execute_plan(&dataset, &plan).await;
        let saved = serde_json::to_vec(&merged).unwrap();
        let merged: Vec<IndexSegmentResult> = serde_json::from_slice(&saved).unwrap();
        let mut dataset = Dataset::open(&test_dir).await.unwrap();
        commit_optimize_indices(&mut dataset, merged, &options)
            .await
            .unwrap();
        let dataset = Dataset::open(&test_dir).await.unwrap();
        let segments = load_all_indices(&dataset).await.unwrap();
        assert_eq!(segments.len(), 1);
        assert!(!old_uuids.contains(&segments[0].uuid));
        assert_eq!(
            segments[0].fragment_bitmap.as_ref(),
            Some(&RoaringBitmap::from_iter([0, 2, 3, 4]))
        );
        // The rows of the retired fragment were filtered out of the merge.
        assert_eq!(indexed_rows(&dataset, &segments).await, 1250);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_vector_retrain(#[values(false, true)] hnsw_rq: bool) {
        let test_dir = TempStrDir::default();
        let mut dataset = write_dataset(&test_dir, 1000, 500).await;
        if hnsw_rq {
            // The test checks which segments the plan builds, not search
            // quality, so a sparse graph is enough.
            let hnsw = HnswBuildParams::default()
                .max_level(2)
                .num_edges(8)
                .ef_construction(16);
            let ivf = IvfBuildParams::new(2);
            let rq = RQBuildParams::default();
            let params = VectorIndexParams::with_ivf_hnsw_rq_params(MetricType::L2, ivf, hnsw, rq);
            let name = Some(VECTOR_INDEX.to_string());
            dataset
                .create_index(&["vector"], IndexType::Vector, name, &params, true)
                .await
                .unwrap();
        } else {
            create_vector_index(&mut dataset).await;
        }
        let original = segments(&dataset, VECTOR_INDEX).await[0].uuid;
        append(&mut dataset, 500, 250).await; // fragments 2, 3

        let options = OptimizeOptions::retrain()
            .max_rows_per_task(Some(500))
            .max_rows_per_segment(Some(500));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(
            task_groups(&plan),
            vec![(0, vec![0]), (1, vec![1]), (2, vec![2, 3])]
        );
        let model = &plan.tasks[0].reference;
        assert_ne!(model.uuid, original);
        assert_eq!(model.fragment_bitmap, Some(RoaringBitmap::new()));
        // The model segment carries the trained model only: no rows, no graphs.
        let opened =
            dataset.open_vector_index_from_metadata("vector", model, &NoOpMetricsCollector);
        assert_eq!(opened.await.unwrap().num_rows(), 0);
        assert!(
            plan.tasks
                .iter()
                .all(|task| task.reference == *model && task.old_segments.is_empty())
        );

        let merged = execute_plan(&dataset, &plan).await;
        // Committing only fragment 0's result still replaces the old segment;
        // fragments 1..=3 go back to unindexed and a later append indexes them
        // against the new model.
        commit_optimize_indices(&mut dataset, vec![merged[0].clone()], &options)
            .await
            .unwrap();
        let rebuilt = segments(&dataset, VECTOR_INDEX).await;
        assert_eq!(rebuilt.len(), 1);
        assert_ne!(rebuilt[0].uuid, original);
        assert_eq!(coverage(&rebuilt), RoaringBitmap::from_iter([0u32]));

        // The rest is appended against the rebuilt segment.
        let options = OptimizeOptions::append()
            .max_rows_per_task(Some(500))
            .max_rows_per_segment(Some(500));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(task_groups(&plan), vec![(0, vec![1]), (1, vec![2, 3])]);
        assert!(
            plan.tasks
                .iter()
                .all(|task| task.reference.uuid == rebuilt[0].uuid)
        );
    }

    #[tokio::test]
    async fn test_partial_results_keep_the_unmerged_vector_segment() {
        let test_dir = TempStrDir::default();
        let mut dataset = write_dataset(&test_dir, 1000, 500).await;
        create_vector_index(&mut dataset).await;
        create_btree_index(&mut dataset).await;
        let original = segments(&dataset, VECTOR_INDEX).await[0].uuid;
        append(&mut dataset, 500, 250).await; // fragments 2, 3

        // Each index's merge folds its old segment with two task results. The
        // vector tasks fail; the BTree ones succeed and get committed.
        let options = OptimizeOptions::merge(1).max_rows_per_task(Some(250));
        let mut plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        plan.tasks
            .retain(|task| task.reference.name != VECTOR_INDEX);
        let merged = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, merged, &options)
            .await
            .unwrap();
        let scalar = segments(&dataset, SCALAR_INDEX).await;
        assert_eq!(coverage(&scalar), RoaringBitmap::from_iter(0u32..=3));
        let vector = segments(&dataset, VECTOR_INDEX).await;
        assert_eq!(
            vector
                .iter()
                .map(|segment| segment.uuid)
                .collect::<Vec<_>>(),
            vec![original]
        );
    }

    #[tokio::test]
    async fn test_split_merge_drops_segments_with_no_live_fragments() {
        let test_dir = TempStrDir::default();
        let mut dataset = write_dataset(&test_dir, 1000, 500).await;
        create_btree_index(&mut dataset).await;
        for _ in 0..2 {
            append(&mut dataset, 500, 500).await; // fragments 2, then 3
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        assert_eq!(segments(&dataset, SCALAR_INDEX).await.len(), 3);
        // The first segment's fragments are gone.
        dataset.delete("id < 1000").await.unwrap();

        // Nothing new to index: one merge folds the two live segments and
        // replaces the dead one.
        let options = OptimizeOptions::merge(3).max_rows_per_segment(Some(1000));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert!(plan.tasks.is_empty());
        assert_eq!(plan.merges.len(), 1);
        assert_eq!(plan.merges[0].old_segments.len(), 2);
        let merged = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, merged, &options)
            .await
            .unwrap();
        let segments = segments(&dataset, SCALAR_INDEX).await;
        assert_eq!(segments.len(), 1);
        assert_eq!(coverage(&segments), RoaringBitmap::from_iter([2u32, 3]));
    }

    #[rstest::rstest]
    #[case::unbounded(2, 50, None, None, 1, 1)]
    #[case::one_build(2, 50, Some(100), None, 1, 1)]
    #[case::parallel_builds(2, 50, Some(25), None, 2, 1)]
    #[case::bounded_segments(2, 50, Some(25), Some(200), 2, 2)]
    #[case::merge_only(2, 0, Some(25), None, 0, 1)]
    #[case::append_only(0, 50, Some(25), None, 2, 3)]
    #[tokio::test]
    async fn test_bloom_filter_segments_merge_without_rescanning(
        #[case] num_indices_to_merge: usize,
        #[case] added: usize,
        #[case] task_limit: Option<u64>,
        #[case] segment_limit: Option<u64>,
        #[case] task_count: usize,
        #[case] segment_count: usize,
    ) {
        let test_dir = TempStrDir::default();
        let mut dataset = bloom_dataset(&test_dir, added).await;
        let indexed_files = data_files(&dataset, 0..4);
        let added_files = data_files(&dataset, 4..u64::MAX);

        let options = OptimizeOptions::merge(num_indices_to_merge)
            .max_rows_per_task(task_limit)
            .max_rows_per_segment(segment_limit);
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), task_count);
        let folded_by_tasks: usize = plan.tasks.iter().map(|task| task.old_segments.len()).sum();
        let folded_by_merges: usize = plan
            .merges
            .iter()
            .map(|merge| merge.old_segments.len())
            .sum();
        // An append folds nothing; otherwise a lone task folds the old
        // segments in itself, and a merge does when there are more tasks.
        let expected_folds = match (num_indices_to_merge, task_count) {
            (0, _) => (0, 0),
            (_, 1) => (2, 0),
            _ => (0, 2),
        };
        assert_eq!((folded_by_tasks, folded_by_merges), expected_folds);

        read_paths(&dataset);
        let merged = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, merged, &options)
            .await
            .unwrap();
        let paths = read_paths(&dataset);
        assert!(!read_any(&paths, &indexed_files), "{paths:?}");
        assert_eq!(read_any(&paths, &added_files), added > 0, "{paths:?}");

        let segments = segments(&dataset, BLOOM_INDEX).await;
        assert_eq!(segments.len(), segment_count);
        assert_eq!(coverage(&segments), *dataset.fragment_bitmap().as_ref());
        let live = (0..200 + added as i32)
            .filter(|id| *id != 1)
            .collect::<Vec<_>>();
        assert_bloom_answers(&dataset, &live).await;
    }

    /// Commit one bloom filter segment per group of fragments, each built with
    /// its own `number_of_items`.
    async fn commit_bloom_segments(dataset: &mut Dataset, groups: &[(Vec<u32>, u64)]) {
        let mut staged = Vec::with_capacity(groups.len());
        for (fragments, number_of_items) in groups {
            staged.push(
                CreateIndexBuilder::new(
                    dataset,
                    &["value"],
                    IndexType::BloomFilter,
                    &bloom_params(*number_of_items),
                )
                .name(BLOOM_INDEX.to_string())
                .fragments(fragments.clone())
                .execute_uncommitted()
                .await
                .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(BLOOM_INDEX, "value", staged)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_bloom_filter_segments_with_different_params_are_rebuilt() {
        let test_dir = TempStrDir::default();
        let mut dataset = write_dataset(&test_dir, 200, 50).await; // fragments 0..=3
        commit_bloom_segments(&mut dataset, &[(vec![0, 1], 64), (vec![2, 3], 32)]).await;
        let indexed_files = data_files(&dataset, 0..4);
        append(&mut dataset, 50, 25).await; // fragments 4, 5

        // The split merge would refuse the mix, so the index stays one task,
        // which rebuilds both segments from the column.
        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(25));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(task_groups(&plan), vec![(0, vec![4, 5])]);
        assert_eq!(plan.tasks[0].old_segments.len(), 2);
        read_paths(&dataset);
        let merged = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, merged, &options)
            .await
            .unwrap();
        assert!(read_any(&read_paths(&dataset), &indexed_files));
        let segments = segments(&dataset, BLOOM_INDEX).await;
        assert_eq!(segments.len(), 1);
        assert_eq!(coverage(&segments), *dataset.fragment_bitmap().as_ref());
        assert_bloom_answers(&dataset, &(0..250).collect::<Vec<_>>()).await;
    }

    /// Rewrite the `value` of row `id`, in its 50-row fragment, to `id * 100`
    /// in place, as a `RewriteColumns` update does.
    async fn rewrite_value(dataset: Dataset, uri: &str, id: i32) -> Dataset {
        let (fragment_id, offset) = (id as u64 / 50, id as u64 % 50);
        rewrite_values(dataset, uri, fragment_id, &[offset], &[Some(id * 100)]).await
    }

    async fn rewrite_values(
        dataset: Dataset,
        uri: &str,
        fragment_id: u64,
        offsets: &[u64],
        values: &[Option<i32>],
    ) -> Dataset {
        let operation = rewrite_values_operation(&dataset, fragment_id, offsets, values).await;
        Dataset::commit(
            uri,
            operation,
            Some(dataset.version().version),
            None,
            None,
            Default::default(),
            true,
        )
        .await
        .unwrap()
    }

    async fn rewrite_values_operation(
        dataset: &Dataset,
        fragment_id: u64,
        offsets: &[u64],
        values: &[Option<i32>],
    ) -> Operation {
        let schema = Arc::new(Schema::new(vec![
            Field::new(ROW_ADDR, DataType::UInt64, false),
            Field::new("value", DataType::Int32, true),
        ]));
        let rewrite = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from_iter_values(offsets.iter().map(
                    |offset| {
                        u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                            fragment_id as u32,
                            *offset as u32,
                        ))
                    },
                ))),
                Arc::new(Int32Array::from(values.to_vec())),
            ],
        )
        .unwrap();
        rewrite_columns_operation(dataset, fragment_id, rewrite).await
    }

    async fn rewrite_columns_operation(
        dataset: &Dataset,
        fragment_id: u64,
        rewrite: RecordBatch,
    ) -> Operation {
        let mut fragment = dataset.get_fragment(fragment_id as usize).unwrap();
        let schema = rewrite.schema();
        let updated = fragment
            .update_columns_with_offsets(
                RecordBatchIterator::new(vec![Ok(rewrite)], schema),
                ROW_ADDR,
                ROW_ADDR,
            )
            .await
            .unwrap();
        let updated_fragment_id = updated.fragment.id;
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![updated.fragment],
            new_fragments: vec![],
            fields_modified: updated.fields_modified,
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(HashMap::from([(
                updated_fragment_id,
                updated.matched_offsets,
            )]))),
        }
    }

    #[rstest::rstest]
    #[case::unchanged(false, None, None, false)]
    #[case::changed_after_merge(false, Some(1), None, false)]
    #[case::built_after_change(true, None, None, false)]
    #[case::standalone_append(false, None, Some(false), false)]
    #[case::detached_append(false, None, Some(true), false)]
    #[case::standalone_stale_append(false, Some(1), Some(false), false)]
    #[case::standalone_stale_build(false, Some(0), Some(false), false)]
    #[case::detached_stale_build(false, Some(0), Some(true), false)]
    #[case::standalone_restore(true, None, Some(false), true)]
    #[case::detached_restore(true, None, Some(true), true)]
    #[case::public_restore(true, None, None, true)]
    #[tokio::test]
    async fn test_mixed_version_zonemap_verifies_null_positions(
        #[case] change_before_build: bool,
        #[case] changed_after_merge: Option<u64>,
        #[case] standalone: Option<bool>,
        #[case] restore_after_merge: bool,
    ) {
        let dir = TempStrDir::default();
        let rows = if restore_after_merge { 100 } else { 50 };
        let mut dataset = write_dataset(dir.as_str(), rows, 50).await;
        let build_version = dataset.version_id();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::json!({"rows_per_zone": 50, "store_null_bitmap": true}));
        let first = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        if !restore_after_merge {
            append(&mut dataset, 50, 50).await;
        }
        // Values at offsets 2 and 3 are NULL and 53. Swap their positions
        // without changing the zone span, extrema, or null count.
        if change_before_build {
            dataset = rewrite_values(dataset, dir.as_str(), 1, &[2, 3], &[Some(53), None]).await;
        }
        let second = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        let merged = dataset
            .merge_existing_index_segments(vec![first, second])
            .await
            .unwrap();
        if restore_after_merge {
            assert_eq!(merged.dataset_version, dataset.version_id());
            dataset
                .checkout_version(build_version)
                .await
                .unwrap()
                .restore()
                .await
                .unwrap();
        }
        if let Some(fragment) = changed_after_merge {
            let values = if fragment == 0 {
                [None, Some(2)]
            } else {
                [Some(53), None]
            };
            rewrite_values(dataset, dir.as_str(), fragment, &[2, 3], &values).await;
        }

        let mut fresh = Dataset::open(dir.as_str()).await.unwrap();
        if let Some(detached) = standalone {
            assert_eq!(
                merged.fragment_bitmap,
                Some(RoaringBitmap::from_iter([0, 1]))
            );
            fresh
                .update_config([("staged_coverage_test", "true")])
                .await
                .unwrap();
            let uuid = merged.uuid;
            let transaction = TransactionBuilder::new(
                fresh.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![merged],
                    removed_indices: vec![],
                },
            )
            .build();
            let committed = lance_table_runtime::CommitBuilder::new(fresh.table_view().to_table())
                .with_detached(detached)
                .execute(transaction)
                .await;
            if changed_after_merge.is_some() || restore_after_merge {
                let error = committed.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }));
                assert!(error.to_string().contains("unverified coverage"), "{error}");
            } else {
                let indices = committed.unwrap().load_index_metadata().await.unwrap();
                let segment = indices.iter().find(|segment| segment.uuid == uuid).unwrap();
                assert_eq!(
                    segment.fragment_bitmap,
                    Some(RoaringBitmap::from_iter([0, 1]))
                );
            }
            return;
        }
        fresh
            .commit_existing_index_segments(SCALAR_INDEX, "value", vec![merged])
            .await
            .unwrap();
        let expected = if changed_after_merge.is_some() || restore_after_merge {
            RoaringBitmap::from_iter([0])
        } else {
            RoaringBitmap::from_iter([0, 1])
        };
        assert_eq!(coverage(&segments(&fresh, SCALAR_INDEX).await), expected);
        let mut flat = fresh.scan();
        flat.filter("value IS NULL").unwrap();
        flat.use_scalar_index(false);
        flat.project(&["id"]).unwrap();
        let flat = flat.try_into_batch().await.unwrap();
        let mut flat_ids = flat["id"].as_primitive::<Int32Type>().values().to_vec();
        flat_ids.sort_unstable();
        let indexed_ids = ids_where(&fresh, "value IS NULL").await;
        assert_eq!(indexed_ids, flat_ids);
        if restore_after_merge {
            assert!(indexed_ids.contains(&52));
            assert!(!indexed_ids.contains(&53));
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_mixed_version_zonemap_cannot_publish_on_its_oldest_input(
        #[values(false, true)] with_index_hook: bool,
        #[values(false, true)] restore_latest: bool,
    ) {
        let dir = TempStrDir::default();
        let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::json!({"rows_per_zone": 50, "store_null_bitmap": true}));
        let first = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let base = dataset.clone();
        let mut later = rewrite_values(dataset, dir.as_str(), 1, &[2, 3], &[Some(53), None]).await;
        let second = CreateIndexBuilder::new(&mut later, &["value"], IndexType::ZoneMap, &params)
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        let mut merged = later
            .merge_existing_index_segments(vec![first.clone(), second])
            .await
            .unwrap();
        assert_eq!(merged.dataset_version, later.version_id());
        // Reproduce a historical writer that stamped the oldest source version.
        merged.dataset_version = base.version_id();
        assert_eq!(
            merged.fragment_bitmap,
            Some(RoaringBitmap::from_iter([0, 1]))
        );
        if restore_latest {
            base.clone().restore().await.unwrap();
        }
        let publish = |index| {
            let transaction = TransactionBuilder::new(
                base.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![index],
                    removed_indices: vec![],
                },
            )
            .build();
            let base = base.clone();
            async move {
                if with_index_hook {
                    crate::dataset::write::CommitBuilder::new(Arc::new(base))
                        .with_detached(true)
                        .execute(transaction)
                        .await
                        .map(|_| ())
                } else {
                    lance_table_runtime::CommitBuilder::new(base.table_view().to_table())
                        .with_detached(true)
                        .execute(transaction)
                        .await
                        .map(|_| ())
                }
            }
        };
        let error = publish(merged).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("unverified coverage of fragment 1"),
            "{error}"
        );
        publish(first).await.unwrap();
    }

    #[rstest::rstest]
    #[case::recorded(true)]
    #[case::legacy(false)]
    #[tokio::test]
    async fn test_srid_fri_rejects_zonemap_from_detached_rewrite(#[case] with_receipt: bool) {
        let dir = TempStrDir::default();
        let rows = batch(0, 200);
        let reader = RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema());
        let mut base = Dataset::write(
            reader,
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..params(50)
            }),
        )
        .await
        .unwrap();
        compact_files(
            &mut base,
            CompactionOptions {
                target_rows_per_fragment: 100,
                excluded_fragment_ids: vec![0, 1],
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        cleanup_frag_reuse_index(&mut base).await.unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::json!({"rows_per_zone": 50, "store_null_bitmap": true}));
        base.create_index(
            &["value"],
            IndexType::ZoneMap,
            Some(SCALAR_INDEX.into()),
            &params,
            false,
        )
        .await
        .unwrap();
        let current = base.load_indices_by_name(SCALAR_INDEX).await.unwrap();
        let first = CreateIndexBuilder::new(&mut base, &["value"], IndexType::ZoneMap, &params)
            .name(SCALAR_INDEX.into())
            .replace(true)
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let rewrite = rewrite_values_operation(&base, 1, &[2, 3], &[Some(53), None]).await;
        let mut other = CommitBuilder::new(Arc::new(base.clone()))
            .with_detached(true)
            .execute(Transaction::new(base.version_id(), rewrite, None))
            .await
            .unwrap();
        let second = CreateIndexBuilder::new(&mut other, &["value"], IndexType::ZoneMap, &params)
            .name(SCALAR_INDEX.into())
            .replace(true)
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        let mut stale = other
            .merge_existing_index_segments(vec![first.clone(), second.clone()])
            .await
            .unwrap();
        assert_eq!(stale.dataset_version, other.version_id());
        // Reproduce a historical writer that hid the detached build behind
        // its oldest input. The version guard alone cannot reject this file.
        stale.dataset_version = base.version_id();
        let sources = RoaringBitmap::from_iter([0, 1]);
        assert_eq!(stale.fragment_bitmap.as_ref(), Some(&sources));
        if !with_receipt {
            let receipt = base
                .indices_dir()
                .join(stale.uuid.to_string())
                .join(STAGED_COVERAGE_FILE);
            base.table_state.storage.delete(&receipt).await.unwrap();
        }

        let publish = |index, detached| {
            CommitBuilder::new(Arc::new(base.clone()))
                .with_detached(detached)
                .execute(Transaction::new(
                    base.version_id(),
                    Operation::CreateIndex {
                        new_indices: vec![index],
                        removed_indices: current.clone(),
                    },
                    None,
                ))
        };
        let expected: Vec<_> = (3..200).step_by(7).collect();
        let valid = publish(first, true).await.unwrap();
        assert_srid_zonemap_null_ids(&valid, &expected).await;
        for detached in [false, true] {
            let result = publish(stale.clone(), detached).await;
            if let Ok(published) = &result {
                assert_srid_zonemap_null_ids(published, &expected).await;
            }
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            let latest = Dataset::open(dir.as_str()).await.unwrap();
            assert_eq!(latest.version_id(), base.version_id());
            assert_eq!(
                latest.load_indices_by_name(SCALAR_INDEX).await.unwrap()[0].uuid,
                current[0].uuid
            );
        }
        let error = publish(second, true).await.unwrap_err();
        assert!(
            error.to_string().contains("different detached snapshot"),
            "{error}"
        );
        base.merge_existing_index_segments(vec![stale.clone()])
            .await
            .unwrap_err();

        let excluded_fragment_ids = base
            .fragments()
            .iter()
            .filter(|fragment| fragment.id > 1)
            .map(|fragment| fragment.id as u32)
            .collect();
        compact_files(
            &mut base,
            CompactionOptions {
                target_rows_per_fragment: 100,
                excluded_fragment_ids,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(sources.is_disjoint(base.fragment_bitmap().as_ref()));
        let reuse = base
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .unwrap();
        let mut projected = sources.clone();
        reuse.remap_fragment_bitmap(&mut projected).unwrap();
        assert_eq!(projected.len(), 1);
        assert!(projected.is_subset(base.fragment_bitmap().as_ref()));
        base.merge_existing_index_segments(vec![stale])
            .await
            .unwrap_err();
        let registered = base.load_indices_by_name(SCALAR_INDEX).await.unwrap();
        assert_eq!(registered[0].uuid, current[0].uuid);
        assert!(projected.is_subset(registered[0].fragment_bitmap.as_ref().unwrap()));
        let valid = base
            .merge_existing_index_segments(registered.clone())
            .await
            .unwrap();
        assert!(projected.is_subset(valid.fragment_bitmap.as_ref().unwrap()));
        let merged_uuid = valid.uuid;
        let published = CommitBuilder::new(Arc::new(base.clone()))
            .execute(Transaction::new(
                base.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![valid],
                    removed_indices: registered,
                },
                None,
            ))
            .await
            .unwrap();
        let segment = published.load_indices_by_name(SCALAR_INDEX).await.unwrap();
        assert_eq!(segment[0].uuid, merged_uuid);
        assert_srid_zonemap_null_ids(&published, &expected).await;
    }

    #[rstest::rstest]
    #[case::attached(false, false)]
    #[case::rebased(false, true)]
    #[case::detached(true, false)]
    #[tokio::test]
    async fn test_srid_fri_raw_publication_checks_rewritten_sources(
        #[case] detached: bool,
        #[case] is_rebased: bool,
        #[values(IndexType::ZoneMap, IndexType::BTree)] index_type: IndexType,
    ) {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let rows = batch(0, 100);
        let reader = RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema());
        let mut base = Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..params(50)
            }),
        )
        .await
        .unwrap();
        let params = srid_test_index_params(index_type);
        let stale = CreateIndexBuilder::new(&mut base, &["value"], index_type, &params)
            .name(SCALAR_INDEX.into())
            .execute_uncommitted()
            .await
            .unwrap();
        // Keep the zone statistics and null count while moving one null.
        let mut base = rewrite_values(base, uri, 1, &[2, 3], &[Some(53), None]).await;
        let fresh = CreateIndexBuilder::new(&mut base, &["value"], index_type, &params)
            .name(SCALAR_INDEX.into())
            .execute_uncommitted()
            .await
            .unwrap();
        let sources = RoaringBitmap::from_iter([0, 1]);
        assert_eq!(stale.fragment_bitmap.as_ref(), Some(&sources));
        assert_eq!(fresh.fragment_bitmap.as_ref(), Some(&sources));
        compact_files(
            &mut base,
            CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let reuse = base
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .unwrap();
        assert!(sources.is_disjoint(base.fragment_bitmap().as_ref()));
        let mut projected = sources;
        reuse.remap_fragment_bitmap(&mut projected).unwrap();
        assert_eq!(&projected, base.fragment_bitmap().as_ref());

        if is_rebased {
            let mut concurrent = base.clone();
            concurrent
                .update_config([("concurrent", "true")])
                .await
                .unwrap();
        }
        let publish = |index| {
            CommitBuilder::new(Arc::new(base.clone()))
                .with_detached(detached)
                .execute(Transaction::new(
                    base.version_id(),
                    Operation::CreateIndex {
                        new_indices: vec![index],
                        removed_indices: vec![],
                    },
                    None,
                ))
        };
        let expected: Vec<_> = (3..100)
            .step_by(7)
            .map(|id| if id == 52 { 53 } else { id })
            .collect();
        let result = publish(stale).await;
        if let Ok(published) = &result {
            assert_srid_index_ids(published, index_type, "value IS NULL", &expected).await;
        }
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("retired source coverage"),
            "{error}"
        );
        let latest = Dataset::open(uri).await.unwrap();
        assert_eq!(
            latest.version_id(),
            base.version_id() + u64::from(is_rebased)
        );
        assert!(
            latest
                .load_indices_by_name(SCALAR_INDEX)
                .await
                .unwrap()
                .is_empty()
        );

        let valid = publish(fresh).await.unwrap();
        assert_srid_index_ids(&valid, index_type, "value IS NULL", &expected).await;
    }

    #[rstest::rstest]
    #[case::separate_destination(101)]
    #[case::shared_destination(52)]
    #[tokio::test]
    async fn test_srid_fri_merge_keeps_only_each_sources_rows(
        #[case] rewritten_id: i32,
        #[values(IndexType::ZoneMap, IndexType::BTree)] index_type: IndexType,
    ) {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let rows = batch(0, 150);
        let reader = RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema());
        let mut dataset = Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..params(50)
            }),
        )
        .await
        .unwrap();
        let params = srid_test_index_params(index_type);
        dataset
            .create_index(
                &["value"],
                index_type,
                Some(SCALAR_INDEX.into()),
                &params,
                false,
            )
            .await
            .unwrap();
        assert!(value_is_null(rewritten_id));
        let rewritten_fragment = (rewritten_id / 50) as u32;
        let mut dataset = rewrite_value(dataset, uri, rewritten_id).await;
        let mut originals = dataset.load_indices_by_name(SCALAR_INDEX).await.unwrap();
        assert_eq!(originals.len(), 1);
        assert!(
            !originals[0]
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .contains(rewritten_fragment)
        );
        let fresh = CreateIndexBuilder::new(&mut dataset, &["value"], index_type, &params)
            .name(SCALAR_INDEX.into())
            .replace(true)
            .fragments(vec![rewritten_fragment])
            .execute_uncommitted()
            .await
            .unwrap();

        // The default planner splits at registered index coverage boundaries.
        // An explicit distributed rewrite can combine these scalar sources.
        let options = CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        };
        let task = CompactionTask {
            task: TaskData::rewrite_fragments(dataset.fragments()[..2].to_vec()),
            read_version: dataset.version_id(),
            options: options.clone(),
        };
        let rewrite = task.execute(&dataset).await.unwrap();
        assert_eq!(rewrite.new_fragments.len(), 1);
        commit_compaction(
            &mut dataset,
            vec![rewrite],
            Arc::new(DatasetIndexRemapperOptions::default()),
            &options,
        )
        .await
        .unwrap();
        assert!(!dataset.fragment_bitmap().contains(0));
        assert!(!dataset.fragment_bitmap().contains(1));
        let registered = dataset.load_indices_by_name(SCALAR_INDEX).await.unwrap();
        if rewritten_fragment == 2 {
            // Exercise the public projection when the old source fully covers
            // the compacted group. In the split case the individual listing
            // does not retain that projection, so use the saved source bitmap.
            originals.clone_from(&registered);
        }
        originals.push(fresh);
        let merged = dataset
            .merge_existing_index_segments(originals)
            .await
            .unwrap();
        assert_eq!(
            merged.fragment_bitmap.as_ref(),
            Some(dataset.fragment_bitmap().as_ref())
        );
        let merged_uuid = merged.uuid;
        let published = CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                dataset.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![merged],
                    removed_indices: registered,
                },
                None,
            ))
            .await
            .unwrap();
        assert_eq!(
            published
                .load_index_by_name(SCALAR_INDEX)
                .await
                .unwrap()
                .unwrap()
                .uuid,
            merged_uuid
        );
        let nulls: Vec<_> = (0..150)
            .filter(|&id| value_is_null(id) && id != rewritten_id)
            .collect();
        let non_nulls: Vec<_> = (0..150)
            .filter(|&id| !value_is_null(id) || id == rewritten_id)
            .collect();
        assert_srid_index_ids(&published, index_type, "value IS NULL", &nulls).await;
        assert_srid_index_ids(&published, index_type, "value IS NOT NULL", &non_nulls).await;
    }

    #[rstest::rstest]
    #[case::index_dropped(true, false)]
    #[case::compacted_again(false, false)]
    #[case::physical_listing_then_index_dropped(true, true)]
    #[tokio::test]
    async fn test_srid_fri_merge_saved_projection(
        #[case] drop_index: bool,
        #[case] save_before_compaction: bool,
        #[values(IndexType::BTree, IndexType::ZoneMap)] index_type: IndexType,
    ) {
        let dir = TempStrDir::default();
        let rows = batch(0, 200);
        let reader = RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema());
        let mut dataset = Dataset::write(
            reader,
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..params(50)
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["value"],
                index_type,
                Some(SCALAR_INDEX.into()),
                &srid_test_index_params(index_type),
                false,
            )
            .await
            .unwrap();

        let physical = if save_before_compaction {
            dataset
                .create_index(
                    &["id"],
                    IndexType::BTree,
                    Some("sibling".into()),
                    &srid_test_index_params(IndexType::BTree),
                    false,
                )
                .await
                .unwrap();
            Some(segments(&dataset, SCALAR_INDEX).await)
        } else {
            None
        };
        let options = CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            excluded_fragment_ids: [2, 3].into_iter().collect(),
            ..Default::default()
        };
        compact_files(&mut dataset, options.clone(), None)
            .await
            .unwrap();
        let saved = match physical {
            Some(physical) => physical,
            None => segments(&dataset, SCALAR_INDEX).await,
        };
        assert_eq!(saved.len(), 1);
        let expected = if save_before_compaction {
            RoaringBitmap::from_iter([0, 1, 2, 3])
        } else {
            RoaringBitmap::from_iter([2, 3, 4])
        };
        assert_eq!(saved[0].fragment_bitmap.as_ref(), Some(&expected));
        let removed_indices = if drop_index {
            dataset.drop_index(SCALAR_INDEX).await.unwrap();
            assert!(
                dataset
                    .load_indices_by_name(SCALAR_INDEX)
                    .await
                    .unwrap()
                    .is_empty()
            );
            Vec::new()
        } else {
            compact_files(
                &mut dataset,
                CompactionOptions {
                    excluded_fragment_ids: [4].into_iter().collect(),
                    ..options
                },
                None,
            )
            .await
            .unwrap();
            let current = dataset.load_indices_by_name(SCALAR_INDEX).await.unwrap();
            assert_eq!(current.len(), 1);
            assert_eq!(current[0].uuid, saved[0].uuid);
            assert_eq!(
                current[0].fragment_bitmap.as_ref(),
                Some(&RoaringBitmap::from_iter([4, 5]))
            );
            current
        };
        let merged = dataset.merge_existing_index_segments(saved).await.unwrap();
        assert_eq!(
            merged.fragment_bitmap.as_ref(),
            Some(dataset.fragment_bitmap().as_ref())
        );
        let published = CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                dataset.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![merged],
                    removed_indices,
                },
                None,
            ))
            .await
            .unwrap();
        let nulls: Vec<_> = (0..200).filter(|&id| value_is_null(id)).collect();
        let non_nulls: Vec<_> = (0..200).filter(|&id| !value_is_null(id)).collect();
        assert_srid_index_ids(&published, index_type, "value IS NULL", &nulls).await;
        assert_srid_index_ids(&published, index_type, "value IS NOT NULL", &non_nulls).await;
    }

    fn srid_test_index_params(index_type: IndexType) -> ScalarIndexParams {
        match index_type {
            IndexType::ZoneMap => ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
                .with_params(&serde_json::json!({"rows_per_zone": 50, "store_null_bitmap": true})),
            IndexType::BTree => ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            _ => unreachable!("unexpected test index type {index_type:?}"),
        }
    }

    async fn assert_srid_zonemap_null_ids(dataset: &Dataset, expected: &[i32]) {
        assert_srid_index_ids(dataset, IndexType::ZoneMap, "value IS NULL", expected).await;
    }

    #[rstest::rstest]
    #[case::zonemap(IndexType::ZoneMap)]
    #[case::bloomfilter(IndexType::BloomFilter)]
    #[tokio::test]
    async fn test_srid_fri_merge_after_local_zonemap_optimize(#[case] index_type: IndexType) {
        let dir = TempStrDir::default();
        let mut dataset = write_srid_dataset(dir.as_str(), 2).await;
        // A zone is larger than a written fragment but smaller than the
        // compacted pair.
        let zone_rows = SRID_FRAGMENT_ROWS + 3;
        let params = match index_type {
            IndexType::ZoneMap => ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
                .with_params(
                    &serde_json::json!({"rows_per_zone": zone_rows, "store_null_bitmap": true}),
                ),
            IndexType::BloomFilter => ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter)
                .with_params(
                    &serde_json::json!({"number_of_items": zone_rows, "probability": 0.01}),
                ),
            other => unreachable!("unexpected index type {other:?}"),
        };
        dataset
            .create_index(
                &["value"],
                index_type,
                Some(SCALAR_INDEX.into()),
                &params,
                false,
            )
            .await
            .unwrap();
        let original = segments(&dataset, SCALAR_INDEX).await.remove(0);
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
        let compacted = dataset.fragment_bitmap().as_ref().clone();
        assert_eq!(compacted.len(), 1);
        assert!(compacted.is_disjoint(original.fragment_bitmap.as_ref().unwrap()));
        append(&mut dataset, SRID_FRAGMENT_ROWS, SRID_FRAGMENT_ROWS).await;
        dataset
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();
        let dataset = Dataset::open(dir.as_str()).await.unwrap();
        assert!(
            dataset
                .open_frag_reuse_index(&NoOpMetricsCollector)
                .await
                .unwrap()
                .is_some()
        );
        let optimized = segments(&dataset, SCALAR_INDEX).await;
        assert_eq!(optimized.len(), 1);
        assert_ne!(optimized[0].uuid, original.uuid);
        assert_eq!(optimized[0].dataset_version, original.dataset_version);
        let stored = dataset
            .table_view()
            .to_table()
            .load_index_metadata()
            .await
            .unwrap();
        let stored = stored
            .iter()
            .find(|segment| segment.uuid == optimized[0].uuid)
            .unwrap();
        assert_eq!(
            stored.fragment_bitmap.as_ref(),
            Some(dataset.fragment_bitmap().as_ref())
        );

        let merged = dataset
            .merge_existing_index_segments(optimized.clone())
            .await
            .unwrap();
        assert_eq!(
            merged.fragment_bitmap.as_ref(),
            Some(dataset.fragment_bitmap().as_ref())
        );
        let mut published = CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                dataset.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![merged],
                    removed_indices: optimized,
                },
                None,
            ))
            .await
            .unwrap();
        let num_rows = 3 * SRID_FRAGMENT_ROWS as i32;
        let nulls: Vec<_> = (0..num_rows).filter(|&id| value_is_null(id)).collect();
        assert_srid_index_ids(&published, index_type, "value IS NULL", &nulls).await;
        for v in 0..num_rows {
            let expected: &[i32] = if value_is_null(v) { &[] } else { &[v] };
            assert_srid_index_ids(&published, index_type, &format!("value = {v}"), expected).await;
        }

        // The merge materialized the new addresses but kept the old zone boundaries.
        // A subsequent worker must be able to carry them into a current-version output.
        let appended_rows = 8;
        append(&mut published, appended_rows, appended_rows).await;
        let options = OptimizeOptions::merge(1);
        let plan = plan_optimize_indices(&published, &options).await.unwrap();
        let results = execute_plan(&published, &plan).await;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].segment.dataset_version, published.version_id());
        let mut driver = Dataset::open(dir.as_str()).await.unwrap();
        commit_optimize_indices(&mut driver, results, &options)
            .await
            .unwrap();
        let num_rows = num_rows + appended_rows as i32;
        let nulls: Vec<_> = (0..num_rows).filter(|&id| value_is_null(id)).collect();
        assert_srid_index_ids(&driver, index_type, "value IS NULL", &nulls).await;
    }

    /// Rows in each fragment [`write_srid_dataset`] writes: enough for a
    /// fragment to have rows between its first and last.
    const SRID_FRAGMENT_ROWS: usize = 5;

    /// The id, and original value, of the row at `offset` in `fragment` of a
    /// [`write_srid_dataset`] table.
    fn srid_id(fragment: u64, offset: u64) -> i32 {
        (fragment as usize * SRID_FRAGMENT_ROWS) as i32 + offset as i32
    }

    async fn write_srid_dataset(uri: &str, num_fragments: usize) -> Dataset {
        let rows = batch(0, num_fragments * SRID_FRAGMENT_ROWS);
        let reader = RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema());
        Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..params(SRID_FRAGMENT_ROWS)
            }),
        )
        .await
        .unwrap()
    }

    async fn staged_value_index(
        dataset: &mut Dataset,
        index_type: IndexType,
        fragments: Vec<u32>,
    ) -> IndexMetadata {
        CreateIndexBuilder::new(
            dataset,
            &["value"],
            index_type,
            &srid_test_index_params(index_type),
        )
        .name(SCALAR_INDEX.into())
        .fragments(fragments)
        .execute_uncommitted()
        .await
        .unwrap()
    }

    async fn remove_staged_coverage_receipt(dataset: &Dataset, segment: &IndexMetadata) {
        let proof = dataset
            .indice_files_dir(segment)
            .unwrap()
            .join(segment.uuid.to_string())
            .join(super::super::provenance::STAGED_COVERAGE_FILE);
        dataset
            .storage_for_index(segment)
            .await
            .unwrap()
            .delete(&proof)
            .await
            .unwrap();
    }

    #[rstest::rstest]
    #[case::zonemap_after_compact(IndexType::ZoneMap, true, false, true)]
    #[case::btree_after_compact(IndexType::BTree, true, false, true)]
    #[case::btree_same_snapshot(IndexType::BTree, false, false, true)]
    #[case::btree_after_restore_and_compact(IndexType::BTree, true, true, true)]
    #[case::btree_without_receipt_after_restore(IndexType::BTree, true, true, false)]
    #[tokio::test]
    async fn test_srid_fri_raw_publication_checks_merge_build_snapshot(
        #[case] index_type: IndexType,
        #[case] rewrite: bool,
        #[case] restore: bool,
        #[case] with_receipt: bool,
    ) {
        let dir = TempStrDir::default();
        let mut base = write_srid_dataset(dir.as_str(), 2).await;
        let rewritten_id = srid_id(1, 3);
        let original = format!("value = {rewritten_id}");
        base.create_index(
            &["id"],
            IndexType::BTree,
            Some("sibling".into()),
            &srid_test_index_params(IndexType::BTree),
            false,
        )
        .await
        .unwrap();
        let first = staged_value_index(&mut base, index_type, vec![0]).await;
        let mut current = if rewrite {
            rewrite_values(base.clone(), dir.as_str(), 1, &[3], &[Some(555)]).await
        } else {
            base.clone()
        };
        let second = staged_value_index(&mut current, index_type, vec![1]).await;
        let mut merged = current
            .merge_existing_index_segments(vec![first, second])
            .await
            .unwrap();
        assert_eq!(merged.dataset_version, current.version_id());
        // Exercise publication of older merges stamped with their earliest input.
        merged.dataset_version = base.version_id();
        let physical = RoaringBitmap::from_iter([0, 1]);
        assert_eq!(merged.fragment_bitmap.as_ref(), Some(&physical));
        if !with_receipt {
            remove_staged_coverage_receipt(&current, &merged).await;
        }
        if restore {
            base.restore().await.unwrap();
            current = base;
        }
        compact_files(
            &mut current,
            CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let live = current.fragment_bitmap().as_ref();
        assert_eq!(live.len(), 1);
        assert!(live.is_disjoint(&physical));
        let reuse = current
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .unwrap();
        let mut projected = physical.clone();
        reuse.remap_fragment_bitmap(&mut projected).unwrap();
        assert_eq!(&projected, live);
        let index_uuid = merged.uuid;
        let result = CommitBuilder::new(Arc::new(current.clone()))
            .execute(Transaction::new(
                current.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![merged.clone()],
                    removed_indices: vec![],
                },
                None,
            ))
            .await;
        if restore {
            if let Ok(published) = &result {
                assert_srid_index_ids(published, index_type, &original, &[rewritten_id]).await;
                assert_srid_index_ids(published, index_type, "value = 555", &[]).await;
            }
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            let diagnostic = if with_receipt {
                "unverified fragments"
            } else {
                "no verified build snapshot"
            };
            assert!(error.to_string().contains(diagnostic), "{error}");
            let latest = Dataset::open(dir.as_str()).await.unwrap();
            assert_eq!(latest.version_id(), current.version_id());
            assert!(segments(&latest, SCALAR_INDEX).await.is_empty());
            assert_eq!(ids_where(&current, &original).await, vec![rewritten_id]);
            assert!(ids_where(&current, "value = 555").await.is_empty());
            return;
        }
        let published = result.unwrap();
        let stored = published
            .table_view()
            .to_table()
            .load_index_metadata()
            .await
            .unwrap();
        let stored = stored
            .iter()
            .find(|segment| segment.uuid == index_uuid)
            .unwrap();
        assert_eq!(stored.fragment_bitmap.as_ref(), Some(&physical));
        assert_eq!(coverage(&segments(&published, SCALAR_INDEX).await), *live);
        let remerged = current
            .merge_existing_index_segments(vec![merged])
            .await
            .unwrap();
        assert_eq!(remerged.fragment_bitmap.as_ref(), Some(live));
        let num_rows = 2 * SRID_FRAGMENT_ROWS as i32;
        let nulls: Vec<_> = (0..num_rows).filter(|&id| value_is_null(id)).collect();
        assert_srid_index_ids(&published, index_type, "value IS NULL", &nulls).await;
        if index_type == IndexType::BTree {
            let ids = [rewritten_id];
            let (original_ids, updated_ids): (&[i32], &[i32]) =
                if rewrite { (&[], &ids) } else { (&ids, &[]) };
            assert_srid_index_ids(&published, index_type, &original, original_ids).await;
            assert_srid_index_ids(&published, index_type, "value = 555", updated_ids).await;
        }
    }

    #[tokio::test]
    async fn test_srid_btree_merge_keeps_coverage_for_caller_uuid_without_fri() {
        let dir = TempStrDir::default();
        let mut dataset = write_srid_dataset(dir.as_str(), 2).await;
        let index_type = IndexType::BTree;
        let uuid = Uuid::new_v4();
        let source = CreateIndexBuilder::new(
            &mut dataset,
            &["value"],
            index_type,
            &srid_test_index_params(index_type),
        )
        .name(SCALAR_INDEX.into())
        .index_uuid(uuid)
        .execute_uncommitted()
        .await
        .unwrap();
        assert_eq!(source.uuid, uuid);
        let live = dataset.fragment_bitmap().as_ref();
        assert_eq!(source.fragment_bitmap.as_ref(), Some(live));
        let merged = dataset
            .merge_existing_index_segments(vec![source])
            .await
            .unwrap();
        assert_eq!(merged.fragment_bitmap.as_ref(), Some(live));
        let receipt = dataset
            .indice_files_dir(&merged)
            .unwrap()
            .join(merged.uuid.to_string())
            .join(STAGED_COVERAGE_FILE);
        assert!(
            !dataset
                .storage_for_index(&merged)
                .await
                .unwrap()
                .exists(&receipt)
                .await
                .unwrap()
        );
        let published = CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                dataset.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![merged],
                    removed_indices: vec![],
                },
                None,
            ))
            .await
            .unwrap();
        assert_eq!(coverage(&segments(&published, SCALAR_INDEX).await), *live);
        let num_rows = 2 * SRID_FRAGMENT_ROWS as i32;
        let nulls: Vec<_> = (0..num_rows).filter(|&id| value_is_null(id)).collect();
        let non_nulls: Vec<_> = (0..num_rows).filter(|&id| !value_is_null(id)).collect();
        assert_srid_index_ids(&published, index_type, "value IS NULL", &nulls).await;
        assert_srid_index_ids(&published, index_type, "value IS NOT NULL", &non_nulls).await;
        for v in 0..num_rows {
            let expected: &[i32] = if value_is_null(v) { &[] } else { &[v] };
            assert_srid_index_ids(&published, index_type, &format!("value = {v}"), expected).await;
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum DetachedBTreeOrigin {
        PreprocessedMixed,
        ExplicitUuidMixed,
        RecordedMixed,
        SameDetached,
    }

    #[rstest::rstest]
    #[case::preprocessed_mixed_merge(DetachedBTreeOrigin::PreprocessedMixed)]
    #[case::explicit_uuid_mixed_merge(DetachedBTreeOrigin::ExplicitUuidMixed)]
    #[case::recorded_mixed_merge(DetachedBTreeOrigin::RecordedMixed)]
    #[case::same_detached_snapshot_merge(DetachedBTreeOrigin::SameDetached)]
    #[tokio::test]
    async fn test_srid_detached_btree_cannot_overwrite_attached_before_fri(
        #[case] origin: DetachedBTreeOrigin,
    ) {
        use crate::dataset::scanner::ColumnOrdering;
        use futures::TryStreamExt;

        async fn build_preprocessed_on_detached(
            detached: &mut Dataset,
            btree_params: &ScalarIndexParams,
        ) -> IndexMetadata {
            let fragment_meta = detached.get_fragment(1).unwrap().metadata().clone();
            let mut scan = detached.scan();
            scan.with_fragments(vec![fragment_meta])
                .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
                    "value".to_string(),
                )]))
                .unwrap()
                .with_row_address()
                .project_with_transform(&[("value", "value")])
                .unwrap();
            let sorted_batches: Vec<RecordBatch> = scan
                .try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let schema = sorted_batches[0].schema();
            let reader = RecordBatchIterator::new(sorted_batches.into_iter().map(Ok), schema);
            CreateIndexBuilder::new(detached, &["value"], IndexType::BTree, btree_params)
                .name(SCALAR_INDEX.into())
                .fragments(vec![1])
                .preprocessed_data(Box::new(reader))
                .execute_uncommitted()
                .await
                .unwrap()
        }

        async fn scan_ids(dataset: &Dataset, filter: &str, use_index: bool) -> Vec<i32> {
            let mut scan = dataset.scan();
            scan.filter(filter)
                .unwrap()
                .project(&["id"])
                .unwrap()
                .use_scalar_index(use_index);
            let batch = scan.try_into_batch().await.unwrap();
            let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
            ids.sort_unstable();
            ids
        }

        /// Indexed and unindexed scans agree with the values written. Equality
        /// filters cover only rows whose answer depends on which fragment, and
        /// so which index segment, holds them: each fragment's first and last
        /// row, the rewritten row, and a null row.
        async fn assert_full_scan_parity(dataset: &Dataset) {
            let num_rows = 4 * SRID_FRAGMENT_ROWS as i32;
            let nulls: Vec<_> = (0..num_rows).filter(|&id| value_is_null(id)).collect();
            let non_nulls: Vec<_> = (0..num_rows).filter(|&id| !value_is_null(id)).collect();
            let last = SRID_FRAGMENT_ROWS as u64 - 1;
            let rows = (0..4)
                .flat_map(|fragment| [srid_id(fragment, 0), srid_id(fragment, last)])
                .chain([srid_id(1, 3), nulls[0]]);
            let mut filters = vec![
                ("value IS NULL".to_string(), nulls.clone()),
                ("value IS NOT NULL".to_string(), non_nulls),
                ("value = 555".to_string(), vec![]),
            ];
            filters.extend(rows.map(|id| {
                let expected = if value_is_null(id) { vec![] } else { vec![id] };
                (format!("value = {id}"), expected)
            }));
            for (filter, expected) in filters {
                let flat = scan_ids(dataset, &filter, false).await;
                let indexed = scan_ids(dataset, &filter, true).await;
                assert_eq!(flat, expected, "flat scan mismatch for {filter}");
                assert_eq!(
                    indexed, flat,
                    "indexed vs flat scan mismatch for {filter}: indexed={indexed:?}, flat={flat:?}"
                );
            }
        }

        let dir = TempStrDir::default();
        let mut attached = write_srid_dataset(dir.as_str(), 4).await;
        let btree_params = srid_test_index_params(IndexType::BTree);
        attached
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("sibling".into()),
                &btree_params,
                false,
            )
            .await
            .unwrap();

        let first = staged_value_index(&mut attached, IndexType::BTree, vec![0]).await;

        let base_for_detached = if matches!(origin, DetachedBTreeOrigin::ExplicitUuidMixed) {
            // Drop fragment 0 on the detached lineage so a full-table explicit-UUID
            // BTree on the detached snapshot is disjoint from `first`'s fragment 0.
            CommitBuilder::new(Arc::new(attached.clone()))
                .with_detached(true)
                .execute(Transaction::new(
                    attached.version_id(),
                    Operation::Delete {
                        updated_fragments: vec![],
                        deleted_fragment_ids: vec![0],
                        predicate: format!("id < {SRID_FRAGMENT_ROWS}"),
                    },
                    None,
                ))
                .await
                .unwrap()
        } else {
            attached.clone()
        };
        let rewrite = rewrite_values_operation(&base_for_detached, 1, &[3], &[Some(555)]).await;
        let mut detached = CommitBuilder::new(Arc::new(base_for_detached.clone()))
            .with_detached(true)
            .execute(Transaction::new(
                base_for_detached.version_id(),
                rewrite,
                None,
            ))
            .await
            .unwrap();

        let merged = match origin {
            DetachedBTreeOrigin::PreprocessedMixed => {
                let second = build_preprocessed_on_detached(&mut detached, &btree_params).await;
                detached
                    .merge_existing_index_segments(vec![first, second])
                    .await
                    .unwrap()
            }
            DetachedBTreeOrigin::ExplicitUuidMixed => {
                let second = CreateIndexBuilder::new(
                    &mut detached,
                    &["value"],
                    IndexType::BTree,
                    &btree_params,
                )
                .name(SCALAR_INDEX.into())
                .index_uuid(Uuid::new_v4())
                .execute_uncommitted()
                .await
                .unwrap();
                assert_eq!(
                    second.fragment_bitmap,
                    Some(RoaringBitmap::from_iter([1, 2, 3]))
                );
                detached
                    .merge_existing_index_segments(vec![first, second])
                    .await
                    .unwrap()
            }
            DetachedBTreeOrigin::RecordedMixed => {
                let second = staged_value_index(&mut detached, IndexType::BTree, vec![1]).await;
                detached
                    .merge_existing_index_segments(vec![first, second])
                    .await
                    .unwrap()
            }
            DetachedBTreeOrigin::SameDetached => {
                let second = build_preprocessed_on_detached(&mut detached, &btree_params).await;
                detached
                    .merge_existing_index_segments(vec![second])
                    .await
                    .unwrap()
            }
        };

        let raw_result = CommitBuilder::new(Arc::new(attached.clone()))
            .execute(Transaction::new(
                attached.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![merged.clone()],
                    removed_indices: vec![],
                },
                None,
            ))
            .await;

        let mut after_publish = match raw_result {
            Ok(published) => {
                assert_full_scan_parity(&published).await;
                assert!(
                    !coverage(&segments(&published, SCALAR_INDEX).await).contains(1),
                    "detached fragment 1 must never become attached coverage"
                );
                published
            }
            Err(error) => {
                assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
                let latest = Dataset::open(dir.as_str()).await.unwrap();
                assert_eq!(latest.version_id(), attached.version_id());
                assert!(segments(&latest, SCALAR_INDEX).await.is_empty());
                assert_full_scan_parity(&latest).await;

                let mut convenience = latest.clone();
                match convenience
                    .commit_existing_index_segments(SCALAR_INDEX, "value", vec![merged.clone()])
                    .await
                {
                    Ok(()) => {
                        assert_full_scan_parity(&convenience).await;
                        assert!(
                            !coverage(&segments(&convenience, SCALAR_INDEX).await).contains(1),
                            "convenience commit must not retain detached fragment 1"
                        );
                        convenience
                    }
                    Err(conv_err) => {
                        assert!(matches!(conv_err, Error::InvalidInput { .. }), "{conv_err}");
                        let reopened = Dataset::open(dir.as_str()).await.unwrap();
                        assert_eq!(reopened.version_id(), attached.version_id());
                        assert!(segments(&reopened, SCALAR_INDEX).await.is_empty());
                        reopened
                    }
                }
            }
        };

        let fresh = CreateIndexBuilder::new(
            &mut after_publish,
            &["value"],
            IndexType::BTree,
            &btree_params,
        )
        .name(SCALAR_INDEX.into())
        .replace(true)
        .fragments(vec![2, 3])
        .execute_uncommitted()
        .await
        .unwrap();

        compact_files(
            &mut after_publish,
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
        let live = after_publish.fragment_bitmap().as_ref().clone();
        let kept_live = RoaringBitmap::from_iter([0, 1]);
        let compacted = &live - &kept_live;
        assert_eq!(compacted.len(), 1);
        assert!(kept_live.is_subset(&live));

        let existing = segments(&after_publish, SCALAR_INDEX).await;
        let v0_inputs = if existing.is_empty() {
            match after_publish
                .merge_existing_index_segments(vec![merged, fresh.clone()])
                .await
            {
                Ok(remerged) => {
                    assert!(!remerged.fragment_bitmap.as_ref().unwrap().contains(1));
                    (vec![remerged], vec![])
                }
                Err(err) => {
                    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
                    let valid = after_publish
                        .merge_existing_index_segments(vec![fresh])
                        .await
                        .unwrap();
                    (vec![valid], vec![])
                }
            }
        } else {
            let mut inputs = existing.clone();
            inputs.push(fresh);
            let remerged = after_publish
                .merge_existing_index_segments(inputs)
                .await
                .unwrap();
            assert!(!remerged.fragment_bitmap.as_ref().unwrap().contains(1));
            assert_eq!(remerged.fragment_bitmap.as_ref(), Some(&compacted));
            (vec![remerged], existing)
        };

        let v0_published = CommitBuilder::new(Arc::new(after_publish.clone()))
            .execute(Transaction::new(
                after_publish.version_id(),
                Operation::CreateIndex {
                    new_indices: v0_inputs.0,
                    removed_indices: v0_inputs.1,
                },
                None,
            ))
            .await
            .unwrap();
        assert!(!coverage(&segments(&v0_published, SCALAR_INDEX).await).contains(1));
        assert_eq!(
            coverage(&segments(&v0_published, SCALAR_INDEX).await),
            compacted
        );
        let rewritten_id = srid_id(1, 3);
        let original = format!("value = {rewritten_id}");
        assert_srid_index_ids(&v0_published, IndexType::BTree, &original, &[rewritten_id]).await;
        assert_srid_index_ids(&v0_published, IndexType::BTree, "value = 555", &[]).await;
        assert_full_scan_parity(&v0_published).await;
    }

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
        let mut restored = write_srid_dataset(dir.as_str(), 4).await;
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
        let mut stale = updated
            .merge_existing_index_segments(vec![first, second])
            .await
            .unwrap();
        assert_eq!(stale.dataset_version, updated.version_id());
        // Keep exercising source validation for merges from older writers.
        stale.dataset_version = restored.version_id();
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
        let rewritten_id = srid_id(1, 3);
        let moved_id = srid_id(2, 3);
        for (filter, expected) in [
            (format!("value = {rewritten_id}"), vec![rewritten_id]),
            ("value = 555".to_string(), vec![]),
            (format!("value = {moved_id}"), vec![moved_id]),
        ] {
            assert_srid_index_ids(&published, index_type, &filter, &expected).await;
        }
    }

    async fn assert_srid_index_ids(
        dataset: &Dataset,
        index_type: IndexType,
        filter: &str,
        expected: &[i32],
    ) {
        let index_in_plan = format!("@{SCALAR_INDEX}({index_type:?})");
        for use_index in [false, true] {
            let mut scan = dataset.scan();
            scan.filter(filter)
                .unwrap()
                .project(&["id"])
                .unwrap()
                .use_scalar_index(use_index);
            if use_index {
                let plan = scan.explain_plan(false).await.unwrap();
                assert!(plan.contains(&index_in_plan), "{plan}");
            }
            let batch = scan.try_into_batch().await.unwrap();
            let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
            ids.sort_unstable();
            assert_eq!(ids, expected);
        }
    }

    /// A historical merge can carry its oldest input's version with values written
    /// after it. Merged again on that version, it must not be certified as
    /// built there: a restore to that version would then serve the newer values.
    #[rstest::rstest]
    #[case::without_record(true)]
    #[case::with_record(false)]
    #[tokio::test]
    async fn test_remerge_on_oldest_input_version_is_not_certified(#[case] delete_record: bool) {
        let dir = TempStrDir::default();
        let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let first = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let base = dataset.clone();
        let mut later = rewrite_values(dataset, dir.as_str(), 1, &[3], &[Some(555)]).await;
        let new = CreateIndexBuilder::new(&mut later, &["value"], IndexType::BTree, &params)
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        let mut merged = later
            .merge_existing_index_segments(vec![first, new])
            .await
            .unwrap();
        assert_eq!(merged.dataset_version, later.version_id());
        // Simulate a historical merge with or without a record of its actual build.
        merged.dataset_version = base.version_id();
        if delete_record {
            remove_staged_coverage_receipt(&later, &merged).await;
        }

        let remerged = base
            .merge_existing_index_segments(vec![merged])
            .await
            .unwrap();
        let mut restored = base.clone();
        restored.restore().await.unwrap();
        match restored
            .commit_existing_index_segments(SCALAR_INDEX, "value", vec![remerged])
            .await
        {
            Err(error) => assert!(error.to_string().contains("unverified coverage"), "{error}"),
            Ok(()) => {
                assert_eq!(ids_where(&restored, "value = 53").await, vec![53]);
                assert!(ids_where(&restored, "value = 555").await.is_empty());
            }
        }
    }

    #[rstest::rstest]
    #[case::public_commit(false)]
    #[case::raw_rebase_after_cleanup(true)]
    #[tokio::test]
    async fn test_historical_btree_coverage_needs_its_build_snapshot(
        #[case] raw_rebase_after_cleanup: bool,
    ) {
        use crate::dataset::cleanup::CleanupPolicyBuilder;
        use crate::dataset::write::CommitBuilder;

        let dir = TempStrDir::default();
        let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let first = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let old = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        let base = dataset.clone();
        let mut later = rewrite_values(dataset, dir.as_str(), 1, &[3], &[Some(555)]).await;

        // This transaction starts after the write, so rebase never checks it.
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(later.clone()))
            .execute(
                TransactionBuilder::new(
                    later.version_id(),
                    Operation::CreateIndex {
                        new_indices: vec![old],
                        removed_indices: vec![],
                    },
                )
                .build(),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("unverified coverage"), "{error}");

        let new = CreateIndexBuilder::new(&mut later, &["value"], IndexType::BTree, &params)
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        let mut merged = later
            .merge_existing_index_segments(vec![first, new])
            .await
            .unwrap();
        assert_eq!(merged.dataset_version, later.version_id());
        // Reproduce a historical writer that stamped the oldest source version.
        merged.dataset_version = base.version_id();
        assert_eq!(
            merged.fragment_bitmap,
            Some(RoaringBitmap::from_iter([0, 1]))
        );
        // Older writers did not record the merge's build snapshot.
        let proof = later
            .indice_files_dir(&merged)
            .unwrap()
            .join(merged.uuid.to_string())
            .join(super::super::provenance::STAGED_COVERAGE_FILE);
        later
            .storage_for_index(&merged)
            .await
            .unwrap()
            .delete(&proof)
            .await
            .unwrap();

        let mut restored = base;
        restored.restore().await.unwrap();
        if raw_rebase_after_cleanup {
            let build_version = merged.dataset_version;
            restored
                .tags()
                .create("build", build_version)
                .await
                .unwrap();
            let restore_version = restored.version_id();
            let latest = CommitBuilder::new(dir.as_str())
                .execute(
                    TransactionBuilder::new(
                        restore_version,
                        Operation::ReserveFragments { num_fragments: 1 },
                    )
                    .build(),
                )
                .await
                .unwrap();
            let rewrite_version = later.version_id();
            let removed = latest
                .cleanup(
                    CleanupPolicyBuilder::default()
                        .versions(vec![rewrite_version, restore_version])
                        .unwrap()
                        .build(),
                )
                .execute()
                .await
                .unwrap();
            assert_eq!(removed.old_versions, 2);
            let fresh = Dataset::open(dir.as_str()).await.unwrap();
            assert!(fresh.checkout_version(build_version).await.is_ok());
            assert!(fresh.checkout_version(rewrite_version).await.is_err());
            assert!(fresh.checkout_version(restore_version).await.is_err());
            assert_eq!(ids_where(&fresh, "value = 53").await, vec![53]);
            let result = CommitBuilder::new(Arc::new(fresh))
                .execute(
                    TransactionBuilder::new(
                        build_version,
                        Operation::CreateIndex {
                            new_indices: vec![merged],
                            removed_indices: vec![],
                        },
                    )
                    .build(),
                )
                .await;
            match result {
                Err(error) => {
                    assert!(matches!(error, Error::InvalidInput { .. }));
                    assert!(error.to_string().contains("unverified coverage"), "{error}");
                }
                Ok(indexed) => {
                    assert_eq!(ids_where(&indexed, "value = 53").await, vec![53]);
                    assert!(ids_where(&indexed, "value = 555").await.is_empty());
                }
            }
            return;
        }
        restored
            .commit_existing_index_segments(SCALAR_INDEX, "value", vec![merged])
            .await
            .unwrap();
        assert_eq!(
            coverage(&segments(&restored, SCALAR_INDEX).await),
            RoaringBitmap::from_iter([0])
        );
        assert_eq!(ids_where(&restored, "value = 53").await, vec![53]);
        assert!(ids_where(&restored, "value = 555").await.is_empty());
    }

    #[rstest::rstest]
    #[case::receipt_present(false)]
    #[case::receipt_missing(true)]
    #[tokio::test]
    async fn test_v0_staged_btree_does_not_claim_restored_values(#[case] remove_receipt: bool) {
        let dir = TempStrDir::default();
        let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("sibling".into()),
                &params,
                false,
            )
            .await
            .unwrap();
        let first = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let mut restored = dataset.clone();
        let mut later = rewrite_values(dataset, dir.as_str(), 1, &[3], &[Some(555)]).await;
        let second = CreateIndexBuilder::new(&mut later, &["value"], IndexType::BTree, &params)
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        let merged = later
            .merge_existing_index_segments(vec![first, second])
            .await
            .unwrap();
        let uuid = merged.uuid;
        assert_eq!(merged.dataset_version, later.version_id());
        if remove_receipt {
            let receipt = later
                .indice_files_dir(&merged)
                .unwrap()
                .join(uuid.to_string())
                .join(super::super::provenance::STAGED_COVERAGE_FILE);
            later
                .storage_for_index(&merged)
                .await
                .unwrap()
                .delete(&receipt)
                .await
                .unwrap();
        }

        restored.restore().await.unwrap();
        compact_files(
            &mut restored,
            CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let reuse = restored
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .unwrap();
        let mut destinations = RoaringBitmap::from_iter([0, 1]);
        reuse.remap_fragment_bitmap(&mut destinations).unwrap();
        assert_eq!(destinations.len(), 1);
        assert_eq!(&destinations, restored.fragment_bitmap().as_ref());

        restored
            .commit_existing_index_segments(SCALAR_INDEX, "value", vec![merged])
            .await
            .unwrap();
        assert!(
            segments(&restored, SCALAR_INDEX)
                .await
                .iter()
                .filter(|segment| segment.uuid == uuid)
                .all(|segment| segment
                    .fragment_bitmap
                    .as_ref()
                    .is_none_or(|bitmap| bitmap.is_disjoint(&destinations)))
        );
        for (filter, expected) in [("value = 53", &[53][..]), ("value = 555", &[][..])] {
            let mut scan = restored.scan();
            scan.use_scalar_index(false)
                .filter(filter)
                .unwrap()
                .project(&["id"])
                .unwrap();
            let flat = scan.try_into_batch().await.unwrap();
            assert_eq!(
                flat["id"].as_primitive::<Int32Type>().values().as_ref(),
                expected
            );
            assert_eq!(ids_where(&restored, filter).await, expected);
        }
    }

    #[tokio::test]
    async fn test_v0_staged_publication_checks_coverage_again_after_concurrent_trim() {
        use crate::dataset::index::frag_reuse::cleanup_frag_reuse_index;
        use crate::index::api::IntoIndexSegment;

        let dir = TempStrDir::default();
        let mut current = write_dataset(dir.as_str(), 100, 50).await;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        current
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("sibling".into()),
                &params,
                false,
            )
            .await
            .unwrap();
        let staged = CreateIndexBuilder::new(&mut current, &["value"], IndexType::BTree, &params)
            .execute_uncommitted()
            .await
            .unwrap();
        compact_files(
            &mut current,
            CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let mut stale = current.clone();
        let (transaction, requires_unchanged_snapshot) =
            super::super::lifecycle::decide_segment_commit(
                &stale,
                SCALAR_INDEX,
                "value",
                vec![staged.clone().into_index_segment().unwrap()],
            )
            .await
            .unwrap();
        let Operation::CreateIndex { new_indices, .. } = transaction.operation else {
            panic!("expected a staged index commit");
        };
        assert!(requires_unchanged_snapshot);
        assert_eq!(new_indices[0].fragment_bitmap, staged.fragment_bitmap);

        current.drop_index("sibling").await.unwrap();
        cleanup_frag_reuse_index(&mut current).await.unwrap();
        let trimmed = current
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .unwrap();
        assert!(trimmed.details.versions.is_empty());
        stale
            .commit_existing_index_segments(SCALAR_INDEX, "value", vec![staged])
            .await
            .unwrap();
        assert!(stale.version_id() > current.version_id());
        assert!(coverage(&segments(&stale, SCALAR_INDEX).await).is_empty());
        assert_eq!(ids_where(&stale, "value = 53").await, vec![53]);
    }

    async fn overlay_value(dataset: &Dataset) -> Dataset {
        use crate::dataset::transaction::Transaction;
        use crate::dataset::write::CommitBuilder;
        use lance_core::{ROW_ADDR, utils::address::RowAddress};

        let value_field = dataset.schema().field("value").unwrap().id;
        let fragment = dataset.get_fragment(1).unwrap();
        let mut writer = fragment
            .write_overlay(&dataset.schema().project_by_ids(&[value_field], true))
            .await
            .unwrap();
        let overlay = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(ROW_ADDR, DataType::UInt64, true),
                Field::new("value", DataType::Int32, true),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![u64::from(
                    RowAddress::new_from_parts(1, 3),
                )])),
                Arc::new(Int32Array::from(vec![999])),
            ],
        )
        .unwrap();
        writer.write_batch(&overlay).await.unwrap();
        let group = writer.finish().await.unwrap().unwrap();
        CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new_from_version(
                dataset.version_id(),
                Operation::DataOverlay {
                    groups: vec![group],
                },
            ))
            .await
            .unwrap()
    }

    enum StagedBuild {
        BeforeOverlay,
        AfterOverlay,
        Merge,
    }

    #[rstest::rstest]
    #[case::pre_overlay_entries(StagedBuild::BeforeOverlay)]
    #[case::build_indexes_overlay_values(StagedBuild::AfterOverlay)]
    #[case::merge_refreshes_overlay_values(StagedBuild::Merge)]
    #[tokio::test]
    async fn test_v0_staged_btree_coverage_after_overlay_is_folded(#[case] build: StagedBuild) {
        let dir = TempStrDir::default();
        let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        for (column, name) in [("id", "sibling"), ("value", SCALAR_INDEX)] {
            dataset
                .create_index(
                    &[column],
                    IndexType::BTree,
                    Some(name.into()),
                    &params,
                    false,
                )
                .await
                .unwrap();
        }
        let mut current = overlay_value(&dataset).await;
        let staged = match build {
            StagedBuild::BeforeOverlay => {
                // Historical merges could copy old entries while recording a
                // receipt for the newer snapshot on which they ran.
                let staged =
                    CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
                        .execute_uncommitted()
                        .await
                        .unwrap();
                super::super::provenance::record_written_coverage(&current, &staged)
                    .await
                    .unwrap();
                staged
            }
            StagedBuild::AfterOverlay => {
                CreateIndexBuilder::new(&mut current, &["value"], IndexType::BTree, &params)
                    .execute_uncommitted()
                    .await
                    .unwrap()
            }
            StagedBuild::Merge => {
                let registered = segments(&current, SCALAR_INDEX).await;
                assert_eq!(coverage(&registered), RoaringBitmap::from_iter([0, 1]));
                current
                    .merge_existing_index_segments(registered)
                    .await
                    .unwrap()
            }
        };
        let refreshed = !matches!(build, StagedBuild::BeforeOverlay);
        assert_eq!(staged.dataset_version == current.version_id(), refreshed);
        assert_eq!(
            staged.fragment_bitmap,
            Some(RoaringBitmap::from_iter([0, 1]))
        );

        compact_files(
            &mut current,
            CompactionOptions {
                defer_index_remap: true,
                max_overlays_per_fragment: Some(0),
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(
            current
                .fragments()
                .iter()
                .all(|fragment| fragment.overlays.is_empty())
        );
        let mut destination = RoaringBitmap::from_iter([0, 1]);
        current
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .unwrap()
            .remap_fragment_bitmap(&mut destination)
            .unwrap();
        assert_eq!(destination.len(), 1);
        assert_eq!(&destination, current.fragment_bitmap().as_ref());
        current.drop_index(SCALAR_INDEX).await.unwrap();
        current
            .commit_existing_index_segments(SCALAR_INDEX, "value", vec![staged])
            .await
            .unwrap();

        for (filter, expected) in [("value = 53", &[][..]), ("value = 999", &[53][..])] {
            let mut scan = current.scan();
            scan.use_scalar_index(false)
                .filter(filter)
                .unwrap()
                .project(&["id"])
                .unwrap();
            let flat = scan.try_into_batch().await.unwrap();
            assert_eq!(
                flat["id"].as_primitive::<Int32Type>().values().as_ref(),
                expected
            );
            assert_eq!(ids_where(&current, filter).await, expected, "{filter}");
        }
        let expected = if refreshed {
            destination
        } else {
            RoaringBitmap::new()
        };
        assert_eq!(coverage(&segments(&current, SCALAR_INDEX).await), expected);
    }

    #[rstest::rstest]
    #[case::removes_overlay(false)]
    #[case::restores_older_overlay(true)]
    #[tokio::test]
    async fn test_rebased_btree_withdraws_overlay_changed_by_cleaned_restore(
        #[case] restore_older_overlay: bool,
    ) {
        use crate::dataset::cleanup::{CleanupPolicyBuilder, cleanup_old_versions};
        use crate::dataset::transaction::Transaction;
        use crate::dataset::write::CommitBuilder;

        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let base = write_dataset(uri, 100, 50).await;
        let overlaid = overlay_value(&base).await;
        let (mut build, mut restored, build_value, restored_value) = if restore_older_overlay {
            let mut build = base;
            build.restore().await.unwrap();
            (build, overlaid, 53, 999)
        } else {
            (overlaid, base, 999, 53)
        };
        let build_filter = format!("value = {build_value}");
        let restored_filter = format!("value = {restored_value}");
        assert_eq!(ids_where(&build, &build_filter).await, vec![53]);
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let mut staged = Vec::new();
        for field in ["value", "id"] {
            staged.push(
                CreateIndexBuilder::new(&mut build, &[field], IndexType::BTree, &params)
                    .name(format!("{field}_restore_idx"))
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }

        restored
            .tags()
            .create("restore_target", restored.version_id())
            .await
            .unwrap();
        build
            .tags()
            .create("build", build.version_id())
            .await
            .unwrap();
        restored.restore().await.unwrap();
        let restore_version = restored.version_id();
        let latest = CommitBuilder::new(uri)
            .execute(Transaction::new_from_version(
                restore_version,
                Operation::ReserveFragments { num_fragments: 1 },
            ))
            .await
            .unwrap();
        cleanup_old_versions(
            &latest,
            CleanupPolicyBuilder::default()
                .before_timestamp(chrono::Utc::now() + chrono::Duration::days(1))
                .error_if_tagged_old_versions(false)
                .build(),
        )
        .await
        .unwrap();
        let latest = Dataset::open(uri).await.unwrap();
        assert!(latest.checkout_version(restore_version).await.is_err());
        assert!(latest.checkout_version(build.version_id()).await.is_ok());
        assert_eq!(ids_where(&latest, &restored_filter).await, vec![53]);

        let indexed = CommitBuilder::new(Arc::new(latest))
            .execute(Transaction::new_from_version(
                build.version_id(),
                Operation::CreateIndex {
                    new_indices: staged,
                    removed_indices: vec![],
                },
            ))
            .await
            .unwrap();
        assert_eq!(ids_where(&indexed, &restored_filter).await, vec![53]);
        assert!(ids_where(&indexed, &build_filter).await.is_empty());
        assert_eq!(
            coverage(&segments(&indexed, "value_restore_idx").await),
            RoaringBitmap::from_iter([0])
        );
        assert_eq!(
            coverage(&segments(&indexed, "id_restore_idx").await),
            RoaringBitmap::from_iter([0, 1])
        );
    }

    #[rstest::rstest]
    #[case::restores_older_overlay(true)]
    #[case::commits_newer_overlay(false)]
    #[tokio::test]
    async fn test_btree_publication_from_latest_checks_overlay_watermark(
        #[case] restore_older_overlay: bool,
        #[values(false, true)] has_concurrent_append: bool,
    ) {
        use crate::dataset::transaction::Transaction;
        use crate::dataset::write::CommitBuilder;

        let dir = TempStrDir::default();
        let mut build = write_dataset(dir.as_str(), 100, 50).await;
        let older_overlay = if restore_older_overlay {
            let overlaid = overlay_value(&build).await;
            build.restore().await.unwrap();
            Some(overlaid)
        } else {
            None
        };
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let staged = CreateIndexBuilder::new(&mut build, &["value"], IndexType::BTree, &params)
            .name(SCALAR_INDEX.into())
            .execute_uncommitted()
            .await
            .unwrap();
        let latest = if let Some(mut overlaid) = older_overlay {
            overlaid.restore().await.unwrap();
            overlaid
        } else {
            overlay_value(&build).await
        };
        let read_version = latest.version_id();
        assert_eq!(ids_where(&latest, "value = 999").await, vec![53]);
        if has_concurrent_append {
            append(&mut latest.clone(), 50, 50).await;
        }

        // The transaction already read the overlay. An unrelated append
        // must not turn invalid coverage into a retryable conflict.
        let result = CommitBuilder::new(Arc::new(latest))
            .execute(Transaction::new_from_version(
                read_version,
                Operation::CreateIndex {
                    new_indices: vec![staged],
                    removed_indices: vec![],
                },
            ))
            .await;
        if restore_older_overlay {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("unverified coverage"), "{error}");
        } else {
            let indexed = result.unwrap();
            assert_eq!(ids_where(&indexed, "value = 999").await, vec![53]);
            assert!(ids_where(&indexed, "value = 53").await.is_empty());
            assert_eq!(
                coverage(&segments(&indexed, SCALAR_INDEX).await),
                RoaringBitmap::from_iter([0, 1])
            );
        }
    }

    /// A column rewrite takes the rewritten fragment out of the segment that
    /// covered it. The merge leaves that fragment's old zones and null rows
    /// out and indexes the fragment anew. A bounded optimize keeps the index
    /// in one task for that, since a split would keep them: in the task that
    /// folds the segment in alone, or in the segment left alone in its bin.
    #[rstest::rstest]
    #[case::unbounded(52, OptimizeOptions::merge(2))]
    #[case::segment_in_the_build_bin(
        52,
        OptimizeOptions::merge(2)
            .max_rows_per_task(Some(25))
            .max_rows_per_segment(Some(100))
    )]
    #[case::segment_alone_in_its_bin(150, OptimizeOptions::merge(2).max_rows_per_segment(Some(50)))]
    #[tokio::test]
    async fn test_bloom_filter_merge_after_a_column_rewrite(
        #[case] rewritten: i32,
        #[case] options: OptimizeOptions,
    ) {
        let test_dir = TempStrDir::default();
        let dataset = bloom_dataset(&test_dir, 0).await;
        assert!(value_is_null(rewritten));
        let mut dataset = rewrite_value(dataset, test_dir.as_str(), rewritten).await;
        let fragment_id = rewritten as u64 / 50;
        assert!(!coverage(&segments(&dataset, BLOOM_INDEX).await).contains(fragment_id as u32));
        let other_files = [
            data_files(&dataset, 0..fragment_id),
            data_files(&dataset, fragment_id + 1..4),
        ]
        .concat();

        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(task_groups(&plan), vec![(0, vec![fragment_id as u32])]);
        assert_eq!(plan.tasks[0].old_segments.len(), 2);
        read_paths(&dataset);
        dataset.optimize_indices(&options).await.unwrap();
        let paths = read_paths(&dataset);
        assert!(
            read_any(&paths, &data_files(&dataset, fragment_id..fragment_id + 1)),
            "{paths:?}"
        );
        assert!(!read_any(&paths, &other_files), "{paths:?}");
        let segments = segments(&dataset, BLOOM_INDEX).await;
        assert_eq!(segments.len(), 1);
        assert_eq!(coverage(&segments), *dataset.fragment_bitmap().as_ref());
        // One zone per fragment, so no old zone of the rewritten fragment is left.
        let index = dataset
            .open_scalar_index("value", &segments[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(index.statistics().unwrap()["num_blocks"], 4);
        assert_eq!(
            ids_where(&dataset, &format!("value = {}", rewritten * 100)).await,
            vec![rewritten]
        );
        let unchanged = (0..200)
            .filter(|id| *id != 1 && *id != rewritten)
            .collect::<Vec<_>>();
        assert_bloom_answers(&dataset, &unchanged).await;
    }

    /// A compaction that defers the index remap may move a rewritten
    /// fragment's rows, and the fragment reuse index then translates its old
    /// zones and null rows onto the new fragment. They keep a bounded optimize
    /// in one task all the same.
    #[tokio::test]
    async fn test_bloom_filter_merge_after_a_column_rewrite_and_a_deferred_compaction() {
        let test_dir = TempStrDir::default();
        let dataset = bloom_dataset(&test_dir, 0).await;
        let mut dataset = rewrite_value(dataset, test_dir.as_str(), 150).await;
        // The deletions make fragment 3 the only one to compact.
        dataset.delete("id >= 190").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 50,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            *dataset.fragment_bitmap().as_ref(),
            RoaringBitmap::from_iter([0, 1, 2, 4])
        );
        let frag_reuse_index = dataset
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .unwrap();
        assert!(!fragment_reuse_affects_segments(
            &frag_reuse_index,
            segments(&dataset, BLOOM_INDEX).await.iter()
        ));

        let options = OptimizeOptions::merge(2).max_rows_per_segment(Some(90));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(task_groups(&plan), vec![(0, vec![4])]);
        assert_eq!(plan.tasks[0].old_segments.len(), 2);
        dataset.optimize_indices(&options).await.unwrap();
        assert_eq!(ids_where(&dataset, "value = 15000").await, vec![150]);
        let unchanged = (0..190)
            .filter(|id| *id != 1 && *id != 150)
            .collect::<Vec<_>>();
        assert_bloom_answers(&dataset, &unchanged).await;
    }

    /// A column rewrite leaves zones outside the segment's coverage. Once
    /// that fragment is deleted, its zones no longer answer queries and do
    /// not keep a bounded optimize in one task.
    #[tokio::test]
    async fn test_bloom_filter_segments_split_with_zones_of_a_deleted_fragment() {
        let test_dir = TempStrDir::default();
        let dataset = bloom_dataset(&test_dir, 0).await;
        let mut dataset = rewrite_value(dataset, test_dir.as_str(), 150).await;
        dataset.delete("id >= 150").await.unwrap(); // fragment 3
        let updated = segments(&dataset, BLOOM_INDEX).await.pop().unwrap();
        assert_eq!(
            updated.fragment_bitmap,
            Some(RoaringBitmap::from_iter([2u32]))
        );
        // One zone per fragment, the deleted fragment 3 included.
        let index = dataset
            .open_scalar_index("value", &updated.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(index.statistics().unwrap()["num_blocks"], 2);

        append(&mut dataset, 50, 25).await; // fragments 4 and 5
        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(25));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(task_groups(&plan), vec![(0, vec![4]), (0, vec![5])]);
        assert_eq!(plan.merges[0].old_segments.len(), 2);
    }

    /// Only a rebuild catches up a pending compaction remap, so the segments it
    /// affects are rebuilt, in one task even when the optimize is bounded.
    #[tokio::test]
    async fn test_bloom_filter_segments_rebuild_under_a_pending_remap() {
        let test_dir = TempStrDir::default();
        let mut dataset = write_dataset(&test_dir, 100, 50).await;
        create_bloom_index(&mut dataset).await;
        append(&mut dataset, 100, 50).await;
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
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
        let frag_reuse_index = dataset
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .unwrap();
        let old = segments(&dataset, BLOOM_INDEX).await;
        assert_eq!(old.len(), 2);
        assert!(fragment_reuse_affects_segments(
            &frag_reuse_index,
            old.iter()
        ));
        let compacted_files = data_files(&dataset, 0..u64::MAX);

        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(25));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), 1);
        assert_eq!(plan.tasks[0].old_segments.len(), 2);
        read_paths(&dataset);
        let merged = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, merged, &options)
            .await
            .unwrap();
        assert!(read_any(&read_paths(&dataset), &compacted_files));
        let segments = segments(&dataset, BLOOM_INDEX).await;
        assert_eq!(segments.len(), 1);
        assert!(!fragment_reuse_affects_segments(
            &frag_reuse_index,
            segments.iter()
        ));
        assert_eq!(coverage(&segments), *dataset.fragment_bitmap().as_ref());
        assert_bloom_answers(&dataset, &(0..200).collect::<Vec<_>>()).await;
    }

    #[tokio::test]
    async fn test_split_bloom_filter_merges_shallow_clone_segments() {
        let test_dir = TempStrDir::default();
        let mut source = bloom_dataset(&format!("{}/source", test_dir.as_str()), 50).await;
        let version = source.manifest.version;
        let mut dataset = source
            .shallow_clone(&format!("{}/clone", test_dir.as_str()), version, None)
            .await
            .unwrap();
        let old = segments(&dataset, BLOOM_INDEX).await;
        assert!(
            old.iter().all(|segment| segment.base_id.is_some()),
            "{old:?}"
        );

        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(25));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(task_groups(&plan), vec![(0, vec![4]), (0, vec![5])]);
        assert_eq!(plan.merges[0].old_segments, old);
        let merged = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, merged, &options)
            .await
            .unwrap();
        let segments = segments(&dataset, BLOOM_INDEX).await;
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].base_id, None);
        assert_eq!(coverage(&segments), *dataset.fragment_bitmap().as_ref());
        let live = (0..250).filter(|id| *id != 1).collect::<Vec<_>>();
        assert_bloom_answers(&dataset, &live).await;
    }

    #[tokio::test]
    async fn test_bloom_filter_merge_after_a_stable_row_id_update() {
        let test_dir = TempStrDir::default();
        let batch = batch(0, 100);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            &test_dir,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..params(50)
            }),
        )
        .await
        .unwrap();
        create_bloom_index(&mut dataset).await;
        append(&mut dataset, 100, 50).await;
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let older = segments(&dataset, BLOOM_INDEX).await[0].uuid;
        let indexed_files = data_files(&dataset, 0..4);
        // The old copy of row 5 is deleted from fragment 0; the new one lands
        // in an unindexed fragment.
        let mut dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 5")
            .unwrap()
            .set("value", "1000")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();

        // Each old segment fills its own bin, so the older one is left as it
        // is: a rewrite could not drop the deleted copy from its zones.
        // Executing the bounded plan commits only the new fragment, and the
        // index still answers for every row with the deletion filtered out.
        let bounded = OptimizeOptions::merge(2).max_rows_per_segment(Some(100));
        let plan = plan_optimize_indices(&dataset, &bounded).await.unwrap();
        assert_eq!(plan.tasks.len(), 1);
        assert!(
            plan.merges
                .iter()
                .all(|merge| merge.old_segments.iter().all(|old| old.uuid != older)),
            "{plan:?}"
        );
        let merged = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, merged, &bounded)
            .await
            .unwrap();
        let merged_segments = segments(&dataset, BLOOM_INDEX).await;
        assert_eq!(merged_segments.len(), 3);
        assert!(merged_segments.iter().any(|segment| segment.uuid == older));
        assert_eq!(
            coverage(&merged_segments),
            *dataset.fragment_bitmap().as_ref()
        );
        assert_eq!(ids_where(&dataset, "value = 1000").await, vec![5]);
        assert!(ids_where(&dataset, "value = 5").await.is_empty());
        let unchanged = (0..200).filter(|id| *id != 5).collect::<Vec<_>>();
        assert_bloom_answers(&dataset, &unchanged).await;

        // With no unindexed fragment left, an unset merge count is append only,
        // so name all three segments: the merge absorbs the older segment too,
        // which covers the deletion, without reading its data.
        read_paths(&dataset);
        dataset
            .optimize_indices(&OptimizeOptions::merge(3))
            .await
            .unwrap();
        let paths = read_paths(&dataset);
        assert!(!read_any(&paths, &indexed_files), "{paths:?}");
        let segments = segments(&dataset, BLOOM_INDEX).await;
        assert_eq!(segments.len(), 1);
        assert_eq!(coverage(&segments), *dataset.fragment_bitmap().as_ref());
        assert_eq!(ids_where(&dataset, "value = 1000").await, vec![5]);
        assert_bloom_answers(&dataset, &unchanged).await;
    }

    #[rstest::rstest]
    #[case::seeded_single_build(4, None, 1)]
    #[case::seeded_multiple_builds(12, Some(16), 2)]
    #[tokio::test]
    async fn test_split_zonemap_merges_without_rescanning(
        #[case] appended_rows: usize,
        #[case] segment_limit: Option<u64>,
        #[case] expected_segments: usize,
    ) {
        let dir = TempStrDir::default();
        let mut dataset = write_dataset(dir.as_str(), 8, 4).await;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::json!({"rows_per_zone": 2, "use_seeds": true}));
        let mut staged = Vec::new();
        for fragment in dataset.get_fragments() {
            staged.push(
                CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::ZoneMap, &params)
                    .name(SCALAR_INDEX.to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(SCALAR_INDEX, "id", staged)
            .await
            .unwrap();
        let indexed_files = data_files(&dataset, 0..2);
        append(&mut dataset, appended_rows, 4).await;
        let options = OptimizeOptions::merge(2)
            .max_rows_per_task(Some(4))
            .max_rows_per_segment(segment_limit);
        read_paths(&dataset);
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), appended_rows / 4);
        assert_eq!(plan.merges.len(), expected_segments);
        if segment_limit.is_some() {
            // The first group folds two old segments and two Build results.
            // The last Build fills a separate output segment.
            assert_eq!(plan.merges[0].old_segments.len(), 2);
            assert!(plan.merges[1].old_segments.is_empty());
            assert_eq!(
                plan.tasks
                    .iter()
                    .filter(|task| task.group == plan.merges[0].group)
                    .count(),
                2
            );
            assert!(plan.tasks.iter().all(|task| task.old_segments.is_empty()));
        } else {
            assert_eq!(plan.tasks[0].old_segments.len(), 2);
            assert!(plan.merges[0].old_segments.is_empty());
        }
        let results = SEED_REUSE_REPORTS
            .scope(std::sync::Mutex::new(Vec::new()), async {
                let results = execute_plan(&dataset, &plan).await;
                SEED_REUSE_REPORTS.with(|reports| {
                    let reports = reports.lock().unwrap();
                    assert_eq!(reports.len(), plan.tasks.len());
                    for (report, fragment_id) in reports.iter().zip(2u64..) {
                        assert_eq!(report.reused_fragments, [fragment_id]);
                        assert_eq!(report.scanned_rows, 0);
                    }
                });
                results
            })
            .await;
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();
        let paths = read_paths(&dataset);
        assert!(!read_any(&paths, &indexed_files), "{paths:?}");

        let dataset = Dataset::open(dir.as_str()).await.unwrap();
        let merged = segments(&dataset, SCALAR_INDEX).await;
        assert_eq!(merged.len(), expected_segments);
        assert_eq!(coverage(&merged), **dataset.fragment_bitmap());
        assert!(merged.iter().all(|segment| segment.index_version == 1));
        if let Some(limit) = segment_limit {
            assert!(
                merged
                    .iter()
                    .all(|segment| segment.fragment_bitmap.as_ref().unwrap().len() * 4 <= limit)
            );
        }
        assert_scalar_query_matches_scan(&dataset, "id >= 3").await;
    }

    async fn assert_scalar_query_matches_scan(dataset: &Dataset, predicate: &str) -> Vec<i32> {
        let scan_ids = async |use_index: bool| {
            let mut scan = dataset.scan();
            scan.project(&["id"])
                .unwrap()
                .filter(predicate)
                .unwrap()
                .use_scalar_index(use_index);
            if use_index {
                assert!(
                    scan.explain_plan(false)
                        .await
                        .unwrap()
                        .contains("ScalarIndexQuery")
                );
            }
            let batch = scan.try_into_batch().await.unwrap();
            let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
            ids.sort_unstable();
            ids
        };
        let indexed = scan_ids(true).await;
        assert_eq!(indexed, scan_ids(false).await, "{predicate}");
        indexed
    }

    const VALUE_ZONES: &str = "value_zones";

    /// Fragments 0 and 1 have separate segments. Fragment 2 predates seed
    /// collection, while fragment 3 was appended with the index in place.
    async fn zonemap_refresh_dataset(uri: &str, stable_ids: bool) -> Dataset {
        let first = batch(0, 12);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(first.clone())], first.schema()),
            uri,
            Some(WriteParams {
                enable_stable_row_ids: stable_ids,
                ..params(4)
            }),
        )
        .await
        .unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::json!({"rows_per_zone": 4, "use_seeds": true}));
        let mut staged = Vec::new();
        for id in [0, 1] {
            staged.push(
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                    .name(VALUE_ZONES.to_string())
                    .fragments(vec![id])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(VALUE_ZONES, "value", staged)
            .await
            .unwrap();
        append(&mut dataset, 4, 4).await;
        dataset
    }

    #[rstest::rstest]
    #[case::unsplit(false, None)]
    #[case::split_stable_ids(true, Some(4))]
    #[tokio::test]
    async fn test_zonemap_refresh_excludes_concurrent_append(
        #[case] stable_ids: bool,
        #[case] task_rows: Option<u64>,
    ) {
        let dir = TempStrDir::default();
        let mut dataset = zonemap_refresh_dataset(dir.as_str(), stable_ids).await;
        let options = OptimizeOptions::merge(2).max_rows_per_task(task_rows);
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        let results = execute_plan(&dataset, &plan).await;
        let mut writer = dataset.clone();
        append(&mut writer, 4, 4).await;
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();

        let mut latest = Dataset::open(dir.as_str()).await.unwrap();
        let committed = segments(&latest, VALUE_ZONES).await;
        assert_eq!(committed.len(), 1);
        assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..4));
        assert_eq!(
            latest
                .statistics()
                .column_value_range("value")
                .await
                .unwrap(),
            None
        );
        assert_eq!(ids_where(&latest, "value = 19").await, [19]);
        assert_scalar_query_matches_scan(&latest, "value IS NULL").await;

        let retry = OptimizeOptions::append().max_rows_per_task(Some(4));
        let plan = plan_optimize_indices(&latest, &retry).await.unwrap();
        assert_eq!(task_groups(&plan), [(0, vec![4])]);
        latest.optimize_indices(&retry).await.unwrap();
        let refreshed = segments(&latest, VALUE_ZONES).await;
        assert_eq!(refreshed.len(), 2);
        assert_eq!(coverage(&refreshed), RoaringBitmap::from_iter(0..5));
        assert!(refreshed.iter().any(|s| s.uuid == committed[0].uuid));
        assert!(
            refreshed
                .iter()
                .any(|s| { s.fragment_bitmap.as_ref() == Some(&RoaringBitmap::from_iter([4])) })
        );
        assert_eq!(
            latest
                .statistics()
                .column_value_range("value")
                .await
                .unwrap(),
            Some((ScalarValue::Int32(Some(0)), ScalarValue::Int32(Some(19))))
        );
        assert_scalar_query_matches_scan(&latest, "value >= 12").await;
    }

    #[tokio::test]
    async fn test_zonemap_refresh_after_concurrent_delete() {
        let dir = TempStrDir::default();
        let mut dataset = zonemap_refresh_dataset(dir.as_str(), true).await;
        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(4));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        let results = execute_plan(&dataset, &plan).await;
        let mut writer = dataset.clone();
        // Retire a whole fragment, a null in the scanned fragment and the
        // maximum in the seeded one. Physical bounds can remain conservative.
        writer
            .delete("id BETWEEN 4 AND 7 OR id IN (10, 15)")
            .await
            .unwrap();
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();

        let latest = Dataset::open(dir.as_str()).await.unwrap();
        let live = RoaringBitmap::from_iter([0, 2, 3]);
        assert_eq!(**latest.fragment_bitmap(), live);
        assert_eq!(
            coverage(&segments(&latest, VALUE_ZONES).await) & &live,
            live
        );
        assert_eq!(ids_where(&latest, "value IS NULL").await, [3]);
        assert_eq!(ids_where(&latest, "value >= 14").await, [14]);
        let range = latest
            .statistics()
            .column_value_range("value")
            .await
            .unwrap();
        assert!(
            matches!(
                range,
                Some((ScalarValue::Int32(Some(min)), ScalarValue::Int32(Some(max))))
                    if min <= 0 && max >= 14
            ),
            "{range:?}"
        );
        for predicate in ["value IS NULL", "value >= 4"] {
            assert_scalar_query_matches_scan(&latest, predicate).await;
        }
    }

    #[rstest::rstest]
    #[case::previously_indexed(0, 3)]
    #[case::newly_scanned(2, 2)]
    #[tokio::test]
    async fn test_zonemap_refresh_with_concurrent_column_rewrite(
        #[case] fragment: u64,
        #[case] offset: u64,
    ) {
        let dir = TempStrDir::default();
        let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
        // Both indices must publish coverage for the rewritten fragment in the
        // same transaction, even though only one column changes.
        CreateIndexBuilder::new(
            &mut dataset,
            &["id"],
            IndexType::ZoneMap,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        )
        .name(SCALAR_INDEX.to_string())
        .fragments(vec![0])
        .await
        .unwrap();
        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(4));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        let results = execute_plan(&dataset, &plan).await;
        assert_eq!(
            results
                .iter()
                .map(|r| r.segment.name.as_str())
                .sorted()
                .collect_vec(),
            [SCALAR_INDEX, VALUE_ZONES]
        );

        // Replace a null with a value outside every old zone's range.
        // Publish from the updated handle, keeping the plan's read version.
        let mut dataset =
            rewrite_values(dataset, dir.as_str(), fragment, &[offset], &[Some(1000)]).await;
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();

        let mut latest = Dataset::open(dir.as_str()).await.unwrap();
        let all = RoaringBitmap::from_iter(0..4);
        let mut expected = all.clone();
        expected.remove(fragment as u32);
        assert_eq!(coverage(&segments(&latest, VALUE_ZONES).await), expected);
        assert_eq!(coverage(&segments(&latest, SCALAR_INDEX).await), all);
        assert_eq!(
            latest
                .statistics()
                .column_value_range("value")
                .await
                .unwrap(),
            None
        );
        let id = (4 * fragment + offset) as i32;
        assert_eq!(ids_where(&latest, "value = 1000").await, [id]);
        assert_scalar_query_matches_scan(&latest, &format!("id = {id}")).await;
        assert_scalar_query_matches_scan(&latest, "value IS NULL").await;

        latest.optimize_indices(&options).await.unwrap();
        let latest = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(coverage(&segments(&latest, VALUE_ZONES).await), all);
        assert_eq!(
            latest
                .statistics()
                .column_value_range("value")
                .await
                .unwrap(),
            Some((ScalarValue::Int32(Some(0)), ScalarValue::Int32(Some(1000))))
        );
        assert_scalar_query_matches_scan(&latest, "value = 1000").await;
        assert_scalar_query_matches_scan(&latest, "value IS NULL").await;
    }

    #[rstest::rstest]
    #[case::append_after_drop(0, false)]
    #[case::merge_after_drop(2, false)]
    #[case::append_after_recreate(0, true)]
    #[case::merge_after_recreate(2, true)]
    #[tokio::test]
    async fn test_zonemap_refresh_conflicts_with_index_drop(
        #[case] merge_count: usize,
        #[case] recreate: bool,
    ) {
        let dir = TempStrDir::default();
        let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
        let options = OptimizeOptions::merge(merge_count);
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        let results = execute_plan(&dataset, &plan).await;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].replaces.len(), merge_count);

        let mut writer = dataset.clone();
        writer.drop_index(VALUE_ZONES).await.unwrap();
        if recreate {
            // Same name, different field and zone boundaries.
            writer
                .create_index(
                    &["id"],
                    IndexType::ZoneMap,
                    Some(VALUE_ZONES.into()),
                    &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
                        .with_params(&serde_json::json!({"rows_per_zone": 2})),
                    false,
                )
                .await
                .unwrap();
        }
        // Compare persisted metadata on both sides: the manifest stores
        // creation timestamps at millisecond precision.
        let before = Dataset::open(dir.as_str()).await.unwrap();
        let expected = segments(&before, VALUE_ZONES).await;
        assert_eq!(expected.len(), usize::from(recreate));
        // A restarted driver may already see the new index. The results
        // still belong to the version from which the workers built them.
        if recreate {
            dataset = before;
        }
        let error = commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(
            error
                .to_string()
                .contains("concurrent transaction CreateIndex"),
            "{error}"
        );

        let latest = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(latest.version_id(), writer.version_id());
        assert_eq!(segments(&latest, VALUE_ZONES).await, expected);
        assert_eq!(
            latest
                .statistics()
                .column_value_range("value")
                .await
                .unwrap(),
            None
        );
        if recreate {
            assert_scalar_query_matches_scan(&latest, "id = 10").await;
        }
    }

    #[rstest::rstest]
    #[case::rename(true)]
    #[case::drop(false)]
    #[tokio::test]
    async fn test_zonemap_refresh_follows_field_identity(#[case] rename: bool) {
        let dir = TempStrDir::default();
        let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
        let field_id = dataset.schema().field("value").unwrap().id;
        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(4));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        let results = execute_plan(&dataset, &plan).await;
        let mut writer = dataset.clone();
        if rename {
            writer
                .alter_columns(&[ColumnAlteration::new("value".into()).rename("renamed".into())])
                .await
                .unwrap();
        } else {
            writer.drop_columns(&["value"]).await.unwrap();
        }
        // The old name now denotes a field whose range is disjoint from the old one.
        writer
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("value".into(), "id + 100".into())]),
                Some(vec!["id".into()]),
                None,
            )
            .await
            .unwrap();
        assert_ne!(writer.schema().field("value").unwrap().id, field_id);

        let committed = commit_optimize_indices(&mut dataset, results, &options).await;
        let latest = Dataset::open(dir.as_str()).await.unwrap();
        let indices = segments(&latest, VALUE_ZONES).await;
        if rename {
            committed.unwrap();
            assert_eq!(indices.len(), 1);
            assert_eq!(indices[0].keyed_field(), Some(field_id));
            assert_eq!(coverage(&indices), RoaringBitmap::from_iter(0..4));
            assert_scalar_query_matches_scan(&latest, "renamed IS NULL").await;
        } else {
            let error = committed.unwrap_err();
            assert!(
                matches!(error, Error::RetryableCommitConflict { .. }),
                "{error}"
            );
            assert!(
                error.to_string().contains("concurrent transaction Project"),
                "{error}"
            );
            assert_eq!(latest.version_id(), writer.version_id());
            assert!(indices.is_empty());
        }
        assert_eq!(
            latest
                .statistics()
                .column_value_range("value")
                .await
                .unwrap(),
            None
        );
        assert_eq!(ids_where(&latest, "value = 110").await, [10]);
    }

    #[tokio::test]
    async fn test_zonemap_refresh_replans_after_fragment_rewrite() {
        let dir = TempStrDir::default();
        let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
        let options = OptimizeOptions::append().max_rows_per_task(Some(4));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        let results = execute_plan(&dataset, &plan).await;
        let mut writer = dataset.clone();
        compact_files(
            &mut writer,
            CompactionOptions {
                target_rows_per_fragment: 8,
                defer_index_remap: false,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(writer.get_fragment(2).is_none());
        assert!(writer.get_fragment(3).is_none());
        let error = commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(
            error.to_string().contains("concurrent transaction Rewrite"),
            "{error}"
        );

        let mut latest = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(latest.version_id(), writer.version_id());
        latest.optimize_indices(&options).await.unwrap();
        let indexed = coverage(&segments(&latest, VALUE_ZONES).await);
        assert_eq!(indexed, **latest.fragment_bitmap());
        assert_scalar_query_matches_scan(&latest, "value IS NULL").await;
        assert_scalar_query_matches_scan(&latest, "value >= 8").await;
    }

    #[tokio::test]
    async fn test_zonemap_refresh_retries_only_unpublished_fragments() {
        let dir = TempStrDir::default();
        let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
        let options = OptimizeOptions::append().max_rows_per_segment(Some(4));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(task_groups(&plan), [(0, vec![2]), (1, vec![3])]);

        // Lose a worker result, then retry the plan and stop before publication.
        let abandoned = plan.tasks[0].execute(&dataset).await.unwrap().unwrap();
        let results = SEED_REUSE_REPORTS
            .scope(std::sync::Mutex::new(Vec::new()), async {
                let results = execute_plan(&dataset, &plan).await;
                SEED_REUSE_REPORTS.with(|reports| {
                    let reports = reports.lock().unwrap();
                    assert_eq!(reports.len(), 2);
                    assert_eq!(reports[0].scanned_fragments, [2]);
                    assert_eq!(reports[1].reused_fragments, [3]);
                    assert_eq!(reports[1].scanned_rows, 0);
                });
                results
            })
            .await;
        assert_eq!(results.len(), 2);
        let before = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(before.version_id(), plan.read_version);
        assert_eq!(
            coverage(&segments(&before, VALUE_ZONES).await),
            RoaringBitmap::from_iter([0, 1])
        );

        // Only the first group reaches the driver. Recover from a lost commit
        // response by planning against the published manifest.
        commit_optimize_indices(&mut dataset, vec![results[0].clone()], &options)
            .await
            .unwrap();
        let mut latest = Dataset::open(dir.as_str()).await.unwrap();
        let committed = segments(&latest, VALUE_ZONES).await;
        assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..3));
        assert!(committed.iter().all(|s| s.uuid != abandoned.segment.uuid));
        assert_eq!(
            latest
                .statistics()
                .column_value_range("value")
                .await
                .unwrap(),
            None
        );
        assert_scalar_query_matches_scan(&latest, "value >= 8").await;
        let retry = plan_optimize_indices(&latest, &options).await.unwrap();
        assert_eq!(task_groups(&retry), [(0, vec![3])]);
        let remaining = execute_plan(&latest, &retry).await;

        let mixed = vec![results[0].clone(), remaining[0].clone()];
        let error = commit_optimize_indices(&mut latest, mixed, &options)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("different dataset versions"),
            "{error}"
        );
        assert_eq!(
            Dataset::open(dir.as_str()).await.unwrap().version_id(),
            retry.read_version
        );

        commit_optimize_indices(&mut latest, remaining, &options)
            .await
            .unwrap();
        let latest = Dataset::open(dir.as_str()).await.unwrap();
        let committed = segments(&latest, VALUE_ZONES).await;
        assert_eq!(committed.len(), 4);
        assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..4));
        assert!(
            committed
                .iter()
                .all(|s| s.fragment_bitmap.as_ref().unwrap().len() == 1)
        );
        let zones = latest
            .statistics()
            .zone_statistics(VALUE_ZONES)
            .await
            .unwrap();
        // Each segment owns one four-row zone. Check its bounds and nulls
        // together so swapped statistics cannot pass as matching totals.
        let fragment = zones["fragment_id"].as_primitive::<UInt64Type>();
        let start = zones["zone_start"].as_primitive::<UInt64Type>();
        let length = zones["zone_length"].as_primitive::<UInt64Type>();
        let nulls = zones["null_count"].as_primitive::<UInt32Type>();
        let min = zones["min"].as_primitive::<Int32Type>();
        let max = zones["max"].as_primitive::<Int32Type>();
        let stats = itertools::izip!(0..zones.num_rows(), min, max)
            .map(|(i, min, max)| {
                assert_eq!((start.value(i), length.value(i)), (0, 4));
                (fragment.value(i), min, max, nulls.value(i))
            })
            .sorted_unstable()
            .collect_vec();
        assert_eq!(
            stats,
            [
                (0, Some(0), Some(2), 1),
                (1, Some(4), Some(7), 0),
                (2, Some(8), Some(11), 1),
                (3, Some(12), Some(15), 0),
            ]
        );
        assert_scalar_query_matches_scan(&latest, "value IS NULL").await;
        let done = plan_optimize_indices(&latest, &options).await.unwrap();
        assert!(done.tasks.is_empty() && done.merges.is_empty());
    }

    #[rstest::rstest]
    #[case::below(4, false)]
    #[case::at(3, true)]
    #[case::above(2, true)]
    #[tokio::test]
    async fn test_zonemap_maintenance_after_append(
        #[case] threshold: usize,
        #[case] expected: bool,
    ) {
        let dir = TempStrDir::default();
        let mut original = zonemap_refresh_dataset(dir.as_str(), false).await;
        original
            .update_config([
                ("lance.auto_cleanup.interval", "1"),
                ("lance.auto_cleanup.older_than", "0ms"),
            ])
            .await
            .unwrap();
        let policy = ZoneMapMaintenance::new(threshold, 8, 64).unwrap();
        let session = Arc::new(Session::default().with_zone_map_maintenance(policy));
        let mut dataset = DatasetBuilder::from_uri(dir.as_str())
            .with_session(session)
            .load()
            .await
            .unwrap();
        let data = batch(16, 4);
        SEED_REUSE_REPORTS
            .scope(std::sync::Mutex::new(Vec::new()), async {
                dataset
                    .append(
                        RecordBatchIterator::new([Ok(data.clone())], data.schema()),
                        Some(WriteParams {
                            skip_auto_cleanup: true,
                            ..params(4)
                        }),
                    )
                    .await
                    .unwrap();
                SEED_REUSE_REPORTS.with(|reports| {
                    let reports = reports.lock().unwrap();
                    assert_eq!(reports.len(), usize::from(expected));
                    if expected {
                        assert_eq!(reports[0].scanned_fragments, [2]);
                        assert_eq!(reports[0].reused_fragments, [3, 4]);
                    }
                });
            })
            .await;
        // Appending still returns the data commit, even if a later index
        // commit has already landed.
        assert_eq!(dataset.version_id(), original.version_id() + 1);
        read_paths(&dataset);
        assert_eq!(
            dataset
                .statistics()
                .column_value_range("value")
                .await
                .unwrap(),
            None
        );
        let reads = read_paths(&dataset);
        assert!(!read_any(&reads, &data_files(&dataset, 0..5)), "{reads:?}");
        let mut latest = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(
            latest.version_id(),
            dataset.version_id() + u64::from(expected)
        );
        // The implicit index commit must not clean up versions the caller
        // asked to retain, including the snapshot just returned by append.
        let versions = latest.versions().await.unwrap();
        for retained in [original.version_id(), dataset.version_id()] {
            assert!(versions.iter().any(|v| v.version == retained), "{retained}");
        }
        let covered = coverage(&segments(&latest, VALUE_ZONES).await);
        assert_eq!(
            covered,
            RoaringBitmap::from_iter(0..if expected { 5 } else { 2 })
        );
        assert_scalar_query_matches_scan(&latest, "value >= 14").await;
        if !expected {
            assert!(policy.run(&mut latest).await.unwrap());
            assert_eq!(
                coverage(&segments(&latest, VALUE_ZONES).await),
                RoaringBitmap::from_iter(0..5)
            );
        }
    }

    #[rstest::rstest]
    #[case::below(4, 64, 3, 4)]
    #[case::at(3, 64, 1, 5)]
    #[case::above(2, 64, 2, 5)]
    #[case::only_merge_fits(3, 16, 1, 4)]
    #[tokio::test]
    async fn test_zonemap_maintenance_merge_threshold(
        #[case] threshold: usize,
        #[case] max_rows: u64,
        #[case] count: usize,
        #[case] covered: u32,
    ) {
        let dir = TempStrDir::default();
        let mut dataset = zonemap_refresh_dataset(dir.as_str(), true).await;
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        // Three segments, but just one pending fragment. Only the merge
        // threshold can trigger maintenance on this append.
        let session =
            Arc::new(Session::default().with_zone_map_maintenance(
                ZoneMapMaintenance::new(8, threshold, max_rows).unwrap(),
            ));
        let opts = WriteParams {
            mode: WriteMode::Append,
            session: Some(session),
            ..params(4)
        };
        let appended = InsertBuilder::new(Arc::new(dataset))
            .with_params(&opts)
            .execute(vec![batch(16, 4)])
            .await
            .unwrap();
        let latest = Dataset::open(dir.as_str()).await.unwrap();
        let is_due = threshold <= 3;
        assert_eq!(
            latest.version_id(),
            appended.version_id() + u64::from(is_due)
        );
        let committed = segments(&latest, VALUE_ZONES).await;
        assert_eq!(committed.len(), count);
        assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..covered));
        assert_scalar_query_matches_scan(&latest, "value IS NULL").await;
    }

    #[tokio::test]
    async fn test_zonemap_maintenance_limits_work_across_columns() {
        let dir = TempStrDir::default();
        let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
        CreateIndexBuilder::new(
            &mut dataset,
            &["id"],
            IndexType::ZoneMap,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        )
        .name(SCALAR_INDEX.to_string())
        .fragments(vec![0])
        .await
        .unwrap();
        let version = dataset.version_id();
        let small = ZoneMapMaintenance::new(8, 4, 3).unwrap();
        assert!(!small.run(&mut dataset).await.unwrap());
        assert_eq!(dataset.version_id(), version);
        let pass = ZoneMapMaintenance::new(8, 4, 16).unwrap();
        assert!(pass.run(&mut dataset).await.unwrap());
        // The larger backlog gets three fragments first. The fourth input
        // is fragment 2 again, this time for the value column.
        assert_eq!(
            coverage(&segments(&dataset, SCALAR_INDEX).await),
            RoaringBitmap::from_iter(0..4)
        );
        assert_eq!(
            coverage(&segments(&dataset, VALUE_ZONES).await),
            RoaringBitmap::from_iter(0..3)
        );
        assert_eq!(dataset.version_id(), version + 1);
        assert!(pass.run(&mut dataset).await.unwrap());
        for name in [SCALAR_INDEX, VALUE_ZONES] {
            let committed = segments(&dataset, name).await;
            assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..4));
            assert_eq!(
                committed
                    .iter()
                    .map(|s| s.fragment_bitmap.as_ref().unwrap().len())
                    .sum::<u64>(),
                4
            );
        }
        assert_scalar_query_matches_scan(&dataset, "id >= 10").await;
        assert_scalar_query_matches_scan(&dataset, "value IS NULL").await;
    }

    #[tokio::test]
    async fn test_zonemap_maintenance_replans_after_compaction() {
        let dir = TempStrDir::default();
        let mut stale = zonemap_refresh_dataset(dir.as_str(), false).await;
        let mut writer = stale.clone();
        compact_files(
            &mut writer,
            CompactionOptions {
                target_rows_per_fragment: 8,
                defer_index_remap: false,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(writer.get_fragment(2).is_none());
        let policy = ZoneMapMaintenance::new(8, 8, 8).unwrap();
        assert!(policy.run(&mut stale).await.unwrap());
        assert_eq!(stale.version_id(), writer.version_id() + 1);
        assert_eq!(
            coverage(&segments(&stale, VALUE_ZONES).await),
            *writer.fragment_bitmap().as_ref()
        );
        assert_scalar_query_matches_scan(&stale, "value IS NULL").await;
    }

    #[rstest::rstest]
    #[case::dropped(false)]
    #[case::recreated(true)]
    #[tokio::test]
    async fn test_zonemap_maintenance_does_not_retry_a_replaced_index(#[case] recreate: bool) {
        let dir = TempStrDir::default();
        let mut stale = zonemap_refresh_dataset(dir.as_str(), false).await;
        let mut writer = stale.clone();
        writer.drop_index(VALUE_ZONES).await.unwrap();
        if recreate {
            CreateIndexBuilder::new(
                &mut writer,
                &["value"],
                IndexType::ZoneMap,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            )
            .name(VALUE_ZONES.to_string())
            .fragments(vec![0])
            .await
            .unwrap();
        }
        let err = ZoneMapMaintenance::default()
            .run(&mut stale)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::RetryableCommitConflict { .. })
                && err
                    .to_string()
                    .contains("concurrent transaction CreateIndex"),
            "{err}"
        );
        let mut latest = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(latest.version_id(), writer.version_id());
        if !recreate {
            assert!(
                !ZoneMapMaintenance::default()
                    .run(&mut latest)
                    .await
                    .unwrap()
            );
        }
        assert_eq!(
            segments(&latest, VALUE_ZONES).await.len(),
            usize::from(recreate)
        );
    }

    #[rstest::rstest]
    #[case::fragments(0, 2, 1, "min_fragments=0")]
    #[case::segments(1, 1, 1, "merge_segments=1")]
    #[case::rows(1, 2, 0, "max_rows=0")]
    fn test_zonemap_maintenance_invalid_limits(
        #[case] fragments: usize,
        #[case] segments: usize,
        #[case] rows: u64,
        #[case] message: &str,
    ) {
        let err = ZoneMapMaintenance::new(fragments, segments, rows).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains(message),
            "{err}"
        );
    }

    #[tokio::test]
    async fn test_zonemap_maintenance_skips_busy_session_and_unrelated_indices() {
        let dir = TempStrDir::default();
        let mut original = zonemap_refresh_dataset(dir.as_str(), false).await;
        original
            .create_index(
                &["id"],
                IndexType::Bitmap,
                Some(SCALAR_INDEX.into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
                false,
            )
            .await
            .unwrap();
        // A ZoneMap carrying extra fields is readable, but cannot be
        // refreshed by the current writer. It must not block other columns.
        let mut covered = CreateIndexBuilder::new(
            &mut original,
            &["id"],
            IndexType::ZoneMap,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        )
        .name("covered".to_string())
        .execute_uncommitted()
        .await
        .unwrap();
        let field = original.schema().field("value").unwrap().id;
        covered.fields.push(field);
        covered.covering_fields = vec![field];
        original
            .commit_existing_index_segments("covered", "id", vec![covered])
            .await
            .unwrap();
        let session = Arc::new(
            Session::default()
                .with_zone_map_maintenance(ZoneMapMaintenance::new(1, 8, 64).unwrap()),
        );
        let mut dataset = DatasetBuilder::from_uri(dir.as_str())
            .with_session(session.clone())
            .load()
            .await
            .unwrap();
        let before = segments(&dataset, SCALAR_INDEX).await;
        let before_covered = segments(&dataset, "covered").await;
        let version = dataset.version_id();
        // Keep a pass active while the second writer commits its data.
        let guard = session
            .zone_map_maintenance
            .as_ref()
            .unwrap()
            .try_lock()
            .unwrap();
        append(&mut dataset, 4, 4).await;
        drop(guard);
        dataset.checkout_latest().await.unwrap();
        assert_eq!(dataset.version_id(), version + 1);
        assert_eq!(
            coverage(&segments(&dataset, VALUE_ZONES).await),
            RoaringBitmap::from_iter(0..2)
        );
        append(&mut dataset, 4, 4).await;
        dataset.checkout_latest().await.unwrap();
        assert_eq!(dataset.version_id(), version + 3);
        assert_eq!(
            coverage(&segments(&dataset, VALUE_ZONES).await),
            RoaringBitmap::from_iter(0..6)
        );
        assert_eq!(segments(&dataset, "covered").await, before_covered);
        assert_eq!(segments(&dataset, SCALAR_INDEX).await, before);
    }

    #[rstest::rstest]
    #[case::one_pending(false, 63)]
    #[case::retired_segment(true, 62)]
    #[tokio::test]
    async fn test_zonemap_maintenance_bounds_tiny_fragments(
        #[case] retire: bool,
        #[case] appended: usize,
    ) {
        let mut dataset = zonemap_refresh_dataset("memory://", false).await;
        if retire {
            // Deletion keeps one empty definition. Build a second segment
            // on fragment 2, leaving fragment 3 and 62 new ones pending.
            dataset.delete("id < 8").await.unwrap();
            let one = ZoneMapMaintenance::new(8, 8, 4).unwrap();
            assert!(one.run(&mut dataset).await.unwrap());
        }
        assert_eq!(segments(&dataset, VALUE_ZONES).await.len(), 2);
        append(&mut dataset, appended, 1).await;
        let policy = ZoneMapMaintenance::default();
        assert!(policy.run(&mut dataset).await.unwrap());
        let first = segments(&dataset, VALUE_ZONES).await;
        // Either 65 pending fragments or 63 plus two merge inputs.
        // The first pass cannot also merge both old segments.
        assert_eq!(first.len(), 3);
        let live = dataset.fragment_bitmap().as_ref();
        let remaining = live - &coverage(&first);
        assert_eq!(remaining.len(), u64::from(!retire));
        if !retire {
            assert!(policy.run(&mut dataset).await.unwrap());
            assert_eq!(
                coverage(&segments(&dataset, VALUE_ZONES).await),
                RoaringBitmap::from_iter(0..67)
            );
        }
        assert_scalar_query_matches_scan(&dataset, "value IS NULL").await;
    }

    #[tokio::test]
    async fn test_zonemap_maintenance_defers_a_merge_outside_the_budget() {
        let dir = TempStrDir::default();
        let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
        // The pending fragments exhaust the first pass. Retain both old
        // segments until the entire merge fits.
        let tight = ZoneMapMaintenance::new(1, 3, 8).unwrap();
        assert!(tight.run(&mut dataset).await.unwrap());
        assert_eq!(segments(&dataset, VALUE_ZONES).await.len(), 3);
        let version = dataset.version_id();
        assert!(!tight.run(&mut dataset).await.unwrap());
        assert_eq!(dataset.version_id(), version);
        let full = ZoneMapMaintenance::new(1, 3, 16).unwrap();
        assert!(full.run(&mut dataset).await.unwrap());
        assert_eq!(segments(&dataset, VALUE_ZONES).await.len(), 1);
        assert!(!full.run(&mut dataset).await.unwrap());
        assert_eq!(dataset.version_id(), version + 1);
        assert_scalar_query_matches_scan(&dataset, "value IS NULL").await;
    }

    #[tokio::test]
    async fn test_zonemap_maintenance_does_not_create_an_index_from_seeds() {
        let input = batch(0, 0);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(input.clone())], input.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let policy = ZoneMapMaintenance::default();
        assert!(!policy.run(&mut dataset).await.unwrap());
        dataset
            .update_config([("lance.zone_write_seeds.enabled", "true")])
            .await
            .unwrap();
        append(&mut dataset, 8, 4).await;
        let version = dataset.version_id();
        assert_eq!(
            dataset
                .statistics()
                .column_value_range("value")
                .await
                .unwrap(),
            None
        );
        assert!(!policy.run(&mut dataset).await.unwrap());
        assert_eq!(dataset.version_id(), version);
        assert!(dataset.load_indices().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_zonemap_maintenance_failure_preserves_append() {
        let dir = TempStrDir::default();
        let original = zonemap_refresh_dataset(dir.as_str(), false).await;
        // Make the reference segment unavailable for the duration of the append.
        let old = segments(&original, VALUE_ZONES).await;
        let path = std::path::Path::new(dir.as_str())
            .join("_indices")
            .join(old.last().unwrap().uuid.to_string())
            .join("zonemap.lance");
        let saved = path.with_extension("saved");
        std::fs::rename(&path, &saved).unwrap();
        let policy = ZoneMapMaintenance::new(1, 8, 64).unwrap();
        let session = Arc::new(Session::default().with_zone_map_maintenance(policy));
        let mut dataset = DatasetBuilder::from_uri(dir.as_str())
            .with_session(session)
            .load()
            .await
            .unwrap();
        append(&mut dataset, 4, 4).await;
        dataset.checkout_latest().await.unwrap();
        assert_eq!(dataset.version_id(), original.version_id() + 1);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 20);
        assert_eq!(
            coverage(&segments(&dataset, VALUE_ZONES).await),
            RoaringBitmap::from_iter(0..2)
        );
        std::fs::rename(&saved, &path).unwrap();
        assert!(policy.run(&mut dataset).await.unwrap());
        assert_eq!(
            coverage(&segments(&dataset, VALUE_ZONES).await),
            RoaringBitmap::from_iter(0..5)
        );
        assert_scalar_query_matches_scan(&dataset, "value >= 16").await;
    }

    /// A column rewrite drops a fragment from index coverage but leaves its old
    /// zones in the index file. Once reindexed, the fragment must get statistics
    /// only from its new segment, even when both segments merge.
    #[tokio::test]
    async fn test_split_zonemap_drops_zones_withdrawn_from_a_source() {
        let dir = TempStrDir::default();
        let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
        let index_name = "value_idx";
        dataset
            .create_index(
                &["value"],
                IndexType::ZoneMap,
                Some(index_name.to_string()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                false,
            )
            .await
            .unwrap();

        // Row 52 was null and is now 5200 in the same fragment and offset.
        dataset = rewrite_value(dataset, dir.as_str(), 52).await;
        assert_eq!(
            coverage(&segments(&dataset, index_name).await),
            RoaringBitmap::from_iter([0])
        );
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(segments(&dataset, index_name).await.len(), 2);
        let indexed_files = data_files(&dataset, 0..2);
        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(4));
        read_paths(&dataset);
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert!(plan.tasks.is_empty());
        assert_eq!(plan.merges.len(), 1);
        assert_eq!(plan.merges[0].old_segments.len(), 2);
        let results = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();
        let paths = read_paths(&dataset);
        assert!(!read_any(&paths, &indexed_files), "{paths:?}");

        let merged = segments(&dataset, index_name).await;
        assert_eq!(merged.len(), 1);
        assert_eq!(coverage(&merged), **dataset.fragment_bitmap());
        assert_scalar_query_matches_scan(&dataset, "value IS NULL").await;
    }

    #[rstest::rstest]
    #[case::physical_ids_single_build(false, 4)]
    #[case::stable_ids_multiple_builds(true, 1)]
    #[tokio::test]
    async fn test_split_zonemap_updates_deletions_and_nulls(
        #[case] stable_ids: bool,
        #[case] task_limit: u64,
    ) {
        let batch = arrow_array::record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
            (
                "value",
                Int32,
                [Some(0), None, None, None, Some(4), Some(5), None, Some(7)]
            )
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: stable_ids,
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::json!({"rows_per_zone": 2, "use_seeds": false}));
        let mut staged = Vec::new();
        for fragment in dataset.get_fragments() {
            staged.push(
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                    .name(SCALAR_INDEX.to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(SCALAR_INDEX, "value", staged)
            .await
            .unwrap();
        dataset.delete("id = 0 OR id = 2 OR id = 3").await.unwrap();
        dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 4")
            .unwrap()
            .set("value", "NULL")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 1")
            .unwrap()
            .set("value", "100")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        let options = OptimizeOptions::merge(4).max_rows_per_task(Some(task_limit));
        if stable_ids {
            // Updating id 4 leaves one live row in fragment 2. The following
            // two-row fragment cannot share its output segment under this bound.
            assert!(
                dataset
                    .get_fragment(2)
                    .unwrap()
                    .metadata()
                    .deletion_file
                    .is_some()
            );
            let old = segments(&dataset, SCALAR_INDEX).await;
            let isolated_uuid = old
                .iter()
                .find(|segment| segment.fragment_bitmap.as_ref().unwrap().contains(2))
                .unwrap()
                .uuid;
            let bounded = options.clone().max_rows_per_segment(Some(2));
            let plan = plan_optimize_indices(&dataset, &bounded).await.unwrap();
            assert!(!plan.tasks.is_empty());
            let mut sources = plan
                .tasks
                .iter()
                .flat_map(|task| &task.old_segments)
                .chain(plan.merges.iter().flat_map(|merge| &merge.old_segments));
            assert!(sources.all(|source| source.uuid != isolated_uuid));
            assert!(
                plan.merges
                    .iter()
                    .all(|merge| !merge.replaces.contains(&isolated_uuid))
            );
        }
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), if task_limit == 1 { 2 } else { 1 });
        assert_eq!(plan.merges.len(), 1);
        if task_limit == 1 {
            assert!(plan.tasks.iter().all(|task| task.old_segments.is_empty()));
            assert!(plan.merges[0].old_segments.len() >= 2);
        } else {
            assert!(plan.tasks[0].old_segments.len() >= 2);
            assert!(plan.merges[0].old_segments.is_empty());
        }
        let results = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();
        assert_eq!(
            coverage(&segments(&dataset, SCALAR_INDEX).await),
            **dataset.fragment_bitmap()
        );
        for predicate in [
            "value IS NULL",
            "value IS NOT NULL",
            "value = 4",
            "value = 100",
        ] {
            assert_scalar_query_matches_scan(&dataset, predicate).await;
        }
    }

    #[tokio::test]
    async fn test_split_zonemap_absorbs_shallow_clone_segment() {
        let source_dir = TempStrDir::default();
        let clone_dir = TempStrDir::default();
        let mut source = write_dataset(source_dir.as_str(), 8, 4).await;
        source
            .create_index(
                &["id"],
                IndexType::ZoneMap,
                Some(SCALAR_INDEX.to_string()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                false,
            )
            .await
            .unwrap();
        let mut dataset = source
            .shallow_clone(clone_dir.as_str(), source.version_id(), None)
            .await
            .unwrap();
        let old = segments(&dataset, SCALAR_INDEX).await;
        assert_eq!(old.len(), 1);
        assert!(old[0].base_id.is_some());

        append(&mut dataset, 4, 4).await;
        let options = OptimizeOptions::merge(1).max_rows_per_task(Some(4));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), 1);
        assert_eq!(plan.tasks[0].fragments, vec![2]);
        assert_eq!(plan.tasks[0].old_segments, old);
        let results = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();
        let committed = segments(&dataset, SCALAR_INDEX).await;
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].base_id, None);
        assert_ne!(committed[0].uuid, old[0].uuid);
        assert_eq!(coverage(&committed), **dataset.fragment_bitmap());
        assert_scalar_query_matches_scan(&dataset, "id >= 2 AND id < 10").await;
    }

    #[rstest::rstest]
    #[case::split(Some(4), 2)]
    #[case::unsplit_single_source(None, 1)]
    #[tokio::test]
    async fn test_zonemap_preserves_shared_remap_policy(
        #[case] task_limit: Option<u64>,
        #[case] source_count: usize,
    ) {
        let batch = arrow_array::record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
            (
                "value",
                Float64,
                [
                    Some(0.0),
                    Some(f64::NAN),
                    None,
                    Some(3.0),
                    Some(4.0),
                    Some(5.0),
                    None,
                    Some(7.0)
                ]
            )
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::json!({"rows_per_zone": 4, "use_seeds": false}));
        let mut staged = Vec::new();
        let groups = if source_count == 1 {
            vec![vec![0, 1]]
        } else {
            vec![vec![0], vec![1]]
        };
        for fragments in groups {
            staged.push(
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                    .name(SCALAR_INDEX.to_string())
                    .fragments(fragments)
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(SCALAR_INDEX, "value", staged)
            .await
            .unwrap();
        dataset.delete("id = 0").await.unwrap();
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
        let old = segments(&dataset, SCALAR_INDEX).await;
        let frag_reuse_index = dataset
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .unwrap();
        assert!(fragment_reuse_affects_segments(
            &frag_reuse_index,
            old.iter()
        ));

        let options = OptimizeOptions::merge(2).max_rows_per_task(task_limit);
        let appended = arrow_array::record_batch!(
            ("id", Int32, [8, 9]),
            ("value", Float64, [Some(8.0), None])
        )
        .unwrap();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
                None,
            )
            .await
            .unwrap();
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), 1);
        if task_limit.is_some() {
            assert!(plan.tasks[0].old_segments.is_empty());
            assert_eq!(
                plan.tasks[0].fragments,
                vec![dataset.fragments().last().unwrap().id as u32]
            );
            assert!(
                plan.merges
                    .iter()
                    .all(|merge| merge.old_segments.is_empty() && merge.replaces.is_empty())
            );
        } else {
            assert_eq!(plan.tasks[0].old_segments.len(), source_count);
        }
        let results = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();
        let merged = segments(&dataset, SCALAR_INDEX).await;
        if task_limit.is_some() {
            assert_eq!(merged.len(), source_count + 1);
            assert!(
                old.iter()
                    .all(|source| merged.iter().any(|segment| segment.uuid == source.uuid))
            );
        } else {
            assert_eq!(merged.len(), 1);
            assert!(old.iter().all(|source| merged[0].uuid != source.uuid));
        }
        assert!(merged.iter().all(|segment| segment.index_version == 1));
        assert_eq!(coverage(&merged), **dataset.fragment_bitmap());
        for predicate in ["value IS NULL", "value >= 3.0"] {
            assert_scalar_query_matches_scan(&dataset, predicate).await;
        }
    }

    async fn install_tagged_partition(dataset: &mut Dataset) {
        let (transition, destinations) = prepare(dataset).await;
        install(
            dataset,
            InlineContent {
                legacy_versions: vec![],
                transitions: vec![transition],
            }
            .encode_to_vec(),
            destinations,
            false,
        )
        .await;
        let stored = load_all_indices(dataset).await.unwrap().as_ref().clone();
        persist_fixture(dataset, stored).await;
    }

    #[rstest::rstest]
    #[case::zonemap("id")]
    #[case::json("doc")]
    #[tokio::test]
    async fn test_tagged_admission_precedes_layout_and_type_checks(
        #[case] column: &str,
    ) -> Result<()> {
        // Partition by id parity so each destination has a different JSON key type.
        let values = [Some(r#"{"x":1}"#), Some(r#"{"x":"a"}"#)].repeat(2);
        let mut dataset = json_dataset_with_fragments("memory://", values, 2, false).await;
        install_tagged_partition(&mut dataset).await;
        let fragments = dataset.fragment_bitmap().clone();
        let mut sources = Vec::with_capacity(2);
        for (id, rows_per_zone) in fragments.iter().zip([1, 2]) {
            let params = if column == "doc" {
                ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
                    "target_index_type": "zonemap", "path": "x",
                }))
            } else {
                ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
                    .with_params(&serde_json::json!({"rows_per_zone": rows_per_zone}))
            };
            sources.push(
                dataset
                    .create_index_builder(&[column], IndexType::Scalar, &params)
                    .name(SCALAR_INDEX.into())
                    .fragments(vec![id])
                    .execute_uncommitted()
                    .await?,
            );
        }
        dataset
            .commit_existing_index_segments(SCALAR_INDEX, column, sources)
            .await?;

        // An unfiltered pass must still schedule the native BloomFilter.
        dataset
            .create_index_builder(&["id"], IndexType::BloomFilter, &bloom_params(64))
            .name(BLOOM_INDEX.into())
            .fragments(vec![fragments.min().unwrap()])
            .await?;
        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(1));
        let plan = plan_optimize_indices(&dataset, &options).await?;
        assert_eq!(plan.tasks.len(), 1);
        assert_eq!(plan.tasks[0].reference.name, BLOOM_INDEX);
        assert_eq!(plan.merges.len(), 1);
        assert_eq!(plan.merges[0].group, plan.tasks[0].group);

        let named = options.index_names(vec![SCALAR_INDEX.into()]);
        let err = plan_optimize_indices(&dataset, &named).await.unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
        assert!(
            err.to_string().contains("tagged fragment reuse history"),
            "{err}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_zonemap_preserves_shared_tagged_policy() {
        let mut dataset = fixture_with_index(IndexType::ZoneMap).await;
        dataset.delete("i = 3").await.unwrap();
        install_tagged_partition(&mut dataset).await;
        let batch = arrow_array::record_batch!(("i", Int32, [8, 9])).unwrap();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                None,
            )
            .await
            .unwrap();
        let options = OptimizeOptions::merge(2)
            .max_rows_per_task(Some(4))
            .max_rows_per_segment(Some(4));
        let read_version = dataset.version_id();
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert!(plan.tasks.is_empty() && plan.merges.is_empty());
        dataset.optimize_indices(&options).await.unwrap();
        assert_eq!(dataset.version_id(), read_version);
        let mut named = options.clone();
        named.index_names = Some(vec!["i_idx".into()]);
        let error = plan_optimize_indices(&dataset, &named).await.unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(
            error.to_string().contains("tagged fragment reuse history"),
            "{error}"
        );

        // The tagged history retains the old segment after its last live
        // rows disappear. The query listing hides it, but it still defines
        // the index for the next refresh.
        dataset.delete("i < 8").await.unwrap();
        assert!(segments(&dataset, "i_idx").await.is_empty());
        assert!(
            ZoneMapMaintenance::default()
                .run(&mut dataset)
                .await
                .unwrap()
        );
        assert_eq!(
            coverage(&segments(&dataset, "i_idx").await),
            **dataset.fragment_bitmap()
        );
        assert_eq!(
            dataset.statistics().column_value_range("i").await.unwrap(),
            Some((ScalarValue::Int32(Some(8)), ScalarValue::Int32(Some(9))))
        );
    }

    #[tokio::test]
    async fn test_zonemap_rebuilds_incompatible_null_policies_in_one_task() {
        let mut dataset = write_dataset("memory://", 8, 4).await;
        for (fragment, store_null_bitmap) in [(0, false), (1, true)] {
            let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(
                &serde_json::json!({"rows_per_zone": 2, "store_null_bitmap": store_null_bitmap}),
            );
            let segment =
                CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::ZoneMap, &params)
                    .name(SCALAR_INDEX.into())
                    .replace(true)
                    .fragments(vec![fragment])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            dataset
                .commit_existing_index_segments(SCALAR_INDEX, "id", vec![segment])
                .await
                .unwrap();
        }
        append(&mut dataset, 4, 4).await;
        let options = OptimizeOptions::merge(2)
            .max_rows_per_task(Some(4))
            .max_rows_per_segment(Some(4));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), 1);
        assert_eq!(plan.tasks[0].old_segments.len(), 2);
        assert_eq!(plan.tasks[0].fragments, vec![2]);
        let results = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();

        let rebuilt = segments(&dataset, SCALAR_INDEX).await;
        assert_eq!(rebuilt.len(), 1);
        assert_eq!(coverage(&rebuilt), **dataset.fragment_bitmap());
        assert_eq!(
            scalar::zonemap::stored_merge_parameters(&dataset, &rebuilt[0])
                .await
                .unwrap(),
            (2, false),
        );
        assert_scalar_query_matches_scan(&dataset, "id >= 2 AND id < 10").await;
    }

    async fn json_optimize_dataset(uri: &str, target: &str, stable_row_ids: bool) -> Dataset {
        let values = if target == "ngram" {
            vec![
                Some(r#"{"x":"hit"}"#),
                Some(r#"{"x":null}"#),
                Some(r#"{"x":"hit"}"#),
                Some(r#"{"x":"miss"}"#),
                Some("{}"),
                None,
                Some(r#"{"x":"miss"}"#),
                Some(r#"{"x":"hit"}"#),
            ]
        } else {
            vec![
                Some(r#"{"x":1}"#),
                Some(r#"{"x":null}"#),
                Some(r#"{"x":1}"#),
                Some(r#"{"x":3}"#),
                Some("{}"),
                None,
                Some(r#"{"x":2}"#),
                Some(r#"{"x":1}"#),
            ]
        };
        json_dataset_with_fragments(uri, values, 2, stable_row_ids).await
    }

    async fn json_dataset_with_fragments(
        uri: &str,
        values: Vec<Option<&str>>,
        rows_per_file: usize,
        stable_row_ids: bool,
    ) -> Dataset {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("doc", DataType::Utf8, true).with_metadata(std::collections::HashMap::from(
                [(
                    lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
                    lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
                )],
            )),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..values.len() as i32)),
                Arc::new(arrow_array::StringArray::from(values)),
            ],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                max_rows_per_file: rows_per_file,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    async fn build_json_segments(
        dataset: &mut Dataset,
        params: &ScalarIndexParams,
        groups: impl IntoIterator<Item = Vec<u32>>,
    ) -> Result<Vec<IndexMetadata>> {
        let mut segments = Vec::new();
        for fragments in groups {
            segments.push(
                dataset
                    .create_index_builder(&["doc"], IndexType::Scalar, params)
                    .name("doc_idx".into())
                    .fragments(fragments)
                    .execute_uncommitted()
                    .await?,
            );
        }
        Ok(segments)
    }

    #[rstest::rstest]
    #[case::wrapper("zonemap", true)]
    #[case::target("ngram", false)]
    #[tokio::test]
    async fn test_json_maintenance_checks_non_reference_version(
        #[case] target: &str,
        #[case] wrapper: bool,
    ) -> Result<()> {
        let mut dataset =
            json_dataset_with_fragments("memory://", vec![Some(r#"{"x":"abc"}"#); 2], 1, false)
                .await;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        let mut sources = build_json_segments(&mut dataset, &params, [vec![0], vec![1]]).await?;
        if wrapper {
            sources[1].index_version = 99;
        } else {
            let mut details = scalar::json::json_details(&sources[1])?;
            details.target_index_version = Some(99);
            sources[1].index_details = Some(Arc::new(prost_types::Any::from_msg(&details)?));
        }
        let named = OptimizeOptions::merge(2).index_names(vec!["doc_idx".into()]);
        persist_fixture(&mut dataset, sources.clone()).await;
        let err = plan_optimize_indices(&dataset, &named).await.unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
        assert!(err.to_string().contains("version 99"), "{err}");
        let err = dataset
            .merge_existing_index_segments(sources)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
        assert!(err.to_string().contains("version 99"), "{err}");
        Ok(())
    }

    #[tokio::test]
    async fn test_json_merge_preserves_opaque_keys_only_without_refresh() -> Result<()> {
        let dir = TempStrDir::default();
        let mut dataset =
            json_dataset_with_fragments(dir.as_str(), vec![Some(r#"{"x":1}"#); 4], 2, false).await;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": "btree", "path": "x",
        }));
        let mut sources = build_json_segments(&mut dataset, &params, [vec![0], vec![1]]).await?;
        for segment in &mut sources {
            let mut details = scalar::json::json_details(segment)?;
            details.target_data_type = 99;
            segment.index_details = Some(Arc::new(prost_types::Any::from_msg(&details)?));
        }
        dataset
            .commit_existing_index_segments("doc_idx", "doc", sources)
            .await?;
        let dataset = Dataset::open(dir.as_str()).await?;
        let old = segments(&dataset, "doc_idx").await;
        let merged = dataset.merge_existing_index_segments(old).await?;
        assert_eq!(scalar::json::json_details(&merged)?.target_data_type, 99);

        // The physical Int64 keys cannot authorize encoding a new path value.
        let dataset = update_json_row(dataset, true, JSON_ROW_UPDATE).await?;
        let err = dataset
            .merge_existing_index_segments(segments(&dataset, "doc_idx").await)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
        assert!(
            err.to_string().contains("unknown target data type 99"),
            "{err}"
        );
        Ok(())
    }

    enum UnsupportedJsonTarget {
        ValueType,
        ReadOnly,
        Plugin,
        Version,
    }

    #[rstest::rstest]
    #[case::unknown_type("bitmap", UnsupportedJsonTarget::ValueType, OptimizeOptions::append())]
    #[case::unknown_plugin("btree", UnsupportedJsonTarget::Plugin, OptimizeOptions::upgrade(4))]
    #[case::read_only_append(
        "bloomfilter",
        UnsupportedJsonTarget::ReadOnly,
        OptimizeOptions::append()
    )]
    #[case::read_only_upgrade(
        "bloomfilter",
        UnsupportedJsonTarget::ReadOnly,
        OptimizeOptions::upgrade(4)
    )]
    #[case::future_append("btree", UnsupportedJsonTarget::Version, OptimizeOptions::append().max_rows_per_task(Some(1)))]
    #[case::future_zonemap("zonemap", UnsupportedJsonTarget::Version, OptimizeOptions::merge(3).max_rows_per_task(Some(1)))]
    #[case::future_bloom("bloomfilter", UnsupportedJsonTarget::Version, OptimizeOptions::merge(3).max_rows_per_task(Some(1)))]
    #[case::future_upgrade("zonemap", UnsupportedJsonTarget::Version, OptimizeOptions::upgrade(4))]
    #[tokio::test]
    async fn test_unsupported_json_target_isolates_optimization(
        #[case] target: &str,
        #[case] unsupported: UnsupportedJsonTarget,
        #[case] options: OptimizeOptions,
    ) -> Result<()> {
        let dir = TempStrDir::default();
        // Appends inspect a string sibling outside the window for type inference.
        // A numeric merge could rebuild the middle segment without ever opening it.
        let (position, value) = if matches!(unsupported, UnsupportedJsonTarget::ReadOnly) {
            (0, "{}")
        } else if options.num_indices_to_merge == Some(0) {
            (0, r#"{"x":"s"}"#)
        } else {
            (1, r#"{"x":7}"#)
        };
        let mut dataset =
            json_dataset_with_fragments(dir.as_str(), vec![Some(value); 4], 1, false).await;
        dataset.start_tracking_index_minor_versions().await?;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        let mut old =
            build_json_segments(&mut dataset, &params, [vec![0], vec![1], vec![2]]).await?;
        let mut details = scalar::json::json_details(&old[position])?;
        let expected = match unsupported {
            UnsupportedJsonTarget::ReadOnly => {
                // Null-only filters have no encoded values. Simulate an older
                // writer declaring the now read-only array/object key type.
                details.target_data_type = JsonTargetDataType::LargeBinary as i32;
                "LargeBinary"
            }
            UnsupportedJsonTarget::ValueType => {
                details.target_data_type = 999;
                "unknown target data type 999"
            }
            UnsupportedJsonTarget::Plugin => {
                details.target_details.as_mut().unwrap().type_url =
                    "/example.BTreeIndexDetails".into();
                "/example.BTreeIndexDetails"
            }
            UnsupportedJsonTarget::Version => {
                details.target_index_version = Some(99);
                "version 99"
            }
        };
        let metadata = Arc::new(prost_types::Any::from_msg(&details)?);
        if matches!(unsupported, UnsupportedJsonTarget::ReadOnly) {
            for source in &mut old {
                source.index_details = Some(metadata.clone());
            }
            if options.max_rows_to_upgrade.is_none() {
                let merged = dataset.merge_existing_index_segments(old.clone()).await?;
                assert_eq!(
                    scalar::json::json_details(&merged)?.target_data_type(),
                    JsonTargetDataType::LargeBinary
                );
            }
        } else {
            old[position].index_details = Some(metadata);
        }
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await?;
        dataset
            .create_index_builder(
                &["id"],
                IndexType::Scalar,
                &ScalarIndexParams::new("btree".into()),
            )
            .name("id_idx".into())
            .fragments(vec![0, 1, 2])
            .await?;
        dataset = Dataset::open(dir.as_str()).await?;
        if options.max_rows_to_upgrade.is_some() {
            crate::index::segment::test_minor_version::set(1);
        }
        let before = segments(&dataset, "doc_idx").await;
        assert_eq!(before.len(), 3);
        dataset.optimize_indices(&options).await?;
        assert_eq!(segments(&dataset, "doc_idx").await, before);
        let updated = segments(&dataset, "id_idx").await;
        if options.max_rows_to_upgrade.is_some() {
            assert_eq!(updated.len(), 1);
            assert_eq!(updated[0].minor_version, 1);
        } else {
            assert_eq!(coverage(&updated), **dataset.fragment_bitmap());
        }

        let named = options.index_names(vec!["doc_idx".into()]);
        let err = plan_optimize_indices(&dataset, &named).await.unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
        let message = err.to_string();
        assert!(message.contains("doc_idx"), "{message}");
        assert!(message.contains(expected), "{message}");
        Ok(())
    }

    #[tokio::test]
    async fn test_json_details_checked_only_for_admitted_work() -> Result<()> {
        let mut dataset =
            json_dataset_with_fragments("memory://", vec![Some(r#"{"x":1}"#); 2], 1, false).await;
        dataset.start_tracking_index_minor_versions().await?;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": "zonemap", "path": "x",
        }));
        let mut old = build_json_segments(&mut dataset, &params, [vec![0, 1]]).await?;
        let mut details = scalar::json::json_details(&old[0])?;
        details.target_details = None;
        old[0].index_details = Some(Arc::new(prost_types::Any::from_msg(&details)?));
        persist_fixture(&mut dataset, old).await;
        dataset
            .create_index_builder(
                &["id"],
                IndexType::Scalar,
                &ScalarIndexParams::new("btree".into()),
            )
            .name("id_idx".into())
            .fragments(vec![0])
            .await?;

        // The JSON index is fully covered and its two-row segment cannot
        // fit a one-row upgrade. Neither pass needs to open its target.
        let before = segments(&dataset, "doc_idx").await;
        dataset.optimize_indices(&OptimizeOptions::append()).await?;
        assert_eq!(
            coverage(&segments(&dataset, "id_idx").await),
            **dataset.fragment_bitmap()
        );
        crate::index::segment::test_minor_version::set(1);
        dataset
            .optimize_indices(&OptimizeOptions::upgrade(1))
            .await?;
        assert!(
            segments(&dataset, "id_idx")
                .await
                .iter()
                .any(|s| s.minor_version == 1)
        );
        assert_eq!(segments(&dataset, "doc_idx").await, before);

        let err = dataset
            .optimize_indices(&OptimizeOptions::upgrade(2))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Index { .. }), "{err}");
        assert!(err.to_string().contains("missing target_details"), "{err}");
        Ok(())
    }

    #[rstest::rstest]
    #[case::single("btree", OptimizeOptions::merge(1))]
    #[case::bounded("bloomfilter", OptimizeOptions::merge(1).max_rows_per_task(Some(1)))]
    #[case::separate_outputs("zonemap", OptimizeOptions::merge(2).max_rows_per_segment(Some(1)))]
    #[tokio::test]
    async fn test_idle_json_index_does_not_block_optimization(
        #[case] target: &str,
        #[case] options: OptimizeOptions,
    ) -> Result<()> {
        let mut dataset = json_dataset_with_fragments(
            "memory://",
            vec![Some(r#"{"x":1}"#), Some(r#"{"x":"abc"}"#)],
            1,
            false,
        )
        .await;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        let old = build_json_segments(&mut dataset, &params, [vec![0], vec![1]]).await?;
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await?;
        dataset
            .create_index_builder(
                &["id"],
                IndexType::Scalar,
                &ScalarIndexParams::new("btree".into()),
            )
            .name("id_idx".into())
            .fragments(vec![0])
            .await?;
        let before = segments(&dataset, "doc_idx").await;
        // Only id_idx has work. The JSON segments cannot be merged together.
        dataset.optimize_indices(&options).await?;
        assert_eq!(segments(&dataset, "doc_idx").await, before);
        assert_eq!(
            coverage(&segments(&dataset, "id_idx").await),
            **dataset.fragment_bitmap()
        );
        let err = dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(
            err.to_string().contains("different target data types"),
            "{err}"
        );
        Ok(())
    }

    #[rstest::rstest]
    #[case::btree("btree")]
    #[case::bitmap("bitmap")]
    #[case::ngram("ngram")]
    #[case::zonemap("zonemap")]
    #[case::bloomfilter("bloomfilter")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_distributed_optimize(
        #[case] target: &str,
        #[values(2, 4)] task_rows: u64,
        #[values(false, true)] stable_row_ids: bool,
    ) {
        let dir = TempStrDir::default();
        let mut dataset = json_optimize_dataset(dir.as_str(), target, stable_row_ids).await;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        let mut old = build_json_segments(&mut dataset, &params, [vec![0], vec![1]])
            .await
            .unwrap();
        // Row indices can recover the key type from a legacy target. Summary
        // indices need the recorded type to extract values from new documents.
        let summary = matches!(target, "zonemap" | "bloomfilter");
        if !summary {
            let first = &mut old[0];
            let mut details = lance_index::pb::JsonIndexDetails::decode(
                first.index_details.as_ref().unwrap().value.as_slice(),
            )
            .unwrap();
            details.target_data_type = lance_index::pb::JsonTargetDataType::Unspecified as i32;
            first.index_details = Some(Arc::new(prost_types::Any::from_msg(&details).unwrap()));
        }
        let expected_details = old[1].index_details.clone();
        let expected_version = old[1].index_version;
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await
            .unwrap();
        dataset.delete("id = 0").await.unwrap();
        dataset = Dataset::open(dir.as_str()).await.unwrap();
        let options = OptimizeOptions::merge(2).max_rows_per_task(Some(task_rows));
        let indexed_files = data_files(&dataset, 0..2);
        read_paths(&dataset);
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), (4 / task_rows) as usize);
        assert_eq!(plan.merges.len(), 1);
        if task_rows == 4 {
            assert_eq!(plan.tasks[0].old_segments.len(), 2);
        } else {
            assert_eq!(plan.merges[0].old_segments.len(), 2);
        }
        let results = execute_plan(&dataset, &plan).await;
        let reads = read_paths(&dataset);
        assert!(read_any(&reads, &data_files(&dataset, 2..4)));
        assert!(
            !read_any(&reads, &indexed_files),
            "planning and execution must not rescan already-indexed JSON files"
        );
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();
        let merged = segments(&dataset, "doc_idx").await;
        assert_eq!(merged.len(), 1);
        assert_eq!(coverage(&merged), **dataset.fragment_bitmap());
        if summary {
            assert_eq!(merged[0].index_version, expected_version);
            assert_eq!(merged[0].index_details, expected_details);
            assert_scalar_query_matches_scan(&dataset, "json_get_int(doc, 'x') IS NULL").await;
            // Bloom filter predicates require rechecking and cannot be negated.
            if target == "zonemap" {
                assert_scalar_query_matches_scan(&dataset, "json_get_int(doc, 'x') IS NOT NULL")
                    .await;
            }
        }
        let predicate = if target == "ngram" {
            "contains(json_get_string(doc, 'x'), 'hit')"
        } else {
            "json_get_int(doc, 'x') = 1"
        };
        assert_eq!(
            assert_scalar_query_matches_scan(&dataset, predicate).await,
            [2, 7]
        );
    }

    const JSON_ROW_UPDATE: &str = r#"{"x":7,"y":7}"#;

    async fn update_json_row(dataset: Dataset, overlay: bool, doc: &str) -> Result<Dataset> {
        let change = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(ROW_ADDR, DataType::UInt64, false),
                json_field("doc", true),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![1])),
                Arc::new(JsonArray::try_from_iter([Some(doc)])?.into_inner()),
            ],
        )?;
        let operation = if overlay {
            let mut writer = dataset
                .get_fragment(0)
                .unwrap()
                .write_overlay(&dataset.schema().project(&["doc"])?)
                .await?;
            writer.write_batch(&change).await?;
            Operation::DataOverlay {
                groups: vec![writer.finish().await?.unwrap()],
            }
        } else {
            rewrite_columns_operation(&dataset, 0, change).await
        };
        let tx = Transaction::new_from_version(dataset.version_id(), operation);
        CommitBuilder::new(Arc::new(dataset)).execute(tx).await
    }

    #[rstest::rstest]
    #[case::overlay("btree", false, false, None)]
    #[case::bounded_overlay("zonemap", false, false, Some(1))]
    #[case::untyped_row("btree", true, false, Some(1))]
    #[case::untyped_summary("zonemap", true, false, Some(1))]
    #[case::integer_first("zonemap", false, true, None)]
    #[tokio::test]
    async fn test_json_type_inference_follows_row_order(
        #[case] target: &str,
        #[case] untyped: bool,
        #[case] integer_first: bool,
        #[case] task_limit: Option<u64>,
    ) -> Result<()> {
        let float = r#"{"x":1.25}"#;
        let integer = r#"{"x":7}"#;
        let (first, last) = if integer_first {
            (integer, float)
        } else {
            (float, integer)
        };
        let mut dataset = json_dataset_with_fragments(
            "memory://",
            vec![
                Some("{}"),
                Some(if untyped { first } else { "{}" }),
                Some("{}"),
                Some(last),
            ],
            2,
            true,
        )
        .await;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        let mut old = build_json_segments(&mut dataset, &params, [vec![0]]).await?;
        if untyped {
            let mut details = scalar::json::json_details(&old[0])?;
            details.target_data_type = JsonTargetDataType::Unspecified as i32;
            old[0].index_details = Some(Arc::new(prost_types::Any::from_msg(&details)?));
        }
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await?;
        if !untyped {
            dataset = update_json_row(dataset, true, first).await?;
        }

        // The first value in fragment 0 precedes the unindexed fragment.
        // Float64 accepts integer values, but Int64 must reject a later float.
        let options = OptimizeOptions::merge(1).max_rows_per_task(task_limit);
        let plan = plan_optimize_indices(&dataset, &options).await?;
        let planned = scalar::json::json_details(&plan.tasks[0].reference)?.target_data_type();
        if integer_first {
            assert_eq!(planned, JsonTargetDataType::Int64);
            let version = dataset.version_id();
            let err = dataset.optimize_indices(&options).await.unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("expected Int64"), "{err}");
            assert_eq!(dataset.version_id(), version);
        } else {
            assert_eq!(planned, JsonTargetDataType::Float64);
            let results = execute_plan(&dataset, &plan).await;
            commit_optimize_indices(&mut dataset, results, &options).await?;
            let merged = segments(&dataset, "doc_idx").await;
            assert_eq!(merged.len(), 1);
            assert_eq!(
                scalar::json::json_details(&merged[0])?.target_data_type(),
                planned
            );
            assert_scalar_query_matches_scan(&dataset, "json_get_float(doc, 'x') = 1.25").await;
        }
        Ok(())
    }

    #[rstest::rstest]
    #[case::append("btree", 0, false, true, None)]
    #[case::partial_window("zonemap", 1, false, true, None)]
    #[case::bounded_partial_window("zonemap", 1, false, true, Some(1))]
    #[case::compatible("bitmap", 2, false, true, Some(1))]
    #[case::legacy_row("btree", 2, true, true, None)]
    #[case::legacy_summary("bloomfilter", 2, true, true, Some(1))]
    #[case::incompatible("zonemap", 2, false, false, None)]
    #[case::bounded_incompatible("zonemap", 2, false, false, Some(1))]
    #[tokio::test]
    async fn test_json_type_outside_merge_window(
        #[case] target: &str,
        #[case] window: usize,
        #[case] legacy: bool,
        #[case] compatible: bool,
        #[case] task_limit: Option<u64>,
    ) -> Result<()> {
        let dir = TempStrDir::default();
        let first = if compatible {
            r#"{"x":1}"#
        } else {
            r#"{"x":"a"}"#
        };
        let mut dataset = json_dataset_with_fragments(
            dir.as_str(),
            vec![Some(first), Some("{}"), Some("{}"), Some(r#"{"x":7}"#)],
            1,
            false,
        )
        .await;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        // Even a fallback outside the merge window needs the first segment's
        // type. The first segment itself must stay untouched.
        let mut old =
            build_json_segments(&mut dataset, &params, [vec![0], vec![1], vec![2]]).await?;
        if legacy {
            for segment in &mut old[1..] {
                let mut details = scalar::json::json_details(segment)?;
                details.target_data_type = JsonTargetDataType::Unspecified as i32;
                segment.index_details = Some(Arc::new(prost_types::Any::from_msg(&details)?));
            }
        }
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await?;
        dataset = Dataset::open(dir.as_str()).await?;
        let before = segments(&dataset, "doc_idx").await;
        let version = dataset.version_id();
        let options = OptimizeOptions::merge(window).max_rows_per_task(task_limit);
        let sibling_files = data_files(&dataset, 0..1);
        read_paths(&dataset);
        let result = dataset.optimize_indices(&options).await;
        let reads = read_paths(&dataset);
        assert!(read_any(&reads, &data_files(&dataset, 3..4)));
        assert!(!read_any(&reads, &sibling_files));
        if compatible {
            result?;
            let merged = segments(&dataset, "doc_idx").await;
            assert_eq!(merged.len(), 2);
            assert!(merged.iter().any(|segment| segment.uuid == before[0].uuid));
            for segment in &merged {
                let details = scalar::json::json_details(segment)?;
                assert_eq!(details.recorded_target_data_type(), Some(DataType::Int64));
            }
            assert_eq!(coverage(&merged), **dataset.fragment_bitmap());
            assert_scalar_query_matches_scan(&dataset, "json_get_int(doc, 'x') = 7").await;
            assert_scalar_query_matches_scan(&dataset, "json_get_int(doc, 'x') IS NULL").await;
        } else {
            let err = result.unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("expected Utf8"), "{err}");
            assert_eq!(dataset.version_id(), version);
            assert_scalar_query_matches_scan(&dataset, "json_get_string(doc, 'x') = 'a'").await;
        }
        Ok(())
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_json_split_cannot_infer_different_types(
        #[values("zonemap", "bloomfilter")] target: &str,
    ) -> Result<()> {
        // The first value agrees with the empty index's fallback. Each new
        // fragment builds a separate output, with no physical merge to catch
        // an independently inferred type.
        let mut dataset = json_dataset_with_fragments(
            "memory://",
            vec![Some("{}"), Some(r#"{"x":"a"}"#), Some(r#"{"x":7}"#)],
            1,
            false,
        )
        .await;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        dataset
            .create_index_builder(&["doc"], IndexType::Scalar, &params)
            .name("doc_idx".into())
            .fragments(vec![0])
            .await?;
        let version = dataset.version_id();
        let options = OptimizeOptions::append().max_rows_per_segment(Some(1));
        let err = dataset.optimize_indices(&options).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("JSON path 'x' expected"), "{err}");
        assert_eq!(dataset.version_id(), version);
        Ok(())
    }

    #[rstest::rstest]
    #[case::unbounded("zonemap", OptimizeOptions::merge(3))]
    #[case::zonemap_outside_window("zonemap", OptimizeOptions::merge(2).max_rows_per_task(Some(2)))]
    #[case::bloom_outside_window("bloomfilter", OptimizeOptions::merge(2).max_rows_per_task(Some(2)))]
    #[tokio::test]
    async fn test_json_first_value_in_overlay(
        #[case] target: &str,
        #[case] options: OptimizeOptions,
    ) -> Result<()> {
        let mut dataset = json_optimize_dataset("memory://", target, true).await;
        // Every document lacks y. The first value lands in the oldest segment,
        // outside the merge window when only the two newest segments are selected.
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "y",
        }));
        let old =
            build_json_segments(&mut dataset, &params, [vec![0], vec![1], vec![2, 3]]).await?;
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await?;
        dataset = update_json_row(dataset, true, JSON_ROW_UPDATE).await?;

        let plan = plan_optimize_indices(&dataset, &options).await?;
        let results = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, results, &options).await?;
        let merged = segments(&dataset, "doc_idx").await;
        assert_eq!(merged.len(), 1);
        assert_eq!(coverage(&merged), **dataset.fragment_bitmap());
        assert_eq!(
            assert_scalar_query_matches_scan(&dataset, "json_get_int(doc, 'y') = 7").await,
            [1]
        );
        assert_scalar_query_matches_scan(&dataset, "json_get_int(doc, 'y') IS NULL").await;
        Ok(())
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_json_upgrade_shares_type_across_tasks(
        #[values("zonemap", "bloomfilter", "btree", "bitmap")] target: &str,
    ) -> Result<()> {
        let dir = TempStrDir::default();
        let mut dataset =
            json_dataset_with_fragments(dir.as_str(), vec![Some("{}"); 6], 2, false).await;
        dataset.start_tracking_index_minor_versions().await?;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        let old = build_json_segments(&mut dataset, &params, [vec![0, 1], vec![2]]).await?;
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await?;
        // Only the first task sees the new value. Both segments need new keys.
        dataset = update_json_row(dataset, true, JSON_ROW_UPDATE).await?;
        crate::index::segment::test_minor_version::set(1);
        let version = dataset.version_id();
        // A budget of two admits only the second segment, four only the first.
        for budget in [2, 4] {
            dataset = Dataset::open(dir.as_str()).await?;
            read_paths(&dataset);
            let plan = plan_optimize_indices(&dataset, &OptimizeOptions::upgrade(budget)).await?;
            assert!(plan.tasks.is_empty() && plan.merges.is_empty());
            let excluded = if budget == 2 { 0..2 } else { 2..3 };
            assert!(!read_any(
                &read_paths(&dataset),
                &data_files(&dataset, excluded)
            ));
        }
        dataset = Dataset::open(dir.as_str()).await?;
        read_paths(&dataset);
        let options = OptimizeOptions::upgrade(6).max_rows_per_task(Some(2));
        let plan = plan_optimize_indices(&dataset, &options).await?;
        assert_eq!(plan.tasks.len(), 3);
        assert!(read_any(&read_paths(&dataset), &data_files(&dataset, 0..1)));
        let plan = serde_json::from_str(&serde_json::to_string(&plan)?)?;
        let results = execute_plan(&dataset, &plan).await;
        assert_eq!(results.len(), 2);
        let err = commit_optimize_indices(&mut dataset, results[..1].to_vec(), &options)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("JSON"), "{err}");
        assert_eq!(dataset.version_id(), version);
        commit_optimize_indices(&mut dataset, results, &options).await?;
        let upgraded = segments(&dataset, "doc_idx").await;
        assert_eq!(upgraded.len(), 2);
        assert!(upgraded.iter().all(|segment| segment.minor_version == 1));
        assert_eq!(coverage(&upgraded), **dataset.fragment_bitmap());
        assert_scalar_query_matches_scan(&dataset, "json_get_int(doc, 'x') = 7").await;
        assert_scalar_query_matches_scan(&dataset, "json_get_int(doc, 'x') IS NULL").await;
        Ok(())
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_json_upgrade_defers_unadmitted_type_scan(
        #[values("zonemap", "bloomfilter")] target: &str,
    ) -> Result<()> {
        let dir = TempStrDir::default();
        let mut dataset =
            json_dataset_with_fragments(dir.as_str(), vec![Some(r#"{"x":1}"#); 10], 2, false).await;
        dataset.start_tracking_index_minor_versions().await?;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        let mut old =
            build_json_segments(&mut dataset, &params, [vec![0, 1, 2, 3], vec![4]]).await?;
        for segment in &mut old {
            let mut details = scalar::json::json_details(segment)?;
            details.target_data_type = lance_index::pb::JsonTargetDataType::Unspecified as i32;
            segment.index_details = Some(Arc::new(prost_types::Any::from_msg(&details)?));
        }
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await?;
        crate::index::segment::test_minor_version::set(1);
        // Only the small segment fits. Resolving the type of the other
        // segment needs source rows, so defer before reading either one.
        for budget in [2, 10] {
            let snapshot = Dataset::open(dir.as_str()).await?;
            read_paths(&snapshot);
            let plan = plan_optimize_indices(&snapshot, &OptimizeOptions::upgrade(budget)).await?;
            let reads = read_paths(&snapshot);
            assert_eq!(read_any(&reads, &data_files(&snapshot, 0..5)), budget == 10);
            assert_eq!(plan.tasks.len(), if budget == 10 { 2 } else { 0 });
        }
        Ok(())
    }

    #[rstest::rstest]
    #[case::overlay(true)]
    #[case::rewrite(false)]
    #[tokio::test]
    async fn test_json_summary_refresh(
        #[case] overlay: bool,
        #[values("zonemap", "bloomfilter")] target: &str,
    ) -> Result<()> {
        let dir = TempStrDir::default();
        let mut dataset = json_optimize_dataset(dir.as_str(), target, overlay).await;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        dataset
            .create_index_builder(&["doc"], IndexType::Scalar, &params)
            .name("doc_idx".into())
            .await?;
        // Row 1 gains a value. Row 0, in the same fragment, must remain indexed.
        update_json_row(dataset, overlay, JSON_ROW_UPDATE).await?;
        let mut dataset = Dataset::open(dir.as_str()).await?;
        let unchanged = data_files(&dataset, 1..4);
        read_paths(&dataset);
        if overlay {
            let options = OptimizeOptions::default().max_rows_per_task(Some(2));
            let plan = plan_optimize_indices(&dataset, &options).await?;
            assert!(plan.tasks.is_empty());
            assert_eq!(plan.merges.len(), 1);
            let results = execute_plan(&dataset, &plan).await;
            commit_optimize_indices(&mut dataset, results, &options).await?;
        } else {
            dataset.optimize_indices(&OptimizeOptions::merge(1)).await?;
        }
        let reads = read_paths(&dataset);
        assert!(read_any(&reads, &data_files(&dataset, 0..1)));
        assert!(!read_any(&reads, &unchanged));
        let merged = segments(&dataset, "doc_idx").await;
        assert_eq!(merged.len(), 1);
        assert_eq!(coverage(&merged), **dataset.fragment_bitmap());
        assert_eq!(
            ids_where(&dataset, "json_get_int(doc, 'x') = 7").await,
            vec![1]
        );
        assert_eq!(
            ids_where(&dataset, "json_get_int(doc, 'x') IS NOT NULL").await,
            vec![0, 1, 2, 3, 6, 7]
        );
        for predicate in ["= 1", "IS NULL"] {
            assert_scalar_query_matches_scan(
                &dataset,
                &format!("json_get_int(doc, 'x') {predicate}"),
            )
            .await;
        }
        Ok(())
    }

    async fn build_json_summaries<const N: usize>(
        dataset: &mut Dataset,
        target: &str,
        sizes: [u64; N],
    ) -> Result<Vec<IndexMetadata>> {
        let mut old = Vec::with_capacity(sizes.len());
        for (fragment, size) in sizes.into_iter().enumerate() {
            let settings = if target == "zonemap" {
                serde_json::json!({"rows_per_zone": size})
            } else {
                serde_json::json!({"number_of_items": size, "probability": 0.01})
            };
            let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
                "target_index_type": target, "path": "x", "target_index_parameters": settings.to_string(),
            }));
            old.extend(build_json_segments(dataset, &params, [vec![fragment as u32]]).await?);
        }
        Ok(old)
    }

    async fn json_target_settings(
        dataset: &Dataset,
        segment: &IndexMetadata,
    ) -> Result<serde_json::Value> {
        let index = dataset
            .open_scalar_index_for_maintenance("doc", &segment.uuid, &NoOpMetricsCollector)
            .await?;
        let json = index
            .as_any()
            .downcast_ref::<lance_index::scalar::json::JsonIndex>()
            .unwrap();
        assert_eq!(
            json.target_type()?,
            lance_index::pb::JsonTargetDataType::Int64
        );
        let params = json.target_index().derive_index_params()?;
        let settings: serde_json::Value = serde_json::from_str(params.params.as_deref().unwrap())?;
        Ok(settings)
    }

    #[rstest::rstest]
    #[case::refresh(OptimizeOptions::default(), r#"{"x":1}"#)]
    #[case::bounded_refresh(OptimizeOptions::default().max_rows_per_task(Some(1)), r#"{"x":1}"#)]
    #[case::upgrade(OptimizeOptions::upgrade(4), r#"{"x":1}"#)]
    #[case::type_change(OptimizeOptions::upgrade(4), "{}")]
    #[tokio::test]
    async fn test_json_segment_settings(
        #[case] options: OptimizeOptions,
        #[case] initial: &str,
        #[values("zonemap", "bloomfilter")] target: &str,
    ) -> Result<()> {
        let mut dataset =
            json_dataset_with_fragments("memory://", vec![Some(initial); 4], 2, false).await;
        dataset.start_tracking_index_minor_versions().await?;
        let sizes = [2, 8];
        let old = build_json_summaries(&mut dataset, target, sizes).await?;
        let original = [old[0].uuid, old[1].uuid];
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await?;
        dataset = update_json_row(dataset, true, JSON_ROW_UPDATE).await?;
        if options.max_rows_to_upgrade.is_some() {
            crate::index::segment::test_minor_version::set(1);
        }
        if options.max_rows_to_upgrade.is_some() && initial != "{}" {
            // Without a type migration a budget can admit just one segment.
            let partial = plan_optimize_indices(&dataset, &OptimizeOptions::upgrade(2)).await?;
            assert_eq!(partial.tasks.len(), 1);
            assert_eq!(partial.tasks[0].reference.uuid, original[0]);
        }
        let plan = plan_optimize_indices(&dataset, &options).await?;
        if options.max_rows_to_upgrade.is_some() {
            assert_eq!(
                plan.tasks
                    .iter()
                    .map(|task| task.reference.uuid)
                    .collect::<Vec<_>>(),
                original
            );
        }
        let plan = serde_json::from_str(&serde_json::to_string(&plan)?)?;
        let results = execute_plan(&dataset, &plan).await;
        commit_optimize_indices(&mut dataset, results, &options).await?;
        // Check the settings loaded from each physical index, not just the task template.
        let updated = segments(&dataset, "doc_idx").await;
        assert_eq!(updated.len(), 2);
        assert_eq!(coverage(&updated), **dataset.fragment_bitmap());
        for segment in updated {
            let fragment = segment.fragment_bitmap.as_ref().unwrap().min().unwrap() as usize;
            if fragment == 1 && options.max_rows_to_upgrade.is_none() {
                assert_eq!(segment.uuid, original[1]);
            }
            let settings = json_target_settings(&dataset, &segment).await?;
            let key = if target == "zonemap" {
                // The all-null source used the Utf8 seed default. Its
                // builder settings survive the migration to numeric keys.
                assert_eq!(settings["use_seeds"], initial == "{}");
                "rows_per_zone"
            } else {
                "number_of_items"
            };
            assert_eq!(settings[key], sizes[fragment]);
        }
        assert_eq!(
            ids_where(&dataset, "json_get_int(doc, 'x') = 7").await,
            vec![1]
        );
        Ok(())
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_json_rebuild_leaves_full_segment_alone(
        #[values("zonemap", "bloomfilter")] target: &str,
    ) -> Result<()> {
        let mut dataset = json_optimize_dataset("memory://", target, false).await;
        let mut old = build_json_summaries(&mut dataset, target, [2, 4]).await?;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        old.extend(build_json_segments(&mut dataset, &params, [vec![2, 3]]).await?);
        let untouched = old[2].uuid;
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await?;

        // Only the first two segments fit together. Their incompatible
        // layouts force a rebuild, which must respect the packed window.
        let options = OptimizeOptions::merge(3).max_rows_per_segment(Some(4));
        dataset.optimize_indices(&options).await?;
        let merged = segments(&dataset, "doc_idx").await;
        assert_eq!(merged.len(), 2);
        assert!(merged.iter().any(|s| s.uuid == untouched));
        assert_eq!(coverage(&merged), **dataset.fragment_bitmap());
        assert_eq!(
            ids_where(&dataset, "json_get_int(doc, 'x') = 1").await,
            vec![0, 2, 7]
        );
        Ok(())
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_json_summary_tagged_split(
        #[values("zonemap", "bloomfilter")] target: &str,
    ) -> Result<()> {
        let mut dataset = json_optimize_dataset("memory://", target, false).await;
        let batch = dataset.scan().try_into_batch().await?;
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target, "path": "x",
        }));
        let old = build_json_segments(&mut dataset, &params, [vec![0, 1, 2, 3]]).await?;
        let original = old[0].uuid;
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await?;
        install_tagged_partition(&mut dataset).await;
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                Some(WriteParams {
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await?;

        // Only the old segment needs translation. The new fragments can be
        // built and merged in their current address space.
        let options = OptimizeOptions::append()
            .max_rows_per_task(Some(2))
            .max_rows_per_segment(Some(4));
        let plan = plan_optimize_indices(&dataset, &options).await?;
        assert_eq!(plan.tasks.len(), 4);
        assert!(plan.tasks.iter().all(|task| task.fragments.len() == 1));
        assert_eq!(plan.merges.len(), 2);
        let results = execute_plan(&dataset, &plan).await;
        assert!(
            results
                .iter()
                .all(|r| r.segment.fragment_bitmap.as_ref().unwrap().len() == 2)
        );
        commit_optimize_indices(&mut dataset, results, &options).await?;
        let current = segments(&dataset, "doc_idx").await;
        assert_eq!(current.len(), 3);
        assert!(current.iter().any(|s| s.uuid == original));
        assert_eq!(coverage(&current), **dataset.fragment_bitmap());

        // Folding the next append into a post-partition segment can reuse
        // its zones even though another owner still needs translation.
        let existing = data_files(&dataset, 0..u64::MAX);
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch.slice(0, 2))], batch.schema()),
                None,
            )
            .await?;
        read_paths(&dataset);
        let merge = OptimizeOptions::merge(1).max_rows_per_task(Some(2));
        dataset.optimize_indices(&merge).await?;
        assert!(!read_any(&read_paths(&dataset), &existing));
        assert_eq!(segments(&dataset, "doc_idx").await.len(), 3);
        assert_scalar_query_matches_scan(&dataset, "json_get_int(doc, 'x') = 1").await;
        assert_scalar_query_matches_scan(&dataset, "json_get_int(doc, 'x') IS NULL").await;

        let merge = OptimizeOptions::merge(3).max_rows_per_task(Some(2));
        let plan = plan_optimize_indices(&dataset, &merge).await?;
        assert!(plan.tasks.is_empty() && plan.merges.is_empty());
        let named = merge.index_names(vec!["doc_idx".into()]);
        let error = plan_optimize_indices(&dataset, &named).await.unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(
            error.to_string().contains("tagged fragment reuse history"),
            "{error}"
        );
        Ok(())
    }

    #[rstest::rstest]
    #[case::compatible(true, false)]
    #[case::different_settings(false, false)]
    #[case::two_merges(true, true)]
    #[case::rebuild_and_merge(false, true)]
    #[tokio::test]
    async fn test_json_summary_segment_limits(
        #[case] compatible: bool,
        #[case] second_group_indexed: bool,
        #[values("zonemap", "bloomfilter")] target: &str,
    ) -> Result<()> {
        let dir = TempStrDir::default();
        let values = [Some(r#"{"x":1}"#), Some("{}")].repeat(4);
        let mut dataset = json_dataset_with_fragments(dir.as_str(), values, 2, false).await;
        let sizes = if compatible { [2, 2] } else { [2, 4] };
        let old = if second_group_indexed {
            build_json_summaries(&mut dataset, target, [sizes[0], sizes[1], 8, 8]).await?
        } else {
            build_json_summaries(&mut dataset, target, sizes).await?
        };
        let count = old.len();
        dataset
            .commit_existing_index_segments("doc_idx", "doc", old)
            .await?;
        if !compatible {
            if !second_group_indexed {
                // Refreshing the first segment's only fragment leaves no
                // zones to copy, but its parameters still govern the merge.
                dataset = update_json_row(dataset, true, JSON_ROW_UPDATE).await?;
            }
            let sources = segments(&dataset, "doc_idx").await;
            let err = dataset
                .merge_existing_index_segments(sources[..2].to_vec())
                .await
                .unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("different"), "{err}");
        }
        // A cold reader makes a physical rebuild distinguishable from
        // reusing zones. Each output has an independent layout and row cap.
        dataset = Dataset::open(dir.as_str()).await?;
        let options = OptimizeOptions::merge(count)
            .max_rows_per_task(Some(2))
            .max_rows_per_segment(Some(4));
        read_paths(&dataset);
        let plan = plan_optimize_indices(&dataset, &options).await?;
        assert_eq!(plan.merges.len(), 2);
        let rebuilt_tasks = if compatible { 0 } else { 2 };
        let appended_tasks = if second_group_indexed { 0 } else { 2 };
        assert_eq!(plan.tasks.len(), rebuilt_tasks + appended_tasks);
        assert!(plan.tasks.iter().all(|task| task.fragments.len() == 1));
        let results = execute_plan(&dataset, &plan).await;
        let reads = read_paths(&dataset);
        assert_eq!(read_any(&reads, &data_files(&dataset, 0..2)), !compatible);
        assert_eq!(
            read_any(&reads, &data_files(&dataset, 2..4)),
            !second_group_indexed
        );
        commit_optimize_indices(&mut dataset, results, &options).await?;
        let merged = segments(&dataset, "doc_idx").await;
        assert_eq!(merged.len(), 2);
        assert_eq!(coverage(&merged), **dataset.fragment_bitmap());
        let key = if target == "zonemap" {
            "rows_per_zone"
        } else {
            "number_of_items"
        };
        for segment in &merged {
            let covered = segment.fragment_bitmap.as_ref().unwrap();
            assert_eq!(covered.len(), 2);
            let settings = json_target_settings(&dataset, segment).await?;
            let expected = if covered.contains(0) {
                sizes[0]
            } else if second_group_indexed {
                8
            } else {
                sizes[1]
            };
            assert_eq!(settings[key], expected);
        }
        assert_scalar_query_matches_scan(&dataset, "json_get_int(doc, 'x') IS NULL").await;
        Ok(())
    }
}
