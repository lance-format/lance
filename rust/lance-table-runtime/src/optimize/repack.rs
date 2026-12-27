// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Column repacking, the compaction task that rewrites some of one fragment's
//! columns into fewer data files without moving rows.
//!
//! Every `add_columns` backfill gives each fragment one more data file, and no
//! rewrite trigger counts files, so they pile up. A
//! [`CompactionTaskKind::RepackColumns`] task reads some of the fragment's
//! columns, writes them to new files, and commits the files as an
//! `Operation::DataReplacement` with `data_change: false`: the fragment id,
//! row addresses, deletions, overlays and index coverage are left as they are.
//!
//! [`CompactionTaskKind::RepackColumns`]: super::CompactionTaskKind::RepackColumns

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use arrow_schema::Schema as ArrowSchema;
use lance_core::datatypes::{Field as LanceField, Schema, format_field_path};
use lance_core::memory::{ObservedOperation, OperationScope, StageReporter};
use lance_file::reader::FileReaderOptions;
use lance_file::version::ConcreteFileVersion;
use lance_file::writer::FileWriterOptions;
use lance_table::format::{DataFile, Fragment};
use serde::{Deserialize, Serialize};

use lance_core::{Error, Result};
use lance_table::transaction::{DataReplacementGroup, Operation, TransactionBuilder};

use super::budget::{
    ConstrainedCompactionPolicy, acquire_compaction_permit, estimate_metadata_batch_size,
};
use super::column_layout::is_dead_user_slot;
use super::commit::{CompactionPhaseOutcome, publish_compaction};
use super::execution::compaction_snapshot;
use super::reader::{schema_contains_dictionary, with_io_schedulers};
use super::{
    CompactionHooks, CompactionMetrics, CompactionOptions, RepackedFiles, RewriteResult, TaskData,
};
use crate::blob::{BlobPayloadInventory, split_batch_by_bytes};
use crate::fragment::read_defaults::{
    get_default_batch_size, get_default_io_buffer_size_override, io_buffer_size,
};
use crate::fragment::validate_write_version;
use crate::write::{PRIMARY_BASE_ID, TargetBaseInfo, cleanup_data_fragments};
use crate::{FileFragment, FragReadConfig, Table, WriteSeedHook};

/// The ids of the leaf fields at and beneath `field`. The planner places a
/// column by where its leaves are: a V2.0 file can keep a struct's header
/// after the struct's last child in it was dropped.
fn leaf_ids(field: &LanceField, ids: &mut HashSet<i32>) {
    if field.children.is_empty() {
        ids.insert(field.id);
    }
    for child in &field.children {
        leaf_ids(child, ids);
    }
}

fn holds_blob(field: &LanceField) -> bool {
    field.is_blob() || field.is_blob_v2() || field.children.iter().any(holds_blob)
}

fn supports_v2_repack(fragment: &Fragment) -> bool {
    fragment.files.iter().all(|file| {
        file.file_version()
            .is_ok_and(|version| version != ConcreteFileVersion::V1)
    })
}

/// What a commit of one new file holding `columns` (top-level field ids) leaves
/// of `fragment`, or `None` when the commit would refuse that file. The file
/// stands in for the one a repack writes: it has no path and takes the version
/// of the fragment's first file.
fn propose(schema: &Schema, fragment: &Fragment, columns: &BTreeSet<i32>) -> Option<Fragment> {
    let columns: Vec<i32> = columns.iter().copied().collect();
    let fields = schema.project_by_ids(&columns, true).field_ids();
    let column_indices = (0..fields.len() as i32).collect();
    let version = fragment.files.first()?.file_version().ok()?;
    let file = DataFile::new("", fields, column_indices, version, None, None);
    fragment.replace_files(schema, &[file]).ok()
}

/// Pick the first mixed file whose live columns can move without changing any
/// other live file. The same projection and replacement rules apply at commit.
pub(super) fn plan_fragment_reclaim(
    schema: &Schema,
    schema_ids: &HashSet<i32>,
    shared_paths: &HashSet<&str>,
    fragment: &Fragment,
) -> Option<Vec<Vec<i32>>> {
    if !supports_v2_repack(fragment) {
        return None;
    }
    let spilled = fragment.spilled_row_lineage_field_ids();
    let is_live = |file: &DataFile| file.fields.iter().any(|id| schema_ids.contains(id));
    fragment.files.iter().enumerate().find_map(|(index, file)| {
        if file.base_id.is_some()
            || shared_paths.contains(file.path.as_str())
            || !is_live(file)
            || file.fields.iter().any(|id| spilled.contains(id))
            || !file
                .fields
                .iter()
                .any(|id| is_dead_user_slot(*id, schema_ids))
        {
            return None;
        }

        let coverage = file.covered_field_ids(schema);
        let mut columns = BTreeSet::new();
        for field in &schema.fields {
            let mut leaves = HashSet::new();
            leaf_ids(field, &mut leaves);
            if leaves.is_disjoint(&coverage) {
                continue;
            }
            if !leaves.is_subset(&coverage) || holds_blob(field) {
                return None;
            }
            columns.insert(field.id);
        }
        if columns.is_empty() {
            return None;
        }
        let after = propose(schema, fragment, &columns)?;
        let other_live_files =
            fragment
                .files
                .iter()
                .enumerate()
                .filter_map(|(other_index, other)| {
                    (other_index != index && is_live(other)).then_some(other)
                });
        let surviving_live_files = after
            .files
            .iter()
            .filter(|file| !file.path.is_empty() && is_live(file));
        if after
            .files
            .iter()
            .any(|remaining| remaining.path == file.path && remaining.base_id.is_none())
            || !surviving_live_files.eq(other_live_files)
        {
            return None;
        }
        Some(vec![columns.into_iter().collect()])
    })
}

/// The new files a repack of `fragment` should write, each the top-level
/// field ids it holds, or `None` when no repack is due. One is due when
/// `live_files`, the fragment's [`FragmentColumnLayoutStats::live_file_count`],
/// is above `max_files` and at least two files can be emptied together.
///
/// Each proposal merges whole files and is applied with
/// [`Fragment::replace_files`], as the commit will apply it; it takes only the
/// files the commit drops. Unless the limit is 1 or a file must stay anyway,
/// one file is kept when a proposal can leave one: a proposal leaving the
/// largest file in place wins, then the one leaving the fewest live files.
///
/// [`FragmentColumnLayoutStats::live_file_count`]: super::column_layout::FragmentColumnLayoutStats::live_file_count
#[doc(hidden)]
pub fn plan_fragment_repack(
    schema: &Schema,
    fragment: &Fragment,
    live_files: usize,
    max_files: usize,
) -> Option<Vec<Vec<i32>>> {
    if live_files <= max_files {
        return None;
    }
    // A V1 file cannot tombstone single fields.
    if !supports_v2_repack(fragment) {
        return None;
    }
    let schema_ids: HashSet<i32> = schema.fields_pre_order().map(|field| field.id).collect();
    let is_live = |file: &DataFile| file.fields.iter().any(|id| schema_ids.contains(id));
    let spilled = fragment.spilled_row_lineage_field_ids();
    let live: Vec<(&DataFile, HashSet<i32>)> = fragment
        .files
        .iter()
        .filter(|file| is_live(file))
        .map(|file| (file, file.covered_field_ids(schema)))
        .collect();
    let covered: HashSet<i32> = live.iter().flat_map(|(_, ids)| ids).copied().collect();
    let column_leaves: Vec<(i32, HashSet<i32>)> = schema
        .fields
        .iter()
        .map(|field| {
            let mut ids = HashSet::new();
            leaf_ids(field, &mut ids);
            (field.id, ids)
        })
        .collect();
    let movable: HashSet<i32> = schema
        .fields
        .iter()
        .zip(&column_leaves)
        .filter(|(field, (_, leaves))| {
            !leaves.is_disjoint(&covered) && !holds_blob(field) && leaves.is_subset(&covered)
        })
        .map(|(field, _)| field.id)
        .collect();
    // The top-level columns each live file holds data for.
    let file_columns: Vec<BTreeSet<i32>> = live
        .iter()
        .map(|(_, coverage)| {
            column_leaves
                .iter()
                .filter(|(_, leaves)| !leaves.is_disjoint(coverage))
                .map(|(column, _)| *column)
                .collect()
        })
        .collect();
    let holds_lineage = |file: &DataFile| file.fields.iter().any(|id| spilled.contains(id));
    let lineage_columns: BTreeSet<i32> = live
        .iter()
        .zip(&file_columns)
        .filter(|((file, _), _)| holds_lineage(file))
        .flat_map(|(_, columns)| columns.iter().copied())
        .collect();
    // The live files a merge may take: every column can move (no blob, all of
    // its leaves in the fragment's files), and moving them takes nothing out
    // of a file holding spilled lineage, which the new files do not carry.
    let candidates: Vec<usize> = (0..live.len())
        .filter(|index| {
            let columns = &file_columns[*index];
            !columns.is_empty()
                && !holds_lineage(live[*index].0)
                && columns.is_disjoint(&lineage_columns)
                && columns.iter().all(|column| movable.contains(column))
        })
        .collect();
    let columns_of = |files: &[usize]| -> BTreeSet<i32> {
        files
            .iter()
            .flat_map(|index| file_columns[*index].iter().copied())
            .collect()
    };
    // Shrinks `files` to those the commit of moving all their columns drops,
    // and returns them with the post-image; `None` once fewer than two are
    // left or the commit would refuse one new file holding all their columns.
    // A file can hold the struct header of a column it has no data for, so
    // taking one file out of the set can keep another alive.
    let merge = |mut files: Vec<usize>| loop {
        if files.len() < 2 {
            return None;
        }
        let after = propose(schema, fragment, &columns_of(&files))?;
        let dropped: Vec<usize> = files
            .iter()
            .copied()
            .filter(|index| {
                !after
                    .files
                    .iter()
                    .any(|file| file.path == live[*index].0.path)
            })
            .collect();
        if dropped.len() == files.len() {
            return Some((files, after));
        }
        files = dropped;
    };

    let (all, _) = merge(candidates)?;
    let holding = file_columns.iter().filter(|c| !c.is_empty()).count();
    let merged = if all.len() < holding || max_files == 1 {
        all
    } else {
        let mut by_size = all.clone();
        by_size.sort_by_key(|index| {
            std::cmp::Reverse((
                live[*index].0.file_size_bytes.get().map(|size| size.get()),
                file_columns[*index].len(),
            ))
        });
        let largest = by_size[0];
        // For each file kept: merge the files sharing no column with it,
        // which leaves its data in place, or every other file as long as the
        // kept file keeps a column.
        let proposals = by_size.iter().flat_map(|kept| {
            let untouched = all
                .iter()
                .copied()
                .filter(|index| file_columns[*index].is_disjoint(&file_columns[*kept]))
                .collect();
            let others = merge(all.iter().copied().filter(|i| i != kept).collect())
                .filter(|(files, _)| !file_columns[*kept].is_subset(&columns_of(files)));
            [merge(untouched), others].into_iter().flatten()
        });
        let mut best: Option<((bool, usize), Vec<usize>)> = None;
        for (files, after) in proposals {
            let live_after = after.files.iter().filter(|file| is_live(file)).count();
            let score = (files.contains(&largest), live_after);
            if best
                .as_ref()
                .is_none_or(|(best_score, _)| score < *best_score)
            {
                best = Some((score, files));
            }
            // Every proposal leaves at least the new file and the file kept.
            if score == (false, 2) {
                break;
            }
        }
        best.map_or(all, |(_, files)| files)
    };
    Some(vec![columns_of(&merged).into_iter().collect()])
}

/// Specification of one output data file in an explicit column repack task.
///
/// `columns` lists the top-level Lance field IDs written together into the new
/// data file. `output_base_id` selects a registered non-primary base (`Some`)
/// or the dataset's primary storage (`None`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepackFileSpec {
    /// Top-level field IDs placed into this output file.
    pub columns: Vec<i32>,
    /// Optional registered non-primary output base ID (`None` = primary storage).
    pub output_base_id: Option<u32>,
}

/// Caller request describing how to repack columns of one fragment into
/// explicit output files and optional registered bases.
///
/// Because Lance data files are immutable, repacking only a subset of columns
/// from a single-file fragment tombstones those columns in the original file
/// without reclaiming its bytes on hot storage. To move cold columns off hot
/// storage and drop the original combined file, cover all live top-level
/// columns across `files` (for example, one hot file and one cold file).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepackFragmentRequest {
    /// Target fragment ID in the current snapshot.
    pub fragment_id: u64,
    /// New column-group files to write for this fragment.
    pub files: Vec<RepackFileSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct RepackTask {
    fragment: Fragment,
    files: Vec<RepackFileSpec>,
}

/// A plan for repacking columns into explicit files and registered bases.
///
/// Its serialized form is scoped to this API. Apply the whole plan with
/// [execute_repack_plan_with_output_bases] so file writes and the commit use
/// one dataset handle. As with other compaction plans, transaction properties
/// are only carried by the in-memory plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepackPlanWithOutputBases {
    tasks: Vec<RepackTask>,
    read_version: u64,
    options: CompactionOptions,
    /// Set only for the explicit regroup path, which publishes the new files
    /// inside a V2 composite that also changes the column-group definitions.
    /// A plain repack keeps every group on its definition base.
    #[serde(default)]
    group_actions: bool,
}

impl RepackPlanWithOutputBases {
    /// Number of fragments to repack.
    pub fn num_tasks(&self) -> usize {
        self.tasks.len()
    }

    /// Dataset version this plan was built against.
    pub fn read_version(&self) -> u64 {
        self.read_version
    }

    /// Compaction options carried by this plan.
    pub fn options(&self) -> &CompactionOptions {
        &self.options
    }

    /// Whether this plan carries the group actions of an explicit regroup.
    pub fn has_group_actions(&self) -> bool {
        self.group_actions
    }
}

// This API writes one file per explicit column group, in sequence. Limit
// options to those the repack reader, encoder, and commit actually consume.
fn validate_repack_options(options: &CompactionOptions) -> Result<()> {
    let supported = CompactionOptions {
        batch_size: options.batch_size,
        io_buffer_size: options.io_buffer_size,
        data_cache_bytes: options.data_cache_bytes,
        data_storage_version: options.data_storage_version,
        transaction_properties: options.transaction_properties.clone(),
        ..Default::default()
    };
    if *options != supported {
        return Err(Error::invalid_input(
            "explicit column repacks only support batch_size, io_buffer_size, data_cache_bytes, \
             data_storage_version, and transaction_properties overrides",
        ));
    }
    if let Some(size) = options.batch_size
        && (size == 0 || u32::try_from(size).is_err())
    {
        return Err(Error::invalid_input(format!(
            "explicit column repack batch_size must be in 1..={}, got {size}",
            u32::MAX
        )));
    }
    if options.io_buffer_size == Some(0) {
        return Err(Error::invalid_input(
            "explicit column repack io_buffer_size must be greater than zero",
        ));
    }
    Ok(())
}

/// The fragment a task targets, taken from `snapshot` rather than from the
/// task. The data written replaces the snapshot's files under
/// `data_change: false`, so a task planned against another table, branch,
/// or version must be refused instead of copying its files' values.
fn snapshot_fragment<'a>(snapshot: &'a Table, planned: &Fragment) -> Result<&'a Fragment> {
    let fragment = snapshot.view().find_fragment(planned.id).ok_or_else(|| {
        Error::invalid_input(format!(
            "column repack fragment {} is not present in snapshot version {}",
            planned.id, snapshot.manifest.version
        ))
    })?;
    if fragment != planned {
        return Err(Error::invalid_input(format!(
            "column repack task for fragment {} does not match snapshot version {}; \
             it was planned against a different table, branch, or version",
            planned.id, snapshot.manifest.version
        )));
    }
    Ok(fragment)
}

fn validate_repack_output_base(dataset: &Table, base_id: u32) -> Result<()> {
    if base_id == PRIMARY_BASE_ID || !dataset.manifest.base_paths.contains_key(&base_id) {
        return Err(Error::invalid_input(format!(
            "column repack output base ID {base_id} must be a registered non-primary base"
        )));
    }
    Ok(())
}

/// Keep a plain column repack from changing a column-group layout.
///
/// On a column-group table each output file must stay with the group whose
/// columns it holds and on that group's definition base. Moving a group to
/// another base, or merging fields of different groups into one file, needs an
/// explicit column-group action (`move_column_group` for Q4, or
/// `regroup_column_groups` for a split/merge); the regroup path marks its plan
/// with `group_actions` to state that such an action commits with the files.
fn validate_repack_group_placement(
    dataset: &Table,
    fragment: &Fragment,
    files: &[RepackFileSpec],
) -> Result<()> {
    if !dataset.manifest.has_column_groups() {
        return Ok(());
    }
    let definitions = dataset.manifest.effective_column_groups()?;
    let mut field_group: HashMap<i32, usize> = HashMap::new();
    for (group_idx, definition) in definitions.iter().enumerate() {
        for field_id in &definition.field_ids {
            field_group.insert(*field_id, group_idx);
        }
    }
    for spec in files {
        let mut group: Option<usize> = None;
        let mut ungrouped: Vec<i32> = Vec::new();
        for column in &spec.columns {
            match field_group.get(column) {
                Some(&column_group) => match group {
                    Some(previous) if previous != column_group => {
                        return Err(Error::invalid_input(format!(
                            "column repack for fragment {} puts fields of column groups {} and \
                             {} in one output file; a plain repack keeps one group per file. \
                             Use Dataset::regroup_column_groups to split or merge groups",
                            fragment.id, previous, column_group
                        )));
                    }
                    _ => group = Some(column_group),
                },
                None => ungrouped.push(*column),
            }
        }
        if !ungrouped.is_empty() {
            if group.is_some() {
                return Err(Error::invalid_input(format!(
                    "column repack for fragment {} puts ungrouped fields {ungrouped:?} together \
                     with fields of column group {}; ungrouped fields stay in a root file",
                    fragment.id,
                    group.unwrap_or_default()
                )));
            }
            if spec.output_base_id.is_some() {
                return Err(Error::invalid_input(format!(
                    "column repack for fragment {} would move ungrouped fields {ungrouped:?} to \
                     {}; ungrouped fields stay at the dataset root",
                    fragment.id,
                    spec.output_base_id.unwrap_or_default()
                )));
            }
            continue;
        }
        let Some(column_group) = group else {
            continue;
        };
        let required_base = definitions[column_group].base_id;
        if spec.output_base_id != required_base {
            return Err(Error::invalid_input(format!(
                "column repack for fragment {} would move column group {} (fields {:?}) from {} \
                 to {}; a plain repack keeps every group on its definition base. Change the \
                 group's base with move_column_group (Q4) or regroup_column_groups instead",
                fragment.id,
                column_group,
                spec.columns,
                describe_repack_base(required_base),
                describe_repack_base(spec.output_base_id)
            )));
        }
    }
    Ok(())
}

fn describe_repack_base(base_id: Option<u32>) -> String {
    match base_id {
        Some(base_id) => format!("registered base {base_id}"),
        None => "the dataset root".to_string(),
    }
}

fn validate_repack_fragment_spec(
    dataset: &Table,
    fragment: &Fragment,
    files: &[RepackFileSpec],
    options: &CompactionOptions,
    group_actions: bool,
) -> Result<()> {
    let write_version = options.write_version(dataset);
    validate_write_version(
        dataset.manifest.data_storage_format.lance_file_format(),
        write_version,
    )?;
    if write_version == ConcreteFileVersion::V1 {
        return Err(Error::not_supported_source(
            "explicit column repacks require a V2 file version".into(),
        ));
    }
    if !supports_v2_repack(fragment) {
        return Err(Error::not_supported_source(
            format!(
                "cannot repack fragment {} because it contains legacy V1 data files",
                fragment.id
            )
            .into(),
        ));
    }
    if files.is_empty() {
        return Err(Error::invalid_input(format!(
            "column repack request for fragment {} must specify at least one output file",
            fragment.id
        )));
    }
    let schema = dataset.schema();
    let spilled = fragment.spilled_row_lineage_field_ids();
    let mut assigned = HashSet::new();
    let mut simulated = fragment.clone();
    for spec in files {
        if spec.columns.is_empty() {
            return Err(Error::invalid_input(format!(
                "column repack file spec for fragment {} must include at least one column field ID",
                fragment.id
            )));
        }
        if let Some(base_id) = spec.output_base_id {
            validate_repack_output_base(dataset, base_id)?;
        }
        let mut spec_set = BTreeSet::new();
        for &col_id in &spec.columns {
            let Some(field) = schema.fields.iter().find(|field| field.id == col_id) else {
                return Err(Error::invalid_input(format!(
                    "column repack field ID {col_id} is not a top-level field in the table schema"
                )));
            };
            if holds_blob(field) {
                return Err(Error::not_supported_source(
                    format!(
                        "column repack with output bases does not support Blob column '{}' (field ID {col_id})",
                        field.name
                    )
                    .into(),
                ));
            }
            if spilled.contains(&col_id) {
                return Err(Error::not_supported_source(
                    format!("column repack cannot move spilled row-lineage field ID {col_id}")
                        .into(),
                ));
            }
            if !assigned.insert(col_id) {
                return Err(Error::invalid_input(format!(
                    "column repack for fragment {} repeats top-level field ID {col_id}",
                    fragment.id
                )));
            }
            spec_set.insert(col_id);
        }
        let next = propose(schema, &simulated, &spec_set).ok_or_else(|| {
            Error::invalid_input(format!(
                "column repack for fragment {} with columns {:?} would not form a valid replacement",
                fragment.id, spec.columns
            ))
        })?;
        simulated = next;
    }
    if !group_actions {
        validate_repack_group_placement(dataset, fragment, files)?;
    }
    Ok(())
}

/// Plan explicit per-fragment column repacks with optional registered output bases.
pub fn plan_repack_columns_with_output_bases(
    dataset: &Table,
    requests: Vec<RepackFragmentRequest>,
    options: CompactionOptions,
) -> Result<RepackPlanWithOutputBases> {
    plan_repack_columns_impl(dataset, requests, options, false)
}

/// Plan explicit column repacks for a caller that commits the files together
/// with the V2 column-group actions that own the new layout (the explicit
/// regroup API). Unlike a plain repack, the output bases may differ from the
/// current group definitions because the same commit moves the groups.
#[doc(hidden)]
pub fn plan_repack_columns_for_group_actions(
    dataset: &Table,
    requests: Vec<RepackFragmentRequest>,
    options: CompactionOptions,
) -> Result<RepackPlanWithOutputBases> {
    plan_repack_columns_impl(dataset, requests, options, true)
}

fn plan_repack_columns_impl(
    dataset: &Table,
    requests: Vec<RepackFragmentRequest>,
    options: CompactionOptions,
    group_actions: bool,
) -> Result<RepackPlanWithOutputBases> {
    validate_repack_options(&options)?;
    let write_version = options.write_version(dataset);
    validate_write_version(
        dataset.manifest.data_storage_format.lance_file_format(),
        write_version,
    )?;

    let mut seen_fragments = HashSet::with_capacity(requests.len());
    let mut tasks = Vec::with_capacity(requests.len());
    let mut plan_options = options;
    plan_options.data_storage_version = Some(write_version.to_selector());

    for request in requests {
        if !seen_fragments.insert(request.fragment_id) {
            return Err(Error::invalid_input(format!(
                "duplicate fragment ID {} in explicit column repack plan",
                request.fragment_id
            )));
        }
        let fragment = dataset
            .view()
            .find_fragment(request.fragment_id)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "fragment {} is not present in snapshot version {}",
                    request.fragment_id, dataset.manifest.version
                ))
            })?;
        validate_repack_fragment_spec(
            dataset,
            fragment,
            &request.files,
            &plan_options,
            group_actions,
        )?;
        tasks.push(RepackTask {
            fragment: fragment.clone(),
            files: request.files,
        });
    }

    Ok(RepackPlanWithOutputBases {
        tasks,
        read_version: dataset.manifest.version,
        options: plan_options,
        group_actions,
    })
}

/// Execute and commit an explicit column-repack plan with per-file registered output bases.
pub async fn execute_repack_plan_with_output_bases(
    table: &mut Table,
    plan: RepackPlanWithOutputBases,
    hooks: &CompactionHooks<'_>,
) -> Result<CompactionMetrics> {
    validate_repack_options(&plan.options)?;
    if plan.tasks.is_empty() {
        return Ok(CompactionMetrics::default());
    }
    let scope = OperationScope::start(ObservedOperation::Compaction, || None)?;
    let stages = scope.stages();
    let snapshot = compaction_snapshot(table, plan.read_version).await?;

    let mut fragments = Vec::with_capacity(plan.tasks.len());
    let mut seen = HashSet::with_capacity(plan.tasks.len());
    let mut base_ids = BTreeSet::new();
    for task in &plan.tasks {
        if !seen.insert(task.fragment.id) {
            return Err(Error::invalid_input(format!(
                "duplicate fragment ID {} in explicit column repack plan",
                task.fragment.id
            )));
        }
        let fragment = snapshot_fragment(snapshot.as_ref(), &task.fragment)?;
        validate_repack_fragment_spec(
            snapshot.as_ref(),
            fragment,
            &task.files,
            &plan.options,
            plan.group_actions,
        )?;
        base_ids.extend(task.files.iter().filter_map(|spec| spec.output_base_id));
        fragments.push(fragment);
    }

    let mut target_bases = HashMap::with_capacity(base_ids.len());
    for base_id in base_ids {
        let base = &snapshot.manifest.base_paths[&base_id];
        target_bases.insert(
            base_id,
            TargetBaseInfo {
                base_id,
                storage: snapshot.storage(Some(base_id)).await?,
                base_dir: base.extract_path(snapshot.state.session.store_registry())?,
                is_dataset_root: base.is_dataset_root,
            },
        );
    }

    let execution_stage = stages.start("repack_files");
    let mut results = Vec::with_capacity(plan.tasks.len());
    for (task, fragment) in plan.tasks.iter().zip(fragments) {
        match execute_repack_with_targets(
            snapshot.as_ref(),
            fragment,
            &task.files,
            &target_bases,
            &plan.options,
            hooks,
        )
        .await
        {
            Ok(result) => results.push(result),
            Err(err) => {
                let cleanup_bases: Vec<_> = target_bases.values().cloned().collect();
                let cleanup_ref = (!cleanup_bases.is_empty()).then_some(cleanup_bases.as_slice());
                for done in results {
                    if let Some(repacked) = done.repacked_files {
                        discard(
                            snapshot.as_ref(),
                            repacked.fragment_id,
                            repacked.files,
                            cleanup_ref,
                        )
                        .await;
                    }
                }
                return Err(err);
            }
        }
    }
    drop(snapshot);
    execution_stage.complete();

    let created_blob_payloads = BlobPayloadInventory::default();
    let metrics = super::commit::commit_fresh_compaction(
        table,
        results,
        &plan.options,
        hooks,
        &stages,
        &created_blob_payloads,
        &target_bases,
    )
    .await?;
    scope.finish();
    Ok(metrics)
}

/// The files an explicit column-repack plan wrote, before any commit.
///
/// Returned by [`execute_repack_plan_files`] to a caller that publishes the
/// files itself (for example inside a V2 composite that also changes column
/// group definitions).
pub struct RepackedPlanFiles {
    /// Dataset version the plan was built against.
    pub read_version: u64,
    /// New files written per task, in plan task order.
    pub repacked: Vec<RepackedFiles>,
    /// Counts of files written by the tasks.
    pub metrics: CompactionMetrics,
    /// Registered target bases the task files were written to, kept so a
    /// caller that abandons the files can delete them.
    target_bases: Vec<TargetBaseInfo>,
}

impl RepackedPlanFiles {
    /// An empty result: no files written.
    pub fn empty() -> Self {
        Self {
            read_version: 0,
            repacked: Vec::new(),
            metrics: CompactionMetrics::default(),
            target_bases: Vec::new(),
        }
    }
}

/// Execute an explicit column-repack plan and return its new files without
/// committing them.
///
/// The files are fresh and unreferenced until the caller publishes them. A
/// failure while writing deletes everything this call wrote; a caller that
/// gives up before attempting a commit should call
/// [`cleanup_repacked_plan_files`]. Once a commit has been attempted, files
/// from a failed attempt must be left for dataset GC: the commit may have
/// landed even if its response was lost.
pub async fn execute_repack_plan_files(
    table: &Table,
    plan: RepackPlanWithOutputBases,
    hooks: &CompactionHooks<'_>,
) -> Result<RepackedPlanFiles> {
    validate_repack_options(&plan.options)?;
    if plan.tasks.is_empty() {
        return Ok(RepackedPlanFiles {
            read_version: plan.read_version,
            repacked: Vec::new(),
            metrics: CompactionMetrics::default(),
            target_bases: Vec::new(),
        });
    }
    let scope = OperationScope::start(ObservedOperation::Compaction, || None)?;
    let stages = scope.stages();
    let snapshot = compaction_snapshot(table, plan.read_version).await?;

    let mut fragments = Vec::with_capacity(plan.tasks.len());
    let mut seen = HashSet::with_capacity(plan.tasks.len());
    let mut base_ids = BTreeSet::new();
    for task in &plan.tasks {
        if !seen.insert(task.fragment.id) {
            return Err(Error::invalid_input(format!(
                "duplicate fragment ID {} in explicit column repack plan",
                task.fragment.id
            )));
        }
        let fragment = snapshot_fragment(snapshot.as_ref(), &task.fragment)?;
        validate_repack_fragment_spec(
            snapshot.as_ref(),
            fragment,
            &task.files,
            &plan.options,
            plan.group_actions,
        )?;
        base_ids.extend(task.files.iter().filter_map(|spec| spec.output_base_id));
        fragments.push(fragment);
    }

    let mut target_bases = HashMap::with_capacity(base_ids.len());
    for base_id in base_ids {
        let base = &snapshot.manifest.base_paths[&base_id];
        target_bases.insert(
            base_id,
            TargetBaseInfo {
                base_id,
                storage: snapshot.storage(Some(base_id)).await?,
                base_dir: base.extract_path(snapshot.state.session.store_registry())?,
                is_dataset_root: base.is_dataset_root,
            },
        );
    }
    let cleanup_bases: Vec<_> = target_bases.values().cloned().collect();
    let cleanup_ref = (!cleanup_bases.is_empty()).then_some(cleanup_bases.as_slice());

    let execution_stage = stages.start("repack_files");
    let mut results = Vec::with_capacity(plan.tasks.len());
    for (task, fragment) in plan.tasks.iter().zip(fragments) {
        match execute_repack_with_targets(
            snapshot.as_ref(),
            fragment,
            &task.files,
            &target_bases,
            &plan.options,
            hooks,
        )
        .await
        {
            Ok(result) => results.push(result),
            Err(err) => {
                for done in results {
                    if let Some(repacked) = done.repacked_files {
                        discard(
                            snapshot.as_ref(),
                            repacked.fragment_id,
                            repacked.files,
                            cleanup_ref,
                        )
                        .await;
                    }
                }
                return Err(err);
            }
        }
    }
    drop(snapshot);
    execution_stage.complete();
    scope.finish();

    let mut metrics = CompactionMetrics::default();
    let mut repacked = Vec::with_capacity(results.len());
    for result in results {
        metrics += result.metrics;
        if let Some(files) = result.repacked_files {
            repacked.push(files);
        }
    }
    Ok(RepackedPlanFiles {
        read_version: plan.read_version,
        repacked,
        metrics,
        target_bases: cleanup_bases,
    })
}

/// Delete the data files a caller received from
/// [`execute_repack_plan_files`] and decided not to publish.
///
/// Only call this before the commit was attempted: once a commit may have
/// landed, the files may be referenced and belong to dataset GC.
pub async fn cleanup_repacked_plan_files(table: &Table, files: &RepackedPlanFiles) {
    let cleanup_ref = (!files.target_bases.is_empty()).then_some(files.target_bases.as_slice());
    for repacked in &files.repacked {
        discard(
            table,
            repacked.fragment_id,
            repacked.files.clone(),
            cleanup_ref,
        )
        .await;
    }
}

/// Write one new file per entry of `files` (the top-level field ids it holds)
/// for repack task `task`, against `dataset`, which must be at the plan's
/// read version.
pub(super) async fn execute_repack(
    dataset: &Table,
    task: &TaskData,
    files: &[Vec<i32>],
    options: &CompactionOptions,
    hooks: &CompactionHooks<'_>,
) -> Result<RewriteResult> {
    let [fragment] = task.fragments.as_slice() else {
        return Err(Error::invalid_input(format!(
            "a RepackColumns task names exactly one fragment, got {}",
            task.fragments.len()
        )));
    };
    if task.output_clustering_id.is_some() || !task.output_metadata.is_empty() {
        return Err(Error::invalid_input(
            "a RepackColumns task writes no new fragment, so it takes no output_clustering_id \
             or output_metadata",
        ));
    }
    // A consolidation task only names columns. On a column-group table each
    // output file stays with its group on the group's definition base, exactly
    // as the group's existing files do; writing to the root would move a
    // false-base group's data off its base.
    let definitions = dataset.manifest.effective_column_groups()?;
    let is_grouped = dataset.manifest.has_column_groups() && !definitions.is_empty();
    let mut field_group: HashMap<i32, usize> = HashMap::new();
    if is_grouped {
        for (group_idx, definition) in definitions.iter().enumerate() {
            for field_id in &definition.field_ids {
                field_group.insert(*field_id, group_idx);
            }
        }
    }
    let mut specs: Vec<RepackFileSpec> = Vec::with_capacity(files.len());
    let mut base_ids = BTreeSet::new();
    for columns in files {
        let output_base_id = if is_grouped {
            let mut group: Option<usize> = None;
            for column in columns {
                let Some(&column_group) = field_group.get(column) else {
                    return Err(Error::invalid_input(format!(
                        "column repack task for fragment {} includes field {column}, which is not \
                         a member of any column group; a grouped consolidation keeps each group \
                         on its definition base",
                        fragment.id
                    )));
                };
                match group {
                    Some(previous) if previous != column_group => {
                        return Err(Error::invalid_input(format!(
                            "column repack task for fragment {} mixes fields of column groups {} \
                             and {} in one output file; a grouped consolidation keeps one group \
                             per file",
                            fragment.id, previous, column_group
                        )));
                    }
                    _ => group = Some(column_group),
                }
            }
            let Some(column_group) = group else {
                return Err(Error::invalid_input(format!(
                    "column repack task for fragment {} has an empty column set",
                    fragment.id
                )));
            };
            let base_id = definitions[column_group].base_id;
            if let Some(base_id) = base_id {
                base_ids.insert(base_id);
            }
            base_id
        } else {
            None
        };
        specs.push(RepackFileSpec {
            columns: columns.clone(),
            output_base_id,
        });
    }
    let mut target_bases = HashMap::with_capacity(base_ids.len());
    for base_id in base_ids {
        let base = dataset.manifest.base_paths.get(&base_id).ok_or_else(|| {
            Error::invalid_input(format!(
                "column group names base ID {base_id}, which is not registered in base_paths"
            ))
        })?;
        target_bases.insert(
            base_id,
            TargetBaseInfo {
                base_id,
                storage: dataset.storage(Some(base_id)).await?,
                base_dir: base.extract_path(dataset.state.session.store_registry())?,
                is_dataset_root: base.is_dataset_root,
            },
        );
    }
    execute_repack_with_targets(dataset, fragment, &specs, &target_bases, options, hooks).await
}

async fn execute_repack_with_targets(
    dataset: &Table,
    fragment: &Fragment,
    files: &[RepackFileSpec],
    target_bases: &HashMap<u32, TargetBaseInfo>,
    options: &CompactionOptions,
    hooks: &CompactionHooks<'_>,
) -> Result<RewriteResult> {
    execute_repack_with_targets_and_policy(
        dataset,
        fragment,
        files,
        target_bases,
        options,
        hooks,
        ConstrainedCompactionPolicy::current(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_repack_with_targets_and_policy(
    dataset: &Table,
    fragment: &Fragment,
    files: &[RepackFileSpec],
    target_bases: &HashMap<u32, TargetBaseInfo>,
    options: &CompactionOptions,
    hooks: &CompactionHooks<'_>,
    constrained_policy: Option<ConstrainedCompactionPolicy>,
) -> Result<RewriteResult> {
    let write_version = options.write_version(dataset);
    validate_write_version(
        dataset.manifest.data_storage_format.lance_file_format(),
        write_version,
    )?;

    let _compaction_permit = match constrained_policy {
        Some(policy) => Some(acquire_compaction_permit(policy.max_concurrent_tasks).await),
        None => None,
    };

    // Copy the base values of every physical row, deleted ones included,
    // as `data_change: false` requires. The overlays and the deletion file
    // stay on the fragment and keep applying to the new files.
    let mut base = fragment.clone();
    base.overlays.clear();
    base.deletion_file = None;
    let source = FileFragment::new(Arc::new(dataset.clone()), base);
    let schema = dataset.schema();
    let batch_size = options.batch_size.map(|size| size as u32);
    let mut file_writer_options = options.file_writer_options();
    if file_writer_options.data_cache_bytes.is_none()
        && let Some(policy) = constrained_policy
    {
        file_writer_options.data_cache_bytes = Some(policy.writer_data_cache_bytes);
    }
    let read_config = task_read_config(dataset, options, constrained_policy);
    let dataset_file_reader_options = dataset.file_reader_options();

    let cleanup_bases: Vec<_> = target_bases.values().cloned().collect();
    let cleanup_ref = (!cleanup_bases.is_empty()).then_some(cleanup_bases.as_slice());

    let mut written: Vec<DataFile> = Vec::with_capacity(files.len());
    for spec in files {
        let paths: Vec<_> = schema
            .fields
            .iter()
            .filter(|field| spec.columns.contains(&field.id))
            .map(|field| format_field_path(&[&field.name]))
            .collect();
        let names: Vec<_> = paths.iter().map(String::as_str).collect();
        let target_base = match spec.output_base_id {
            Some(base_id) => Some(target_bases.get(&base_id).cloned().ok_or_else(|| {
                Error::internal(format!(
                    "repack output base ID {base_id} was not resolved before execution"
                ))
            })?),
            None => None,
        };
        let file = write_one_file(
            &source,
            schema,
            &names,
            batch_size,
            write_version,
            &file_writer_options,
            &read_config,
            dataset_file_reader_options,
            hooks.write_seeds.clone(),
            target_base,
            constrained_policy,
        )
        .await;
        match file {
            Ok(file) => written.push(file),
            Err(err) => {
                discard(dataset, fragment.id, written, cleanup_ref).await;
                return Err(err);
            }
        }
    }

    let after = match fragment.replace_files(schema, &written) {
        Ok(after) => after,
        Err(err) => {
            discard(dataset, fragment.id, written, cleanup_ref).await;
            return Err(err);
        }
    };
    let metrics = CompactionMetrics {
        files_added: written.len(),
        files_removed: fragment.files.len() + written.len() - after.files.len(),
        ..Default::default()
    };
    Ok(RewriteResult {
        metrics,
        new_fragments: Vec::new(),
        read_version: dataset.manifest.version,
        original_fragments: Vec::new(),
        row_addrs: None,
        repacked_files: Some(RepackedFiles {
            fragment_id: fragment.id,
            files: written,
        }),
    })
}

/// Delete the files a repack task of fragment `fragment_id` wrote before it
/// failed.
async fn discard(
    dataset: &Table,
    fragment_id: u64,
    files: Vec<DataFile>,
    target_bases: Option<&[TargetBaseInfo]>,
) {
    let partial = Fragment {
        files,
        ..Fragment::new(fragment_id)
    };
    cleanup_data_fragments(
        &dataset.state.storage,
        &dataset.state.base,
        target_bases,
        &[partial],
    )
    .await;
}

/// How a repack task reads its fragment: through one scheduler for the
/// dataset's own files and one per base for files in other bases, such as the
/// source of a shallow clone. Repack reads are not admitted by a read memory
/// limit, so they keep their I/O buffer.
fn task_read_config(
    table: &Table,
    options: &CompactionOptions,
    constrained_policy: Option<ConstrainedCompactionPolicy>,
) -> FragReadConfig {
    let io_buffer = io_buffer_size(options.io_buffer_size, false).or_else(|| {
        get_default_io_buffer_size_override()
            .or_else(|| constrained_policy.map(|policy| policy.io_buffer_bytes))
    });
    let mut config = with_io_schedulers(FragReadConfig::default(), &table.state.storage, io_buffer);
    if let Some(file_options) = table.file_reader_options() {
        config = config.with_file_reader_options(file_options.clone());
    }
    config
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy)]
pub struct RepackSplitStats {
    pub decoded_batches: usize,
    pub split_batches: usize,
    pub split_pieces: usize,
    pub max_decoded_batch_bytes: usize,
    pub max_coexisting_split_bytes: usize,
}

#[cfg(test)]
tokio::task_local! {
    static TEST_REPACK_SPLIT_STATS: Arc<std::sync::Mutex<RepackSplitStats>>;
}

#[cfg(test)]
pub async fn with_repack_split_stats<F, T>(fut: F) -> (T, RepackSplitStats)
where
    F: std::future::Future<Output = T>,
{
    let stats = Arc::new(std::sync::Mutex::new(RepackSplitStats::default()));
    let out = TEST_REPACK_SPLIT_STATS.scope(stats.clone(), fut).await;
    let snapshot = *stats
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    (out, snapshot)
}

#[cfg(test)]
fn record_test_repack_decoded_batch() {
    let _ = TEST_REPACK_SPLIT_STATS.try_with(|stats| {
        let mut guard = stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.decoded_batches += 1;
    });
}

#[cfg(test)]
fn record_test_repack_split(pieces: usize, decoded_bytes: usize, coexisting_bytes: usize) {
    let _ = TEST_REPACK_SPLIT_STATS.try_with(|stats| {
        let mut guard = stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.split_batches += 1;
        guard.split_pieces += pieces;
        guard.max_decoded_batch_bytes = guard.max_decoded_batch_bytes.max(decoded_bytes);
        guard.max_coexisting_split_bytes = guard.max_coexisting_split_bytes.max(coexisting_bytes);
    });
}

/// Write `columns` of `source` to one new data file.
#[allow(clippy::too_many_arguments)]
async fn write_one_file(
    source: &FileFragment,
    schema: &Schema,
    columns: &[&str],
    batch_size: Option<u32>,
    write_version: ConcreteFileVersion,
    file_writer_options: &FileWriterOptions,
    read_config: &FragReadConfig,
    dataset_file_reader_options: Option<&FileReaderOptions>,
    seed_hook: Option<Arc<dyn WriteSeedHook>>,
    target_base: Option<TargetBaseInfo>,
    constrained_policy: Option<ConstrainedCompactionPolicy>,
) -> Result<DataFile> {
    let write_schema = schema.project(columns)?;
    let has_dictionary = schema_contains_dictionary(&ArrowSchema::from(&write_schema));
    let mut file_read_config = read_config.clone();
    if !has_dictionary && let Some(policy) = constrained_policy {
        // Shared dictionary buffers are charged per batch by decoder feedback,
        // so skip byte-bounded decoder rechunking when this repack projection
        // carries a dictionary (matching rewrite reader & scanner behavior).
        match dataset_file_reader_options {
            Some(file_options) if file_options.batch_size_bytes.is_some() => {}
            Some(file_options) => {
                let mut opts = file_options.clone();
                opts.batch_size_bytes = Some(policy.batch_size_bytes);
                file_read_config = file_read_config.with_file_reader_options(opts);
            }
            None => {
                file_read_config = file_read_config.with_file_reader_options(FileReaderOptions {
                    batch_size_bytes: Some(policy.batch_size_bytes),
                    ..Default::default()
                });
            }
        }
    }
    let effective_batch_size = batch_size.or_else(|| {
        if get_default_batch_size().is_some() || has_dictionary {
            return None;
        }
        constrained_policy.map(|policy| {
            let rows = estimate_metadata_batch_size(
                std::slice::from_ref(source.metadata()),
                &write_schema,
                1024,
                policy.batch_size_bytes,
            );
            u32::try_from(rows).unwrap_or(u32::MAX)
        })
    });
    let mut updater = source
        .updater_with_version(
            Some(columns),
            Some((write_schema, schema.clone())),
            effective_batch_size,
            None,
            write_version,
            || get_default_batch_size().unwrap_or(1024),
            file_read_config,
        )
        .await?;
    if let Some(hook) = seed_hook {
        updater = updater.with_seed_hook(hook);
    }
    if let Some(target_base) = target_base {
        updater = updater.with_target_base(target_base);
    }
    updater.set_file_writer_options(file_writer_options.clone());
    let finished: Result<Fragment> = async {
        while let Some(batch) = updater.next().await?.cloned() {
            #[cfg(test)]
            record_test_repack_decoded_batch();
            if let Some(policy) = constrained_policy {
                let max_bytes = usize::try_from(policy.batch_size_bytes.saturating_mul(2))
                    .unwrap_or(usize::MAX)
                    .max(1);
                let decoded_bytes = batch.get_array_memory_size();
                if decoded_bytes > max_bytes {
                    let pieces = split_batch_by_bytes(batch, max_bytes)?;
                    if pieces.len() > 1 {
                        #[cfg(test)]
                        {
                            let pieces_bytes: usize = pieces
                                .iter()
                                .map(arrow_array::RecordBatch::get_array_memory_size)
                                .sum();
                            record_test_repack_split(
                                pieces.len(),
                                decoded_bytes,
                                decoded_bytes.saturating_add(pieces_bytes),
                            );
                        }
                        for piece in pieces {
                            updater.write_batch_chunk_bounded(piece, max_bytes).await?;
                        }
                        updater.finish_batch_chunks(max_bytes).await?;
                        continue;
                    } else if let Some(single) = pieces.into_iter().next() {
                        updater.update(single).await?;
                        continue;
                    }
                    continue;
                }
            }
            updater.update(batch).await?;
        }
        updater.finish().await
    }
    .await;
    let mut fragment = match finished {
        Ok(fragment) => fragment,
        Err(err) => {
            updater.cleanup_unfinished_writer().await;
            return Err(err);
        }
    };
    // The updater appends the file it wrote, and writes none for no rows.
    fragment
        .files
        .split_off(source.metadata().files.len())
        .pop()
        .ok_or_else(|| Error::invalid_input(format!("fragment {} has no rows", fragment.id)))
}

/// Commit the files of repack results as one `DataReplacement` that moves
/// values without changing them. Each result applies to its fragment as it
/// stands at commit. The commit goes through `base`; if it lands, `dataset`
/// is set to it.
pub(super) async fn commit_repacked_files(
    dataset: &mut Table,
    base: Table,
    results: Vec<RewriteResult>,
    options: &CompactionOptions,
    hooks: &CompactionHooks<'_>,
    stages: &StageReporter,
    outcome: &mut CompactionPhaseOutcome,
) -> Result<CompactionMetrics> {
    let mut metrics = CompactionMetrics::default();
    let mut read_version = u64::MAX;
    let mut replacements = Vec::new();
    for result in results {
        let Some(repacked) = result.repacked_files else {
            continue;
        };
        metrics += result.metrics;
        read_version = read_version.min(result.read_version);
        replacements.extend(
            repacked
                .files
                .into_iter()
                .map(|file| DataReplacementGroup(repacked.fragment_id, file)),
        );
    }
    if replacements.is_empty() {
        return Ok(CompactionMetrics::default());
    }
    let transaction = TransactionBuilder::new(
        // The earliest version a repack read, so the conflict check covers
        // every write since, as for rewrites.
        read_version,
        Operation::DataReplacement {
            replacements,
            data_change: false,
        },
    )
    .transaction_properties(options.transaction_properties.clone())
    .build();
    // Like a rewrite's, a repack result can be retried after an ambiguous
    // success, so this layer leaves its files for GC; `commit_fresh_compaction`
    // deletes those of a call that produced them.
    let commit_stage = stages.start("commit");
    *dataset = publish_compaction(
        &base,
        transaction,
        hooks,
        Default::default(),
        Some((outcome, &metrics)),
    )
    .await?;
    commit_stage.complete();
    Ok(metrics)
}
