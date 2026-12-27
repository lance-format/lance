// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: The Lance Authors

//! Explicit column-group regroup (3A) and per-group repair.
//!
//! [`regroup_column_groups`] executes a caller-stated [`RegroupColumnGroupsRequest`]:
//! its result groups repartition the fields of the source groups, either
//! retaining a source group (same id) or minting a new one. The whole change is
//! one atomic V2 composite:
//!
//! * data actions (`TombstoneFieldData` + `AddDataFile`, both `data_change =
//!   false`) rewrite only the fragments that need new per-result-group files,
//!   keeping fragment ids, row addresses, deletions, overlays and index
//!   coverage;
//! * group actions then `UpdateColumnGroup` the retained groups, `AddColumnGroup`
//!   the new ones (ids allocated by apply from the high-water mark, so replay on
//!   a newer version re-allocates them) and `DropColumnGroup` the unretained
//!   sources.
//!
//! No default retention, width-based packing or name derivation is inferred;
//! [`super::super::regroup_plan`] validates the whole plan before any data file
//! is written.
//!
//! [`regroup_columns_preserving_groups`] is the maintenance repair pass used by
//! compaction and update: it puts cross-group files back into the existing
//! groups without changing their membership, key or base.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_table::format::column_manifest::field_contains_blob;
use lance_table::format::{DataFile, Fragment, file_top_level_fields, top_level_owner_map};
use lance_table::transaction::action::{
    Action, AddColumnGroup, AddDataFile, CompositeOperation, DropColumnGroup, FieldRef, Ref,
    TombstoneFieldData, UpdateColumnGroup, UserStep,
};

use super::super::regroup_plan::{RegroupColumnGroupsRequest, RegroupPlan};
use super::{
    CompactionOptions, RepackFileSpec, RepackFragmentRequest, RepackedPlanFiles,
    cleanup_repacked_plan_files, execute_repack_plan_files, execute_repack_plan_with_output_bases,
    plan_repack_columns_for_group_actions, plan_repack_columns_with_output_bases,
};
use crate::Dataset;
use crate::dataset::transaction::{Operation, TransactionBuilder};
use crate::index::loading::load_all_indices;

/// What a regroup pass did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RegroupMetrics {
    /// Fragments rewritten into per-group files.
    pub fragments: usize,
    /// Data files written.
    pub files_added: usize,
    /// Data files replaced.
    pub files_removed: usize,
}

/// Execute an explicit regroup/split/merge plan.
///
/// Validation runs before anything is written, so a rejected request leaves
/// the dataset and its storage untouched. An identity plan (nothing changes
/// and no data needs rewriting) returns `Ok(None)` without committing a
/// version. See [`crate::Dataset::regroup_column_groups`] for the rules.
pub async fn regroup_column_groups(
    dataset: &mut Dataset,
    request: RegroupColumnGroupsRequest,
) -> Result<Option<RegroupMetrics>> {
    let indices = load_all_indices(dataset).await?;
    let plan = super::super::regroup_plan::plan_regroup(
        dataset.manifest.as_ref(),
        dataset.schema(),
        indices.as_ref(),
        &request,
    )?;
    if plan.is_noop() {
        return Ok(None);
    }

    // Write the new files first, without committing. A failure here cleans up
    // whatever this call wrote (see `execute_repack_plan_files`).
    let mut repacked = RepackedPlanFiles::empty();
    if !plan.rewrites.is_empty() {
        let requests: Vec<RepackFragmentRequest> = plan
            .rewrites
            .iter()
            .map(|rewrite| RepackFragmentRequest {
                fragment_id: rewrite.fragment_id,
                files: rewrite
                    .files
                    .iter()
                    .map(|file| RepackFileSpec {
                        columns: file.columns.clone(),
                        output_base_id: file.output_base_id,
                    })
                    .collect(),
            })
            .collect();
        // The regroup composite carries the V2 group actions that own the new
        // layout, so this plan may place files on bases the current definitions
        // do not name yet.
        let repack_plan =
            plan_repack_columns_for_group_actions(dataset, requests, CompactionOptions::default())?;
        repacked = execute_repack_plan_files(dataset, repack_plan).await?;
    }

    let actions = match build_regroup_actions(&plan, &repacked) {
        Ok(actions) => actions,
        Err(error) => {
            // Nothing was committed yet, so the files are certainly unreferenced.
            if !repacked.repacked.is_empty() {
                cleanup_repacked_plan_files(dataset, &repacked).await;
            }
            return Err(error);
        }
    };
    let metrics = RegroupMetrics {
        fragments: plan.rewrites.len(),
        files_added: repacked.metrics.files_added,
        files_removed: repacked.metrics.files_removed,
    };
    let operation = Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
        "regroup column groups",
        actions,
    )]));
    let transaction = TransactionBuilder::new(dataset.manifest.version, operation).build();
    // Once the commit is attempted an error does not prove the new files are
    // unreferenced (it may have landed and only its response been lost), so
    // they are left for dataset GC rather than deleted here.
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await?;
    Ok(Some(metrics))
}

/// Build the ordered action list of one regroup composite.
///
/// The order satisfies apply's per-action checks:
///
/// 1. tombstone the source-group fields in every rewritten fragment;
/// 2. remove departing members from retained groups (a retained group that
///    keeps at least one member is never emptied);
/// 3. drop the unretained source groups (their old files are already
///    tombstoned and they own no index, checked by the plan);
/// 4. add the new data files (their fields may be ungrouped at this point);
/// 5. add incoming members / rename / rebase retained groups (their old fields
///    are free after step 2, the dropped groups are gone after step 3, and the
///    new files are visible for placement checks after step 4);
/// 6. mint the new groups (all member fields are free, and the new files are
///    visible for the placement check).
fn build_regroup_actions(plan: &RegroupPlan, repacked: &RepackedPlanFiles) -> Result<Vec<Action>> {
    let mut actions: Vec<Action> = Vec::new();
    let files_by_fragment: HashMap<u64, &Vec<DataFile>> = repacked
        .repacked
        .iter()
        .map(|repacked| (repacked.fragment_id, &repacked.files))
        .collect();

    // 1. Tombstone the source-group data in each rewritten fragment.
    for rewrite in &plan.rewrites {
        actions.push(Action::TombstoneFieldData(
            TombstoneFieldData::new_unchecked(
                Ref::Committed(rewrite.fragment_id),
                rewrite
                    .tombstone_fields
                    .iter()
                    .map(|field_id| FieldRef::Committed(*field_id))
                    .collect(),
                false,
            ),
        ));
    }

    // 2. Remove departing members from retained groups.
    for result in &plan.results {
        let Some(group_id) = result.retain else {
            continue;
        };
        let source = plan.source(group_id).ok_or_else(|| {
            Error::internal(format!(
                "retained column group {group_id} is missing from the regroup plan"
            ))
        })?;
        let new: HashSet<i32> = result.field_ids.iter().copied().collect();
        let removed: Vec<FieldRef> = source
            .field_ids
            .iter()
            .filter(|field_id| !new.contains(field_id))
            .map(|field_id| FieldRef::Committed(*field_id))
            .collect();
        if removed.is_empty() {
            continue;
        }
        actions.push(Action::UpdateColumnGroup(UpdateColumnGroup::try_new(
            Ref::Committed(u64::from(group_id)),
            None,
            None,
            Vec::new(),
            removed,
            None,
            false,
        )?));
    }

    // 3. Drop the unretained source groups.
    for group_id in &plan.drops {
        actions.push(Action::DropColumnGroup(DropColumnGroup::new(
            Ref::Committed(u64::from(*group_id)),
        )));
    }

    // 4. Bind the new data files.
    for rewrite in &plan.rewrites {
        let files = files_by_fragment.get(&rewrite.fragment_id).ok_or_else(|| {
            Error::internal(format!(
                "fragment {} was planned for a regroup rewrite but no new files were written",
                rewrite.fragment_id
            ))
        })?;
        if files.len() != rewrite.files.len() {
            return Err(Error::internal(format!(
                "fragment {} planned {} result-group files but the repack wrote {}",
                rewrite.fragment_id,
                rewrite.files.len(),
                files.len()
            )));
        }
        for file in files.iter() {
            let field_ids: Vec<FieldRef> = file
                .fields
                .iter()
                .map(|field_id| FieldRef::Committed(*field_id))
                .collect();
            if field_ids.is_empty() {
                return Err(Error::internal(format!(
                    "a repacked file for fragment {} carries no field ids",
                    rewrite.fragment_id
                )));
            }
            let mut stripped = file.clone();
            stripped.fields = Arc::from([]);
            stripped.base_id = None;
            let base = file
                .base_id
                .map(|base_id| Ref::Committed(u64::from(base_id)));
            actions.push(Action::AddDataFile(AddDataFile::try_new_unchecked(
                Ref::Committed(rewrite.fragment_id),
                stripped,
                field_ids,
                base,
                false,
            )?));
        }
    }

    // 5. Apply member additions, renames and base changes to retained groups.
    for result in &plan.results {
        let Some(group_id) = result.retain else {
            continue;
        };
        let source = plan.source(group_id).ok_or_else(|| {
            Error::internal(format!(
                "retained column group {group_id} is missing from the regroup plan"
            ))
        })?;
        let old: HashSet<i32> = source.field_ids.iter().copied().collect();
        let added: Vec<FieldRef> = result
            .field_ids
            .iter()
            .filter(|field_id| !old.contains(field_id))
            .map(|field_id| FieldRef::Committed(*field_id))
            .collect();
        let key_changed = result.name != source.name || result.version != source.version;
        let base_changed = result.base_id != source.base_id;
        if added.is_empty() && !key_changed && !base_changed {
            continue;
        }
        let (name, version) = if key_changed {
            (Some(result.name.clone()), Some(result.version.clone()))
        } else {
            (None, None)
        };
        let (base, clear_base) = if base_changed {
            match result.base_id {
                Some(base_id) => (Some(Ref::Committed(u64::from(base_id))), false),
                None => (None, true),
            }
        } else {
            (None, false)
        };
        actions.push(Action::UpdateColumnGroup(UpdateColumnGroup::try_new(
            Ref::Committed(u64::from(group_id)),
            name,
            version,
            added,
            Vec::new(),
            base,
            clear_base,
        )?));
    }

    // 6. Mint the new groups; apply allocates their ids from the high-water
    // mark (and re-allocates on a replay), keyed by the local token.
    let mut next_local = 0u32;
    for result in &plan.results {
        if result.retain.is_some() {
            continue;
        }
        let field_refs: Vec<FieldRef> = result
            .field_ids
            .iter()
            .map(|field_id| FieldRef::Committed(*field_id))
            .collect();
        let base = result
            .base_id
            .map(|base_id| Ref::Committed(u64::from(base_id)));
        let add = AddColumnGroup::try_new(
            next_local,
            result.name.clone(),
            result.version.clone(),
            field_refs,
            base,
        )?;
        next_local += 1;
        actions.push(Action::AddColumnGroup(add));
    }

    Ok(actions)
}

/// What restoring the per-group layout of one fragment needs.
enum FragmentGroupRepair {
    /// Every live file already covers one column group on that group's
    /// definition base (or holds only root-only fields at the root).
    Clean,
    /// Rewrite the fragment with these repack specs: one file per group, plus
    /// one root file when the fragment carries ungrouped fields.
    Rewrite(Vec<RepackFileSpec>),
    /// The layout is wrong and a data replacement cannot fix it.
    Unrepairable(String),
}

fn describe_group_base(base_id: Option<u32>) -> String {
    match base_id {
        Some(base_id) => format!("registered base {base_id}"),
        None => "the dataset root".to_string(),
    }
}

/// Decide whether one fragment needs its group layout restored and, if so,
/// which per-group files the repair must write.
///
/// Placement is judged only on groupable fields (blob and spilled-lineage
/// columns stay at the root by design). A fragment is clean when every live
/// file covers at most one group, sits on that group's definition base, and a
/// file holding root-only fields sits at the root. Files whose fields are all
/// tombstoned or hidden are left alone.
fn plan_fragment_group_repair(
    fragment: &Fragment,
    schema: &Schema,
    field_to_group: &HashMap<i32, usize>,
    group_bases: &[Option<u32>],
    owners: &HashMap<i32, i32>,
) -> FragmentGroupRepair {
    let top_fields: HashMap<i32, &lance_core::datatypes::Field> = schema
        .fields
        .iter()
        .map(|field| (field.id, field))
        .collect();
    let mut per_group: BTreeMap<usize, BTreeSet<i32>> = BTreeMap::new();
    let mut root_fields: BTreeSet<i32> = BTreeSet::new();
    let mut needs_rewrite = false;
    let mut issues: Vec<String> = Vec::new();
    let mut unrepairable: Option<String> = None;
    for file in fragment.files.iter() {
        let Some(tops) = file_top_level_fields(file, owners) else {
            // A file carrying only tombstoned slots or hidden lineage fields
            // stays where it is and is not part of the group layout.
            continue;
        };
        let mut groups_in_file: BTreeSet<usize> = BTreeSet::new();
        let mut has_root_only = false;
        let mut file_has_blob = false;
        for top in tops.iter().copied() {
            let Some(field) = top_fields.get(&top).copied() else {
                continue;
            };
            if let Some(&group) = field_to_group.get(&top) {
                groups_in_file.insert(group);
                per_group.entry(group).or_default().insert(top);
            } else {
                has_root_only = true;
                if field_contains_blob(field) {
                    file_has_blob = true;
                } else if lance_core::row_lineage_field_id(&field.name) != Some(field.id) {
                    // Ungrouped user fields are repaired into their own root
                    // file. Blob and lineage columns cannot be repacked and
                    // stay in the existing root file.
                    root_fields.insert(top);
                }
            }
        }
        let mut file_issue: Option<String> = None;
        if groups_in_file.len() > 1 {
            let names: Vec<String> = groups_in_file
                .iter()
                .map(|group| group.to_string())
                .collect();
            file_issue = Some(format!(
                "data file '{}' carries fields from column groups {}",
                file.path,
                names.join(", ")
            ));
        } else if let Some(&group) = groups_in_file.iter().next() {
            if file.base_id != group_bases[group] {
                file_issue = Some(format!(
                    "data file '{}' carries fields of column group {group} on {} instead of {}",
                    file.path,
                    describe_group_base(file.base_id),
                    describe_group_base(group_bases[group])
                ));
            } else if has_root_only && file.base_id.is_some() {
                file_issue = Some(format!(
                    "data file '{}' mixes ungrouped fields with column group {group} on {}",
                    file.path,
                    describe_group_base(file.base_id)
                ));
            }
        } else if has_root_only && file.base_id.is_some() {
            file_issue = Some(format!(
                "data file '{}' carries ungrouped fields on {}; ungrouped fields stay at the \
                 dataset root",
                file.path,
                describe_group_base(file.base_id)
            ));
        }
        if let Some(issue) = file_issue {
            needs_rewrite = true;
            if file_has_blob && file.base_id.is_some() {
                unrepairable = Some(format!(
                    "{issue}; the file holds blob columns on a false base, which a column repack \
                     cannot move"
                ));
            }
            issues.push(issue);
        }
    }
    if !needs_rewrite {
        return FragmentGroupRepair::Clean;
    }
    if let Some(reason) = unrepairable {
        return FragmentGroupRepair::Unrepairable(reason);
    }
    let mut specs: Vec<RepackFileSpec> = Vec::with_capacity(per_group.len() + 1);
    for (group, columns) in per_group {
        specs.push(RepackFileSpec {
            columns: columns.into_iter().collect(),
            output_base_id: group_bases[group],
        });
    }
    if !root_fields.is_empty() {
        specs.push(RepackFileSpec {
            columns: root_fields.into_iter().collect(),
            output_base_id: None,
        });
    }
    if specs.is_empty() {
        return FragmentGroupRepair::Unrepairable(format!(
            "{}; no column can be repacked to repair the layout",
            issues.join("; ")
        ));
    }
    FragmentGroupRepair::Rewrite(specs)
}

/// Restore per-group files without changing the group layout.
///
/// Used by maintenance that runs on its own (compaction, update repair): every
/// fragment whose files span the persisted groups or sit on a group's wrong
/// base is rewritten into one file per group on that group's definition base
/// (plus a root file for ungrouped fields). Group definitions (ids, members,
/// keys, bases) come from the authoritative definitions and never change, so
/// this pass only commits data replacement. A normal grouped write already
/// produces per-group files, so the pass is a no-op and adds no version.
///
/// A fragment that cannot be repaired (a legacy V1 file, a blob file on the
/// wrong base, ...) fails the maintenance call with the fragment id and a
/// `regroup_column_groups` / rebuild hint instead of being skipped silently:
/// otherwise the committed version would keep a cross-group or misplaced
/// layout.
pub(super) async fn regroup_columns_preserving_groups(
    dataset: &mut Dataset,
    options: &CompactionOptions,
) -> Result<Option<RegroupMetrics>> {
    let definitions = dataset.manifest.effective_column_groups()?;
    if definitions.is_empty() {
        // No persisted groups (a plain table or an empty B layout): routine
        // maintenance has no group layout to restore.
        return Ok(None);
    }
    let schema = dataset.schema();
    let owners = top_level_owner_map(&schema.fields);
    let top_fields: HashMap<i32, &lance_core::datatypes::Field> = schema
        .fields
        .iter()
        .map(|field| (field.id, field))
        .collect();
    let groups: Vec<Vec<i32>> = definitions
        .iter()
        .map(|definition| {
            definition
                .field_ids
                .iter()
                .copied()
                .filter(|field| {
                    top_fields.get(field).copied().is_some_and(|field| {
                        !field_contains_blob(field)
                            && lance_core::row_lineage_field_id(&field.name) != Some(field.id)
                    })
                })
                .collect()
        })
        .collect();
    let group_bases: Vec<Option<u32>> = definitions
        .iter()
        .map(|definition| definition.base_id)
        .collect();
    let mut field_to_group: HashMap<i32, usize> = HashMap::new();
    for (group_idx, group) in groups.iter().enumerate() {
        for field in group {
            field_to_group.insert(*field, group_idx);
        }
    }

    // Repack planning accepts only the read/write tuning overrides. Carry those
    // over from the compaction options so a grouped compaction and a standalone
    // repair use the same batch and file-version settings.
    let repack_options = CompactionOptions {
        batch_size: options.batch_size,
        io_buffer_size: options.io_buffer_size,
        data_cache_bytes: options.data_cache_bytes,
        data_storage_version: options.data_storage_version,
        transaction_properties: options.transaction_properties.clone(),
        ..Default::default()
    };

    let mut requests: Vec<RepackFragmentRequest> = Vec::new();
    let mut violations: Vec<String> = Vec::new();
    for fragment in dataset.manifest.fragments.iter() {
        let specs = match plan_fragment_group_repair(
            fragment,
            schema,
            &field_to_group,
            &group_bases,
            &owners,
        ) {
            FragmentGroupRepair::Clean => continue,
            FragmentGroupRepair::Unrepairable(reason) => {
                violations.push(format!("fragment {}: {reason}", fragment.id));
                continue;
            }
            FragmentGroupRepair::Rewrite(specs) => specs,
        };
        let request = RepackFragmentRequest {
            fragment_id: fragment.id,
            files: specs,
        };
        // Validate each fragment's rewrite on its own so the error names the
        // fragments that cannot be repaired together.
        match plan_repack_columns_with_output_bases(
            dataset,
            vec![request.clone()],
            repack_options.clone(),
        ) {
            Ok(_) => requests.push(request),
            Err(error) => violations.push(format!(
                "fragment {} cannot be rewritten per group: {error}",
                fragment.id
            )),
        }
    }
    if !violations.is_empty() {
        return Err(Error::invalid_input(format!(
            "cannot restore the column-group layout before this maintenance commit: {}. \
             Existing cross-group or misplaced files are read-compatible only; run \
             Dataset::regroup_column_groups to rewrite the affected groups explicitly, or \
             drop/rebuild them, then retry",
            violations.join("; ")
        )));
    }
    if requests.is_empty() {
        return Ok(None);
    }

    let fragments = requests.len();
    let plan = plan_repack_columns_with_output_bases(dataset, requests, repack_options)?;
    let metrics = execute_repack_plan_with_output_bases(dataset, plan).await?;

    // The repair is only complete when no fragment is left spanning groups or
    // sitting on a group's wrong base. Fail rather than report success on a
    // layout the commit did not actually restore.
    let remaining: Vec<String> = dataset
        .manifest
        .fragments
        .iter()
        .filter_map(|fragment| {
            match plan_fragment_group_repair(
                fragment,
                dataset.schema(),
                &field_to_group,
                &group_bases,
                &owners,
            ) {
                FragmentGroupRepair::Clean => None,
                _ => Some(format!("fragment {}", fragment.id)),
            }
        })
        .collect();
    if !remaining.is_empty() {
        return Err(Error::internal(format!(
            "column-group repair left fragments with a cross-group or misplaced layout: {}",
            remaining.join(", ")
        )));
    }

    Ok(Some(RegroupMetrics {
        fragments,
        files_added: metrics.files_added,
        files_removed: metrics.files_removed,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_file::version::ConcreteFileVersion;
    use lance_table::format::DataFile;

    use crate::dataset::blob::test_util::complete_blob_v2_field;

    fn test_schema(fields: Vec<ArrowField>) -> Schema {
        let mut schema = Schema::try_from(&ArrowSchema::new(fields)).unwrap();
        schema.try_assign_new_table_field_ids().unwrap();
        schema
    }

    fn data_file(fields: &[i32], base_id: Option<u32>) -> DataFile {
        DataFile::new(
            "data/test.lance",
            fields.to_vec(),
            (0..fields.len() as i32).collect(),
            ConcreteFileVersion::V2_1,
            None,
            base_id,
        )
    }

    fn fragment(files: Vec<DataFile>) -> Fragment {
        let mut fragment = Fragment::new(7);
        fragment.physical_rows = Some(1);
        fragment.files = files;
        fragment
    }

    fn int_field(name: &str) -> ArrowField {
        ArrowField::new(name, DataType::Int32, true)
    }

    type FalseBaseFixture = (
        Schema,
        HashMap<i32, usize>,
        Vec<Option<u32>>,
        HashMap<i32, i32>,
    );

    /// One group on a false base, one root group and an ungrouped blob.
    fn false_base_fixture() -> FalseBaseFixture {
        let schema = test_schema(vec![
            int_field("a"),
            int_field("b"),
            complete_blob_v2_field("blob", true),
        ]);
        let field_to_group = HashMap::from([(0i32, 0usize), (1, 1)]);
        let group_bases = vec![Some(1u32), None];
        let owners = top_level_owner_map(&schema.fields);
        (schema, field_to_group, group_bases, owners)
    }

    fn repair(
        fragment: &Fragment,
        schema: &Schema,
        field_to_group: &HashMap<i32, usize>,
        group_bases: &[Option<u32>],
        owners: &HashMap<i32, i32>,
    ) -> FragmentGroupRepair {
        plan_fragment_group_repair(fragment, schema, field_to_group, group_bases, owners)
    }

    #[test]
    fn repair_plan_keeps_a_clean_layout() {
        let (schema, field_to_group, group_bases, owners) = false_base_fixture();
        // `a` in its false-base group, `b` in its root group, blob at the root.
        let fragment = fragment(vec![
            data_file(&[0], Some(1)),
            data_file(&[1], None),
            data_file(&[2], None),
        ]);
        assert!(matches!(
            repair(&fragment, &schema, &field_to_group, &group_bases, &owners),
            FragmentGroupRepair::Clean
        ));
    }

    #[test]
    fn repair_plan_splits_a_cross_group_root_file() {
        let (schema, field_to_group, group_bases, owners) = false_base_fixture();
        let fragment = fragment(vec![data_file(&[0, 1], None)]);
        match repair(&fragment, &schema, &field_to_group, &group_bases, &owners) {
            FragmentGroupRepair::Rewrite(specs) => assert_eq!(
                specs,
                vec![
                    RepackFileSpec {
                        columns: vec![0],
                        output_base_id: Some(1),
                    },
                    RepackFileSpec {
                        columns: vec![1],
                        output_base_id: None,
                    },
                ]
            ),
            _ => panic!("a cross-group file must be rewritten per group"),
        }
    }

    #[test]
    fn repair_plan_moves_a_misplaced_group_file_to_its_base() {
        let (schema, field_to_group, group_bases, owners) = false_base_fixture();
        // Group 0 is defined on base 1, but its file sits at the root.
        let fragment = fragment(vec![data_file(&[0], None)]);
        match repair(&fragment, &schema, &field_to_group, &group_bases, &owners) {
            FragmentGroupRepair::Rewrite(specs) => assert_eq!(
                specs,
                vec![RepackFileSpec {
                    columns: vec![0],
                    output_base_id: Some(1),
                }]
            ),
            _ => panic!("a misplaced group file must be rewritten onto its base"),
        }
    }

    #[test]
    fn repair_plan_moves_root_only_fields_back_to_the_root() {
        let (schema, field_to_group, group_bases, owners) = false_base_fixture();
        // `b` is a root-only field but its file sits on a false base.
        let fragment = fragment(vec![data_file(&[0], Some(1)), data_file(&[1], Some(1))]);
        match repair(&fragment, &schema, &field_to_group, &group_bases, &owners) {
            FragmentGroupRepair::Rewrite(specs) => assert_eq!(
                specs,
                vec![
                    RepackFileSpec {
                        columns: vec![0],
                        output_base_id: Some(1),
                    },
                    RepackFileSpec {
                        columns: vec![1],
                        output_base_id: None,
                    },
                ]
            ),
            _ => panic!("root-only fields on a false base must move to the root"),
        }
    }

    #[test]
    fn repair_plan_refuses_a_blob_file_on_a_false_base() {
        let (schema, field_to_group, group_bases, owners) = false_base_fixture();
        // Blob sidecars cannot be repacked, so a blob file on a false base
        // cannot be repaired by maintenance.
        let fragment = fragment(vec![data_file(&[2], Some(1))]);
        match repair(&fragment, &schema, &field_to_group, &group_bases, &owners) {
            FragmentGroupRepair::Unrepairable(reason) => {
                assert!(reason.contains("blob"), "unexpected reason: {reason}");
            }
            _ => panic!("a blob file on a false base cannot be repaired"),
        }
    }

    #[test]
    fn repair_plan_keeps_root_ungrouped_and_group_fields_at_the_root() {
        let schema = test_schema(vec![int_field("a"), int_field("b"), int_field("c")]);
        let field_to_group = HashMap::from([(0, 0usize)]);
        let group_bases = vec![None];
        let owners = top_level_owner_map(&schema.fields);
        // A root group plus an ungrouped root field share one root file: both
        // belong at the root, so maintenance leaves them where they are.
        let fragment = fragment(vec![data_file(&[0, 2], None), data_file(&[1], None)]);
        assert!(matches!(
            repair(&fragment, &schema, &field_to_group, &group_bases, &owners),
            FragmentGroupRepair::Clean
        ));
    }
}
