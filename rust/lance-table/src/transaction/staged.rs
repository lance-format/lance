// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Staged change tracking and action lowering for composite transactions.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use lance_core::{Error, Result};

use super::action::{
    Action, AddDataFile, AddFragment, AddFragmentParts, AssertCellsUnchanged, AssertUniqueKeys,
    CompositeOperation, FieldRef, Ref, RemoveFragment, RowSelection, SetDeletionFile, StepOutcome,
    TombstoneFieldData, UserStep, WorkingManifest, is_assertable_field,
};
use super::row_version::resolve_rewritten_created_at_versions;
use super::{Operation, Transaction, TransactionBuilder};
use crate::format::key_existence::KeyExistenceFilter;
use crate::format::{
    DataFile, DeletionFile, Fragment, IndexMetadata, Manifest, ManifestBuildConfig,
};
use crate::rowids::version::SpilledRowLineage;

mod decisions;
#[cfg(test)]
mod replan_tests;
mod rows;
mod schema;

use decisions::{FieldRole, StepDecisions};
pub use rows::{RowChangePlan, RowChanges};

/// Staged steps and working manifest state for a [`CompositeOperation`] transaction.
#[derive(Clone)]
pub struct StagedChanges {
    working: WorkingManifest,
    steps: Vec<UserStep>,
    next_local_fragment_id: u32,
    requires_original_version: bool,
    write_schema_dirty: bool,
    cached_manifest: Option<(Manifest, Vec<IndexMetadata>)>,
    /// One entry per planned step, including steps that staged no actions. Only
    /// tests read it, to compare plans made against different versions.
    decisions: Vec<StepDecisions>,
}

impl StagedChanges {
    /// Start from committed `base` and `indices`.
    pub fn new(
        base: Arc<Manifest>,
        indices: Vec<IndexMetadata>,
        config: &ManifestBuildConfig,
    ) -> Result<Self> {
        let working = WorkingManifest::at_read_version(base, indices, config)?;
        Ok(Self {
            working,
            steps: Vec::new(),
            next_local_fragment_id: 0,
            requires_original_version: false,
            write_schema_dirty: false,
            cached_manifest: None,
            decisions: Vec::new(),
        })
    }

    /// The fields each planned step resolved, in the order they were planned.
    #[cfg(test)]
    pub(crate) fn decisions(&self) -> &[StepDecisions] {
        &self.decisions
    }

    /// Build the decisions of a step, naming fields so that they compare equal
    /// across table versions. The caller records them once the step commits.
    fn step_decisions(
        &self,
        named: impl IntoIterator<Item = (FieldRole, String, Option<i32>)>,
        unnamed: impl IntoIterator<Item = i32>,
    ) -> StepDecisions {
        let working = &self.working;
        StepDecisions {
            named: named
                .into_iter()
                .map(|(role, name, id)| ((role, name), id.map(|id| working.field_ref_for_id(id))))
                .collect(),
            // The built manifest gives a promoted blob column children that the
            // working schema lacks. Their ids differ between versions.
            unnamed: unnamed
                .into_iter()
                .filter(|&id| working.schema().field_by_id(id).is_some())
                .map(|id| working.field_ref_for_id(id))
                .collect(),
        }
    }

    pub fn base_version(&self) -> u64 {
        self.working.base_version()
    }

    pub fn working_manifest(&self) -> &WorkingManifest {
        &self.working
    }

    /// Fragment IDs currently allocated to local tokens in this staged working manifest.
    pub fn local_fragment_ids(&self) -> Vec<u64> {
        self.working.local_fragment_ids().into_keys().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn steps(&self) -> &[UserStep] {
        &self.steps
    }

    pub fn next_local_fragment_id(&self) -> u32 {
        self.next_local_fragment_id
    }

    pub fn requires_original_version(&self) -> bool {
        self.requires_original_version
    }

    /// Pin publication to [`Self::base_version`] after exposing row addresses or reading the staged view.
    pub fn pin_base_version(&mut self) {
        self.requires_original_version = true;
    }

    /// Whether an earlier step changed the effective write schema (for example, legacy blob promotion).
    pub fn write_schema_dirty(&self) -> bool {
        self.write_schema_dirty
    }

    pub fn clear_write_schema_dirty(&mut self) {
        self.write_schema_dirty = false;
    }

    /// Build or return the cached uncommitted `(Manifest, Vec<IndexMetadata>)` for all staged steps.
    pub fn built_manifest(&mut self) -> Result<(Manifest, Vec<IndexMetadata>)> {
        if let Some(cached) = self.cached_manifest.as_ref() {
            return Ok(cached.clone());
        }
        let built = self.working.build_manifest()?;
        self.cached_manifest = Some(built.clone());
        Ok(built)
    }

    /// Validate and append a pre-built [`UserStep`], leaving state unchanged on error.
    pub fn apply_step(&mut self, step: UserStep) -> Result<StepOutcome> {
        let mut next_local_id = self.next_local_fragment_id;
        for action in &step.actions {
            if let Action::AddFragment(add) = action
                && let Some(token) = add.parts().id.local()
            {
                let candidate = token.checked_add(1).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Staged step local fragment token {token} overflows u32"
                    ))
                })?;
                next_local_id = next_local_id.max(candidate);
            }
        }
        let (next_working, outcome) = self.working.apply_step_checked_with_outcome(&step)?;
        self.working = next_working;
        self.steps.push(step);
        self.next_local_fragment_id = next_local_id;
        self.requires_original_version |= outcome.pins_base_version;
        self.write_schema_dirty |= outcome.schema_changed;
        self.cached_manifest = outcome.built_manifest.clone();
        Ok(outcome)
    }

    /// Extend spilled row lineage loaded ahead of commit for rewritten fragments.
    pub fn extend_spilled_row_lineage(&mut self, lineage: &Arc<SpilledRowLineage>) -> Result<()> {
        self.working.extend_spilled_row_lineage(lineage)
    }

    /// Resolve `created_at_version_meta` for rewritten fragments carrying inline row IDs
    /// against the current working manifest and loaded spilled row lineage.
    ///
    /// Callers that already populate `created_at_version_meta` directly from scanned rows
    /// do not need to call this helper.
    pub fn resolve_created_at_versions(&self, fragments: &mut [Fragment]) -> Result<()> {
        if !self.working.uses_stable_row_ids() || fragments.is_empty() {
            return Ok(());
        }
        let live_fragments = self.working.live_fragments()?;
        resolve_rewritten_created_at_versions(
            &live_fragments,
            fragments,
            self.working.base_version() + 1,
            self.working.spilled_row_lineage_ref(),
        )
    }

    /// Begin composing a single atomic [`UserStep`] against this staged state.
    ///
    /// Dropping the returned [`StagedStep`] without calling [`StagedStep::commit`],
    /// or encountering an error during staging or commit, leaves `self` unchanged.
    pub fn step(&mut self, label: impl Into<String>) -> StagedStep<'_> {
        let next_local_fragment_id = self.next_local_fragment_id;
        let local_frags = self.working.local_fragment_ids();
        StagedStep {
            changes: self,
            label: label.into(),
            actions: Vec::new(),
            next_local_fragment_id,
            local_frags,
            pins_base_version: false,
        }
    }

    /// Build a [`Transaction`] carrying [`Operation::CompositeOperation`], or `None` if empty.
    pub fn into_transaction(
        self,
        uuid: impl Into<String>,
        tag: Option<String>,
        transaction_properties: Option<Arc<HashMap<String, String>>>,
    ) -> Option<Transaction> {
        if self.steps.is_empty() {
            return None;
        }
        Some(
            TransactionBuilder::new(
                self.working.base_version(),
                Operation::CompositeOperation(CompositeOperation::new(self.steps)),
            )
            .uuid(uuid.into())
            .tag(tag)
            .transaction_properties(transaction_properties)
            .build(),
        )
    }
}

/// Borrowed builder that composes table-level metadata changes into one atomic [`UserStep`].
///
/// Accumulates [`Action`]s and local fragment allocations without mutating the underlying
/// [`StagedChanges`] until [`Self::commit`] validates and applies the step. Dropping the
/// step or returning an error leaves [`StagedChanges`] untouched.
pub struct StagedStep<'a> {
    changes: &'a mut StagedChanges,
    label: String,
    actions: Vec<Action>,
    next_local_fragment_id: u32,
    local_frags: HashMap<u64, u32>,
    pins_base_version: bool,
}

impl<'a> StagedStep<'a> {
    /// Resolve a fragment ID from the current working manifest view to a local or committed [`Ref`].
    pub fn fragment_ref(&self, fragment_id: u64) -> Ref {
        self.local_frags
            .get(&fragment_id)
            .copied()
            .map_or(Ref::Committed(fragment_id), Ref::Local)
    }

    /// Stage newly written fragments, returning their allocated [`Ref::Local`] tokens.
    ///
    /// Atomic: if any fragment fails validation, `self` is left unchanged.
    pub fn add_fragments(
        &mut self,
        fragments: impl IntoIterator<Item = Fragment>,
    ) -> Result<Vec<Ref>> {
        let iter = fragments.into_iter();
        let mut refs = Vec::with_capacity(iter.size_hint().0);
        let mut staged_actions = Vec::with_capacity(iter.size_hint().0.saturating_mul(2));
        let mut next_local_id = self.next_local_fragment_id;
        for fragment in iter {
            let token = next_local_id;
            let next_id = token.checked_add(1).ok_or_else(|| {
                Error::invalid_input(format!(
                    "Staged step local fragment token {token} overflows u32"
                ))
            })?;
            let frag_ref = Ref::Local(token);
            let new_actions =
                actions_for_new_fragment(frag_ref, fragment, true, &self.changes.working)?;
            staged_actions.extend(new_actions);
            next_local_id = next_id;
            refs.push(frag_ref);
        }
        self.actions.extend(staged_actions);
        self.next_local_fragment_id = next_local_id;
        Ok(refs)
    }

    /// Stage removal of an existing committed or locally staged fragment.
    pub fn remove_fragment(&mut self, fragment_id: u64) -> &mut Self {
        let frag_ref = self.fragment_ref(fragment_id);
        self.actions
            .push(Action::RemoveFragment(RemoveFragment::new_unchecked(
                frag_ref, true,
            )));
        self
    }

    /// Stage replacing the deletion file of an existing committed or locally staged fragment.
    pub fn set_deletion_file(
        &mut self,
        fragment_id: u64,
        deletion_file: DeletionFile,
    ) -> Result<&mut Self> {
        let frag_ref = self.fragment_ref(fragment_id);
        let base = deletion_file
            .base_id
            .map(|base_id| self.changes.working.base_ref_for_id(base_id));
        let deletion_file = DeletionFile {
            base_id: None,
            ..deletion_file
        };
        self.actions
            .push(Action::SetDeletionFile(SetDeletionFile::try_new_unchecked(
                frag_ref,
                deletion_file,
                base,
                true,
            )?));
        Ok(self)
    }

    /// Stage tombstoning data-file field bindings on an existing committed or locally staged fragment.
    pub fn tombstone_field_data(
        &mut self,
        fragment_id: u64,
        field_ids: impl IntoIterator<Item = i32>,
    ) -> &mut Self {
        let fields: Vec<FieldRef> = field_ids
            .into_iter()
            .map(|id| self.changes.working.field_ref_for_id(id))
            .collect();
        if fields.is_empty() {
            return self;
        }
        let frag_ref = self.fragment_ref(fragment_id);
        self.actions.push(Action::TombstoneFieldData(
            TombstoneFieldData::new_unchecked(frag_ref, fields, true),
        ));
        self
    }

    /// Stage binding a new [`DataFile`] to an existing committed or locally staged fragment.
    pub fn add_data_file(&mut self, fragment_id: u64, file: DataFile) -> Result<&mut Self> {
        let frag_ref = self.fragment_ref(fragment_id);
        self.actions.push(Action::AddDataFile(data_file_action(
            frag_ref,
            file,
            true,
            &self.changes.working,
        )?));
        Ok(self)
    }

    /// Stage a unique-key conflict assertion over inserted rows, if all key fields are assertable.
    ///
    /// If any key field is missing from the schema or non-assertable (e.g. a non-leaf/container
    /// column), pins the transaction's base version on commit so concurrent rewrites cannot race.
    pub fn assert_unique_keys(&mut self, key_filter: KeyExistenceFilter) -> Result<&mut Self> {
        if key_filter.field_ids.is_empty() {
            return Ok(self);
        }
        let schema = self.changes.working.schema();
        if !key_filter
            .field_ids
            .iter()
            .all(|&id| schema.field_by_id(id).is_some_and(is_assertable_field))
        {
            self.pins_base_version = true;
            return Ok(self);
        }
        let mut seen = HashSet::with_capacity(key_filter.field_ids.len());
        let refs = key_filter
            .field_ids
            .iter()
            .copied()
            .filter(|id| seen.insert(*id))
            .map(|id| self.changes.working.field_ref_for_id(id))
            .collect();
        self.actions.push(Action::AssertUniqueKeys(
            AssertUniqueKeys::try_new_unchecked(refs, key_filter)?,
        ));
        Ok(self)
    }

    /// Stage a read-cell conflict assertion for assertable fields among `field_ids` at `selections`.
    ///
    /// If `selections` is non-empty and any field in `field_ids` cannot be asserted by exact field
    /// ID (e.g. `List`, unpacked `Struct`, `Map`, `BlobV2`, or unknown field ID), pins `base_version`
    /// on commit so concurrent `RewriteColumns` on that column cannot silently slip past.
    ///
    /// Skips a field this transaction added. No other writer can name it, so its values
    /// cannot change concurrently.
    pub fn assert_cells_unchanged(
        &mut self,
        field_ids: impl IntoIterator<Item = i32>,
        selections: Vec<RowSelection>,
    ) -> Result<&mut Self> {
        if selections.is_empty() {
            return Ok(self);
        }
        let schema = self.changes.working.schema();
        let mut seen = HashSet::new();
        let mut fields = Vec::new();
        for id in field_ids {
            if !seen.insert(id) {
                continue;
            }
            let field_ref = self.changes.working.field_ref_for_id(id);
            if field_ref.local().is_some() {
                continue;
            }
            if let Some(field) = schema.field_by_id(id)
                && is_assertable_field(field)
            {
                fields.push(field_ref);
            } else {
                self.pins_base_version = true;
            }
        }
        if fields.is_empty() {
            return Ok(self);
        }
        self.actions
            .push(Action::AssertCellsUnchanged(AssertCellsUnchanged::try_new(
                fields, selections,
            )?));
        Ok(self)
    }

    /// Stage an assertion that `field_ids` are still in the schema, whatever
    /// else changed about them.
    ///
    /// Skips a field that a cell assertion in this step already names, which
    /// asserts more, and a field this transaction added, which no other writer
    /// can drop.
    fn assert_fields_exist(&mut self, field_ids: impl IntoIterator<Item = i32>) -> Result<()> {
        let mut seen: HashSet<FieldRef> = self
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::AssertCellsUnchanged(assertion) => Some(assertion.fields()),
                _ => None,
            })
            .flatten()
            .copied()
            .collect();
        let fields: Vec<FieldRef> = field_ids
            .into_iter()
            .map(|id| self.changes.working.field_ref_for_id(id))
            .filter(|field| field.local().is_none() && seen.insert(*field))
            .collect();
        if !fields.is_empty() {
            let assertion = AssertCellsUnchanged::try_new(fields, Vec::new())?;
            self.actions.push(Action::AssertCellsUnchanged(assertion));
        }
        Ok(())
    }

    /// Append a raw [`Action`] to this step.
    ///
    /// Advances the local fragment token allocator if `action` is an [`Action::AddFragment`]
    /// carrying a [`Ref::Local`] token.
    pub fn push_action(&mut self, action: Action) -> Result<&mut Self> {
        if let Action::AddFragment(ref add) = action
            && let Some(token) = add.parts().id.local()
        {
            let candidate = token.checked_add(1).ok_or_else(|| {
                Error::invalid_input(format!(
                    "Staged step local fragment token {token} overflows u32"
                ))
            })?;
            self.next_local_fragment_id = self.next_local_fragment_id.max(candidate);
        }
        self.actions.push(action);
        Ok(self)
    }

    /// Validate and atomically commit this step into [`StagedChanges`].
    ///
    /// Returns `Ok(None)` without recording an empty [`UserStep`] when no actions were staged.
    /// On error, [`StagedChanges`] is left unchanged.
    pub fn commit(self) -> Result<Option<StepOutcome>> {
        if self.actions.is_empty() {
            if self.pins_base_version {
                self.changes.pin_base_version();
            }
            return Ok(None);
        }
        let mut outcome = self
            .changes
            .apply_step(UserStep::new(self.label, self.actions))?;
        if self.pins_base_version {
            self.changes.pin_base_version();
            outcome.pins_base_version = true;
        }
        Ok(Some(outcome))
    }
}

/// Lower one newly written fragment into [`AddFragment`] and [`AddDataFile`]
/// actions.
///
/// The fragment is taken apart field by field so any new field on [`Fragment`]
/// fails to compile until explicitly handled or rejected.
fn actions_for_new_fragment(
    id: Ref,
    fragment: Fragment,
    data_change: bool,
    working: &WorkingManifest,
) -> Result<Vec<Action>> {
    let Fragment {
        id: _,
        files,
        overlays,
        deletion_file,
        row_id_meta,
        physical_rows,
        last_updated_at_version_meta,
        created_at_version_meta,
        clustering_id,
        metadata,
    } = fragment;
    let first_path = files.first().map_or("<none>", |file| file.path.as_str());
    if !overlays.is_empty() {
        return Err(unstageable_fragment("overlays", first_path));
    }
    if deletion_file.is_some() {
        return Err(unstageable_fragment("deletion_file", first_path));
    }
    let physical_rows = physical_rows.ok_or_else(|| {
        Error::invalid_input(format!(
            "Fragment written for staging must record physical rows. Its first data file is {first_path}"
        ))
    })?;
    let physical_rows = u64::try_from(physical_rows).map_err(|_| {
        Error::invalid_input(format!(
            "Fragment written for staging has {physical_rows} physical rows, which does not fit in u64. Its first data file is {first_path}"
        ))
    })?;
    let mut actions = vec![Action::AddFragment(AddFragment::new_unchecked(
        AddFragmentParts {
            id,
            physical_rows,
            row_id_meta,
            last_updated_at_version_meta,
            created_at_version_meta,
            clustering_id: clustering_id.map(|id| Ref::Committed(u64::from(id))),
            metadata: Arc::new(metadata),
            data_change,
        },
    ))];
    for file in files {
        actions.push(Action::AddDataFile(data_file_action(
            id,
            file,
            data_change,
            working,
        )?));
    }
    Ok(actions)
}

fn unstageable_fragment(part: &str, first_path: &str) -> Error {
    Error::not_supported(format!(
        "Staged transaction cannot stage a new fragment that carries {part}. Its first data file is {first_path}"
    ))
}

fn data_file_action(
    fragment: Ref,
    file: DataFile,
    data_change: bool,
    working: &WorkingManifest,
) -> Result<AddDataFile> {
    let field_ids = file
        .fields
        .iter()
        .copied()
        .map(|id| working.field_ref_for_id(id))
        .collect();
    let base = file.base_id.map(|base_id| working.base_ref_for_id(base_id));
    let file = DataFile {
        fields: Arc::<[i32]>::from([]),
        base_id: None,
        ..file
    };
    AddDataFile::try_new_unchecked(fragment, file, field_ids, base, data_change)
}

#[cfg(test)]
mod tests {
    use super::super::action::{RefreshRowVersionMetadata, SelectedRows};
    use super::*;
    use crate::feature_flags::FLAG_STABLE_ROW_IDS;
    use crate::format::key_existence::FilterType;
    use crate::format::{
        DataStorageFormat, DeletionFile, DeletionFileType, RowDatasetVersionSequence, RowIdMeta,
    };
    use crate::rowids::{RowIdSequence, read_row_ids, write_row_ids};
    use lance_arrow::BLOB_META_KEY;
    use lance_core::datatypes::Schema;
    use lance_file::version::ConcreteFileVersion;

    pub(super) fn sample_manifest(stable_row_ids: bool, num_base_frags: u64) -> Arc<Manifest> {
        let arrow_schema = arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "id",
            arrow_schema::DataType::Int32,
            false,
        )]);
        let mut schema = Schema::try_from(&arrow_schema).unwrap();
        schema.fields[0].id = 0;

        let mut fragments = Vec::new();
        let mut next_row_id = 0u64;
        for frag_id in 0..num_base_frags {
            let mut frag = Fragment::new(frag_id).with_file(
                format!("data/base_{frag_id}.lance"),
                vec![0],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
            );
            frag.physical_rows = Some(2);
            if stable_row_ids {
                frag.row_id_meta = Some(RowIdMeta::Inline(
                    write_row_ids(&RowIdSequence::from(next_row_id..next_row_id + 2)).into(),
                ));
                let seq = RowDatasetVersionSequence::from_versions(&[1, 1]);
                frag.created_at_version_meta =
                    Some(crate::format::RowDatasetVersionMeta::from_sequence(&seq).unwrap());
                frag.last_updated_at_version_meta = frag.created_at_version_meta.clone();
                next_row_id += 2;
            }
            fragments.push(frag);
        }

        let mut manifest = Manifest::new(
            schema,
            Arc::new(fragments),
            DataStorageFormat::new(ConcreteFileVersion::V2_1),
            HashMap::new(),
        );
        manifest.version = 3;
        manifest.max_fragment_id = num_base_frags.checked_sub(1).map(|id| id as u32);
        if stable_row_ids {
            manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
            manifest.writer_feature_flags |= FLAG_STABLE_ROW_IDS;
            manifest.next_row_id = next_row_id;
        }
        Arc::new(manifest)
    }

    pub(super) fn legacy_blob_manifest() -> Arc<Manifest> {
        let mut metadata = HashMap::new();
        metadata.insert(BLOB_META_KEY.to_string(), "true".to_string());
        let arrow_schema = arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("blob", arrow_schema::DataType::LargeBinary, true)
                .with_metadata(metadata),
        ]);
        let mut schema = Schema::try_from(&arrow_schema).unwrap();
        schema.fields[0].id = 0;
        let mut manifest = Manifest::new(
            schema,
            Arc::new(Vec::new()),
            DataStorageFormat::new(ConcreteFileVersion::V2_1),
            HashMap::new(),
        );
        manifest.version = 2;
        Arc::new(manifest)
    }

    pub(super) fn new_fragment(path: &str, rows: usize, version: ConcreteFileVersion) -> Fragment {
        let mut frag = Fragment::new(0).with_file(path, vec![0], vec![0], version, None);
        frag.physical_rows = Some(rows);
        frag
    }

    fn stage_append(changes: &mut StagedChanges, fragments: Vec<Fragment>) -> Result<Vec<Ref>> {
        let mut step = changes.step("append");
        let refs = step.add_fragments(fragments)?;
        step.commit()?;
        Ok(refs)
    }

    #[test]
    fn test_staged_changes_appends_fragments_and_assembles_transaction() {
        let base = sample_manifest(true, 1);
        let mut changes =
            StagedChanges::new(base.clone(), Vec::new(), &ManifestBuildConfig::default()).unwrap();

        let refs1 = stage_append(
            &mut changes,
            vec![new_fragment(
                "data/staged_1.lance",
                3,
                ConcreteFileVersion::V2_1,
            )],
        )
        .unwrap();
        assert_eq!(refs1, vec![Ref::Local(0)]);
        assert_eq!(changes.next_local_fragment_id(), 1);
        assert!(!changes.requires_original_version());
        assert!(!changes.write_schema_dirty());

        let (built1, _) = changes.built_manifest().unwrap();
        assert_eq!(built1.fragments.len(), 2);
        assert_eq!(built1.fragments[1].id, 1);
        let staged_row_ids = match &built1.fragments[1].row_id_meta {
            Some(RowIdMeta::Inline(bytes)) => {
                read_row_ids(bytes).unwrap().iter().collect::<Vec<_>>()
            }
            other => panic!("unexpected row_id_meta: {other:?}"),
        };
        assert_eq!(staged_row_ids, vec![2, 3, 4]);

        let refs2 = stage_append(
            &mut changes,
            vec![new_fragment(
                "data/staged_2.lance",
                2,
                ConcreteFileVersion::V2_1,
            )],
        )
        .unwrap();
        assert_eq!(refs2, vec![Ref::Local(1)]);
        assert_eq!(changes.next_local_fragment_id(), 2);

        let (final_manifest, final_indices) = changes.built_manifest().unwrap();
        assert_eq!(final_manifest.fragments.len(), 3);
        assert_eq!(changes.base_version(), base.version);
        assert_eq!(changes.working_manifest().base_version(), base.version);

        let tx = changes
            .into_transaction("tx-1", None, None)
            .expect("non-empty transaction");
        let (built_from_tx, built_indices) = tx
            .build_manifest(
                Some(&base),
                Vec::new(),
                "tx-1.txn",
                &ManifestBuildConfig::default(),
            )
            .unwrap();
        assert_eq!(built_from_tx.fragments, final_manifest.fragments);
        assert_eq!(built_indices, final_indices);
    }

    #[test]
    fn test_staged_changes_tracks_legacy_blob_promotion_and_caches_built_manifest() {
        let base = legacy_blob_manifest();
        let mut changes =
            StagedChanges::new(base, Vec::new(), &ManifestBuildConfig::default()).unwrap();

        stage_append(
            &mut changes,
            vec![new_fragment("data/v20.lance", 1, ConcreteFileVersion::V2_0)],
        )
        .unwrap();
        assert!(!changes.write_schema_dirty());
        assert!(changes.cached_manifest.is_none());

        stage_append(
            &mut changes,
            vec![new_fragment(
                "data/v22_first.lance",
                1,
                ConcreteFileVersion::V2_2,
            )],
        )
        .unwrap();
        assert!(changes.write_schema_dirty());
        assert!(changes.cached_manifest.is_some());

        let (built, _) = changes.built_manifest().unwrap();
        assert!(built.schema.fields[0].is_blob_v2());
        changes.clear_write_schema_dirty();

        stage_append(
            &mut changes,
            vec![new_fragment(
                "data/v22_second.lance",
                1,
                ConcreteFileVersion::V2_2,
            )],
        )
        .unwrap();
        assert!(!changes.write_schema_dirty());
    }

    #[test]
    fn test_staged_changes_pins_base_version_for_spilled_row_ids() {
        let base = sample_manifest(true, 1);
        let mut changes =
            StagedChanges::new(base, Vec::new(), &ManifestBuildConfig::default()).unwrap();
        assert!(!changes.requires_original_version());

        let mut reserved_inline = new_fragment("data/reserved.lance", 2, ConcreteFileVersion::V2_1);
        reserved_inline.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(0..2)).into(),
        ));
        stage_append(&mut changes, vec![reserved_inline]).unwrap();
        assert!(!changes.requires_original_version());

        let mut spilled = new_fragment("data/spilled.lance", 2, ConcreteFileVersion::V2_1);
        spilled.files.push(DataFile::new(
            "data/spilled_ids.lance",
            vec![lance_core::ROW_ID_FIELD_ID],
            vec![1],
            ConcreteFileVersion::V2_1,
            None,
            None,
        ));
        spilled.row_id_meta = Some(RowIdMeta::Column);
        stage_append(&mut changes, vec![spilled]).unwrap();
        assert!(changes.requires_original_version());
    }

    #[test]
    fn test_staged_step_drop_and_error_leave_state_untouched() {
        let base = sample_manifest(false, 1);
        let mut changes =
            StagedChanges::new(base, Vec::new(), &ManifestBuildConfig::default()).unwrap();

        // Dropping an uncommitted step with staged fragments leaves state untouched.
        {
            let mut step = changes.step("dropped");
            let refs = step
                .add_fragments([new_fragment(
                    "data/dropped.lance",
                    1,
                    ConcreteFileVersion::V2_1,
                )])
                .unwrap();
            assert_eq!(refs, vec![Ref::Local(0)]);
        }
        assert!(changes.is_empty());
        assert_eq!(changes.next_local_fragment_id(), 0);

        // Empty step commit is a no-op and does not record a UserStep.
        let outcome = changes.step("empty").commit().unwrap();
        assert!(outcome.is_none());
        assert!(changes.is_empty());

        // Rejecting an unstageable fragment mid-step leaves StagedChanges untouched.
        let mut bad = new_fragment("data/bad.lance", 1, ConcreteFileVersion::V2_1);
        bad.deletion_file = Some(DeletionFile {
            read_version: 3,
            id: 0,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        });
        let err = {
            let mut step = changes.step("bad_frag");
            step.add_fragments([new_fragment(
                "data/good_first.lance",
                1,
                ConcreteFileVersion::V2_1,
            )])
            .unwrap();
            step.add_fragments([bad]).unwrap_err()
        };
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
        assert!(err.to_string().contains("deletion_file"), "{err}");
        assert!(changes.is_empty());
        assert_eq!(changes.next_local_fragment_id(), 0);

        // Rejecting during commit (removing a nonexistent fragment) leaves StagedChanges untouched.
        let err = {
            let mut step = changes.step("bad_commit");
            step.add_fragments([new_fragment(
                "data/good.lance",
                1,
                ConcreteFileVersion::V2_1,
            )])
            .unwrap();
            step.remove_fragment(999);
            step.commit().unwrap_err()
        };
        assert!(
            err.to_string().contains("999"),
            "expected missing fragment error, got {err}"
        );
        assert!(changes.is_empty());
        assert_eq!(changes.next_local_fragment_id(), 0);
    }

    #[test]
    fn test_staged_step_push_action_advances_local_token_and_checks_overflow() {
        let base = sample_manifest(false, 1);
        let mut changes =
            StagedChanges::new(base, Vec::new(), &ManifestBuildConfig::default()).unwrap();

        {
            let mut step = changes.step("push_overflow");
            let err = step
                .push_action(Action::AddFragment(AddFragment::new_unchecked(
                    AddFragmentParts {
                        id: Ref::Local(u32::MAX),
                        physical_rows: 1,
                        row_id_meta: None,
                        last_updated_at_version_meta: None,
                        created_at_version_meta: None,
                        clustering_id: None,
                        metadata: Default::default(),
                        data_change: true,
                    },
                )))
                .err()
                .unwrap();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        }

        let mut step = changes.step("push_advance");
        step.push_action(Action::AddFragment(AddFragment::new_unchecked(
            AddFragmentParts {
                id: Ref::Local(2),
                physical_rows: 1,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
                data_change: true,
            },
        )))
        .unwrap();
        let refs = step
            .add_fragments([new_fragment(
                "data/after_push.lance",
                1,
                ConcreteFileVersion::V2_1,
            )])
            .unwrap();
        assert_eq!(refs, vec![Ref::Local(3)]);
    }

    #[test]
    fn test_staged_changes_empty_returns_none_transaction() {
        let base = sample_manifest(false, 1);
        let changes =
            StagedChanges::new(base, Vec::new(), &ManifestBuildConfig::default()).unwrap();
        assert!(changes.is_empty());
        assert!(changes.into_transaction("id", None, None).is_none());
    }

    #[test]
    fn test_staged_step_row_rewrite_preserves_created_at_across_rebase() {
        let read_base = sample_manifest(true, 1);
        let mut concurrent_base = read_base.as_ref().clone();
        concurrent_base.version = 3;
        concurrent_base.next_row_id = 10;

        let mut changes = StagedChanges::new(
            read_base.clone(),
            Vec::new(),
            &ManifestBuildConfig::default(),
        )
        .unwrap();

        let mut deleted = roaring::RoaringBitmap::new();
        deleted.insert(0);
        let mut inline_bytes = Vec::new();
        deleted.serialize_into(&mut inline_bytes).unwrap();
        let dv = DeletionFile {
            read_version: read_base.version,
            id: 1,
            file_type: crate::format::DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: Some(inline_bytes.into()),
        };

        let mut updated = new_fragment("data/updated.lance", 1, ConcreteFileVersion::V2_1);
        updated.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(0..1)).into(),
        ));
        let mut updated_fragments = vec![updated];
        changes
            .resolve_created_at_versions(&mut updated_fragments)
            .unwrap();

        let inserted = new_fragment("data/inserted.lance", 1, ConcreteFileVersion::V2_1);

        let mut step = changes.step("merge_insert");
        step.set_deletion_file(0, dv).unwrap();
        step.add_fragments(updated_fragments).unwrap();
        step.add_fragments([inserted]).unwrap();
        step.commit().unwrap();
        assert!(!changes.requires_original_version());

        let tx = changes.into_transaction("id", None, None).unwrap();
        let (rebased, _) = tx
            .build_manifest(
                Some(&concurrent_base),
                Vec::new(),
                "tx.txn",
                &ManifestBuildConfig::default(),
            )
            .unwrap();

        let upd_frag = rebased
            .fragments
            .iter()
            .find(|f| f.files[0].path == "data/updated.lance")
            .unwrap();
        let upd_created = upd_frag
            .created_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        let upd_updated = upd_frag
            .last_updated_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        assert_eq!(upd_created.version_at(0), Some(1));
        assert_eq!(upd_updated.version_at(0), Some(4));

        let ins_frag = rebased
            .fragments
            .iter()
            .find(|f| f.files[0].path == "data/inserted.lance")
            .unwrap();
        let ins_created = ins_frag
            .created_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        assert_eq!(ins_created.version_at(0), Some(4));
    }

    #[test]
    fn test_staged_step_column_rewrite_committed_and_local_fragments() {
        let arrow_schema = arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Int32, false),
            arrow_schema::Field::new("v", arrow_schema::DataType::Int32, true),
        ]);
        let mut schema = Schema::try_from(&arrow_schema).unwrap();
        schema.fields[0].id = 0;
        schema.fields[1].id = 1;

        let mut base_frag = Fragment::new(0);
        base_frag.physical_rows = Some(2);
        base_frag.files = vec![
            DataFile::new(
                "data/c_id.lance",
                vec![0],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                None,
            ),
            DataFile::new(
                "data/c_v.lance",
                vec![1],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                None,
            ),
        ];
        base_frag.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(0..2)).into(),
        ));
        let seq = RowDatasetVersionSequence::from_versions(&[1, 1]);
        base_frag.created_at_version_meta =
            Some(crate::format::RowDatasetVersionMeta::from_sequence(&seq).unwrap());
        base_frag.last_updated_at_version_meta = base_frag.created_at_version_meta.clone();

        let mut base = Manifest::new(
            schema,
            Arc::new(vec![base_frag]),
            DataStorageFormat::new(ConcreteFileVersion::V2_1),
            HashMap::new(),
        );
        base.version = 1;
        base.next_row_id = 2;
        base.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        base.writer_feature_flags |= FLAG_STABLE_ROW_IDS;
        let base = Arc::new(base);

        let mut changes =
            StagedChanges::new(base.clone(), Vec::new(), &ManifestBuildConfig::default()).unwrap();

        let mut local_frag = Fragment::new(0);
        local_frag.physical_rows = Some(2);
        local_frag.files = vec![
            DataFile::new(
                "data/l_id.lance",
                vec![0],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                None,
            ),
            DataFile::new(
                "data/l_v.lance",
                vec![1],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                None,
            ),
        ];
        stage_append(&mut changes, vec![local_frag]).unwrap();

        let mut step = changes.step("rewrite_both");
        assert_eq!(step.fragment_ref(0), Ref::Committed(0));
        assert_eq!(step.fragment_ref(1), Ref::Local(0));
        step.tombstone_field_data(0, vec![1]);
        step.add_data_file(
            0,
            DataFile::new(
                "data/c_v_rewritten.lance",
                vec![1],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                None,
            ),
        )
        .unwrap();
        step.tombstone_field_data(1, vec![1]);
        step.add_data_file(
            1,
            DataFile::new(
                "data/l_v_rewritten.lance",
                vec![1],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                None,
            ),
        )
        .unwrap();
        step.push_action(Action::RefreshRowVersionMetadata(
            RefreshRowVersionMetadata::try_new(vec![RowSelection {
                fragment_id: 0,
                rows: SelectedRows::Offsets(roaring::RoaringBitmap::from_iter([1u32])),
            }])
            .unwrap(),
        ))
        .unwrap();
        step.assert_cells_unchanged(
            [0],
            vec![RowSelection {
                fragment_id: 0,
                rows: SelectedRows::Full,
            }],
        )
        .unwrap();
        step.commit().unwrap();

        let tx = changes.into_transaction("id", None, None).unwrap();
        let (built, _) = tx
            .build_manifest(
                Some(&base),
                Vec::new(),
                "tx.txn",
                &ManifestBuildConfig::default(),
            )
            .unwrap();
        let c_updated = built.fragments[0]
            .last_updated_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        assert_eq!(c_updated.version_at(0), Some(1));
        assert_eq!(c_updated.version_at(1), Some(2));
        assert!(
            built.fragments[0]
                .files
                .iter()
                .any(|f| f.path == "data/c_v_rewritten.lance")
        );
        assert!(
            built.fragments[1]
                .files
                .iter()
                .any(|f| f.path == "data/l_v_rewritten.lance")
        );
    }

    #[test]
    fn test_staged_step_add_fragments_is_atomic_on_error() {
        let base = sample_manifest(false, 1);
        let mut changes =
            StagedChanges::new(base, Vec::new(), &ManifestBuildConfig::default()).unwrap();

        let valid = new_fragment("data/good.lance", 2, ConcreteFileVersion::V2_1);
        let mut bad = new_fragment("data/bad.lance", 2, ConcreteFileVersion::V2_1);
        bad.physical_rows = None;

        let mut step = changes.step("atomic_add");
        let err = step.add_fragments(vec![valid, bad]).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(step.commit().unwrap().is_none());
        assert!(changes.is_empty());
        assert_eq!(changes.next_local_fragment_id(), 0);
    }

    #[test]
    fn test_staged_step_assert_cells_unchanged_pins_non_assertable_fields() {
        use arrow_schema::{DataType, Field as ArrowField, Fields};

        let arrow_schema = arrow_schema::Schema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "tags",
                DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
                true,
            ),
            ArrowField::new(
                "s",
                DataType::Struct(Fields::from(vec![ArrowField::new(
                    "x",
                    DataType::Int32,
                    true,
                )])),
                true,
            ),
        ]);
        let mut base = sample_manifest(false, 1).as_ref().clone();
        base.schema = Schema::try_from(&arrow_schema).unwrap();
        let mut changes =
            StagedChanges::new(Arc::new(base), Vec::new(), &ManifestBuildConfig::default())
                .unwrap();

        // A failing commit must NOT pin base_version on StagedChanges.
        let mut bad_step = changes.step("bad_pin");
        bad_step
            .assert_cells_unchanged(
                [1],
                vec![RowSelection {
                    fragment_id: 0,
                    rows: SelectedRows::Full,
                }],
            )
            .unwrap();
        bad_step.remove_fragment(999);
        assert!(bad_step.commit().is_err());
        assert!(!changes.requires_original_version());

        // Committing a step with a List or unpacked Struct field pins base_version.
        let mut good_step = changes.step("pin_list");
        good_step
            .assert_cells_unchanged(
                [0, 1, 3],
                vec![RowSelection {
                    fragment_id: 0,
                    rows: SelectedRows::Full,
                }],
            )
            .unwrap();
        let outcome = good_step.commit().unwrap().unwrap();
        assert!(outcome.pins_base_version);
        assert!(changes.requires_original_version());
    }

    #[test]
    fn test_staged_step_field_and_base_refs_work_across_steps() {
        use super::super::action::{AddBase, AddField};
        use crate::format::BasePath;
        use arrow_schema::{DataType, Field as ArrowField};

        let base = sample_manifest(false, 1);
        let mut changes =
            StagedChanges::new(base, Vec::new(), &ManifestBuildConfig::default()).unwrap();

        let mut step1 = changes.step("add_schema_and_base");
        step1
            .push_action(Action::AddField(AddField::new(
                0,
                lance_core::datatypes::Field::try_from(&ArrowField::new(
                    "extra",
                    DataType::Int32,
                    true,
                ))
                .unwrap(),
            )))
            .unwrap();
        step1
            .push_action(Action::AddBase(AddBase::new(
                0,
                BasePath::new(0, "file:///tmp/ext_base".into(), Some("ext".into()), true),
            )))
            .unwrap();
        let outcome1 = step1.commit().unwrap().unwrap();
        assert!(outcome1.schema_changed);

        let (built_mid, _) = changes.built_manifest().unwrap();
        let added_field_id = built_mid.schema.field("extra").unwrap().id;
        let added_base_id = built_mid.base_paths.values().next().unwrap().id;

        let mut step2 = changes.step("write_to_local_field_and_base");
        let mut frag = Fragment::new(0)
            .with_file(
                "data/id_col.lance",
                vec![0],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
            )
            .with_file(
                "data/ext_col.lance",
                vec![added_field_id],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
            );
        frag.files[1].base_id = Some(added_base_id);
        frag.physical_rows = Some(2);
        let refs = step2.add_fragments(vec![frag]).unwrap();
        assert_eq!(refs, vec![Ref::Local(0)]);
        step2.commit().unwrap();

        let mut step3 = changes.step("tombstone_local_field");
        step3.tombstone_field_data(1, [added_field_id]);
        step3.commit().unwrap();
    }

    /// Stage a step that adds `column` to a one-fragment table, and return the
    /// staged state with the id the column was given.
    fn changes_with_added_column(column: arrow_schema::Field) -> (StagedChanges, i32) {
        let mut changes = StagedChanges::new(
            sample_manifest(false, 1),
            Vec::new(),
            &ManifestBuildConfig::default(),
        )
        .unwrap();
        changes
            .stage_add_null_column(lance_core::datatypes::Field::try_from(&column).unwrap())
            .unwrap();
        let id = changes
            .working_manifest()
            .schema()
            .field(column.name())
            .unwrap()
            .id;
        (changes, id)
    }

    fn whole_fragment_zero() -> Vec<RowSelection> {
        vec![RowSelection {
            fragment_id: 0,
            rows: SelectedRows::Full,
        }]
    }

    #[rstest::rstest]
    #[case::leaf(arrow_schema::DataType::Int32)]
    #[case::list(arrow_schema::DataType::List(Arc::new(arrow_schema::Field::new(
        "item",
        arrow_schema::DataType::Int32,
        true,
    ))))]
    fn test_assert_cells_unchanged_skips_a_column_added_in_the_transaction(
        #[case] data_type: arrow_schema::DataType,
    ) {
        let (mut changes, added) =
            changes_with_added_column(arrow_schema::Field::new("extra", data_type, true));

        let mut step = changes.step("read both");
        step.assert_cells_unchanged([0, added], whole_fragment_zero())
            .unwrap();
        step.commit().unwrap();

        // No other writer can have written the new column, so it needs neither
        // a guard nor a pin. The committed column keeps its guard.
        let [Action::AssertCellsUnchanged(guard)] = changes.steps()[1].actions.as_slice() else {
            panic!("expected one guard, got {:?}", changes.steps()[1].actions);
        };
        assert_eq!(guard.fields(), [FieldRef::Committed(0)]);
        assert!(!changes.requires_original_version());
    }

    #[test]
    fn test_assert_unique_keys_names_a_column_added_in_the_transaction_by_its_token() {
        let (mut changes, added) = changes_with_added_column(arrow_schema::Field::new(
            "extra",
            arrow_schema::DataType::Int32,
            true,
        ));

        let mut step = changes.step("insert keys");
        step.assert_unique_keys(KeyExistenceFilter {
            field_ids: vec![0, added],
            filter: FilterType::ExactSet(Default::default()),
        })
        .unwrap();
        step.commit().unwrap();

        let [Action::AssertUniqueKeys(keys)] = changes.steps()[1].actions.as_slice() else {
            panic!("expected one guard, got {:?}", changes.steps()[1].actions);
        };
        assert_eq!(
            keys.key_fields(),
            [FieldRef::Committed(0), FieldRef::Local(0)]
        );
        assert!(!changes.requires_original_version());
    }

    #[test]
    fn test_add_index_segment_ref_local_pins_base_version() {
        use super::super::action::{AddIndexSegment, AddIndexSegmentParts};

        let base = sample_manifest(false, 1);
        let mut changes =
            StagedChanges::new(base, Vec::new(), &ManifestBuildConfig::default()).unwrap();

        let mut step1 = changes.step("append");
        let refs = step1
            .add_fragments(vec![new_fragment(
                "data/f1.lance",
                2,
                ConcreteFileVersion::V2_1,
            )])
            .unwrap();
        step1.commit().unwrap();
        assert!(!changes.requires_original_version());

        let action = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            uuid: uuid::Uuid::new_v4(),
            name: "id_idx".into(),
            fields: vec![FieldRef::Committed(0)],
            covering_fields: Vec::new(),
            index_details: None,
            index_version: 1,
            covered_fragments: Some(refs),
            files: Vec::new(),
            base: None,
            created_at: None,
            dataset_version: None,
            data_change: false,
            minor_version: 0,
            clustering_id: None,
            metadata: Default::default(),
        })
        .unwrap();
        let mut step2 = changes.step("index_local");
        step2.push_action(Action::AddIndexSegment(action)).unwrap();
        let outcome = step2.commit().unwrap().unwrap();
        assert!(outcome.pins_base_version);
        assert!(changes.requires_original_version());
    }
}
