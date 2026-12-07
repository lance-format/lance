// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Staged change tracking and action lowering for composite transactions.

use std::collections::HashMap;
use std::sync::Arc;

use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};

use super::action::{
    Action, AddDataFile, AddFragment, AddFragmentParts, CompositeOperation, FieldRef, Ref,
    StepOutcome, UserStep, WorkingManifest,
};
use super::{Operation, Transaction, TransactionBuilder};
use crate::format::{DataFile, Fragment, IndexMetadata, Manifest, ManifestBuildConfig};

/// Staged steps and working manifest state for a [`CompositeOperation`] transaction.
#[derive(Clone)]
pub struct StagedChanges {
    working: WorkingManifest,
    steps: Vec<UserStep>,
    first_local_fragment_id: u64,
    next_local_fragment_id: u64,
    requires_original_version: bool,
    write_schema_dirty: bool,
    cached_manifest: Option<(Manifest, Vec<IndexMetadata>)>,
}

impl StagedChanges {
    /// Start from committed `base` and `indices`.
    pub fn new(
        base: Arc<Manifest>,
        indices: Vec<IndexMetadata>,
        config: &ManifestBuildConfig,
    ) -> Result<Self> {
        let first_local_fragment_id = base.max_fragment_id().map_or(0, |id| id.saturating_add(1));
        let working = WorkingManifest::at_read_version(base, indices, config)?;
        Ok(Self {
            working,
            steps: Vec::new(),
            first_local_fragment_id,
            next_local_fragment_id: first_local_fragment_id,
            requires_original_version: false,
            write_schema_dirty: false,
            cached_manifest: None,
        })
    }

    pub fn base_version(&self) -> u64 {
        self.working.base_version()
    }

    pub fn working_manifest(&self) -> &WorkingManifest {
        &self.working
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn steps(&self) -> &[UserStep] {
        &self.steps
    }

    pub fn first_local_fragment_id(&self) -> u64 {
        self.first_local_fragment_id
    }

    pub fn next_local_fragment_id(&self) -> u64 {
        self.next_local_fragment_id
    }

    /// Map each staged local fragment's materialized snapshot id back to its local token.
    pub fn local_fragment_ids(&self) -> Result<HashMap<u64, u32>> {
        let count = (self.next_local_fragment_id - self.first_local_fragment_id) as usize;
        let mut ids = HashMap::with_capacity(count);
        for local_id in self.first_local_fragment_id..self.next_local_fragment_id {
            let local_id = u32::try_from(local_id).map_err(|_| {
                Error::invalid_input(format!(
                    "Staged local fragment id {local_id} does not fit in u32"
                ))
            })?;
            let snapshot_id = self.working.resolve_local_fragment(local_id)?;
            ids.insert(snapshot_id, local_id);
        }
        Ok(ids)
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
                let candidate = u64::from(token) + 1;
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

    /// Lower and stage newly written fragments as an `"append"` step.
    pub fn stage_appended_fragments(&mut self, fragments: Vec<Fragment>) -> Result<Vec<Ref>> {
        if fragments.is_empty() {
            return Ok(Vec::new());
        }
        let start = self.next_local_fragment_id;
        let _ = start.checked_add(fragments.len() as u64).ok_or_else(|| {
            Error::invalid_input(format!(
                "Staged append already holds fragment ids through {start} and this step adds {} fragments",
                fragments.len()
            ))
        })?;
        let mut refs = Vec::with_capacity(fragments.len());
        let mut actions = Vec::new();
        for (offset, fragment) in fragments.into_iter().enumerate() {
            let frag_ref = Ref::Local(local_fragment_id(start, offset)?);
            refs.push(frag_ref);
            actions.extend(actions_for_new_fragment(frag_ref, fragment)?);
        }
        self.apply_step(UserStep::new("append", actions))?;
        Ok(refs)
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

fn local_fragment_id(start: u64, offset: usize) -> Result<u32> {
    start
        .checked_add(offset as u64)
        .and_then(|id| u32::try_from(id).ok())
        .filter(|&id| id != RowAddress::TOMBSTONE_FRAG)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "Staged append fragment id starting at {start} plus offset {offset} does not fit in a local fragment id"
            ))
        })
}

/// Lower one newly written fragment into [`AddFragment`] and [`AddDataFile`]
/// actions.
///
/// The fragment is taken apart field by field so any new field on [`Fragment`]
/// fails to compile until explicitly handled or rejected.
fn actions_for_new_fragment(id: Ref, fragment: Fragment) -> Result<Vec<Action>> {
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
    if clustering_id.is_some() {
        return Err(unstageable_fragment("clustering_id", first_path));
    }
    if !metadata.is_empty() {
        return Err(unstageable_fragment("metadata", first_path));
    }
    let physical_rows = physical_rows.ok_or_else(|| {
        Error::invalid_input(format!(
            "Fragment written for append must record physical rows. Its first data file is {first_path}"
        ))
    })?;
    let physical_rows = u64::try_from(physical_rows).map_err(|_| {
        Error::invalid_input(format!(
            "Fragment written for append has {physical_rows} physical rows, which does not fit in u64. Its first data file is {first_path}"
        ))
    })?;
    let mut actions = vec![Action::AddFragment(AddFragment::new_unchecked(
        AddFragmentParts {
            id,
            physical_rows,
            row_id_meta,
            last_updated_at_version_meta,
            created_at_version_meta,
            data_change: true,
        },
    ))];
    for file in files {
        actions.push(Action::AddDataFile(data_file_action(id, file)?));
    }
    Ok(actions)
}

fn unstageable_fragment(part: &str, first_path: &str) -> Error {
    Error::not_supported(format!(
        "Staged append cannot stage a new fragment that carries {part}. Its first data file is {first_path}"
    ))
}

fn data_file_action(fragment: Ref, file: DataFile) -> Result<AddDataFile> {
    let field_ids = file
        .fields
        .iter()
        .copied()
        .map(FieldRef::Committed)
        .collect();
    let base = file
        .base_id
        .map(|base_id| Ref::Committed(u64::from(base_id)));
    let file = DataFile {
        fields: Arc::<[i32]>::from([]),
        base_id: None,
        ..file
    };
    AddDataFile::try_new_unchecked(fragment, file, field_ids, base, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_flags::FLAG_STABLE_ROW_IDS;
    use crate::format::{DataStorageFormat, RowDatasetVersionSequence, RowIdMeta};
    use crate::rowids::{RowIdSequence, read_row_ids, write_row_ids};
    use lance_arrow::BLOB_META_KEY;
    use lance_core::datatypes::Schema;
    use lance_file::version::ConcreteFileVersion;

    fn sample_manifest(stable_row_ids: bool, num_base_frags: u64) -> Arc<Manifest> {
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

    fn legacy_blob_manifest() -> Arc<Manifest> {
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

    fn new_fragment(path: &str, rows: usize, version: ConcreteFileVersion) -> Fragment {
        let mut frag = Fragment::new(0).with_file(path, vec![0], vec![0], version, None);
        frag.physical_rows = Some(rows);
        frag
    }

    #[test]
    fn test_staged_changes_appends_fragments_and_assembles_transaction() {
        let base = sample_manifest(true, 1);
        let mut changes =
            StagedChanges::new(base.clone(), Vec::new(), &ManifestBuildConfig::default()).unwrap();

        let refs1 = changes
            .stage_appended_fragments(vec![new_fragment(
                "data/staged_1.lance",
                3,
                ConcreteFileVersion::V2_1,
            )])
            .unwrap();
        assert_eq!(refs1, vec![Ref::Local(1)]);
        assert_eq!(changes.first_local_fragment_id(), 1);
        assert_eq!(changes.next_local_fragment_id(), 2);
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

        let refs2 = changes
            .stage_appended_fragments(vec![new_fragment(
                "data/staged_2.lance",
                2,
                ConcreteFileVersion::V2_1,
            )])
            .unwrap();
        assert_eq!(refs2, vec![Ref::Local(2)]);
        assert_eq!(changes.next_local_fragment_id(), 3);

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

        changes
            .stage_appended_fragments(vec![new_fragment(
                "data/v20.lance",
                1,
                ConcreteFileVersion::V2_0,
            )])
            .unwrap();
        assert!(!changes.write_schema_dirty());
        assert!(changes.cached_manifest.is_none());

        changes
            .stage_appended_fragments(vec![new_fragment(
                "data/v22_first.lance",
                1,
                ConcreteFileVersion::V2_2,
            )])
            .unwrap();
        assert!(changes.write_schema_dirty());
        assert!(changes.cached_manifest.is_some());

        let (built, _) = changes.built_manifest().unwrap();
        assert!(built.schema.fields[0].is_blob_v2());
        changes.clear_write_schema_dirty();

        changes
            .stage_appended_fragments(vec![new_fragment(
                "data/v22_second.lance",
                1,
                ConcreteFileVersion::V2_2,
            )])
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
        changes
            .stage_appended_fragments(vec![reserved_inline])
            .unwrap();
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
        changes.stage_appended_fragments(vec![spilled]).unwrap();
        assert!(changes.requires_original_version());
    }

    #[test]
    fn test_staged_changes_rejects_unstageable_fragment_parts_without_mutating_state() {
        let base = sample_manifest(false, 1);
        let mut changes =
            StagedChanges::new(base, Vec::new(), &ManifestBuildConfig::default()).unwrap();
        let mut bad = new_fragment("data/bad.lance", 1, ConcreteFileVersion::V2_1);
        bad.clustering_id = Some(7);

        let err = changes.stage_appended_fragments(vec![bad]).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
        assert!(changes.is_empty());
        assert_eq!(changes.next_local_fragment_id(), 1);
    }

    #[test]
    fn test_staged_changes_empty_returns_none_transaction() {
        let base = sample_manifest(false, 1);
        let changes =
            StagedChanges::new(base, Vec::new(), &ManifestBuildConfig::default()).unwrap();
        assert!(changes.is_empty());
        assert!(changes.into_transaction("id", None, None).is_none());
    }
}
