// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Mint an immutable clustering definition.

use super::apply::{ApplyError, ApplyResult, WorkingManifest};
use super::{FieldRef, Footprint};
use crate::format::{ClusteringDefinition, pb_actions};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use std::collections::HashSet;

/// Mint a clustering definition that later actions can name with a local
/// [`Ref`](super::Ref). Replay allocates a fresh id against the target manifest.
///
/// Definitions must be allocated on the main version chain. Detached commits
/// reject this action because their allocations are invisible to that chain.
///
/// ```
/// use lance_core::FieldId;
/// use lance_table::transaction::action::{AddClustering, FieldRef};
/// let clustering = AddClustering::try_new(
///     0, vec![FieldRef::Committed(FieldId::from(1))], "org.example.cluster".into(), 1,
/// )?;
/// assert_eq!(clustering.local(), 0);
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct AddClustering {
    local: u32,
    columns: Vec<FieldRef>,
    provider: String,
    version: u64,
}

impl AddClustering {
    /// Create a definition with nonempty, distinct schema field references, a
    /// nonempty provider, and a nonzero provider-assigned version. Committed
    /// columns must retain their type identity across concurrent commits. If
    /// the read version allows field ID reuse, no intervening commit may change
    /// the schema, even if the landing schema matches the read schema;
    /// local columns must have been minted earlier in the operation.
    pub fn try_new(
        local: u32,
        columns: Vec<FieldRef>,
        provider: String,
        version: u64,
    ) -> Result<Self> {
        if columns.is_empty() {
            return Err(Error::invalid_input(
                "AddClustering.columns must not be empty",
            ));
        }
        let mut seen = HashSet::with_capacity(columns.len());
        for column in &columns {
            if matches!(column, FieldRef::Committed(id) if !id.is_schema()) {
                return Err(Error::invalid_input(format!(
                    "AddClustering.columns contains reserved {column}; clustering requires schema fields"
                )));
            }
            if !seen.insert(*column) {
                return Err(Error::invalid_input(format!(
                    "AddClustering.columns repeats {column}"
                )));
            }
        }
        if provider.is_empty() {
            return Err(Error::invalid_input(
                "AddClustering.provider must not be empty",
            ));
        }
        if version == 0 {
            return Err(Error::invalid_input(
                "AddClustering.version must be nonzero, got 0",
            ));
        }
        Ok(Self {
            local,
            columns,
            provider,
            version,
        })
    }

    /// The token later actions use to reference this definition.
    pub fn local(&self) -> u32 {
        self.local
    }

    /// Ordered clustering key columns, before resolving local references.
    pub fn columns(&self) -> &[FieldRef] {
        &self.columns
    }

    /// Case-sensitive clustering implementation name.
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// Provider-assigned layout/configuration version.
    pub fn version(&self) -> u64 {
        self.version
    }

    pub(super) fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
        let columns = self
            .columns
            .iter()
            .map(|column| state.resolve_clustering_column(*column))
            .collect::<ApplyResult<Vec<_>>>()?;
        let id = state.mint_clustering(self.local)?;
        let definition = ClusteringDefinition {
            id,
            columns,
            provider: self.provider.clone(),
            version: self.version,
        };
        definition.validate().map_err(ApplyError::rejection)?;
        state.push_clustering(definition);
        Ok(())
    }

    pub(super) fn is_data_change(&self) -> bool {
        false
    }

    pub(super) fn footprint(&self, footprint: &mut Footprint) {
        footprint.require_clustering_fields(&self.columns);
    }
}

impl From<&AddClustering> for pb_actions::AddClustering {
    fn from(value: &AddClustering) -> Self {
        Self {
            local: value.local,
            columns: value.columns.iter().copied().map(Into::into).collect(),
            provider: value.provider.clone(),
            version: value.version,
        }
    }
}

impl TryFrom<pb_actions::AddClustering> for AddClustering {
    type Error = Error;

    fn try_from(message: pb_actions::AddClustering) -> Result<Self> {
        Self::try_new(
            message.local,
            message
                .columns
                .into_iter()
                .map(FieldRef::try_from)
                .collect::<Result<Vec<_>>>()?,
            message.provider,
            message.version,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_flags::{FLAG_NON_REUSABLE_FIELD_IDS, FLAG_OBJECT_METADATA};
    use crate::format::DataFile;
    use crate::transaction::action::test_support::{
        added_field, apply, apply_after_reading, one_column_file, unbacked_manifest,
    };
    use crate::transaction::action::{
        Action, AddDataFile, AddField, AddFragment, AddFragmentParts, AddIndexSegment,
        AddIndexSegmentParts, CompositeOperation, ConfigUpdate, DropField, Ref, ResetTable,
        UserStep, Verdict, Window,
    };
    use crate::transaction::test_support::default_build_config;
    use crate::transaction::{Operation, ReadVersionState, Transaction, UpdateMap};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_arrow::BLOB_META_KEY;
    use lance_core::FieldId;
    use lance_core::datatypes::Field;
    use lance_file::version::ConcreteFileVersion;
    use prost::Message;
    use rstest::rstest;
    use std::collections::HashMap;
    use std::sync::Arc;
    use uuid::Uuid;

    fn add(local: u32, columns: Vec<FieldRef>) -> Action {
        Action::AddClustering(
            AddClustering::try_new(local, columns, "org.example.cluster".into(), 1).unwrap(),
        )
    }

    fn fragment(clustering_id: Ref) -> Action {
        Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
            id: Ref::Local(0),
            physical_rows: 2,
            row_id_meta: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: Some(clustering_id),
            metadata: Default::default(),
            data_change: true,
        }))
    }

    #[rstest]
    #[case::empty_columns(vec![], "provider", 1, "columns must not be empty")]
    #[case::duplicate_committed(vec![FieldRef::Committed(FieldId::from(0)); 2], "provider", 1, "repeats field 0")]
    #[case::duplicate_local(vec![FieldRef::Local(0); 2], "provider", 1, "repeats local field token 0")]
    #[case::reserved(vec![FieldRef::Committed(FieldId::from(-3))], "provider", 1, "reserved field -3")]
    #[case::empty_provider(vec![FieldRef::Committed(FieldId::from(0))], "", 1, "provider must not be empty")]
    #[case::zero_version(vec![FieldRef::Committed(FieldId::from(0))], "provider", 0, "version must be nonzero")]
    fn test_invalid_definition_is_rejected_by_constructor_and_decoder(
        #[case] columns: Vec<FieldRef>,
        #[case] provider: &str,
        #[case] version: u64,
        #[case] message: &str,
    ) {
        let wire = pb_actions::AddClustering {
            local: 0,
            columns: columns.iter().copied().map(Into::into).collect(),
            provider: provider.into(),
            version,
        };
        for result in [
            AddClustering::try_new(0, columns, provider.into(), version),
            AddClustering::try_from(wire),
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[rstest]
    fn test_definition_alone_activates_writer_contracts(#[values(false, true)] auto_flags: bool) {
        let read = unbacked_manifest();
        let transaction = Transaction::new(
            read.version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "cluster",
                vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])],
            )])),
            None,
        );
        let (next, _) = transaction
            .build_manifest(
                Some(&read),
                vec![],
                "tx",
                &default_build_config().with_auto_set_feature_flags(auto_flags),
            )
            .unwrap();
        assert_eq!(
            next.clustering,
            vec![ClusteringDefinition {
                id: 1,
                columns: vec![FieldId::from(0)],
                provider: "org.example.cluster".into(),
                version: 1,
            }]
        );
        assert_eq!(next.max_clustering_id, 1);
        assert_eq!(next.max_allocated_field_id, Some(read.max_field_id()));
        let flags = FLAG_OBJECT_METADATA | FLAG_NON_REUSABLE_FIELD_IDS;
        assert_eq!(next.writer_feature_flags & flags, flags);
        assert_eq!(next.reader_feature_flags & flags, 0);
    }

    #[test]
    fn test_checked_steps_isolate_clustering_allocations_and_preserve_them_on_reset() {
        let initial = WorkingManifest::at_read_version(
            Arc::new(unbacked_manifest()),
            vec![],
            &default_build_config(),
        )
        .unwrap();
        let first = initial
            .apply_step_checked(&UserStep::new(
                "first definition",
                vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])],
            ))
            .unwrap();
        let error = first
            .apply_step_checked(&UserStep::new(
                "rejected definition and reference",
                vec![
                    add(1, vec![FieldRef::Committed(FieldId::from(0))]),
                    fragment(Ref::Local(99)),
                ],
            ))
            .err()
            .unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("clustering token 99"), "{error}");

        let second = first
            .apply_step_checked(&UserStep::new(
                "reuse rejected token",
                vec![add(1, vec![FieldRef::Committed(FieldId::from(0))])],
            ))
            .unwrap();
        let reset = second
            .apply_step_checked(&UserStep::new(
                "reset",
                vec![Action::ResetTable(ResetTable)],
            ))
            .unwrap();
        for (state, mark) in [(&initial, 0), (&first, 1), (&second, 2), (&reset, 2)] {
            let (manifest, _) = state.build_manifest().unwrap();
            assert_eq!(manifest.max_clustering_id, mark);
            assert_eq!(
                manifest
                    .clustering
                    .iter()
                    .map(|definition| definition.id)
                    .collect::<Vec<_>>(),
                (1..=mark).collect::<Vec<_>>(),
            );
        }
        assert_eq!(reset.resolve_clustering(Ref::Local(0)).unwrap(), 1);
        assert_eq!(reset.resolve_clustering(Ref::Local(1)).unwrap(), 2);
    }

    #[rstest]
    fn test_later_checked_steps_validate_pending_clustering_activation(
        #[values(false, true)] is_already_active: bool,
    ) {
        let mut read = unbacked_manifest();
        read.schema =
            lance_core::datatypes::Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
                "s",
                DataType::Struct(
                    vec![
                        ArrowField::new("x", DataType::Int32, true),
                        ArrowField::new("y", DataType::Int32, true),
                    ]
                    .into(),
                ),
                true,
            )]))
            .unwrap();
        if is_already_active {
            read = apply(
                &read,
                vec![add(0, vec![FieldRef::Committed(FieldId::from(1))])],
            )
            .unwrap();
        }
        let state =
            WorkingManifest::at_read_version(Arc::new(read), vec![], &default_build_config())
                .unwrap()
                .apply_step_checked(&UserStep::new(
                    "allocate clustering",
                    vec![add(0, vec![FieldRef::Committed(FieldId::from(1))])],
                ))
                .unwrap();
        let mut actions = vec![fragment(Ref::Local(0))];
        for (child, path) in [(1, "data/x.lance"), (2, "data/y.lance")] {
            let mut file = one_column_file(path);
            file.column_indices = vec![-1, 0].into();
            actions.push(Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(0),
                    file,
                    vec![
                        FieldRef::Committed(FieldId::from(0)),
                        FieldRef::Committed(FieldId::from(child)),
                    ],
                    None,
                    true,
                )
                .unwrap(),
            ));
        }
        let step = UserStep::new("append split struct", actions);
        let mut unchecked = state.clone();
        unchecked.apply_step(&step).unwrap();
        let built = unchecked.build_manifest();
        let checked = state.apply_step_checked(&step);
        if is_already_active {
            let (manifest, _) = built.unwrap();
            assert_eq!(manifest.fragments.last().unwrap().files.len(), 2);
            let (manifest, _) = checked.unwrap().build_manifest().unwrap();
            assert_eq!(manifest.fragments.last().unwrap().files.len(), 2);
        } else {
            let expected = built.unwrap_err();
            let error = checked.err().unwrap();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(
                error
                    .to_string()
                    .contains("must be repaired before field ids"),
                "{error}"
            );
            assert_eq!(error.to_string(), expected.to_string());
        }
    }

    #[rstest]
    #[case::schema_metadata(None)]
    #[case::field_metadata(Some(FieldRef::Committed(FieldId::from(0))))]
    #[case::local_field(Some(FieldRef::Local(0)))]
    fn test_legacy_schema_changes_cannot_be_undone_to_allow_clustering(
        #[case] field: Option<FieldRef>,
    ) {
        let read = unbacked_manifest();
        let mut concurrent = vec![];
        if matches!(field, Some(FieldRef::Local(_))) {
            concurrent.push(Action::AddField(AddField::new(0, added_field("temporary"))));
        }
        for value in [Some("value"), None] {
            let update = UpdateMap {
                update_entries: vec![("test.key", value).into()],
                replace: false,
            };
            let config = match field {
                Some(field) => ConfigUpdate::default().with_field_metadata(field, update),
                None => ConfigUpdate::default().with_schema_metadata(update),
            };
            concurrent.push(Action::ConfigUpdate(config));
        }
        if let Some(field @ FieldRef::Local(_)) = field {
            concurrent.push(Action::DropField(DropField::new(field)));
        }
        let latest = apply(&read, concurrent.clone()).unwrap();
        assert_eq!(latest.schema, read.schema);
        assert_eq!(latest.schema.metadata, read.schema.metadata);
        let concurrent =
            CompositeOperation::new(vec![UserStep::new("change and restore", concurrent)]);
        let pending = CompositeOperation::new(vec![UserStep::new(
            "cluster",
            vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])],
        )]);
        assert!(matches!(
            Footprint::from(&pending).check(&Window::new(
                &read,
                &latest,
                vec![Footprint::from(&concurrent)],
            )),
            Verdict::Conflict(_)
        ));
    }

    fn manifest_with_legacy_blob() -> crate::format::Manifest {
        let blob = Field::try_from(
            ArrowField::new("blob", DataType::LargeBinary, true)
                .with_metadata(HashMap::from([(BLOB_META_KEY.into(), "true".into())])),
        )
        .unwrap();
        apply(
            &unbacked_manifest(),
            vec![Action::AddField(AddField::new(0, blob))],
        )
        .unwrap()
    }

    #[rstest]
    #[case::legacy(None, true)]
    #[case::active(Some(1), true)]
    #[case::last_two_ids(Some(i32::MAX - 3), true)]
    #[case::one_id_left(Some(i32::MAX - 2), false)]
    #[case::exhausted(Some(i32::MAX - 1), false)]
    fn test_blob_promotion_does_not_reuse_dropped_clustering_key(
        #[case] field_high_water: Option<i32>,
        #[case] has_room_for_children: bool,
        #[values(false, true)] is_staged: bool,
    ) {
        let mut read = manifest_with_legacy_blob();
        if let Some(high_water) = field_high_water {
            read = apply(
                &read,
                vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])],
            )
            .unwrap();
            read.max_allocated_field_id = Some(FieldId::from(high_water));
        }
        let key_id = read.max_field_id().get() + 1;
        let actions = vec![
            Action::AddField(AddField::new(0, added_field("temporary"))),
            add(0, vec![FieldRef::Local(0)]),
            Action::DropField(DropField::new(FieldRef::Local(0))),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(0),
                    DataFile {
                        column_indices: Arc::from([0]),
                        ..DataFile::new_unstarted("blob.lance", ConcreteFileVersion::V2_2)
                    },
                    vec![FieldRef::Committed(FieldId::from(1))],
                    None,
                    true,
                )
                .unwrap(),
            ),
        ];
        let result = if is_staged {
            let state =
                WorkingManifest::at_read_version(Arc::new(read), vec![], &default_build_config())
                    .unwrap();
            actions
                .into_iter()
                .try_fold(state, |state, action| {
                    state.apply_step_checked(&UserStep::new("step", vec![action]))
                })
                .and_then(WorkingManifest::into_manifest)
                .map(|(manifest, _)| manifest)
        } else {
            apply(&read, actions)
        };
        if !has_room_for_children {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(error.to_string().contains("IDs are exhausted"), "{error}");
            return;
        }
        let next = result.unwrap();
        assert_eq!(
            next.clustering.last().unwrap().columns,
            vec![FieldId::from(key_id)]
        );
        assert!(next.schema.field_by_id(key_id).is_none());
        let blob = next.schema.field_by_id(1).unwrap();
        assert!(blob.is_blob_v2());
        assert_eq!(
            blob.children
                .iter()
                .map(|child| child.id)
                .collect::<Vec<_>>(),
            vec![FieldId::from(key_id + 1), FieldId::from(key_id + 2)]
        );
        assert_eq!(next.max_allocated_field_id, next.schema.max_field_id());
    }

    #[test]
    fn test_legacy_clustering_rejects_implicit_blob_schema_promotion() {
        let read = manifest_with_legacy_blob();
        let concurrent = vec![Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Committed(0),
                DataFile {
                    column_indices: Arc::from([0]),
                    ..DataFile::new_unstarted("blob.lance", ConcreteFileVersion::V2_2)
                },
                vec![FieldRef::Committed(FieldId::from(1))],
                None,
                true,
            )
            .unwrap(),
        )];
        let latest = apply(&read, concurrent.clone()).unwrap();
        assert!(latest.schema.field_by_id(1).unwrap().is_blob_v2());
        let concurrent = CompositeOperation::new(vec![UserStep::new("write blob", concurrent)]);
        assert!(!Footprint::from(&concurrent).changes_schema());
        let pending = CompositeOperation::new(vec![UserStep::new(
            "cluster unrelated key",
            vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])],
        )]);
        assert!(matches!(
            Footprint::from(&pending).check(&Window::new(
                &read,
                &latest,
                vec![Footprint::from(&concurrent)],
            )),
            Verdict::Conflict(_)
        ));
    }

    #[test]
    fn test_definition_and_object_references_relocate_together() {
        let read = unbacked_manifest();
        let winner = vec![
            Action::AddField(AddField::new(0, added_field("concurrent"))),
            add(0, vec![FieldRef::Local(0)]),
            fragment(Ref::Local(0)),
        ];
        let current = apply(&read, winner.clone()).unwrap();
        let operation = CompositeOperation::new(vec![UserStep::new(
            "cluster and append",
            vec![
                Action::AddField(AddField::new(0, added_field("ours"))),
                add(0, vec![FieldRef::Local(0)]),
                fragment(Ref::Local(0)),
                Action::AddIndexSegment(
                    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                        uuid: Uuid::from_u128(17),
                        name: "by_ours".into(),
                        fields: vec![FieldRef::Local(0)],
                        covering_fields: vec![],
                        index_details: None,
                        index_version: 1,
                        // Local fragment coverage pins the read version until
                        // local_fragment_aliases is wired; keep the segment empty here so
                        // field, clustering, and fragment relocation still rebase together.
                        covered_fragments: Some(vec![]),
                        files: vec![],
                        base: None,
                        created_at: None,
                        dataset_version: None,
                        clustering_id: Some(Ref::Local(0)),
                        metadata: Default::default(),
                        data_change: false,
                        minor_version: 0,
                    })
                    .unwrap(),
                ),
            ],
        )]);
        let message = pb_actions::CompositeOperation::from(&operation);
        let decoded =
            pb_actions::CompositeOperation::decode(message.encode_to_vec().as_slice()).unwrap();
        let operation = CompositeOperation::try_from(decoded).unwrap();
        let committed = CompositeOperation::new(vec![UserStep::new("winner", winner)]);
        let window = Window::new(&read, &current, vec![Footprint::from(&committed)]);
        assert!(matches!(
            Footprint::from(&operation).check(&window),
            Verdict::Compatible(_)
        ));
        let transaction =
            Transaction::new(read.version, Operation::CompositeOperation(operation), None);
        for (landing, id) in [(&read, 1), (&current, 2)] {
            let (next, indices) = transaction
                .build_manifest_with_read_version(
                    Some(landing),
                    vec![],
                    "tx",
                    &default_build_config(),
                    Some(ReadVersionState {
                        manifest: &read,
                        indices: &[],
                    }),
                )
                .unwrap();
            assert_eq!(next.max_clustering_id, id);
            assert_eq!(
                next.clustering.last().unwrap().columns,
                vec![FieldId::from(id as i32)]
            );
            assert_eq!(
                &next.clustering[..landing.clustering.len()],
                landing.clustering.as_slice()
            );
            let appended = next.fragments.last().unwrap();
            assert_eq!(appended.id, u64::from(id));
            assert_eq!(appended.clustering_id, Some(id));
            assert_eq!(
                &next.fragments[..landing.fragments.len()],
                landing.fragments.as_slice()
            );
            assert_eq!(indices[0].clustering_id, Some(id));
            assert_eq!(indices[0].fields, vec![FieldId::from(id as i32)]);
            assert_eq!(indices[0].fragment_bitmap, Some(Default::default()));
            assert_eq!(indices[0].dataset_version, read.version);
        }
    }

    #[test]
    fn test_reset_preserves_definitions_and_allocation_marks() {
        let read = apply(
            &unbacked_manifest(),
            vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])],
        )
        .unwrap();
        let next = apply(
            &read,
            vec![
                Action::AddField(AddField::new(0, added_field("discarded"))),
                add(0, vec![FieldRef::Local(0)]),
                Action::ResetTable(ResetTable),
                Action::AddField(AddField::new(1, added_field("retained"))),
                add(1, vec![FieldRef::Local(1)]),
                fragment(Ref::Local(0)),
            ],
        )
        .unwrap();
        assert_eq!(
            next.clustering
                .iter()
                .map(|definition| definition.id)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(next.clustering[1].columns, vec![FieldId::from(1)]);
        assert_eq!(next.clustering[2].columns, vec![FieldId::from(2)]);
        assert_eq!(next.max_clustering_id, 3);
        assert_eq!(next.max_allocated_field_id, Some(FieldId::from(2)));
        assert_eq!(next.schema.fields[0].id, FieldId::from(2));
        assert_eq!(next.fragments[0].clustering_id, Some(2));
    }

    #[rstest]
    #[case::missing_column(vec![add(0, vec![FieldRef::Committed(FieldId::from(1))])], "read version")]
    #[case::unminted_column(vec![add(0, vec![FieldRef::Local(0)])], "token 0")]
    #[case::duplicate_token(vec![add(0, vec![FieldRef::Committed(FieldId::from(0))]), add(0, vec![FieldRef::Committed(FieldId::from(0))])], "token 0")]
    #[case::duplicate_after_reset(vec![add(0, vec![FieldRef::Committed(FieldId::from(0))]), Action::ResetTable(ResetTable), Action::AddField(AddField::new(0, added_field("new"))), add(0, vec![FieldRef::Local(0)])], "token 0")]
    #[case::before_mint(vec![fragment(Ref::Local(0)), add(0, vec![FieldRef::Committed(FieldId::from(0))])], "token 0")]
    #[case::zero(vec![fragment(Ref::Committed(0))], "clustering id 0")]
    #[case::oversized(vec![fragment(Ref::Committed(u64::from(u32::MAX) + 1))], "read version")]
    fn test_invalid_state_is_rejected(#[case] actions: Vec<Action>, #[case] message: &str) {
        let error = apply(&unbacked_manifest(), actions).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn test_exhaustion_rejects_without_reusing_an_id() {
        let mut read = unbacked_manifest();
        read.max_clustering_id = u32::MAX;
        let error = apply(
            &read,
            vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])],
        )
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("clustering id"), "{error}");
        assert!(error.to_string().contains(&u32::MAX.to_string()), "{error}");
        assert_eq!(read.max_clustering_id, u32::MAX);
        assert!(read.clustering.is_empty());
    }

    #[test]
    fn test_discarded_field_ids_are_covered_when_clustering_activates_identity() {
        let next = apply(
            &unbacked_manifest(),
            vec![
                Action::AddField(AddField::new(0, added_field("discarded"))),
                add(0, vec![FieldRef::Local(0)]),
                Action::ResetTable(ResetTable),
            ],
        )
        .unwrap();
        assert!(next.schema.fields.is_empty());
        assert_eq!(next.max_allocated_field_id, Some(FieldId::from(1)));
        assert_eq!(next.max_clustering_id, 1);
        assert_eq!(next.clustering[0].columns, vec![FieldId::from(1)]);
        let next = apply(
            &next,
            vec![Action::AddField(AddField::new(0, added_field("after")))],
        )
        .unwrap();
        assert_eq!(next.schema.fields[0].id, FieldId::from(2));
    }

    #[test]
    fn test_concurrent_type_change_is_rejected_at_apply() {
        let mut read = unbacked_manifest();
        Transaction::activate_field_identity_for_clustering(&mut read).unwrap();
        let mut current = read.clone();
        current.version += 1;
        current.schema.fields[0].logical_type = "string".into();
        let error = apply_after_reading(
            &read,
            &current,
            vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])],
        )
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("type identity changed"),
            "{error}"
        );
    }
    #[rstest]
    #[case::duplicate(vec![1, 1], 1, "defined more than once")]
    #[case::above_mark(vec![3], 1, "above max_clustering_id")]
    fn test_allocation_rejects_an_invalid_inherited_definition_set(
        #[case] ids: Vec<u32>,
        #[case] mark: u32,
        #[case] message: &str,
        #[values(false, true)] is_staged: bool,
    ) {
        let mut read = unbacked_manifest();
        read.clustering = ids
            .into_iter()
            .map(|id| ClusteringDefinition {
                id,
                columns: vec![FieldId::from(0)],
                provider: "provider".into(),
                version: 1,
            })
            .collect();
        read.max_clustering_id = mark;
        let actions = vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])];
        let result = if is_staged {
            WorkingManifest::at_read_version(Arc::new(read), vec![], &default_build_config())
                .unwrap()
                .apply_step_checked(&UserStep::new("allocate clustering", actions))
                .map(|_| ())
        } else {
            apply(&read, actions).map(|_| ())
        };
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[rstest]
    fn test_activation_rejects_duplicate_file_field_ids(#[values(false, true)] is_staged: bool) {
        let mut read = crate::transaction::action::test_support::backed_manifest();
        let fragment = &mut std::sync::Arc::make_mut(&mut read.fragments)[0];
        let mut duplicate = fragment.files[0].clone();
        duplicate.path = "data/duplicate.lance".into();
        fragment.files.push(duplicate);
        let actions = vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])];
        let result = if is_staged {
            WorkingManifest::at_read_version(
                Arc::new(read.clone()),
                vec![],
                &default_build_config(),
            )
            .unwrap()
            .apply_step_checked(&UserStep::new("activate clustering", actions))
            .map(|_| ())
        } else {
            apply(&read, actions).map(|_| ())
        };
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("must be repaired before field ids"),
            "{error}"
        );
        assert!(!read.uses_non_reusable_field_ids());
    }
    #[test]
    fn test_committed_ref_cannot_bind_a_same_operation_definition_on_another_branch() {
        let mut read = unbacked_manifest();
        Transaction::activate_field_identity_for_clustering(&mut read).unwrap();
        read.max_clustering_id = 7;
        read.clustering = vec![ClusteringDefinition {
            id: 7,
            columns: vec![FieldId::from(0)],
            provider: "historical".into(),
            version: 1,
        }];
        let mut target = unbacked_manifest();
        target.version = read.version + 1;
        let error = apply_after_reading(
            &read,
            &target,
            vec![
                add(0, vec![FieldRef::Committed(FieldId::from(0))]),
                fragment(Ref::Committed(1)),
            ],
        )
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("clustering id 1"), "{error}");
        let next = apply_after_reading(
            &read,
            &target,
            vec![
                add(0, vec![FieldRef::Committed(FieldId::from(0))]),
                fragment(Ref::Local(0)),
            ],
        )
        .unwrap();
        assert_eq!(next.max_clustering_id, 1);
        assert_eq!(next.fragments.last().unwrap().clustering_id, Some(1));
    }

    #[test]
    fn test_landing_manifest_cannot_substitute_for_the_read_version() {
        let read = unbacked_manifest();
        let landing = apply(
            &read,
            vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])],
        )
        .unwrap();
        assert!(landing.uses_non_reusable_field_ids());
        let transaction = Transaction::new(
            read.version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "cluster",
                vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])],
            )])),
            None,
        );
        let error = transaction
            .build_manifest_with_read_version(
                Some(&landing),
                vec![],
                "tx",
                &default_build_config(),
                Some(ReadVersionState {
                    manifest: &landing,
                    indices: &[],
                }),
            )
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("does not match supplied read manifest version"),
            "{error}"
        );
    }

    #[test]
    fn test_legacy_drop_and_readd_cannot_hide_in_equal_schemas() {
        let read = apply(
            &unbacked_manifest(),
            vec![Action::AddField(AddField::new(0, added_field("key")))],
        )
        .unwrap();
        let dropped = vec![Action::DropField(DropField::new(FieldRef::Committed(
            FieldId::from(1),
        )))];
        let added = vec![Action::AddField(AddField::new(0, added_field("key")))];
        let middle = apply(&read, dropped.clone()).unwrap();
        let landing = apply(&middle, added.clone()).unwrap();
        assert_eq!(read.schema, landing.schema);
        let pending = CompositeOperation::new(vec![UserStep::new(
            "cluster",
            vec![add(0, vec![FieldRef::Committed(FieldId::from(1))])],
        )]);
        let committed = [dropped, added]
            .into_iter()
            .map(|actions| {
                Footprint::from(&CompositeOperation::new(vec![UserStep::new(
                    "schema", actions,
                )]))
            })
            .collect();
        let verdict = Footprint::from(&pending).check(&Window::new(&read, &landing, committed));
        let Verdict::Conflict(conflict) = verdict else {
            panic!("reused field ID was accepted");
        };
        assert_eq!(
            conflict.cause,
            super::super::ConflictCause::Collision(super::super::Collision::SchemaChanged,)
        );
        let error =
            apply_after_reading(&read, &landing, pending.steps[0].actions.clone()).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("verified schema history"),
            "{error}"
        );
    }

    #[rstest]
    #[case::missing(None, false)]
    #[case::verified(Some((0, 0)), true)]
    #[case::wrong_read(Some((1, 0)), false)]
    #[case::wrong_landing(Some((0, 1)), false)]
    fn test_legacy_replay_requires_history_for_the_exact_versions(
        #[case] offsets: Option<(u64, u64)>,
        #[case] is_accepted: bool,
    ) {
        let read = unbacked_manifest();
        let landing = apply(
            &read,
            vec![Action::ReserveFragmentIds(
                super::super::ReserveFragmentIds::new(1),
            )],
        )
        .unwrap();
        let mut config = default_build_config();
        if let Some((read_offset, landing_offset)) = offsets {
            config = config.with_verified_clustering_schema(
                read.version + read_offset,
                landing.version + landing_offset,
            );
        }
        let transaction = Transaction::new(
            read.version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "cluster",
                vec![add(0, vec![FieldRef::Committed(FieldId::from(0))])],
            )])),
            None,
        );
        let result = transaction.build_manifest_with_read_version(
            Some(&landing),
            vec![],
            "tx",
            &config,
            Some(ReadVersionState {
                manifest: &read,
                indices: &[],
            }),
        );
        if is_accepted {
            assert_eq!(
                result.unwrap().0.clustering[0].columns,
                vec![FieldId::from(0)]
            );
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(
                error.to_string().contains("verified schema history"),
                "{error}"
            );
        }
    }
}
