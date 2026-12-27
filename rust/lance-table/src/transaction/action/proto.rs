// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The envelope around the per-action protobuf encodings.
//!
//! Each action encodes itself, in its own module; this module carries the
//! [`Ref`], [`FieldRef`], [`CompositeOperation`], and [`UserStep`] wrappers, the dispatch over
//! the `oneof`, and the helpers the per-action conversions share.
//!
//! Reading is fail-closed: an action this build does not recognize is an error,
//! never a silently skipped element. The commit path collects concurrent
//! transactions with `try_collect`, so a transaction carrying an unknown action
//! must abort the commit rather than be treated as a no-op. A specified action
//! without runtime support is also rejected. Protobuf drops unknown fields, so
//! an action from a newer vocabulary decodes as no variant.

use super::{Action, CompositeOperation, FieldRef, Ref, UserStep};
use crate::format::pb_actions;
use lance_core::{Error, Result};

pub(super) fn required<T>(value: Option<T>, what: &str) -> Result<T> {
    value.ok_or_else(|| Error::invalid_input(format!("{what} is required but was not set")))
}

/// A required string field. Protobuf gives an unset string the empty value, so
/// the two cases cannot be told apart and neither is usable.
pub(super) fn non_empty(value: String, what: &str) -> Result<String> {
    if value.is_empty() {
        return Err(Error::invalid_input(format!(
            "{what} is required but was empty"
        )));
    }
    Ok(value)
}

impl From<Ref> for pb_actions::Ref {
    fn from(value: Ref) -> Self {
        let kind = match value {
            Ref::Committed(id) => pb_actions::r#ref::Kind::Committed(id),
            Ref::Local(token) => pb_actions::r#ref::Kind::Local(token),
        };
        Self { kind: Some(kind) }
    }
}

impl TryFrom<pb_actions::Ref> for Ref {
    type Error = Error;

    fn try_from(message: pb_actions::Ref) -> Result<Self> {
        match message.kind {
            Some(pb_actions::r#ref::Kind::Committed(id)) => Ok(Self::Committed(id)),
            Some(pb_actions::r#ref::Kind::Local(token)) => Ok(Self::Local(token)),
            None => Err(Error::invalid_input(
                "a Ref in an action was empty; it must be either committed or local",
            )),
        }
    }
}

impl From<FieldRef> for pb_actions::FieldRef {
    fn from(value: FieldRef) -> Self {
        let kind = match value {
            FieldRef::Committed(id) => pb_actions::field_ref::Kind::Committed(id),
            FieldRef::Local(token) => pb_actions::field_ref::Kind::Local(token),
        };
        Self { kind: Some(kind) }
    }
}

impl TryFrom<pb_actions::FieldRef> for FieldRef {
    type Error = Error;

    fn try_from(message: pb_actions::FieldRef) -> Result<Self> {
        match message.kind {
            Some(pb_actions::field_ref::Kind::Committed(id)) => Ok(Self::Committed(id)),
            Some(pb_actions::field_ref::Kind::Local(token)) => Ok(Self::Local(token)),
            None => Err(Error::invalid_input(
                "a FieldRef in an action was empty; it must be either committed or local",
            )),
        }
    }
}

impl From<&CompositeOperation> for pb_actions::CompositeOperation {
    fn from(value: &CompositeOperation) -> Self {
        Self {
            steps: value.steps.iter().map(pb_actions::UserStep::from).collect(),
        }
    }
}

impl TryFrom<pb_actions::CompositeOperation> for CompositeOperation {
    type Error = Error;

    fn try_from(message: pb_actions::CompositeOperation) -> Result<Self> {
        Ok(Self {
            steps: message
                .steps
                .into_iter()
                .map(UserStep::try_from)
                .collect::<Result<Vec<_>>>()?,
        })
    }
}

impl From<&UserStep> for pb_actions::UserStep {
    fn from(value: &UserStep) -> Self {
        Self {
            description: value.description.clone(),
            actions: value.actions.iter().map(pb_actions::Action::from).collect(),
        }
    }
}

impl TryFrom<pb_actions::UserStep> for UserStep {
    type Error = Error;

    fn try_from(message: pb_actions::UserStep) -> Result<Self> {
        Ok(Self {
            description: message.description,
            actions: message
                .actions
                .into_iter()
                .map(Action::try_from)
                .collect::<Result<Vec<_>>>()?,
        })
    }
}

macro_rules! define_action_proto {
    ($($variant:ident,)*) => {
        impl From<&Action> for pb_actions::Action {
            fn from(value: &Action) -> Self {
                let action = match value {
                    $(Action::$variant(action) => pb_actions::action::Action::$variant(action.into()),)*
                };
                // The mutation itself must be unknown to older decoders;
                // extra fields on their recognized variants are silently lost.
                let action = match action {
                    pb_actions::action::Action::AddFragment(message)
                        if message.clustering_id.is_some() || !message.metadata.is_empty() =>
                    {
                        pb_actions::action::Action::AddFragmentWithMetadata(message)
                    }
                    pb_actions::action::Action::AddIndexSegment(message)
                        if message.clustering_id.is_some() || !message.metadata.is_empty() =>
                    {
                        pb_actions::action::Action::AddIndexSegmentWithMetadata(message)
                    }
                    action => action,
                };
                Self {
                    action: Some(action),
                }
            }
        }

        impl TryFrom<pb_actions::Action> for Action {
            type Error = Error;

            fn try_from(message: pb_actions::Action) -> Result<Self> {
                match message.action {
                    Some(pb_actions::action::Action::AddFragment(message))
                        if message.clustering_id.is_some() || !message.metadata.is_empty() =>
                    {
                        Err(Error::invalid_input(
                            "AddFragment with clustering_id or metadata must use the AddFragmentWithMetadata action variant",
                        ))
                    }
                    Some(pb_actions::action::Action::AddIndexSegment(message))
                        if message.clustering_id.is_some() || !message.metadata.is_empty() =>
                    {
                        Err(Error::invalid_input(
                            "AddIndexSegment with clustering_id or metadata must use the AddIndexSegmentWithMetadata action variant",
                        ))
                    }
                    Some(pb_actions::action::Action::AddFragmentWithMetadata(message)) => {
                        Ok(Self::AddFragment(message.try_into()?))
                    }
                    Some(pb_actions::action::Action::AddIndexSegmentWithMetadata(message)) => {
                        Ok(Self::AddIndexSegment(message.try_into()?))
                    }
                    $(Some(pb_actions::action::Action::$variant(action)) => {
                        Ok(Self::$variant(action.try_into()?))
                    })*
                    // An action written by a newer Lance decodes to no known
                    // variant, because protobuf drops the field it does not
                    // know. Reject rather than skip: silently dropping an
                    // action would apply a partial transaction.
                    None => Err(Error::not_supported(
                        "an Action in a CompositeOperation carried no change this version of \
                         Lance understands; it was either empty or written by a newer version",
                    )),
                }
            }
        }
    };
}

for_each_action!(define_action_proto);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::key_existence::{FilterType, KeyExistenceFilter};
    use crate::format::overlay::{DataOverlayFile, OverlayCoverage};
    use crate::format::{BasePath, DataFile, DeletionFile, DeletionFileType, IndexFile, RowIdMeta};
    use crate::rowids::version::RowDatasetVersionMeta;
    use crate::system_index::mem_wal::CompactedSsTable;
    use crate::transaction::UpdateMap;
    use crate::transaction::action::{
        AddBase, AddClustering, AddColumnGroup, AddDataFile, AddField, AddFragment,
        AddFragmentParts, AddIndexSegment, AddIndexSegmentParts, AddOverlays, AdjustIndexCoverage,
        AdjustIndexCoverageParts, AlterField, AssertCellsUnchanged, AssertUniqueKeys, ConfigUpdate,
        DropColumnGroup, DropField, DropIndex, RefreshRowVersionMetadata, RemoveFragment,
        RemoveIndexSegment, ReserveFragmentIds, ReserveRowIds, ResetTable, RowSelection,
        SelectedRows, SetDeletionFile, TombstoneFieldData, UpdateColumnGroup,
        UpdateCompactedSsTables,
    };
    use arrow_schema::{DataType, Field as ArrowField};
    use chrono::DateTime;
    use lance_core::datatypes::Field;
    use lance_file::version::ConcreteFileVersion;
    use prost::Message;
    use roaring::RoaringBitmap;
    use rstest::rstest;
    use std::collections::HashMap;
    use std::sync::Arc;
    use uuid::Uuid;

    fn sample_data_file() -> DataFile {
        DataFile::new_unstarted("data/1.lance", ConcreteFileVersion::V2_0)
    }

    fn all_actions(
        clustering_id: Option<Ref>,
        metadata: Arc<HashMap<String, String>>,
    ) -> Vec<Action> {
        vec![
            Action::AddClustering(
                AddClustering::try_new(
                    0,
                    vec![FieldRef::Committed(0), FieldRef::Local(0)],
                    "org.example.cluster".into(),
                    1,
                )
                .unwrap(),
            ),
            Action::AddColumnGroup(
                AddColumnGroup::try_new(
                    0,
                    "price".into(),
                    "v1".into(),
                    vec![FieldRef::Committed(0), FieldRef::Local(3)],
                    Some(Ref::Local(1)),
                )
                .unwrap(),
            ),
            Action::UpdateColumnGroup(
                UpdateColumnGroup::try_new(
                    Ref::Local(0),
                    Some("cost".into()),
                    Some("v2".into()),
                    vec![FieldRef::Local(3)],
                    vec![FieldRef::Committed(1)],
                    Some(Ref::Committed(2)),
                    false,
                )
                .unwrap(),
            ),
            Action::DropColumnGroup(DropColumnGroup::new(Ref::Committed(7))),
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 10,
                row_id_meta: Some(RowIdMeta::Inline(vec![1, 2, 3].into())),
                last_updated_at_version_meta: Some(RowDatasetVersionMeta::Inline(Arc::from(
                    [4u8, 5].as_slice(),
                ))),
                created_at_version_meta: None,
                clustering_id,
                metadata: metadata.clone(),
                data_change: true,
            })),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(0),
                    sample_data_file(),
                    vec![FieldRef::Committed(1), FieldRef::Local(3)],
                    Some(Ref::Local(1)),
                    false,
                )
                .unwrap(),
            ),
            Action::AddField(
                AddField::new(
                    3,
                    Field::try_from(ArrowField::new("added", DataType::Int32, true)).unwrap(),
                )
                .with_parent(FieldRef::Committed(1)),
            ),
            Action::AddBase(AddBase::new(
                1,
                BasePath::new(0, "s3://bucket/x".into(), Some("other".into()), false),
            )),
            Action::TombstoneFieldData(TombstoneFieldData::new(
                Ref::Committed(4),
                vec![FieldRef::Committed(7), FieldRef::Committed(8)],
            )),
            Action::RemoveFragment(RemoveFragment::new(Ref::Committed(5))),
            Action::SetDeletionFile(
                SetDeletionFile::try_new_unchecked(
                    Ref::Committed(6),
                    DeletionFile {
                        read_version: 3,
                        id: 9,
                        file_type: DeletionFileType::Bitmap,
                        num_deleted_rows: Some(4),
                        base_id: None,
                        path: Some("_deletions/9.bin".into()),
                        inline: None,
                    },
                    Some(Ref::Committed(2)),
                    true,
                )
                .unwrap(),
            ),
            Action::AddOverlays(AddOverlays::new_unchecked(
                Ref::Committed(6),
                vec![DataOverlayFile {
                    data_file: sample_data_file(),
                    coverage: OverlayCoverage::PerField(vec![Arc::new(
                        [1u32, 4].into_iter().collect::<RoaringBitmap>(),
                    )]),
                    committed_version: 11,
                }],
            )),
            Action::RefreshRowVersionMetadata(
                RefreshRowVersionMetadata::try_new(vec![
                    RowSelection {
                        fragment_id: 4,
                        rows: SelectedRows::Full,
                    },
                    RowSelection {
                        fragment_id: 6,
                        rows: SelectedRows::Offsets(RoaringBitmap::from_iter([0u32, 2])),
                    },
                ])
                .unwrap(),
            ),
            Action::AlterField(
                AlterField::new(FieldRef::Committed(2))
                    .with_name("renamed")
                    .with_nullable(false),
            ),
            Action::DropField(DropField::new(FieldRef::Committed(3))),
            Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    uuid: Uuid::from_u128(7),
                    name: "by_a".into(),
                    fields: vec![FieldRef::Committed(1), FieldRef::Local(3)],
                    covering_fields: vec![FieldRef::Local(3)],
                    index_details: Some(Arc::new(prost_types::Any {
                        type_url: "type.googleapis.com/lance.table.MemWalIndexDetails".into(),
                        value: vec![1, 2, 3],
                    })),
                    index_version: 2,
                    covered_fragments: Some(vec![Ref::Committed(4), Ref::Local(0)]),
                    files: vec![IndexFile {
                        path: "index.idx".into(),
                        size_bytes: 512,
                        file_metadata_size_bytes: std::num::NonZero::new(128),
                        digest: None,
                    }],
                    base: Some(Ref::Local(1)),
                    column_group: None,
                    created_at: DateTime::from_timestamp_millis(1_700_000_000_000),
                    dataset_version: Some(3),
                    clustering_id,
                    metadata,
                    data_change: false,
                    minor_version: 2,
                })
                .unwrap(),
            ),
            Action::RemoveIndexSegment(
                RemoveIndexSegment::try_new(Uuid::from_u128(8), "by_a").unwrap(),
            ),
            Action::DropIndex(DropIndex::try_new("by_c").unwrap()),
            Action::AdjustIndexCoverage(
                AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
                    uuid: Uuid::from_u128(9),
                    name: "by_b".into(),
                    add_fragments: vec![Ref::Committed(1), Ref::Local(0)],
                    remove_fragments: vec![2, 3],
                    fields: vec![FieldRef::Committed(0)],
                    covering_fields: vec![FieldRef::Committed(1)],
                })
                .unwrap(),
            ),
            Action::UpdateCompactedSsTables(
                UpdateCompactedSsTables::try_new_unchecked(vec![
                    CompactedSsTable::new(Uuid::from_u128(10), 2),
                    CompactedSsTable::new(Uuid::from_u128(11), 5),
                ])
                .unwrap(),
            ),
            Action::AssertUniqueKeys(
                AssertUniqueKeys::try_new_unchecked(
                    vec![FieldRef::Committed(1), FieldRef::Local(3)],
                    KeyExistenceFilter {
                        field_ids: Vec::new(),
                        filter: FilterType::ExactSet([7u64, 9].into_iter().collect()),
                    },
                )
                .unwrap(),
            ),
            Action::AssertCellsUnchanged(
                AssertCellsUnchanged::try_new(
                    vec![FieldRef::Committed(1)],
                    vec![
                        RowSelection {
                            fragment_id: 4,
                            rows: SelectedRows::Full,
                        },
                        RowSelection {
                            fragment_id: 5,
                            rows: SelectedRows::Offsets(RoaringBitmap::from_iter([1u32, 3])),
                        },
                    ],
                )
                .unwrap(),
            ),
            Action::ReserveFragmentIds(ReserveFragmentIds::new(4)),
            Action::ReserveRowIds(ReserveRowIds::new(40)),
            Action::ResetTable(ResetTable),
            Action::ConfigUpdate(
                ConfigUpdate::default()
                    .with_config(UpdateMap {
                        update_entries: vec![("a", "1").into(), ("b", None).into()],
                        replace: false,
                    })
                    .with_schema_metadata(UpdateMap {
                        update_entries: vec![("c", "2").into()],
                        replace: true,
                    })
                    .with_field_metadata(
                        FieldRef::Local(3),
                        UpdateMap {
                            update_entries: vec![("d", "3").into()],
                            replace: false,
                        },
                    ),
            ),
        ]
    }

    #[rstest]
    #[case::plain(None, false)]
    #[case::clustering(Some(Ref::Committed(7)), false)]
    #[case::metadata(None, true)]
    #[case::both(Some(Ref::Committed(7)), true)]
    #[case::zero(Some(Ref::Committed(0)), true)]
    #[case::local(Some(Ref::Local(0)), true)]
    #[case::maximum(Some(Ref::Committed(u64::from(u32::MAX))), true)]
    fn test_composite_operation_round_trips(
        #[case] clustering_id: Option<Ref>,
        #[case] has_metadata: bool,
    ) {
        let metadata = if has_metadata {
            HashMap::from([
                ("org.example.unknown".into(), "layout 🦀\0v1".into()),
                ("".into(), "".into()),
            ])
        } else {
            HashMap::new()
        };
        let operation = CompositeOperation::new(vec![
            UserStep::new("everything", all_actions(clustering_id, Arc::new(metadata))),
            UserStep::new("nothing", vec![]),
        ]);

        let message = pb_actions::CompositeOperation::from(&operation);
        for wire in &message.steps[0].actions {
            let (expected_tag, old_variant) = match wire.action.clone().unwrap() {
                pb_actions::action::Action::AddFragmentWithMetadata(message) => {
                    assert!(clustering_id.is_some() || has_metadata);
                    (26, Some(pb_actions::action::Action::AddFragment(message)))
                }
                pb_actions::action::Action::AddIndexSegmentWithMetadata(message) => {
                    assert!(clustering_id.is_some() || has_metadata);
                    (
                        27,
                        Some(pb_actions::action::Action::AddIndexSegment(message)),
                    )
                }
                pb_actions::action::Action::AddFragment(_) => {
                    assert!(clustering_id.is_none() && !has_metadata);
                    (1, None)
                }
                pb_actions::action::Action::AddIndexSegment(_) => {
                    assert!(clustering_id.is_none() && !has_metadata);
                    (14, None)
                }
                _ => continue,
            };
            // These tags are the compatibility boundary: v15 must encounter
            // an unknown action even without an AddClustering beside it.
            let bytes = wire.encode_to_vec();
            let (tag, _) = prost::encoding::decode_key(&mut bytes.as_slice()).unwrap();
            assert_eq!(tag, expected_tag);
            let decoded = pb_actions::Action::decode(bytes.as_slice()).unwrap();
            assert_eq!(
                Action::try_from(decoded).unwrap(),
                Action::try_from(wire.clone()).unwrap()
            );
            if let Some(action) = old_variant {
                let error = Action::try_from(pb_actions::Action {
                    action: Some(action),
                })
                .unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
                assert!(error.to_string().contains("must use"), "{error}");
            }
        }
        let encoded = message.encode_to_vec();
        let message = pb_actions::CompositeOperation::decode(encoded.as_slice()).unwrap();
        let round_tripped = CompositeOperation::try_from(message).unwrap();

        assert_eq!(round_tripped, operation);
    }

    #[test]
    fn test_column_group_actions_use_provisional_tags_30_to_32() {
        let actions = [
            Action::AddColumnGroup(
                AddColumnGroup::try_new(
                    0,
                    "price".into(),
                    "v1".into(),
                    vec![FieldRef::Committed(0)],
                    Some(Ref::Local(0)),
                )
                .unwrap(),
            ),
            Action::UpdateColumnGroup(
                UpdateColumnGroup::try_new(
                    Ref::Committed(3),
                    Some("cost".into()),
                    None,
                    vec![FieldRef::Local(0)],
                    vec![FieldRef::Committed(1)],
                    None,
                    true,
                )
                .unwrap(),
            ),
            Action::DropColumnGroup(DropColumnGroup::new(Ref::Committed(0))),
        ];
        for (action, expected_tag) in actions.iter().zip([30u32, 31, 32]) {
            let wire = pb_actions::Action::from(action);
            let bytes = wire.encode_to_vec();
            let (tag, _) = prost::encoding::decode_key(&mut bytes.as_slice()).unwrap();
            assert_eq!(tag, expected_tag, "unexpected tag for {action}");
            let decoded = pb_actions::Action::decode(bytes.as_slice()).unwrap();
            assert_eq!(Action::try_from(decoded).unwrap(), *action);
        }
        // The group messages live under their own names and round-trip through
        // their oneof variants.
        let operation = CompositeOperation::new(vec![UserStep::new(
            "groups",
            vec![actions[0].clone(), actions[1].clone(), actions[2].clone()],
        )]);
        let message = pb_actions::CompositeOperation::from(&operation);
        let encoded = message.encode_to_vec();
        let decoded = pb_actions::CompositeOperation::decode(encoded.as_slice()).unwrap();
        assert_eq!(CompositeOperation::try_from(decoded).unwrap(), operation);
    }

    #[test]
    fn test_omitted_data_unchanged_reads_as_a_data_change() {
        // The wire default is the conservative reading: a writer that omits the
        // flag claims a data change, and the common case costs no bytes.
        let message = pb_actions::RemoveFragment::from(&RemoveFragment::new(Ref::Committed(1)));
        assert!(!message.data_unchanged);
        assert!(RemoveFragment::try_from(message).unwrap().is_data_change());

        let rearrangement = pb_actions::RemoveFragment::from(&RemoveFragment::new_unchecked(
            Ref::Committed(1),
            false,
        ));
        assert!(rearrangement.data_unchanged);
        assert!(
            !RemoveFragment::try_from(rearrangement)
                .unwrap()
                .is_data_change()
        );
    }

    #[rstest]
    #[case::fragment(false)]
    #[case::index_segment(true)]
    fn test_empty_clustering_ref_is_rejected(#[case] is_index_segment: bool) {
        let clustering_id = Some(pb_actions::Ref { kind: None });
        let fragment = pb_actions::AddFragment {
            id: Some(Ref::Local(0).into()),
            clustering_id,
            ..Default::default()
        };
        let segment = pb_actions::AddIndexSegment {
            uuid: Some((&Uuid::from_u128(1)).into()),
            name: "by_a".into(),
            fields: vec![FieldRef::Committed(0).into()],
            covered_fragments: Some(pb_actions::FragmentCoverage {
                fragments: vec![Ref::Committed(0).into()],
            }),
            clustering_id,
            ..Default::default()
        };
        let (action, name) = if is_index_segment {
            (
                pb_actions::action::Action::AddIndexSegmentWithMetadata(segment),
                "AddIndexSegment",
            )
        } else {
            (
                pb_actions::action::Action::AddFragmentWithMetadata(fragment),
                "AddFragment",
            )
        };
        let message = pb_actions::Action {
            action: Some(action),
        };
        let error = Action::try_from(message).unwrap_err();
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "{name}: {error:?}"
        );
        assert!(error.to_string().contains("committed or local"), "{error}");
    }

    #[test]
    fn test_an_unrecognized_action_is_rejected() {
        // An empty action and one a newer Lance wrote decode the same way:
        // protobuf drops the field this build does not know.
        let error = Action::try_from(pb_actions::Action { action: None }).unwrap_err();
        assert!(
            matches!(error, Error::NotSupported { .. }),
            "expected NotSupported, got {error:?}"
        );
        assert!(
            error.to_string().contains("written by a newer version"),
            "unexpected message: {error}"
        );
    }

    #[rstest]
    #[case::addition(pb_actions::Action {
        action: Some(pb_actions::action::Action::AddIndexSegment(pb_actions::AddIndexSegment {
            uuid: Some((&Uuid::from_u128(1)).into()),
            name: String::new(),
            ..Default::default()
        })),
    }, "AddIndexSegment.name")]
    #[case::removal(pb_actions::Action {
        action: Some(pb_actions::action::Action::RemoveIndexSegment(pb_actions::RemoveIndexSegment {
            uuid: Some((&Uuid::from_u128(1)).into()),
            name: String::new(),
            data_unchanged: false,
        })),
    }, "RemoveIndexSegment.name")]
    #[case::coverage(pb_actions::Action {
        action: Some(pb_actions::action::Action::AdjustIndexCoverage(pb_actions::AdjustIndexCoverage {
            uuid: Some((&Uuid::from_u128(1)).into()),
            name: String::new(),
            add_fragments: Vec::new(),
            remove_fragments: Vec::new(),
            fields: Vec::new(),
            covering_fields: Vec::new(),
        })),
    }, "AdjustIndexCoverage.name")]
    fn test_an_index_action_without_a_name_is_rejected(
        #[case] message: pb_actions::Action,
        #[case] expected: &str,
    ) {
        // Protobuf cannot tell an unset string from an empty one, and an index
        // action that does not say which index it edits cannot be checked for
        // conflicts.
        let error = Action::try_from(message).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains(expected),
            "unexpected message: {error}"
        );
    }

    #[test]
    fn test_empty_ref_is_rejected() {
        let error = Ref::try_from(pb_actions::Ref { kind: None }).unwrap_err();
        assert!(
            error.to_string().contains("committed or local"),
            "unexpected message: {error}"
        );
        let error = FieldRef::try_from(pb_actions::FieldRef { kind: None }).unwrap_err();
        assert!(
            error.to_string().contains("committed or local"),
            "unexpected message: {error}"
        );
    }
}
