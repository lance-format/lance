// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::format::{BasePath, DataFile};
use crate::transaction::action::test_support::{added_field, apply_with_indices, backed_manifest};
use crate::transaction::action::{
    Action, AddBase, AddDataFile, AddField, AddFragment, AddFragmentParts, AdjustIndexCoverage,
    AdjustIndexCoverageParts, CompositeOperation, DropField, RemoveFragment, RemoveIndexSegment,
    ResetTable, TombstoneFieldData, UserStep,
};
use crate::transaction::test_support::{default_build_config, sample_index_metadata};
use crate::transaction::{Operation, ReadVersionState, Transaction};
use lance_core::ROW_ID_FIELD_ID;
use lance_file::version::ConcreteFileVersion;
use rstest::rstest;

fn segment(name: &str, fields: Vec<FieldRef>) -> AddIndexSegment {
    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        uuid: Uuid::new_v4(),
        name: name.into(),
        fields,
        covering_fields: Vec::new(),
        index_details: None,
        index_version: 1,
        covered_fragments: Some(vec![Ref::Committed(0)]),
        files: Vec::new(),
        base: None,
        created_at: None,
        dataset_version: None,
        data_change: false,
        minor_version: 0,
    })
    .unwrap()
}

#[test]
fn test_add_index_segment_records_coverage_and_the_version_it_describes() {
    let manifest = backed_manifest();
    let action = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        files: vec![IndexFile {
            path: "index.idx".into(),
            size_bytes: 1024,
            file_metadata_size_bytes: None,
        }],
        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
    })
    .unwrap();

    let (next, indices) = apply_with_indices(
        &manifest,
        vec![Action::AddIndexSegment(action.clone())],
        Vec::new(),
    )
    .unwrap();

    assert_eq!(indices.len(), 1);
    let index = &indices[0];
    assert_eq!(index.uuid, action.parts().uuid);
    assert_eq!(index.name, "by_a");
    assert_eq!(index.fields, vec![0]);
    assert_eq!(index.fragment_bitmap, Some([0].into_iter().collect()));
    assert_eq!(index.files, Some(action.parts().files.clone()));
    // A segment that does not say what it reflects reflects the version the
    // operation read, so replaying it elsewhere restamps it.
    assert_eq!(index.dataset_version, manifest.version);
    assert!(index.dataset_version < next.version);
}

#[rstest::rstest]
#[case::tracked(true, false, 3)]
#[case::opted_in_together(false, true, 3)]
#[case::untracked(false, false, 0)]
fn test_add_index_segment_records_its_minor_version(
    #[case] tracked: bool,
    #[case] opt_in: bool,
    #[case] expected: u32,
) {
    let mut manifest = backed_manifest();
    if tracked {
        manifest.writer_feature_flags |= crate::feature_flags::FLAG_INDEX_MINOR_VERSIONS;
    }
    let mut actions = Vec::new();
    if opt_in {
        actions.push(Action::ConfigUpdate(
            crate::transaction::action::ConfigUpdate::default().with_config(
                crate::transaction::UpdateMap {
                    update_entries: vec![
                        (crate::feature_flags::INDEX_MINOR_VERSIONS_KEY, Some("true")).into(),
                    ],
                    replace: false,
                },
            ),
        ));
    }
    actions.push(Action::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            minor_version: 3,
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap(),
    ));
    let (next, indices) = apply_with_indices(&manifest, actions, Vec::new()).unwrap();
    assert_eq!(indices[0].minor_version, expected);
    assert_eq!(
        crate::feature_flags::tracks_index_minor_versions(&next),
        expected != 0
    );
}

#[test]
fn test_local_fragment_aliases_follow_the_fragment_high_water() {
    let action = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        covered_fragments: Some(vec![Ref::Local(0)]),
        index_details: type_url("type.googleapis.com/lance.table.BTreeIndexDetails"),
        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
    })
    .unwrap();
    let add = Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
        id: Ref::Local(0),
        physical_rows: 10,
        row_id_meta: None,
        last_updated_at_version_meta: None,
        created_at_version_meta: None,
        data_change: true,
    }));

    let low = backed_manifest();
    let (_, low_indices) = apply_with_indices(
        &low,
        vec![add.clone(), Action::AddIndexSegment(action.clone())],
        Vec::new(),
    )
    .unwrap();
    assert_eq!(low_indices[0].local_fragment_aliases.get(&0), Some(&1));
    assert!(low_indices[0].fragment_bitmap.as_ref().unwrap().contains(1));

    let mut high = low;
    high.max_fragment_id = Some(9);
    let (_, high_indices) = apply_with_indices(
        &high,
        vec![add, Action::AddIndexSegment(action)],
        Vec::new(),
    )
    .unwrap();
    assert_eq!(high_indices[0].local_fragment_aliases.get(&0), Some(&10));
    assert!(
        high_indices[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .contains(10)
    );
    assert_eq!(low_indices[0].uuid, high_indices[0].uuid);

    let mut near_top = backed_manifest();
    near_top.max_fragment_id = Some(RowAddress::TOMBSTONE_FRAG - 3);
    let first_committed = RowAddress::TOMBSTONE_FRAG - 2;
    let second_committed = RowAddress::TOMBSTONE_FRAG - 1;
    let add_second = Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
        id: Ref::Local(1),
        physical_rows: 10,
        row_id_meta: None,
        last_updated_at_version_meta: None,
        created_at_version_meta: None,
        data_change: true,
    }));
    let two_locals = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        covered_fragments: Some(vec![Ref::Local(0), Ref::Local(1)]),
        index_details: type_url("type.googleapis.com/lance.table.BTreeIndexDetails"),
        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
    })
    .unwrap();
    let (_, two_local_indices) = apply_with_indices(
        &near_top,
        vec![
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 10,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                data_change: true,
            })),
            add_second,
            Action::AddIndexSegment(two_locals),
        ],
        Vec::new(),
    )
    .unwrap();
    assert_eq!(
        two_local_indices[0].local_fragment_aliases,
        BTreeMap::from([(0, first_committed), (1, second_committed)])
    );

    let removed_err = apply_with_indices(
        &backed_manifest(),
        vec![
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 10,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                data_change: true,
            })),
            Action::RemoveFragment(RemoveFragment::new(Ref::Local(0))),
            Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    covered_fragments: Some(vec![Ref::Local(0)]),
                    index_details: type_url("type.googleapis.com/lance.table.BTreeIndexDetails"),
                    ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            ),
        ],
        Vec::new(),
    )
    .unwrap_err();
    assert!(
        matches!(removed_err, Error::InvalidInput { .. }),
        "{removed_err}"
    );

    // Reject colliding committed and local ids, duplicate local ids, and the
    // reserved tombstone fragment id.
    for bad_parts in [
        AddIndexSegmentParts {
            covered_fragments: Some(vec![Ref::Committed(0), Ref::Local(0)]),
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        },
        AddIndexSegmentParts {
            covered_fragments: Some(vec![Ref::Local(0), Ref::Local(0)]),
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        },
        AddIndexSegmentParts {
            covered_fragments: Some(vec![Ref::Local(RowAddress::TOMBSTONE_FRAG)]),
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        },
    ] {
        let err = AddIndexSegment::try_new_unchecked(bad_parts).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    // Mixing non-colliding committed and local ids succeeds. Uncontended apply
    // leaves aliases empty, and replay onto a higher high-water aliases only
    // the local fragment.
    let mixed_action = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        covered_fragments: Some(vec![Ref::Committed(0), Ref::Local(1)]),
        index_details: type_url("type.googleapis.com/lance.table.BTreeIndexDetails"),
        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
    })
    .unwrap();
    let add_local_one = Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
        id: Ref::Local(1),
        physical_rows: 10,
        row_id_meta: None,
        last_updated_at_version_meta: None,
        created_at_version_meta: None,
        data_change: true,
    }));
    let (_, uncontended_mixed) = apply_with_indices(
        &backed_manifest(),
        vec![
            add_local_one.clone(),
            Action::AddIndexSegment(mixed_action.clone()),
        ],
        Vec::new(),
    )
    .unwrap();
    assert_eq!(
        uncontended_mixed[0].fragment_bitmap,
        Some([0, 1].into_iter().collect())
    );
    assert!(uncontended_mixed[0].local_fragment_aliases.is_empty());

    let mut contended = backed_manifest();
    contended.max_fragment_id = Some(1);
    let (_, contended_mixed) = apply_with_indices(
        &contended,
        vec![add_local_one, Action::AddIndexSegment(mixed_action)],
        Vec::new(),
    )
    .unwrap();
    assert_eq!(
        contended_mixed[0].fragment_bitmap,
        Some([0, 2].into_iter().collect())
    );
    assert_eq!(
        contended_mixed[0].local_fragment_aliases,
        BTreeMap::from([(1, 2)])
    );
}

#[test]
fn test_proto_decode_enforces_coverage_invariants_and_identity_alias_replay() {
    let base_proto =
        pb_actions::AddIndexSegment::from(&segment("by_a", vec![FieldRef::Committed(0)]));

    // Proto decode enforces the same coverage checks as try_new_unchecked.
    for bad_refs in [
        vec![Ref::Committed(0), Ref::Local(0)],
        vec![Ref::Local(0), Ref::Local(0)],
        vec![Ref::Local(RowAddress::TOMBSTONE_FRAG)],
    ] {
        let message = pb_actions::AddIndexSegment {
            covered_fragments: Some(pb_actions::FragmentCoverage {
                fragments: bad_refs.into_iter().map(pb_actions::Ref::from).collect(),
            }),
            ..base_proto.clone()
        };
        let err = AddIndexSegment::try_from(message).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    // Valid committed, local, and non-colliding mixed segments round-trip through protobuf.
    for good_refs in [
        vec![Ref::Committed(0), Ref::Committed(1)],
        vec![Ref::Local(0), Ref::Local(1)],
        vec![Ref::Committed(0), Ref::Local(1)],
    ] {
        let action = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            covered_fragments: Some(good_refs),
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap();
        let round_tripped =
            AddIndexSegment::try_from(pb_actions::AddIndexSegment::from(&action)).unwrap();
        assert_eq!(round_tripped, action);
    }

    // On an empty table Local(0) lands on fragment 0, so no alias is needed.
    // Replaying onto a table where fragment 0 is taken aliases 0 -> 1.
    let local_action = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        covered_fragments: Some(vec![Ref::Local(0)]),
        index_details: type_url("type.googleapis.com/lance.table.BTreeIndexDetails"),
        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
    })
    .unwrap();
    let decoded =
        AddIndexSegment::try_from(pb_actions::AddIndexSegment::from(&local_action)).unwrap();
    let add_local = Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
        id: Ref::Local(0),
        physical_rows: 10,
        row_id_meta: None,
        last_updated_at_version_meta: None,
        created_at_version_meta: None,
        data_change: true,
    }));

    let mut empty_manifest = backed_manifest();
    empty_manifest.fragments = Arc::new(Vec::new());
    empty_manifest.max_fragment_id = None;
    let (_, empty_indices) = apply_with_indices(
        &empty_manifest,
        vec![add_local.clone(), Action::AddIndexSegment(decoded.clone())],
        Vec::new(),
    )
    .unwrap();
    assert_eq!(
        empty_indices[0].fragment_bitmap,
        Some([0].into_iter().collect())
    );
    assert!(empty_indices[0].local_fragment_aliases.is_empty());

    let (_, shifted_indices) = apply_with_indices(
        &backed_manifest(),
        vec![add_local, Action::AddIndexSegment(decoded)],
        Vec::new(),
    )
    .unwrap();
    assert_eq!(
        shifted_indices[0].fragment_bitmap,
        Some([1].into_iter().collect())
    );
    assert_eq!(
        shifted_indices[0].local_fragment_aliases,
        BTreeMap::from([(0, 1)])
    );
}

/// A segment that does not say what it reflects reflects the version its
/// writer read -- not whatever version the set ends up landing on. The two
/// are the same only when the commit is uncontended; after a lost race the
/// manifest has moved on while the segment has not.
#[test]
fn test_a_relocated_segment_reflects_the_version_it_was_built_against() {
    // Stand in for a retry: the set was built against `read_version` and is
    // being applied to a manifest two commits further along.
    let read = backed_manifest();
    let mut manifest = read.clone();
    manifest.version += 2;
    let read_version = read.version;

    let transaction = Transaction::new(
        read_version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "step",
            vec![Action::AddIndexSegment(segment(
                "by_a",
                vec![FieldRef::Committed(0)],
            ))],
        )])),
        None,
    );
    let (_, indices) = transaction
        .build_manifest_with_read_version(
            Some(&manifest),
            Vec::new(),
            "tx.txn",
            &default_build_config(),
            Some(ReadVersionState {
                manifest: &read,
                indices: &[],
            }),
        )
        .unwrap();

    assert_eq!(indices[0].dataset_version, read_version);
}

/// The bound on an explicit `dataset_version` is the version the set read,
/// for the same reason: a segment cannot reflect data its writer could not
/// have seen, however far the manifest has moved since.
#[test]
fn test_a_segment_cannot_reflect_a_version_committed_after_the_one_it_read() {
    let read = backed_manifest();
    let mut manifest = read.clone();
    manifest.version += 2;
    let read_version = read.version;

    let transaction = Transaction::new(
        read_version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "step",
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    dataset_version: Some(read_version + 1),
                    ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            )],
        )])),
        None,
    );
    let error = transaction
        .build_manifest_with_read_version(
            Some(&manifest),
            Vec::new(),
            "tx.txn",
            &default_build_config(),
            Some(ReadVersionState {
                manifest: &read,
                indices: &[],
            }),
        )
        .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("could not have seen"), "{error}");
}

/// The footprint only compares against commits after the read, so nothing
/// would catch a rewrite between the build and the read; a segment has to
/// have been built from the snapshot the operation reads.
/// A segment indexes schema fields; a reserved id names a column of one
/// data file, which no index can be keyed on or carry.
#[rstest]
#[case::keyed(segment("idx", vec![FieldRef::Committed(ROW_ID_FIELD_ID)]))]
#[case::carried(AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
    covering_fields: vec![FieldRef::Committed(ROW_ID_FIELD_ID)],
    ..segment("idx", vec![FieldRef::Committed(0)]).into_parts()
}).unwrap())]
fn test_a_segment_over_a_reserved_field_id_is_rejected(#[case] action: AddIndexSegment) {
    let error = apply_with_indices(
        &backed_manifest(),
        vec![Action::AddIndexSegment(action)],
        Vec::new(),
    )
    .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("names reserved field id -3"),
        "unexpected error: {error}"
    );
}

#[test]
fn test_a_segment_built_before_the_version_read_is_rejected() {
    let manifest = backed_manifest();
    let error = apply_with_indices(
        &manifest,
        vec![Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                dataset_version: Some(manifest.version - 1),
                ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
            })
            .unwrap(),
        )],
        Vec::new(),
    )
    .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("build snapshot"),
        "unexpected error: {error}"
    );
}

#[test]
fn test_a_segment_stating_the_version_read_commits() {
    let manifest = backed_manifest();
    let (_, indices) = apply_with_indices(
        &manifest,
        vec![Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                dataset_version: Some(manifest.version),
                ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
            })
            .unwrap(),
        )],
        Vec::new(),
    )
    .unwrap();

    assert_eq!(indices[0].dataset_version, manifest.version);
}

#[test]
fn test_a_segment_reflecting_a_future_version_is_rejected() {
    let manifest = backed_manifest();
    let error = apply_with_indices(
        &manifest,
        vec![Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                dataset_version: Some(manifest.version + 1),
                ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
            })
            .unwrap(),
        )],
        Vec::new(),
    )
    .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("could not have seen"),
        "unexpected error: {error}"
    );
}

/// The action names keys and carried columns independently, but a manifest
/// can only carry the legacy form -- one `fields` list with the carried
/// columns as its tail -- until a release implements
/// `FLAG_INDEPENDENT_COVERING_FIELDS`. Apply converts between the two.
#[test]
fn test_a_disjoint_covering_declaration_lowers_to_the_legacy_form() {
    let (next, indices) = apply_with_indices(
        &backed_manifest(),
        vec![
            Action::AddField(AddField::new(0, added_field("carried"))),
            Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    covering_fields: vec![FieldRef::Local(0)],
                    ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            ),
        ],
        Vec::new(),
    )
    .unwrap();

    let carried = next.schema.field("carried").unwrap().id;
    assert_eq!(indices[0].fields, vec![0, carried]);
    assert_eq!(indices[0].covering_fields, vec![carried]);
}

/// A column both keyed and carried has no legacy representation: dropping
/// it from `covering_fields` would leave the manifest claiming only that
/// the index is keyed on the column, losing the fact that it also serves
/// the column's values. Reject rather than publish the weaker claim.
#[test]
fn test_a_covering_field_that_is_also_a_key_is_rejected_for_now() {
    let error = apply_with_indices(
        &backed_manifest(),
        vec![Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                covering_fields: vec![FieldRef::Committed(0)],
                ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
            })
            .unwrap(),
        )],
        Vec::new(),
    )
    .unwrap_err();

    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("FLAG_INDEPENDENT_COVERING_FIELDS"),
        "unexpected error: {error}"
    );
}

#[test]
fn test_a_second_segment_extends_the_same_index() {
    let manifest = two_fragment_manifest();
    let existing = sample_index_metadata("by_a");
    let added = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        covered_fragments: Some(vec![Ref::Committed(1)]),
        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
    })
    .unwrap();

    let (_, indices) = apply_with_indices(
        &manifest,
        vec![Action::AddIndexSegment(added.clone())],
        vec![existing.clone()],
    )
    .unwrap();

    // A logical index is the set of segments sharing a name, so adding one
    // leaves the other in place rather than replacing it.
    assert_eq!(indices.len(), 2);
    let uuids = indices.iter().map(|index| index.uuid).collect::<Vec<_>>();
    assert!(uuids.contains(&existing.uuid));
    assert!(uuids.contains(&added.parts().uuid));
}

fn two_fragment_manifest() -> crate::format::Manifest {
    let mut manifest = backed_manifest();
    let mut second = manifest.fragments[0].clone();
    second.id = 1;
    second.files[0].path = "data/1.lance".into();
    manifest.fragments = Arc::new(vec![manifest.fragments[0].clone(), second]);
    manifest
}

fn type_url(url: &str) -> Option<Arc<prost_types::Any>> {
    details(url, Vec::new())
}

fn details(url: &str, value: Vec<u8>) -> Option<Arc<prost_types::Any>> {
    Some(Arc::new(prost_types::Any {
        type_url: url.into(),
        value,
    }))
}

const VECTOR_DETAILS: &str = "type.googleapis.com/lance.index.pb.VectorIndexDetails";

/// The query path unions a logical index's segments, so they have to agree
/// on what the index is and not describe a fragment twice.
#[rstest]
#[case::different_keyed_field(
    |added: &mut AddIndexSegmentParts| added.fields = vec![FieldRef::Committed(1)],
    Some("fields")
)]
#[case::different_carried_field(
    |added: &mut AddIndexSegmentParts| added.covering_fields = vec![FieldRef::Committed(1)],
    Some("fields")
)]
#[case::different_index_type(
    |added: &mut AddIndexSegmentParts| added.index_details = type_url("other.Type"),
    Some("type")
)]
#[case::overlapping_coverage(
    |added: &mut AddIndexSegmentParts| added.covered_fragments = Some(vec![Ref::Committed(0)]),
    Some("fragment 0")
)]
#[case::compatible_and_disjoint(
    |_: &mut AddIndexSegmentParts| {},
    None
)]
// Rejections here are permanent, and segments of one index legitimately
// differ in details: a per-build training knob, say, or a different metric
// that only the query path can judge.
#[case::different_details_payload(
    |added: &mut AddIndexSegmentParts| added.index_details = details("btree.Details", vec![1, 2]),
    None
)]
fn test_a_segment_must_be_compatible_with_the_rest_of_its_index(
    #[case] change: fn(&mut AddIndexSegmentParts),
    #[case] rejected_for: Option<&str>,
) {
    let mut manifest = two_fragment_manifest();
    manifest.schema = lance_core::datatypes::Schema::try_from(&arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("a", arrow_schema::DataType::Int32, false),
        arrow_schema::Field::new("b", arrow_schema::DataType::Int32, false),
    ]))
    .unwrap();
    let existing = IndexMetadata {
        index_details: type_url("btree.Details"),
        ..sample_index_metadata("shared")
    };
    let mut added = AddIndexSegmentParts {
        index_details: type_url("btree.Details"),
        covered_fragments: Some(vec![Ref::Committed(1)]),
        ..segment("shared", vec![FieldRef::Committed(0)]).into_parts()
    };
    change(&mut added);
    let added = AddIndexSegment::try_new_unchecked(added).unwrap();

    let result = apply_with_indices(
        &manifest,
        vec![Action::AddIndexSegment(added)],
        vec![existing],
    );

    match rejected_for {
        None => {
            result.unwrap();
        }
        Some(reason) => {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            let message = error.to_string();
            assert!(message.contains("shared"), "{message}");
            assert!(message.contains(reason), "{message}");
        }
    }
}

/// Two segments added by one operation are checked against each other just
/// as a segment is checked against one already committed.
#[rstest]
#[case::overlapping_coverage(
    |second: &mut AddIndexSegmentParts| {
        second.covered_fragments = Some(vec![Ref::Committed(0)])
    },
    "fragment 0"
)]
#[case::different_index_type(
    |second: &mut AddIndexSegmentParts| second.index_details = type_url("bitmap.Details"),
    "type"
)]
fn test_two_segments_added_by_one_operation_must_agree(
    #[case] change: fn(&mut AddIndexSegmentParts),
    #[case] rejected_for: &str,
) {
    let first = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        index_details: type_url("btree.Details"),
        ..segment("shared", vec![FieldRef::Committed(0)]).into_parts()
    })
    .unwrap();
    let mut second = AddIndexSegmentParts {
        index_details: type_url("btree.Details"),
        covered_fragments: Some(vec![Ref::Committed(1)]),
        ..segment("shared", vec![FieldRef::Committed(0)]).into_parts()
    };
    change(&mut second);
    let second = AddIndexSegment::try_new_unchecked(second).unwrap();

    let error = apply_with_indices(
        &two_fragment_manifest(),
        vec![
            Action::AddIndexSegment(first),
            Action::AddIndexSegment(second),
        ],
        Vec::new(),
    )
    .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains(rejected_for), "{error}");
}

/// An operation is only answerable for the indices it adds to or adjusts.
/// Removing a segment leaves the rest of the index as it was, so it does
/// not count.
#[test]
fn test_only_indices_the_operation_adds_to_or_adjusts_are_validated() {
    let mut manifest = two_fragment_manifest();
    let mut third = manifest.fragments[1].clone();
    third.id = 2;
    third.files[0].path = "data/2.lance".into();
    manifest.fragments = Arc::new(manifest.fragments.iter().cloned().chain([third]).collect());
    let inconsistent = |details: &str, fragment: u32| IndexMetadata {
        index_details: type_url(details),
        fragment_bitmap: Some([fragment].into_iter().collect()),
        ..sample_index_metadata("mixed")
    };
    let existing = vec![
        inconsistent("btree.Details", 0),
        inconsistent("bitmap.Details", 1),
        inconsistent("inverted.Details", 2),
    ];
    let removed = existing[0].uuid;
    let adjusted = existing[1].uuid;

    let (_, indices) = apply_with_indices(
        &manifest,
        vec![
            Action::AddIndexSegment(segment("other", vec![FieldRef::Committed(0)])),
            Action::RemoveIndexSegment(
                RemoveIndexSegment::try_new_unchecked(removed, "mixed", false).unwrap(),
            ),
        ],
        existing.clone(),
    )
    .unwrap();
    assert_eq!(indices.len(), 3);

    let error = apply_with_indices(
        &manifest,
        vec![Action::AdjustIndexCoverage(
            AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
                uuid: adjusted,
                name: "mixed".into(),
                add_fragments: Vec::new(),
                remove_fragments: Vec::new(),
                fields: vec![FieldRef::Committed(0)],
                covering_fields: Vec::new(),
            })
            .unwrap(),
        )],
        existing,
    )
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("mixed"), "{error}");
}

/// A reset discards the segments that were there and the ones added before
/// it; a segment added after it describes the new table.
#[test]
fn test_a_reset_keeps_only_segments_added_after_it() {
    let (next, indices) = apply_with_indices(
        &backed_manifest(),
        vec![
            Action::AddIndexSegment(segment("early", vec![FieldRef::Committed(0)])),
            Action::ResetTable(ResetTable),
            Action::AddField(AddField::new(0, added_field("fresh"))),
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 4,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                data_change: true,
            })),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(0),
                    DataFile::new_unstarted("data/fresh.lance", ConcreteFileVersion::V2_0),
                    vec![FieldRef::Local(0)],
                    None,
                    true,
                )
                .unwrap(),
            ),
            Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    covered_fragments: Some(vec![Ref::Local(0)]),
                    index_details: type_url("type.googleapis.com/lance.table.BTreeIndexDetails"),
                    ..segment("fresh", vec![FieldRef::Local(0)]).into_parts()
                })
                .unwrap(),
            ),
        ],
        vec![sample_index_metadata("old")],
    )
    .unwrap();

    let field = next.schema.field("fresh").unwrap().id;
    let fragment = next.fragments[0].id as u32;
    assert_eq!(indices.len(), 1, "{indices:?}");
    assert_eq!(indices[0].name, "fresh");
    assert_eq!(indices[0].fields, vec![field]);
    assert_eq!(
        indices[0].fragment_bitmap,
        Some([fragment].into_iter().collect())
    );
}

#[test]
fn test_a_fragment_id_an_index_cannot_record_is_rejected() {
    let beyond = u64::from(u32::MAX) + 1;
    let error = apply_with_indices(
        &backed_manifest(),
        vec![Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                covered_fragments: Some(vec![Ref::Committed(beyond)]),
                ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
            })
            .unwrap(),
        )],
        Vec::new(),
    )
    .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains(&beyond.to_string()), "{error}");
}

#[rstest]
#[case::beyond_chrono(i64::MAX as u64)]
#[case::beyond_i64(u64::MAX)]
fn test_an_unrepresentable_created_at_is_rejected(#[case] millis: u64) {
    let message = pb_actions::AddIndexSegment {
        created_at: Some(millis),
        ..pb_actions::AddIndexSegment::from(&segment("by_a", vec![FieldRef::Committed(0)]))
    };

    let error = AddIndexSegment::try_from(message).unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("AddIndexSegment.created_at"),
        "{error}"
    );
}

/// `Local(0)` is a different field in each operation that mints one, so the
/// check has to compare what the tokens resolved to.
#[test]
fn test_local_tokens_from_separate_operations_are_different_fields() {
    let mint_and_index = |fragment: u64| {
        vec![
            Action::AddField(AddField::new(0, added_field("c"))),
            Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    covered_fragments: Some(vec![Ref::Committed(fragment)]),
                    ..segment("shared", vec![FieldRef::Local(0)]).into_parts()
                })
                .unwrap(),
            ),
        ]
    };
    let manifest = two_fragment_manifest();
    let (next, indices) = apply_with_indices(&manifest, mint_and_index(0), Vec::new()).unwrap();

    let mut second = mint_and_index(1);
    second[0] = Action::AddField(AddField::new(0, added_field("d")));
    let error = apply_with_indices(&next, second, indices).unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("fields"), "{error}");
}

#[test]
fn test_a_segment_base_resolves_to_a_committed_or_minted_base() {
    let mut manifest = backed_manifest();
    manifest.base_paths = [(
        3,
        BasePath::new(3, "s3://bucket/committed".into(), None, false),
    )]
    .into_iter()
    .collect();
    let (next, indices) = apply_with_indices(
        &manifest,
        vec![
            Action::AddBase(AddBase::new(
                0,
                BasePath::new(0, "s3://bucket/minted".into(), None, false),
            )),
            Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    base: Some(Ref::Committed(3)),
                    ..segment("committed", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            ),
            Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    base: Some(Ref::Local(0)),
                    ..segment("minted", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            ),
        ],
        Vec::new(),
    )
    .unwrap();

    let base_of = |name: &str| {
        indices
            .iter()
            .find(|index| index.name == name)
            .unwrap()
            .base_id
    };
    let minted = next
        .base_paths
        .values()
        .find(|base| base.path == "s3://bucket/minted")
        .unwrap()
        .id;
    assert_eq!(base_of("committed"), Some(3));
    assert_eq!(base_of("minted"), Some(minted));
}

#[rstest]
#[case::unbound_local_token(Ref::Local(0), "local base token 0")]
#[case::committed_id_the_manifest_lacks(Ref::Committed(0), "base id 0")]
fn test_a_segment_base_must_exist(#[case] base: Ref, #[case] expected: &str) {
    let error = apply_with_indices(
        &backed_manifest(),
        vec![Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                base: Some(base),
                ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
            })
            .unwrap(),
        )],
        Vec::new(),
    )
    .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains(expected), "{error}");
}

#[test]
fn test_re_adding_a_segment_is_rejected() {
    let existing = sample_index_metadata("by_a");
    let error = apply_with_indices(
        &backed_manifest(),
        vec![Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                uuid: existing.uuid,
                ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
            })
            .unwrap(),
        )],
        vec![existing],
    )
    .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("added once"),
        "unexpected error: {error}"
    );
}

#[test]
fn test_unrecorded_coverage_is_not_the_same_as_covering_nothing() {
    let unknown = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        covered_fragments: None,
        ..segment(MEM_WAL_INDEX_NAME, vec![]).into_parts()
    })
    .unwrap();
    let empty = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        covered_fragments: Some(Vec::new()),
        ..segment("empty", vec![]).into_parts()
    })
    .unwrap();

    let (_, indices) = apply_with_indices(
        &backed_manifest(),
        vec![
            Action::AddIndexSegment(unknown),
            Action::AddIndexSegment(empty),
        ],
        Vec::new(),
    )
    .unwrap();

    let bitmap_of = |name: &str| {
        indices
            .iter()
            .find(|index| index.name == name)
            .unwrap()
            .fragment_bitmap
            .clone()
    };
    assert_eq!(bitmap_of(MEM_WAL_INDEX_NAME), None);
    assert_eq!(bitmap_of("empty"), Some(RoaringBitmap::new()));
}

/// Only the system indices go without recorded coverage. A user index
/// segment that does not say which fragments it describes would be served
/// for every fragment, including ones it has no entries for.
#[test]
fn test_a_user_index_segment_must_record_its_coverage() {
    let error = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        covered_fragments: None,
        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
    })
    .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("by_a"), "{message}");
    assert!(message.contains("covered_fragments"), "{message}");
}

#[test]
fn test_a_segment_can_cover_a_fragment_minted_in_the_same_operation() {
    // Indexing what an operation just wrote is the point of composing the
    // two, and the fragment has no committed id until this apply runs.
    let (_, indices) = apply_with_indices(
        &backed_manifest(),
        vec![
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 10,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                data_change: true,
            })),
            Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    covered_fragments: Some(vec![Ref::Local(0)]),
                    index_details: type_url("type.googleapis.com/lance.table.BTreeIndexDetails"),
                    ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            ),
        ],
        Vec::new(),
    )
    .unwrap();

    assert_eq!(indices[0].fragment_bitmap, Some([1].into_iter().collect()));
    assert_eq!(indices[0].local_fragment_aliases, BTreeMap::from([(0, 1)]));
}

#[test]
fn test_a_segment_can_index_a_field_minted_in_the_same_operation() {
    let (next, indices) = apply_with_indices(
        &backed_manifest(),
        vec![
            Action::AddField(AddField::new(0, added_field("added"))),
            Action::AddIndexSegment(segment("by_added", vec![FieldRef::Local(0)])),
        ],
        Vec::new(),
    )
    .unwrap();

    let field = next.schema.field("added").unwrap();
    assert_eq!(indices[0].fields, vec![field.id]);
}

/// A rewrite prunes the segments that were there when it ran. One added
/// after it, in the same operation, was built over the rewritten data and
/// keeps its coverage; one added before it describes the replaced values.
/// A re-encode with `data_change` false replaces no values, so it prunes
/// neither.
#[rstest]
#[case::segment_after_the_rewrite(true, true, Some([0].into_iter().collect()))]
#[case::segment_before_the_rewrite(false, true, Some(RoaringBitmap::new()))]
#[case::segment_before_a_reencode(false, false, Some([0].into_iter().collect()))]
fn test_a_rewrite_prunes_only_segments_added_before_it(
    #[case] segment_after_rewrite: bool,
    #[case] data_change: bool,
    #[case] expected_bitmap: Option<RoaringBitmap>,
) {
    let rewrite = vec![
        Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
            Ref::Committed(0),
            vec![FieldRef::Committed(0)],
            data_change,
        )),
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Committed(0),
                DataFile::new_unstarted("data/new.lance", ConcreteFileVersion::V2_0),
                vec![FieldRef::Committed(0)],
                None,
                data_change,
            )
            .unwrap(),
        ),
    ];
    let build = Action::AddIndexSegment(segment("by_a", vec![FieldRef::Committed(0)]));
    let actions = if segment_after_rewrite {
        rewrite.into_iter().chain([build]).collect()
    } else {
        [build].into_iter().chain(rewrite).collect()
    };

    let (_, indices) = apply_with_indices(&backed_manifest(), actions, Vec::new()).unwrap();

    assert_eq!(indices[0].fragment_bitmap, expected_bitmap);
}

#[test]
fn test_a_segment_over_a_dropped_field_does_not_survive_the_commit() {
    // The assembly prunes indices whose fields left the schema, so an
    // operation that drops a field and indexes it cannot smuggle one in.
    let (_, indices) = apply_with_indices(
        &backed_manifest(),
        vec![
            Action::DropField(DropField::new(FieldRef::Committed(0))),
            Action::AddIndexSegment(segment("by_a", vec![FieldRef::Committed(0)])),
        ],
        Vec::new(),
    )
    .unwrap();

    assert!(indices.is_empty());
}

#[test]
fn test_a_struct_drop_discards_a_segment_over_its_child() {
    let mut manifest = backed_manifest();
    manifest.schema = lance_core::datatypes::Schema::try_from(&arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("id", arrow_schema::DataType::Int32, false),
        arrow_schema::Field::new(
            "s",
            arrow_schema::DataType::Struct(
                vec![arrow_schema::Field::new(
                    "a",
                    arrow_schema::DataType::Int32,
                    true,
                )]
                .into(),
            ),
            true,
        ),
    ]))
    .unwrap();
    let committed_segment = IndexMetadata {
        fields: vec![2],
        ..sample_index_metadata("by_a")
    };
    let (_, indices) = apply_with_indices(
        &manifest,
        vec![
            Action::DropField(DropField::new(FieldRef::Committed(2))),
            Action::DropField(DropField::new(FieldRef::Committed(1))),
        ],
        vec![committed_segment],
    )
    .unwrap();
    assert!(indices.is_empty(), "{indices:?}");
}

#[rstest]
#[case::missing_details(None)]
#[case::vector(type_url(VECTOR_DETAILS))]
#[case::minhash(type_url("type.googleapis.com/lance.index.pb.MinHashLshIndexDetails"))]
#[case::json(type_url("type.googleapis.com/lance.index.pb.JsonIndexDetails"))]
#[case::unknown_plugin(type_url("type.googleapis.com/example.CustomIndexDetails"))]
fn test_unsupported_segment_rejects_local_fragment_aliases(
    #[case] details: Option<Arc<prost_types::Any>>,
) {
    let add = Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
        id: Ref::Local(0),
        physical_rows: 10,
        row_id_meta: None,
        last_updated_at_version_meta: None,
        created_at_version_meta: None,
        data_change: true,
    }));
    let action = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        covered_fragments: Some(vec![Ref::Local(0)]),
        index_details: details,
        ..segment("idx", vec![FieldRef::Committed(0)]).into_parts()
    })
    .unwrap();

    let err = apply_with_indices(
        &backed_manifest(),
        vec![add, Action::AddIndexSegment(action)],
        Vec::new(),
    )
    .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
}

#[rstest]
#[case::carried_twice(
    vec![FieldRef::Committed(0)],
    vec![FieldRef::Committed(1), FieldRef::Committed(1)],
    "more than once"
)]
#[case::carried_without_keys(Vec::new(), vec![FieldRef::Committed(1)], "no fields")]
fn test_a_malformed_covering_declaration_is_refused_on_construction(
    #[case] fields: Vec<FieldRef>,
    #[case] covering_fields: Vec<FieldRef>,
    #[case] message: &str,
) {
    let error = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        covering_fields,
        ..segment("idx", fields).into_parts()
    })
    .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains(message),
        "unexpected error: {error}"
    );
}
