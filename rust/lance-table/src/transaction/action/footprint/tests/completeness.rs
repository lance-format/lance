// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Checks that a footprint declares every [`Part`] apply changes.
//!
//! Each case applies one operation to a small table and compares the manifests
//! before and after. A transaction that changes a part it does not declare can
//! land over a concurrent write of that part and revert it, so each case lists
//! exactly the parts its operation leaves undeclared, and why that is safe.
//!
//! The comparison cannot show a part restated with the value it was read at,
//! which can still revert a concurrent write, nor what goes into [`Did`] and
//! [`Forbid`]. The pair tests cover those.
//!
//! # When a case fails
//!
//! - A part is undeclared that the case does not list: usually the footprint is
//!   wrong, so declare the part. List it only if no concurrent write of it can
//!   be lost, and say why.
//! - A listed part is now declared, or no longer changes: remove it.

use super::*;
use crate::feature_flags::FLAG_STABLE_ROW_IDS;

const WHEN_IT_FAILS: &str = "left: parts changed but not declared; right: those the case \
     lists. See \"When a case fails\" in footprint/tests/completeness.rs";

/// [`table`] with something to lose in every part: an overlay over `c` and a
/// deletion in fragment 1, an entry in each string map, and a base.
fn fixture() -> Manifest {
    let entry = || HashMap::from([("k".to_string(), "old".to_string())]);
    let mut manifest = table();
    let fragment = &mut Arc::make_mut(&mut manifest.fragments)[1];
    fragment.overlays = vec![overlay_with_field(C, 1)];
    fragment.deletion_file = Some(deletion_file(2));
    let base = BasePath::new(1, "s3://old".into(), Some("old".into()), false);
    manifest.base_paths.insert(base.id, base);
    manifest.config = entry();
    manifest.table_metadata = entry();
    manifest.schema.metadata = entry();
    manifest.schema.mut_field_by_id(C).unwrap().metadata = entry();
    manifest
}

/// [`fixture`] with stable row ids, so that new values restamp their rows.
fn stable_fixture() -> Manifest {
    let mut manifest = fixture();
    for fragment in Arc::make_mut(&mut manifest.fragments) {
        fragment.row_id_meta = Some(inline_row_ids(fragment.id * 3));
    }
    manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
    manifest.next_row_id = 6;
    manifest
}

/// The parts of `read` that differ in `latest`, each at its most specific.
fn changed_parts(read: &Manifest, latest: &Manifest) -> Vec<Part> {
    let fields: Vec<i32> = read.schema.fields_pre_order().map(|f| f.id).collect();
    let mut parts = vec![Part::NewRowSchema];
    for fragment in read.fragments.iter().map(|fragment| fragment.id) {
        parts.extend([
            Part::FragmentExists(fragment),
            Part::RowVersions(fragment),
            Part::Deletions(fragment),
        ]);
        parts.extend(fields.iter().map(|field| Part::FieldData {
            fragment,
            field: *field,
        }));
    }
    for field in &fields {
        parts.extend([Part::FieldExists(*field), Part::FieldDefinition(*field)]);
    }
    // Keys and bases are named rather than minted, so a concurrent writer can
    // add the same one: those only in `latest` count too.
    for manifest in [read, latest] {
        let field_maps = fields
            .iter()
            .filter_map(|id| manifest.schema.field_by_id(*id))
            .map(|field| (ConfigMap::Field(field.id), &field.metadata));
        let maps = [
            (ConfigMap::Config, &manifest.config),
            (ConfigMap::TableMetadata, &manifest.table_metadata),
            (ConfigMap::SchemaMetadata, &manifest.schema.metadata),
        ];
        for (map, entries) in maps.into_iter().chain(field_maps) {
            parts.extend(entries.keys().map(|key| Part::MapEntry {
                map: map.clone(),
                key: key.clone(),
            }));
        }
        for base in manifest.base_paths.values() {
            parts.extend(base.name.clone().map(Part::BaseName));
            parts.push(Part::BaseLocation(base.path.clone()));
        }
    }
    let window = Window::new(read, latest, vec![]);
    parts.retain(|part| window.changed(part));

    // What only shows in a part that also holds more specific ones is compared
    // here: a fragment's row count, clustering and metadata, and the overlays
    // over one field.
    for was in read.fragments.iter() {
        let now = latest.fragment_by_id(was.id);
        let rest = |fragment: &Fragment| {
            let metadata = fragment.metadata.clone();
            (fragment.physical_rows, fragment.clustering_id, metadata)
        };
        if now.is_some_and(|now| rest(now) != rest(was)) {
            parts.push(Part::DataFiles(was.id));
        }
        for field in fields.iter().copied() {
            if overlays_over(Some(was), field) != overlays_over(now, field) {
                parts.push(Part::Cells {
                    fragment: was.id,
                    field,
                });
            }
        }
    }
    parts.sort_unstable();
    parts.dedup();
    parts
}

fn overlays_over(fragment: Option<&Fragment>, field: i32) -> Vec<&str> {
    fragment
        .into_iter()
        .flat_map(|fragment| &fragment.overlays)
        .filter(|overlay| overlay.data_file.fields.contains(&field))
        .map(|overlay| overlay.data_file.path.as_str())
        .collect()
}

/// The wider parts that include `part`, so that declaring one declares it.
///
/// A dropped field's data is an exception: fragments are compared without it,
/// so an operation that drops a field must not count on `DataFiles` or
/// `Overlays` for it. No case does.
///
/// Matched without a wildcard, so that a new part has to be placed: with the
/// parts [`changed_parts`] looks for, or with those it leaves to finer ones.
fn wider_parts(part: &Part) -> Vec<Part> {
    match part {
        Part::FragmentExists(_)
        | Part::DataFiles(_)
        | Part::RowVersions(_)
        | Part::Deletions(_) => vec![Part::Fragments],
        Part::FieldData { fragment, .. } => vec![Part::DataFiles(*fragment), Part::Fragments],
        Part::Cells { fragment, .. } => vec![Part::Overlays(*fragment), Part::Fragments],
        Part::FieldExists(field) => vec![Part::FieldDefinition(*field), Part::Schema],
        Part::FieldDefinition(_) | Part::NewRowSchema => vec![Part::Schema],
        Part::MapEntry { map, .. } => {
            let mut wider = vec![Part::Map(map.clone())];
            if matches!(map, ConfigMap::SchemaMetadata | ConfigMap::Field(_)) {
                wider.push(Part::Schema);
            }
            wider
        }
        Part::BaseName(_) | Part::BaseLocation(_) => vec![],
        // Declaring the whole column-group state covers every finer group part.
        Part::ColumnGroupName
        | Part::ColumnGroupDefinition(_)
        | Part::ColumnGroupData(_)
        | Part::ColumnGroupFieldData(_) => vec![Part::ColumnGroupSet],
        Part::Schema
        | Part::Fragments
        | Part::Map(_)
        | Part::Overlays(_)
        | Part::IndexedFieldData { .. }
        | Part::FieldTypeIdentity(_)
        | Part::ColumnGroupSet => unreachable!("{part:?} is left to finer parts"),
    }
}

/// The parts `operation` changes when applied to `read` without declaring them.
fn undeclared(read: &Manifest, operation: Operation) -> Vec<Part> {
    let transaction = Transaction::new(read.version, operation, None);
    let (latest, _) = transaction
        .build_manifest(Some(read), vec![], "tx.txn", &default_build_config())
        .unwrap();
    let footprint = Footprint::of(&transaction, read);
    let mut parts = changed_parts(read, &latest);
    assert!(!parts.is_empty(), "the operation changes no part");
    parts.retain(|part| {
        !footprint.parts.contains_key(part)
            && !wider_parts(part)
                .iter()
                .any(|wider| footprint.parts.contains_key(wider))
    });
    parts
}

fn cells(fragment: u64, field: i32) -> Part {
    Part::Cells { fragment, field }
}

/// What a drop of `c` leaves undeclared. It tombstones the field out of every
/// fragment and takes its metadata with it, but every writer of the field
/// declares that the field exists, or leaves it out of the fragments it mints
/// (`Rebase::dropped_fields`).
fn data_of_c() -> Vec<Part> {
    vec![
        Part::FieldData {
            fragment: 0,
            field: C,
        },
        Part::FieldData {
            fragment: 1,
            field: C,
        },
        cells(1, C),
    ]
}

/// Fragment 1 removed by a legacy update that moves its rows out.
fn update_moving_fragment_1() -> Operation {
    let mut operation = legacy_update(vec![], vec![table().fragments[0].clone()]);
    if let Operation::Update {
        removed_fragment_ids,
        ..
    } = &mut operation
    {
        *removed_fragment_ids = vec![1];
    }
    operation
}

/// A legacy merge that changes only fragment 0's row count, which no part finer
/// than its data files shows.
fn merge_recounting_fragment_0() -> Operation {
    let mut fragments = fixture().fragments.as_ref().clone();
    fragments[0].physical_rows = Some(4);
    Operation::Merge {
        fragments,
        schema: fixture().schema,
        preserves_nullability: true,
    }
}

fn legacy_config_update() -> Operation {
    let set_k = || UpdateMap {
        update_entries: vec![UpdateMapEntry::from(("k", Some("v")))],
        replace: false,
    };
    Operation::UpdateConfig {
        config_updates: Some(set_k()),
        table_metadata_updates: Some(set_k()),
        schema_metadata_updates: Some(set_k()),
        field_metadata_updates: HashMap::from([(C, set_k())]),
    }
}

#[rstest]
// Data.
#[case::a_rewrite(replace_c(1), vec![])]
#[case::a_reencode(reencode_c(1), vec![])]
#[case::a_delete(delete_rows(0), vec![])]
#[case::a_compaction(compaction(1), vec![])]
// Removed as a data change, a fragment takes concurrent overlays and restamps
// with it by design. It declares its data files and deletions, which it must
// see as read.
#[case::a_removal(remove(1), vec![Part::RowVersions(1), cells(1, C)])]
// Appended overlays commute with each other and with a re-encode beneath them;
// new base values and moved rows are caught by `Forbid::OverlaySuperseded` and
// `Forbid::RelocationFrom`.
#[case::an_overlay(overlay(0), vec![cells(0, C)])]
// Schema. `NewRowSchema` is declared by writers of rows and values. What moves
// it is serialized by the field's definition, its parent's existence, or
// `Forbid::Inserts` for a new required column.
#[case::a_rename(alter_c(|alter| alter.with_name("d")), vec![])]
#[case::a_tightening(alter_c(|alter| alter.with_nullable(false)), vec![Part::NewRowSchema])]
#[case::a_required_column(add_column(false), vec![Part::NewRowSchema])]
// A child added needs only its struct to exist, and commutes with other edits
// of the struct.
#[case::a_child_added(add_child_under_s(), vec![Part::FieldDefinition(S), Part::NewRowSchema])]
#[case::a_drop(drop_c(), [
    data_of_c(),
    vec![Part::MapEntry { map: ConfigMap::Field(C), key: "k".into() }],
].concat())]
// String maps and bases.
#[case::a_config_edit(config("k"), vec![])]
#[case::a_config_replaced(replace_config("a"), vec![])]
#[case::a_table_metadata_edit(table_metadata("k"), vec![])]
#[case::a_schema_metadata_edit(schema_metadata("k"), vec![])]
#[case::a_field_metadata_edit(field_metadata(C), vec![])]
#[case::a_base(add_base("b", "s3://x"), vec![])]
// Named operations.
#[case::a_legacy_delete(legacy_delete(), vec![])]
// As `a_removal`.
#[case::a_legacy_delete_of_a_fragment(
    Operation::Delete {
        updated_fragments: vec![],
        deleted_fragment_ids: vec![1],
        predicate: "a = 0".into(),
    },
    vec![Part::RowVersions(1), cells(1, C)]
)]
// As `a_removal`, but the moved rows carry the overlays, so it declares them.
#[case::a_legacy_update_moving_a_fragment(update_moving_fragment_1(), vec![Part::RowVersions(1)])]
#[case::a_legacy_reencode(replace_data_of_c(false), vec![])]
#[case::a_legacy_projection(legacy_drop_c(&fixture()), data_of_c())]
#[case::a_legacy_cast(legacy_cast_c(), vec![])]
#[case::a_legacy_merge_changing_a_row_count(merge_recounting_fragment_0(), vec![])]
#[case::a_legacy_rewrite(legacy_rewrite(0), vec![])]
#[case::a_legacy_config_update(legacy_config_update(), vec![])]
#[case::a_legacy_base(
    Operation::UpdateBases {
        new_bases: vec![BasePath::new(2, "s3://x".into(), Some("b".into()), false)],
    },
    vec![]
)]
fn test_what_each_operation_leaves_undeclared(
    #[case] operation: Operation,
    #[case] mut expected: Vec<Part>,
) {
    expected.sort_unstable();
    assert_eq!(
        undeclared(&fixture(), operation),
        expected,
        "{WHEN_IT_FAILS}"
    );
}

/// With stable row ids, new values also restamp the rows' last-updated
/// versions. A restamp only needs the fragment to stay: a compaction carrying
/// the versions it read declares `RowVersions` and sees it.
#[rstest]
#[case::a_refresh(set(vec![refresh(&[1])]), vec![Part::RowVersions(1)])]
// It tombstones only overlays committed by its read version, and one landing
// after it stays on top.
#[case::a_legacy_replacement(replace_data_of_c(true), vec![Part::RowVersions(1), cells(1, C)])]
// As `an_overlay`.
#[case::a_legacy_overlay(legacy_overlay(), vec![Part::RowVersions(0), cells(0, C)])]
#[case::a_legacy_update_of_a_column(legacy_update_of_c(&stable_fixture()), vec![])]
fn test_what_each_operation_leaves_undeclared_with_stable_row_ids(
    #[case] operation: Operation,
    #[case] mut expected: Vec<Part>,
) {
    expected.sort_unstable();
    assert_eq!(
        undeclared(&stable_fixture(), operation),
        expected,
        "{WHEN_IT_FAILS}"
    );
}

/// A table reset preempts everything that read before it and wins over what
/// landed since it read, so it need not declare what it discards. It keeps the
/// config, the table metadata and the bases, so it declares those it sets.
#[test]
fn test_a_reset_declares_what_it_sets_beside_the_data() {
    let overwrite = Operation::Overwrite {
        fragments: vec![table().fragments[0].clone()],
        schema: table().schema,
        config_upsert_values: Some(HashMap::from([("k".to_string(), "v".to_string())])),
        initial_bases: None,
    };
    let mut kept = undeclared(&fixture(), overwrite);
    kept.retain(|part| {
        matches!(
            part,
            Part::MapEntry {
                map: ConfigMap::Config | ConfigMap::TableMetadata,
                ..
            } | Part::BaseName(_)
                | Part::BaseLocation(_)
        )
    });
    assert_eq!(kept, vec![], "{WHEN_IT_FAILS}");
}
