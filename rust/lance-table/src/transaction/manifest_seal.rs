// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pure post-migration manifest repair and validation steps.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use lance_core::{Error, FieldId, Result};

use crate::format::Manifest;
use crate::format::storage_contract::check_manifest_storage_version_for_commit;
use crate::transaction::{Operation, validate_non_reusable_field_id_transition};

/// Run the pure post-migration manifest repair and validation phase.
///
/// The step order is observable because it decides which error is reported
/// first and later steps inspect mutations made by earlier ones:
/// 1. [`fix_schema`] repairs legacy duplicate field ids before validating
///    transitions or fragment ids.
/// 2. [`validate_non_reusable_field_id_transition`] checks the repaired schema
///    against the parent manifest.
/// 3. [`check_manifest_storage_version_for_commit`] validates the storage
///    contract for the candidate manifest.
/// 4. Duplicate fragment id checks reject commits on a parent manifest that
///    already contains duplicate fragment ids (except [`Operation::Overwrite`]
///    and [`Operation::Restore`]) and [`check_fragment_ids`] rejects duplicate
///    fragment ids in the candidate manifest, after legacy fixups so rollback
///    diagnostics from earlier steps surface first.
pub fn seal_manifest_after_migration(
    previous_manifest: &Manifest,
    manifest: &mut Manifest,
    operation: &Operation,
) -> Result<()> {
    fix_schema(manifest)?;
    validate_non_reusable_field_id_transition(previous_manifest, manifest, operation)?;
    check_manifest_storage_version_for_commit(manifest)?;
    if !matches!(
        operation,
        Operation::Overwrite { .. } | Operation::Restore { .. }
    ) {
        check_previous_fragment_ids(previous_manifest)?;
    }
    check_fragment_ids(manifest)?;
    Ok(())
}

/// Return the first duplicate fragment id in `manifest`, if any.
///
/// Scans in a single pass with no allocation while fragment ids are
/// non-decreasing. Falls back to a `HashSet` only if an out-of-order id is
/// encountered (legacy manifests written before fragments were kept sorted).
fn find_duplicate_fragment_id(manifest: &Manifest) -> Option<u64> {
    let mut prev_id: Option<u64> = None;
    for (idx, fragment) in manifest.fragments.iter().enumerate() {
        let id = fragment.id;
        if let Some(prev) = prev_id {
            if id == prev {
                return Some(id);
            }
            if id < prev {
                let mut seen = HashSet::with_capacity(manifest.fragments.len());
                for f in &manifest.fragments[..idx] {
                    seen.insert(f.id);
                }
                for f in &manifest.fragments[idx..] {
                    if !seen.insert(f.id) {
                        return Some(f.id);
                    }
                }
                return None;
            }
        }
        prev_id = Some(id);
    }
    None
}

fn check_previous_fragment_ids(previous_manifest: &Manifest) -> Result<()> {
    if let Some(id) = find_duplicate_fragment_id(previous_manifest) {
        return Err(Error::invalid_input(format!(
            "Cannot commit to a dataset whose manifest already contains two fragments \
             with id {id}. Fragment ids must be unique. Datasets written before 11.0.0 \
             may contain duplicate ids; overwrite the dataset or restore an older \
             version without the duplicate."
        )));
    }
    Ok(())
}

/// Reject a manifest in which two fragments share an id. Per-fragment state is
/// keyed by fragment id — deletion file paths, cached row id sequences, row
/// addresses — so a duplicate makes it ambiguous which rows that state describes.
///
/// Runs after the legacy fixups above, so a dataset that needs a rollback for some
/// other reason is diagnosed with that first.
pub fn check_fragment_ids(manifest: &Manifest) -> Result<()> {
    if let Some(id) = find_duplicate_fragment_id(manifest) {
        return Err(Error::invalid_input(format!(
            "The commit would produce two fragments with id {id}. Fragment ids must be \
             unique. Datasets written before 11.0.0 may already contain duplicate ids; \
             overwrite the dataset or restore an older version without the duplicate."
        )));
    }
    Ok(())
}

/// Fix schema in case of duplicate field ids.
///
/// See test dataset v0.10.5/corrupt_schema
pub fn fix_schema(manifest: &mut Manifest) -> Result<()> {
    // We can short-circuit if there is only one file per fragment or no fragments.
    if manifest.fragments.iter().all(|f| f.files.len() <= 1) {
        return Ok(());
    }

    // First, see which, if any fields have duplicate ids, within any fragment.
    // Data file field lists are interned `Arc<[FieldId]>`s shared across fragments, so
    // fragments whose files carry the same lists were already checked.
    let mut fields_with_duplicate_ids = HashSet::new();
    let mut seen_fields = HashSet::new();
    let mut checked_field_lists: HashSet<Vec<usize>> = HashSet::new();
    for fragment in manifest.fragments.iter() {
        let field_lists: Vec<usize> = fragment
            .files
            .iter()
            .map(|file| file.fields.as_ptr() as usize)
            .collect();
        if !checked_field_lists.insert(field_lists) {
            continue;
        }
        for file in fragment.files.iter() {
            for field_id in file.fields.iter() {
                if field_id.is_schema() && !seen_fields.insert(*field_id) {
                    fields_with_duplicate_ids.insert(*field_id);
                }
            }
        }
        seen_fields.clear();
    }
    if fields_with_duplicate_ids.is_empty() {
        return Ok(());
    }

    if manifest.uses_non_reusable_field_ids() {
        return Err(Error::invalid_input(
            "Cannot repair duplicate field IDs after non-reusable field identity is activated; repair would change an existing identity",
        ));
    }

    // Now, we need to remap the field ids to be unique.
    let mut old_field_id_mapping: HashMap<FieldId, FieldId> = HashMap::new();
    let mut fields_with_duplicate_ids = fields_with_duplicate_ids.into_iter().collect::<Vec<_>>();
    fields_with_duplicate_ids.sort_unstable();
    let next_field_ids = i64::from(manifest.max_field_id().get()) + 1..;
    for (next_field_id, field_id) in next_field_ids.zip(fields_with_duplicate_ids) {
        let assigned_field_id = FieldId::from(i32::try_from(next_field_id).map_err(|_| {
            Error::invalid_input(
                "Cannot repair duplicate field IDs because the field-ID space is exhausted",
            )
        })?);
        old_field_id_mapping.insert(field_id, assigned_field_id);
    }

    let mut fragments = manifest.fragments.as_ref().clone();

    // Apply mapping to fragment files list
    // We iterate over files in reverse order so that we only map the last field id
    seen_fields.clear();
    for fragment in fragments.iter_mut() {
        for file in fragment.files.iter_mut().rev() {
            let new_fields: Arc<[FieldId]> = file
                .fields
                .iter()
                .map(|field_id| {
                    if let Some(new_field_id) = old_field_id_mapping.get(field_id)
                        && seen_fields.insert(*field_id)
                    {
                        *new_field_id
                    } else {
                        *field_id
                    }
                })
                .collect::<Vec<_>>()
                .into();
            file.fields = new_fields;
        }
        seen_fields.clear();
    }

    // Apply mapping to the schema. Children carry an independent `parent_id`
    // that is serialized verbatim, so re-parent them onto the new id as well.
    // A field's children are named by this field's id only, so each entry can
    // be applied independently of the order the mapping is iterated in.
    for (old_field_id, new_field_id) in &old_field_id_mapping {
        let field = manifest.schema.mut_field_by_id(*old_field_id).ok_or_else(|| {
            Error::invalid_input(format!(
                "Cannot repair duplicate field id {} because it does not exist in the manifest schema",
                old_field_id
            ))
        })?;
        field.id = *new_field_id;
        for child in field.children.iter_mut() {
            child.parent_id = *new_field_id;
        }
    }

    // Drop data files that are no longer in use.
    let remaining_field_ids = manifest
        .schema
        .fields_pre_order()
        .map(|f| f.id)
        .collect::<HashSet<_>>();
    for fragment in fragments.iter_mut() {
        fragment.files.retain(|file| {
            file.fields
                .iter()
                .any(|field_id| remaining_field_ids.contains(field_id))
        });
    }

    manifest.fragments = Arc::new(fragments);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_flags::FLAG_MIXED_DATA_FILE_VERSIONS;
    use crate::format::{DataFile, DataStorageFormat, Fragment};
    use crate::transaction::test_support::sample_manifest;
    use arrow_schema::{DataType, Field as ArrowField};
    use lance_core::datatypes::{Field, Schema};
    use lance_file::version::ConcreteFileVersion;
    use rstest::rstest;

    fn noop_operation() -> Operation {
        Operation::Append { fragments: vec![] }
    }

    #[test]
    fn test_fix_schema() {
        // Manifest has a fragment with no fields in use
        // Manifest has a duplicate field id in one fragment but not others.
        let mut field0 = Field::try_from(ArrowField::new("a", DataType::Int64, false)).unwrap();
        field0.set_id(FieldId::UNASSIGNED, &mut 0);
        let mut field2 = Field::try_from(ArrowField::new("b", DataType::Int64, false)).unwrap();
        field2.set_id(FieldId::UNASSIGNED, &mut 2);

        let schema = Schema {
            fields: vec![field0.clone(), field2.clone()],
            metadata: Default::default(),
        };
        let fragments = vec![
            Fragment {
                id: 0,
                files: vec![
                    DataFile::new_legacy_from_fields(
                        "path1",
                        [0, 1, 2].map(FieldId::from).to_vec(),
                        None,
                    ),
                    DataFile::new_legacy_from_fields("unused", vec![FieldId::from(9)], None),
                ],
                overlays: vec![],
                deletion_file: None,
                row_id_meta: None,
                physical_rows: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
            Fragment {
                id: 1,
                files: vec![
                    DataFile::new_legacy_from_fields(
                        "path2",
                        [0, 1, 2].map(FieldId::from).to_vec(),
                        None,
                    ),
                    DataFile::new_legacy_from_fields("path3", vec![FieldId::from(2)], None),
                ],
                overlays: vec![],
                deletion_file: None,
                row_id_meta: None,
                physical_rows: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
        ];

        let mut manifest = Manifest::new(
            schema,
            Arc::new(fragments),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        fix_schema(&mut manifest).unwrap();

        // Because of the duplicate field id, the field id of field2 should have been changed to 10
        field2.id = FieldId::from(10);
        let expected_schema = Schema {
            fields: vec![field0, field2],
            metadata: Default::default(),
        };
        assert_eq!(manifest.schema, expected_schema);

        // The fragment with just field 9 should have been removed, since it's
        // not used in the current schema.
        // The field 2 should have been changed to 10, except in the first
        // file of the second fragment.
        let expected_fragments = vec![
            Fragment {
                id: 0,
                files: vec![DataFile::new_legacy_from_fields(
                    "path1",
                    [0, 1, 10].map(FieldId::from).to_vec(),
                    None,
                )],
                overlays: vec![],
                deletion_file: None,
                row_id_meta: None,
                physical_rows: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
            Fragment {
                id: 1,
                files: vec![
                    DataFile::new_legacy_from_fields(
                        "path2",
                        [0, 1, 2].map(FieldId::from).to_vec(),
                        None,
                    ),
                    DataFile::new_legacy_from_fields("path3", vec![FieldId::from(10)], None),
                ],
                overlays: vec![],
                deletion_file: None,
                row_id_meta: None,
                physical_rows: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
        ];
        assert_eq!(manifest.fragments.as_ref(), &expected_fragments);
    }

    #[test]
    fn test_fix_schema_nested() {
        // A duplicated struct field is renumbered, so its children must be
        // re-parented onto the new id. Otherwise the manifest serializes a
        // parent_id that no longer exists and can never be read back.
        let mut field0 = Field::try_from(ArrowField::new("a", DataType::Int64, false)).unwrap();
        field0.set_id(FieldId::UNASSIGNED, &mut 0);

        let inner = ArrowField::new(
            "inner",
            DataType::Struct(vec![ArrowField::new("ordinal", DataType::Int32, false)].into()),
            false,
        );
        let mut outer = Field::try_from(ArrowField::new(
            "s",
            DataType::Struct(vec![ArrowField::new("text", DataType::Utf8, false), inner].into()),
            false,
        ))
        .unwrap();
        // ids: s = 1, text = 2, inner = 3, ordinal = 4
        outer.set_id(FieldId::UNASSIGNED, &mut 1);

        let schema = Schema {
            fields: vec![field0, outer],
            metadata: Default::default(),
        };
        // Both the struct (1) and the nested struct (3) have duplicate coverage
        // within this fragment, so both get renumbered.
        let fragments = vec![Fragment {
            id: 0,
            files: vec![
                DataFile::new_legacy_from_fields(
                    "path1",
                    [0, 1, 2, 3, 4].map(FieldId::from).to_vec(),
                    None,
                ),
                DataFile::new_legacy_from_fields("path2", [1, 3].map(FieldId::from).to_vec(), None),
            ],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            physical_rows: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        }];

        let mut manifest = Manifest::new(
            schema,
            Arc::new(fragments),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        fix_schema(&mut manifest).unwrap();

        // max_field_id was 4, so 1 -> 5 and 3 -> 6.
        let outer = &manifest.schema.fields[1];
        assert_eq!(outer.id, FieldId::from(5));
        let text = &outer.children[0];
        let inner = &outer.children[1];
        assert_eq!(
            text.parent_id,
            FieldId::from(5),
            "child of a renumbered struct kept a stale parent_id"
        );
        assert_eq!(
            inner.parent_id,
            FieldId::from(5),
            "child of a renumbered struct kept a stale parent_id"
        );
        assert_eq!(inner.id, FieldId::from(6));
        assert_eq!(
            inner.children[0].parent_id,
            FieldId::from(6),
            "grandchild of a renumbered struct kept a stale parent_id"
        );

        // Every non-root field must name a parent that still exists in the schema.
        let live_ids = manifest
            .schema
            .fields_pre_order()
            .map(|f| f.id)
            .collect::<HashSet<_>>();
        for field in manifest.schema.fields_pre_order() {
            if field.parent_id.is_schema() {
                assert!(
                    live_ids.contains(&field.parent_id),
                    "field '{}' (id={}) references parent id {}, which no longer exists",
                    field.name,
                    field.id,
                    field.parent_id
                );
            }
        }
    }

    #[test]
    fn test_fix_schema_rejects_field_id_exhaustion() {
        let mut field = Field::try_from(ArrowField::new("a", DataType::Int64, false)).unwrap();
        field.id = FieldId::from(i32::MAX);
        let schema = Schema {
            fields: vec![field],
            metadata: Default::default(),
        };
        let mut fragment = Fragment::new(0);
        fragment.files = vec![
            DataFile::new_legacy_from_fields("first", vec![FieldId::from(i32::MAX)], None),
            DataFile::new_legacy_from_fields("second", vec![FieldId::from(i32::MAX)], None),
        ];
        let mut manifest = Manifest::new(
            schema,
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        let err = fix_schema(&mut manifest).unwrap_err();

        assert!(err.to_string().contains("space is exhausted"), "{err}");
    }

    #[test]
    fn test_fix_schema_does_not_reassign_non_reusable_field_identity() {
        let mut field = Field::try_from(ArrowField::new("a", DataType::Int64, false)).unwrap();
        field.id = FieldId::from(0);
        let schema = Schema {
            fields: vec![field],
            metadata: Default::default(),
        };
        let mut fragment = Fragment::new(0);
        fragment.files = vec![
            DataFile::new_legacy_from_fields("first", vec![FieldId::from(0)], None),
            DataFile::new_legacy_from_fields("second", vec![FieldId::from(0)], None),
        ];
        let mut manifest = Manifest::new(
            schema,
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.activate_non_reusable_field_ids();

        let err = fix_schema(&mut manifest).unwrap_err();

        assert!(
            err.to_string().contains("non-reusable field identity"),
            "{err}"
        );
        assert_eq!(manifest.schema.field("a").unwrap().id, FieldId::from(0));
    }

    #[test]
    fn test_fix_schema_checks_distinct_field_lists_after_shared_ones() {
        // Fragments sharing interned field lists are scanned once; a later
        // fragment with a distinct duplicate-id list must still be remapped.
        let mut field0 = Field::try_from(ArrowField::new("a", DataType::Int64, false)).unwrap();
        field0.set_id(FieldId::UNASSIGNED, &mut 0);
        let mut field1 = Field::try_from(ArrowField::new("b", DataType::Int64, false)).unwrap();
        field1.set_id(FieldId::UNASSIGNED, &mut 1);
        let schema = Schema {
            fields: vec![field0.clone(), field1.clone()],
            metadata: Default::default(),
        };

        let shared_a = DataFile::new_legacy_from_fields("a.lance", vec![FieldId::from(0)], None);
        let shared_b = DataFile::new_legacy_from_fields("b.lance", vec![FieldId::from(1)], None);
        let make_fragment = |id: u64, files: Vec<DataFile>| Fragment {
            id,
            files,
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            physical_rows: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };
        let fragments = vec![
            make_fragment(0, vec![shared_a.clone(), shared_b.clone()]),
            make_fragment(1, vec![shared_a.clone(), shared_b]),
            make_fragment(
                2,
                vec![
                    shared_a,
                    DataFile::new_legacy_from_fields(
                        "dup.lance",
                        [0, 1].map(FieldId::from).to_vec(),
                        None,
                    ),
                ],
            ),
        ];
        let mut manifest = Manifest::new(
            schema,
            Arc::new(fragments),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        fix_schema(&mut manifest).unwrap();

        // Field 0 is duplicated only in fragment 2 -> remapped to max_field_id + 1 = 2.
        field0.id = FieldId::from(2);
        let expected_schema = Schema {
            fields: vec![field0, field1],
            metadata: Default::default(),
        };
        assert_eq!(manifest.schema, expected_schema);
        // Shared lists in fragments 0/1 are remapped too; fragment 2's first
        // file only held the old id and is dropped as no longer in use.
        assert_eq!(
            manifest.fragments[0].files[0].fields.as_ref(),
            &[FieldId::from(2)]
        );
        assert_eq!(
            manifest.fragments[0].files[1].fields.as_ref(),
            &[FieldId::from(1)]
        );
        let frag2 = &manifest.fragments[2];
        assert_eq!(frag2.files.len(), 1);
        assert_eq!(frag2.files[0].path, "dup.lance");
        assert_eq!(
            frag2.files[0].fields.as_ref(),
            &[FieldId::from(2), FieldId::from(1)]
        );
    }

    #[test]
    fn test_seal_rejects_duplicate_fragment_ids() {
        let previous = sample_manifest();
        let mut candidate = sample_manifest();
        candidate.fragments = Arc::new(vec![Fragment::new(0), Fragment::new(0)]);

        let err = seal_manifest_after_migration(&previous, &mut candidate, &noop_operation())
            .unwrap_err();

        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("two fragments with id 0. Fragment ids must be unique"),
            "{err}"
        );
    }

    #[test]
    fn test_seal_repairs_duplicate_field_ids() {
        let previous = sample_manifest();
        let mut candidate = sample_manifest();
        let mut fragment = Fragment::new(0);
        fragment.files = vec![
            DataFile::new(
                "first.lance",
                vec![FieldId::from(0)],
                vec![0],
                ConcreteFileVersion::V2_0,
                None,
                None,
            ),
            DataFile::new(
                "second.lance",
                vec![FieldId::from(0)],
                vec![0],
                ConcreteFileVersion::V2_0,
                None,
                None,
            ),
        ];
        candidate.fragments = Arc::new(vec![fragment]);

        seal_manifest_after_migration(&previous, &mut candidate, &noop_operation()).unwrap();

        assert_eq!(candidate.schema.field("id").unwrap().id, FieldId::from(1));
        assert_eq!(candidate.fragments.len(), 1);
        assert_eq!(candidate.fragments[0].files.len(), 1);
        assert_eq!(
            candidate.fragments[0].files[0].fields.as_ref(),
            &[FieldId::from(1)]
        );
    }

    #[test]
    fn test_seal_checks_storage_version() {
        let previous = sample_manifest();
        let mut candidate = sample_manifest();
        candidate.data_storage_format = DataStorageFormat::new(ConcreteFileVersion::V1);
        candidate.reader_feature_flags = FLAG_MIXED_DATA_FILE_VERSIONS;
        candidate.writer_feature_flags = FLAG_MIXED_DATA_FILE_VERSIONS;

        let err = seal_manifest_after_migration(&previous, &mut candidate, &noop_operation())
            .unwrap_err();

        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("mixed data-file-version capability enabled"),
            "{err}"
        );
    }

    #[test]
    fn test_seal_checks_non_reusable_field_id_transition() {
        let mut previous = sample_manifest();
        previous.activate_non_reusable_field_ids();
        let candidate = &mut sample_manifest();

        let err =
            seal_manifest_after_migration(&previous, candidate, &noop_operation()).unwrap_err();

        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("Non-reusable field-ID activation marker is missing"),
            "{err}"
        );
    }

    #[test]
    fn test_seal_runs_fix_schema_before_fragment_id_check() {
        let mut previous = sample_manifest();
        previous.activate_non_reusable_field_ids();
        let mut candidate = sample_manifest();
        candidate.activate_non_reusable_field_ids();
        let mut dup_fields = Fragment::new(0);
        dup_fields.files = vec![
            DataFile::new_legacy_from_fields("first.lance", vec![FieldId::from(0)], None),
            DataFile::new_legacy_from_fields("second.lance", vec![FieldId::from(0)], None),
        ];
        candidate.fragments = Arc::new(vec![dup_fields, Fragment::new(0)]);

        let err = seal_manifest_after_migration(&previous, &mut candidate, &noop_operation())
            .unwrap_err();

        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string().contains("non-reusable field identity"),
            "{err}"
        );
    }

    fn manifest_with_fragment_ids(ids: &[u64]) -> Manifest {
        let mut manifest = sample_manifest();
        manifest.fragments = Arc::new(ids.iter().copied().map(Fragment::new).collect());
        manifest
    }

    #[rstest]
    #[case::pair(&[0, 0])]
    #[case::leading_dup(&[0, 0, 1])]
    #[case::unsorted_dup(&[0, 1, 0])]
    fn test_seal_duplicate_previous_fragment_ids(#[case] prev_ids: &[u64]) {
        let previous = manifest_with_fragment_ids(prev_ids);
        let refused_ops = [
            noop_operation(),
            Operation::Delete {
                updated_fragments: vec![],
                deleted_fragment_ids: vec![0],
                predicate: "true".into(),
            },
            Operation::Update {
                removed_fragment_ids: vec![0],
                updated_fragments: vec![],
                new_fragments: vec![],
                fields_modified: vec![],
                compacted_sstables: vec![],
                mem_wal_dir_id: None,
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: None,
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            Operation::Rewrite {
                groups: vec![],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
            Operation::Merge {
                fragments: vec![],
                schema: previous.schema.clone(),
                preserves_nullability: false,
            },
        ];
        for op in refused_ops {
            let mut candidate = manifest_with_fragment_ids(&[]);
            let err = seal_manifest_after_migration(&previous, &mut candidate, &op).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
            let msg = err.to_string();
            assert!(
                msg.contains("already contains two fragments with id 0")
                    && msg.contains("before 11.0.0")
                    && msg.contains("overwrite the dataset or restore an older version"),
                "{msg}"
            );
        }
        let repair_ops = [
            Operation::Overwrite {
                fragments: vec![],
                schema: previous.schema.clone(),
                config_upsert_values: None,
                initial_bases: None,
            },
            Operation::Restore { version: 1 },
        ];
        for op in repair_ops {
            seal_manifest_after_migration(&previous, &mut manifest_with_fragment_ids(&[0, 1]), &op)
                .unwrap();
            for dup_ids in [&[0u64, 0][..], &[0, 1, 0][..]] {
                let err = seal_manifest_after_migration(
                    &previous,
                    &mut manifest_with_fragment_ids(dup_ids),
                    &op,
                )
                .unwrap_err();
                assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
                assert!(
                    err.to_string()
                        .contains("would produce two fragments with id 0")
                        && err.to_string().contains("before 11.0.0"),
                    "{err}"
                );
            }
        }
    }

    #[test]
    fn test_seal_allows_unsorted_unique_fragment_ids() {
        let previous = manifest_with_fragment_ids(&[2, 0, 1]);
        let mut candidate = manifest_with_fragment_ids(&[2, 0, 1, 3]);
        seal_manifest_after_migration(&previous, &mut candidate, &noop_operation()).unwrap();
    }
}
