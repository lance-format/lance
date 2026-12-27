// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Delta form of the merge operation.
//!
//! `Operation::Merge` carries the full post-image of every fragment. That is
//! fine for a small table, but on a wide table it makes a one-column change
//! carry `O(columns x fragments)` metadata. [`Operation::MergeDelta`] carries
//! only the data files added to each existing fragment; the builder expands it
//! against the manifest it builds on.

use std::collections::{HashMap, HashSet};

use lance_core::{Error, Result};

use crate::format::{Fragment, Manifest};

/// Expand a delta fragment list against `manifest`.
///
/// Existing fragments keep everything from the current manifest (row counts,
/// deletion files, row ids, overlays, clustering metadata) and only gain the
/// files listed in the delta. Entries with an unassigned (0) or unknown id are
/// new fragments and are appended.
pub(crate) fn apply_merge_delta(manifest: &Manifest, delta: &[Fragment]) -> Result<Vec<Fragment>> {
    let previous_ids: HashSet<u64> = manifest.fragments.iter().map(|f| f.id).collect();
    let mut by_id: HashMap<u64, &Fragment> = HashMap::with_capacity(delta.len());
    for fragment in delta {
        if !previous_ids.contains(&fragment.id) {
            return Err(Error::invalid_input(format!(
                "MergeDelta names unknown fragment {}; new fragments must use Merge",
                fragment.id
            )));
        }
        if by_id.insert(fragment.id, fragment).is_some() {
            return Err(Error::invalid_input(format!(
                "MergeDelta lists fragment {} more than once",
                fragment.id
            )));
        }
    }

    let mut result = Vec::with_capacity(manifest.fragments.len());
    for previous in manifest.fragments.iter() {
        let mut fragment = previous.clone();
        if let Some(patch) = by_id.get(&previous.id) {
            if !patch.overlays.is_empty() {
                return Err(Error::invalid_input(format!(
                    "MergeDelta fragment {} carries overlays; only data files may be added",
                    patch.id
                )));
            }
            let existing_fields: HashSet<i32> = fragment
                .files
                .iter()
                .flat_map(|file| file.fields.iter().copied())
                .collect();
            for file in &patch.files {
                if fragment
                    .files
                    .iter()
                    .any(|existing| existing.path == file.path)
                {
                    return Err(Error::invalid_input(format!(
                        "MergeDelta adds data file '{}' to fragment {} twice",
                        file.path, fragment.id
                    )));
                }
                if file
                    .fields
                    .iter()
                    .any(|field| existing_fields.contains(field))
                {
                    return Err(Error::invalid_input(format!(
                        "MergeDelta file '{}' covers a field already present in fragment {}",
                        file.path, fragment.id
                    )));
                }
                fragment.files.push(file.clone());
            }
        }
        result.push(fragment);
    }
    Ok(result)
}

/// Build the delta form of a full post-image.
///
/// Existing fragments contribute only their files whose path is not in the
/// current manifest; new fragments are carried whole.
pub fn delta_from_full(manifest: &Manifest, full: &[Fragment]) -> Result<Vec<Fragment>> {
    let previous: HashMap<u64, HashSet<&str>> = manifest
        .fragments
        .iter()
        .map(|fragment| {
            (
                fragment.id,
                fragment
                    .files
                    .iter()
                    .map(|file| file.path.as_str())
                    .collect(),
            )
        })
        .collect();

    let mut delta = Vec::with_capacity(full.len());
    for fragment in full {
        let Some(previous_paths) = previous.get(&fragment.id) else {
            return Err(Error::invalid_input(format!(
                "MergeDelta is for existing fragments only; fragment {} is new",
                fragment.id
            )));
        };
        let files = fragment
            .files
            .iter()
            .filter(|file| !previous_paths.contains(file.path.as_str()))
            .cloned()
            .collect::<Vec<_>>();
        if files.is_empty() {
            continue;
        }
        let mut patch = Fragment::new(fragment.id);
        patch.files = files;
        patch.physical_rows = fragment.physical_rows;
        delta.push(patch);
    }
    Ok(delta)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_file::version::ConcreteFileVersion;

    use super::*;
    use crate::format::{ColumnGroupDefinition, ColumnManifestRef, DataFile, DataStorageFormat};

    fn schema(columns: usize) -> lance_core::datatypes::Schema {
        let fields = (0..columns)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>();
        lance_core::datatypes::Schema::try_from(&ArrowSchema::new(fields)).unwrap()
    }

    fn file(path: &str, fields: &[i32]) -> DataFile {
        DataFile::new(
            path.to_string(),
            fields.to_vec(),
            (0..fields.len() as i32).collect(),
            ConcreteFileVersion::V2_1,
            None,
            None,
        )
    }

    fn fragment(id: u64, files: Vec<DataFile>) -> Fragment {
        let mut fragment = Fragment::new(id);
        fragment.physical_rows = Some(16);
        fragment.files = files;
        fragment
    }

    fn manifest(fragments: Vec<Fragment>) -> Manifest {
        let mut manifest = Manifest::new(
            schema(4),
            Arc::new(fragments),
            DataStorageFormat::default(),
            Default::default(),
        );
        manifest.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0, 1, 2, 3])];
        manifest.column_manifests = vec![ColumnManifestRef {
            group_id: 0,
            manifest_path: "_column_manifests/test.manifest".to_string(),
            manifest_size: Some(1),
            has_indices: None,
        }];
        manifest.max_column_group_id = Some(0);
        manifest
    }

    #[test]
    fn merges_into_fragment_zero() {
        let manifest = manifest(vec![fragment(0, vec![file("a.lance", &[0])])]);
        let mut patch = Fragment::new(0);
        patch.files = vec![file("b.lance", &[1])];
        let merged = apply_merge_delta(&manifest, &[patch]).unwrap();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].files.len(), 2);
        assert_eq!(merged[0].physical_rows, Some(16));
    }

    #[test]
    fn rejects_unknown_fragment() {
        let manifest = manifest(vec![fragment(0, vec![file("a.lance", &[0])])]);
        let mut patch = Fragment::new(9);
        patch.files = vec![file("b.lance", &[1])];
        assert!(apply_merge_delta(&manifest, &[patch]).is_err());
    }

    #[test]
    fn rejects_duplicate_fragment() {
        let manifest = manifest(vec![fragment(0, vec![file("a.lance", &[0])])]);
        let mut patch = Fragment::new(0);
        patch.files = vec![file("b.lance", &[1])];
        assert!(apply_merge_delta(&manifest, &[patch.clone(), patch]).is_err());
    }

    #[test]
    fn rejects_overlay_and_duplicate_path() {
        let manifest = manifest(vec![fragment(0, vec![file("a.lance", &[0])])]);
        let mut patch = Fragment::new(0);
        patch.files = vec![file("a.lance", &[1])];
        assert!(apply_merge_delta(&manifest, &[patch]).is_err());

        let mut patch = Fragment::new(0);
        patch.files = vec![file("b.lance", &[1])];
        patch.overlays = vec![crate::format::overlay::DataOverlayFile {
            data_file: file("c.lance", &[1]),
            coverage: crate::format::overlay::OverlayCoverage::Shared(Arc::new(
                roaring::RoaringBitmap::new(),
            )),
            committed_version: 1,
        }];
        assert!(apply_merge_delta(&manifest, &[patch]).is_err());
    }

    #[test]
    fn rejects_field_already_present() {
        let manifest = manifest(vec![fragment(0, vec![file("a.lance", &[0])])]);
        let mut patch = Fragment::new(0);
        patch.files = vec![file("b.lance", &[0])];
        assert!(apply_merge_delta(&manifest, &[patch]).is_err());
    }

    #[test]
    fn delta_from_full_keeps_only_new_files() {
        let manifest = manifest(vec![fragment(
            0,
            vec![file("a.lance", &[0]), file("b.lance", &[1])],
        )]);
        let full = vec![fragment(
            0,
            vec![
                file("a.lance", &[0]),
                file("b.lance", &[1]),
                file("c.lance", &[2]),
            ],
        )];
        let delta = delta_from_full(&manifest, &full).unwrap();
        assert_eq!(delta.len(), 1);
        assert_eq!(delta[0].files.len(), 1);
        assert_eq!(delta[0].files[0].path, "c.lance");
    }

    #[test]
    fn delta_from_full_rejects_new_fragment() {
        let manifest = manifest(vec![fragment(0, vec![file("a.lance", &[0])])]);
        let full = vec![fragment(1, vec![file("b.lance", &[1])])];
        assert!(delta_from_full(&manifest, &full).is_err());
    }
}
