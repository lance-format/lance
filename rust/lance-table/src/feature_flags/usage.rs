// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Which features a table uses, and whether it may start or stop having one.

use lance_arrow::BLOB_META_KEY;
use lance_core::datatypes::first_decimal32_or_decimal64_field;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;

use super::{
    DisableRule, Edition, EnableRule, FEATURES_URL, Feature, FeatureChange, FeatureSet,
    managed_blobs_enabled,
};
use crate::format::{DataStorageFormat, IndexMetadata, Manifest};
use crate::system_index::frag_reuse::metadata::has_frag_reuse_with_stable_row_ids;

/// The features beyond the baseline that `manifest` and `indices` use, each with the
/// operation to name in an error. The storage contract checks mixed file versions.
fn features_in_use(
    manifest: &Manifest,
    indices: &[IndexMetadata],
) -> Result<Vec<(Feature, &'static str)>> {
    let mut in_use = Vec::new();
    let mut note = |is_used: bool, feature, operation| {
        if is_used {
            in_use.push((feature, operation));
        }
    };
    let fragments = || manifest.fragments.iter();
    let deletion_files = || fragments().filter_map(|frag| frag.deletion_file.as_ref());

    note(
        deletion_files().any(|file| file.is_inline()),
        Feature::InlineDeletions,
        "Storing deletions in the manifest",
    );
    note(
        deletion_files().any(|file| file.path.is_some()),
        Feature::DeletionFilePaths,
        "Recording the path of a deletion file",
    );
    note(
        first_decimal32_or_decimal64_field(&manifest.schema).is_some(),
        Feature::Decimal32AndDecimal64,
        "Adding a decimal32 or decimal64 column",
    );
    note(
        fragments().any(|frag| frag.has_spilled_row_lineage()),
        Feature::SpilledRowLineage,
        "Storing row lineage in data files",
    );
    note(
        manifest.max_clustering_id != 0
            || !manifest.clustering.is_empty()
            || fragments().any(|frag| frag.clustering_id.is_some() || !frag.metadata.is_empty())
            || indices
                .iter()
                .any(|index| index.clustering_id.is_some() || !index.metadata.is_empty()),
        Feature::ObjectMetadata,
        "Adding clustering or metadata to a fragment or index",
    );
    note(
        indices
            .iter()
            .any(IndexMetadata::stores_fts_fragment_membership),
        Feature::ObjectMetadata,
        "Creating a full-text index with covering columns",
    );
    note(
        indices
            .iter()
            .any(|index| !index.covering_fields.is_empty()),
        Feature::CoveredIndexMetadata,
        "Creating an index with covering columns",
    );
    note(
        manifest.uses_stable_row_ids() && indices.iter().any(IndexMetadata::results_are_row_addrs),
        Feature::RowAddrIndices,
        "Creating this index on a table with stable row IDs",
    );
    // v15 would corrupt these; see `Feature::IndexMinorVersions`.
    note(
        manifest.uses_stable_row_ids()
            && indices
                .iter()
                .any(IndexMetadata::is_row_addr_inverted_or_vector),
        Feature::IndexMinorVersions,
        "Creating this index on a table with stable row IDs",
    );
    note(
        managed_blobs_enabled(&manifest.schema)?,
        Feature::ManagedBlobs,
        "Storing managed blobs",
    );
    note(
        indices
            .iter()
            .any(IndexMetadata::requires_independent_contract),
        Feature::IndependentCoveringFields,
        "Creating an index with these covering columns",
    );
    note(
        indices
            .iter()
            .any(|index| !index.local_fragment_aliases.is_empty()),
        Feature::LocalFragmentAliases,
        "Adding an index segment that translates fragment IDs",
    );
    note(
        indices
            .iter()
            .any(crate::system_index::frag_reuse::metadata::is_tagged),
        Feature::FragmentReuseIndex,
        "Deferring index remapping",
    );
    note(
        has_frag_reuse_with_stable_row_ids(manifest, indices),
        Feature::FragReuseWithStableRowIds,
        "Deferring index remapping on a table with stable row IDs",
    );
    Ok(in_use)
}

/// Refuse a manifest whose content needs a feature the table has not enabled.
pub fn ensure_features_enabled(manifest: &Manifest, indices: &[IndexMetadata]) -> Result<()> {
    let mut in_use = features_in_use(manifest, indices)?;
    in_use.retain(|(feature, _)| !manifest.feature_set.is_enabled(*feature));
    let Some((_, operation)) = in_use.first() else {
        return Ok(());
    };
    // Names every missing feature, but only the first operation that needs one.
    let features: Vec<_> = Feature::KNOWN
        .iter()
        .copied()
        .filter(|feature| in_use.iter().any(|(used, _)| used == feature))
        .collect();
    manifest.feature_set.ensure_enabled(&features, operation)
}

/// The features that `manifest` uses without having them enabled. Older releases could
/// write such content without setting the flag.
///
/// ```
/// # use lance_table::{feature_flags::unrecorded_features, format::Manifest};
/// # fn check(manifest: &Manifest) -> lance_core::Result<()> {
/// for feature in unrecorded_features(manifest, &[])? {
///     println!("the next commit enables {}", feature.name());
/// }
/// # Ok(())
/// # }
/// ```
pub fn unrecorded_features(manifest: &Manifest, indices: &[IndexMetadata]) -> Result<Vec<Feature>> {
    let mut features = features_in_use(manifest, indices)?;
    features.retain(|(feature, _)| !manifest.feature_set.is_enabled(*feature));
    Ok(features.into_iter().map(|(feature, _)| feature).collect())
}

/// Enable what `manifest` still uses of `unrecorded`, the [`unrecorded_features`] of the
/// version before it.
pub fn enable_features_already_in_use(
    manifest: &mut Manifest,
    indices: &[IndexMetadata],
    mut unrecorded: Vec<Feature>,
) -> Result<()> {
    if !unrecorded.is_empty() {
        let in_use = features_in_use(manifest, indices)?;
        unrecorded.retain(|feature| in_use.iter().any(|(used, _)| used == feature));
        manifest.feature_set = manifest.feature_set.with(&unrecorded)?;
    }
    Ok(())
}

/// Whether `manifest` or its `indices` use `feature`, as far as they record it. For a
/// feature that cannot be disabled, tells whether the table has it enabled.
///
/// ```
/// # use lance_table::{feature_flags::{Feature, is_feature_in_use}, format::Manifest};
/// # fn check(manifest: &Manifest) -> lance_core::Result<()> {
/// if !is_feature_in_use(manifest, &[], Feature::InlineDeletions)? {
///     // No deletion vector is stored in this version of the table.
/// }
/// # Ok(())
/// # }
/// ```
pub fn is_feature_in_use(
    manifest: &Manifest,
    indices: &[IndexMetadata],
    feature: Feature,
) -> Result<bool> {
    Ok(match feature {
        // Fragments do not record that a file holds a blob descriptor, so any column
        // that can is counted.
        Feature::ManagedBlobs => {
            managed_blobs_enabled(&manifest.schema)?
                || manifest
                    .schema
                    .fields_pre_order()
                    .any(|field| field.is_blob_v2())
        }
        Feature::MixedDataFileVersions => {
            let default = manifest.data_storage_format.lance_file_format();
            let mut files = manifest
                .fragments
                .iter()
                .flat_map(|frag| frag.referenced_lance_files());
            files.try_fold(false, |mixed, file| {
                Ok::<_, Error>(mixed || file.file_version()? != default)
            })?
        }
        Feature::InlineDeletions
        | Feature::DeletionFilePaths
        | Feature::Decimal32AndDecimal64
        | Feature::SpilledRowLineage
        | Feature::CoveredIndexMetadata
        | Feature::RowAddrIndices
        | Feature::ObjectMetadata
        | Feature::IndependentCoveringFields
        | Feature::LocalFragmentAliases
        | Feature::FragmentReuseIndex
        | Feature::FragReuseWithStableRowIds => features_in_use(manifest, indices)?
            .iter()
            .any(|(used, _)| *used == feature),
        // Only a marker.
        Feature::PinnedFeatures => false,
        // These cannot be disabled, because they always apply, because no user enabled
        // them, or because of their rule.
        Feature::DeletionFiles
        | Feature::StableRowIds
        | Feature::UseV2FormatDeprecated
        | Feature::TableConfig
        | Feature::BasePaths
        | Feature::DisableTransactionFile
        | Feature::UnstableDataOverlayFiles
        | Feature::FragmentTree
        | Feature::NonReusableFieldIds
        | Feature::ZoneWriteSeeds
        | Feature::BtreeKeyLayout
        | Feature::IndexFeatureFlags
        | Feature::IndexMinorVersions
        | Feature::TableUuid => manifest.feature_set.contains(feature),
    })
}

/// Apply a user's request to `manifest`, the next version of a table whose current
/// version is `current`, with its indices. `current` is `None` for a new table.
///
/// The checks run against the version the commit lands on, so a concurrent write
/// that starts to use a feature makes disabling it fail. `history_checked_through` is
/// the last version of the table that the caller checked, with every version before it,
/// for features that [`DisableRule::WhenUnusedInHistory`] covers.
pub fn apply_feature_change(
    manifest: &mut Manifest,
    change: &FeatureChange,
    current: Option<(&Manifest, &[IndexMetadata])>,
    history_checked_through: Option<u64>,
) -> Result<()> {
    let before = manifest.feature_set;
    let mut after = change.apply(before)?;
    if current.is_none() && manifest.table_uuid.is_none() {
        // The commit records the feature together with the UUID that it assigns.
        after = after.without(&[Feature::TableUuid])?;
    }
    if let Some(feature) = after
        .known()
        .find(|f| f.enable_rule() == EnableRule::Migration && !before.is_enabled(*f))
    {
        return Err(Error::invalid_input(format!(
            "Enabling feature '{}' has to migrate the table. Use update_features",
            feature.name()
        )));
    }
    if let Some((current, indices)) = current {
        if let Some(feature) = after
            .known()
            .find(|f| f.enable_rule() == EnableRule::AtCreation && !before.is_enabled(*f))
        {
            return Err(Error::invalid_input(format!(
                "Feature '{}' can only be enabled when a table is created",
                feature.name()
            )));
        }
        for feature in before.known().filter(|f| !after.is_enabled(*f)) {
            let name = feature.name();
            if feature.disable_rule() == DisableRule::Never {
                return Err(Error::invalid_input(format!(
                    "Feature '{name}' cannot be disabled. Copy the data into a new table \
                     without it"
                )));
            }
            if is_feature_in_use(current, indices, feature)?
                || is_feature_in_use(manifest, indices, feature)?
            {
                return Err(Error::invalid_input(format!(
                    "Feature '{name}' cannot be disabled because the table uses it. \
                     See {FEATURES_URL} for what uses it"
                )));
            }
            if feature.disable_rule() == DisableRule::WhenUnusedInHistory {
                match history_checked_through {
                    None => {
                        return Err(Error::invalid_input(format!(
                            "Disabling feature '{name}' has to check the earlier versions of the \
                             table. Use update_features"
                        )));
                    }
                    Some(checked) if checked < current.version => {
                        return Err(Error::retryable_commit_conflict_source(
                            current.version,
                            format!(
                                "the table changed while its versions were checked for feature \
                                 '{name}'"
                            )
                            .into(),
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
    }
    manifest.feature_set = after;
    Ok(())
}

/// Give `manifest` the default data file version of `edition`, unless it already writes
/// a newer one. Existing data files stay as they are.
///
/// A table with legacy blob columns keeps its version, since 2.2 cannot store them and
/// writes that name no version would start to fail.
pub fn raise_default_file_version(manifest: &mut Manifest, edition: &Edition) -> Result<()> {
    let before = manifest.data_storage_format.lance_file_format();
    let after = edition.file_version();
    if before == ConcreteFileVersion::V1 && !manifest.fragments.is_empty() {
        return Err(Error::invalid_input(format!(
            "Cannot move this table to edition {}: its data files have the legacy version 0.1, \
             which cannot be mixed with others. Rewrite the table first",
            edition.name()
        )));
    }
    let has_legacy_blobs = manifest
        .schema
        .fields_pre_order()
        .any(|field| field.metadata.contains_key(BLOB_META_KEY));
    if before.to_data_file_numbers() < after.to_data_file_numbers()
        && (before == ConcreteFileVersion::V1 || !has_legacy_blobs)
    {
        manifest.data_storage_format = DataStorageFormat::new(after);
    }
    Ok(())
}

/// Whether `change` would change the table whose latest version is `current`. Fails if
/// the table cannot move to the edition that it names.
///
/// ```
/// # use lance_table::feature_flags::{FeatureChange, changes_table};
/// # fn check(current: &lance_table::format::Manifest) -> lance_core::Result<()> {
/// let none: &[&str] = &[];
/// let change = FeatureChange::parse(Some("17"), none, none)?;
/// if changes_table(current, &change)? {
///     println!("{} is not at edition 17 yet", current.feature_set());
/// }
/// # Ok(())
/// # }
/// ```
pub fn changes_table(current: &Manifest, change: &FeatureChange) -> Result<bool> {
    let mut next = current.clone();
    next.feature_set = change.apply(current.feature_set)?;
    if let Some(edition) = change.edition() {
        raise_default_file_version(&mut next, edition)?;
    }
    Ok(next.feature_set != current.feature_set
        || next.data_storage_format != current.data_storage_format)
}

/// The features left after an overwrite with only legacy files, which cannot be mixed
/// with others. A pinned table keeps every feature, and [`validate_feature_change`]
/// then refuses the overwrite.
pub fn drop_mixed_file_versions(features: FeatureSet) -> Result<FeatureSet> {
    if features.is_enabled(Feature::PinnedFeatures) {
        return Ok(features);
    }
    features.without(&[Feature::MixedDataFileVersions])
}

/// Check that a write of files with `file_version` could make `change`, without making
/// it. `current` is the table that it overwrites, or `None` if it creates one. Writers
/// call this before they write data; the commit checks again.
///
/// ```
/// # use lance_file::version::ConcreteFileVersion;
/// # use lance_table::feature_flags::{FeatureChange, validate_feature_change};
/// # fn check(current: &lance_table::format::Manifest) -> lance_core::Result<()> {
/// let none: &[&str] = &[];
/// let change = FeatureChange::parse(None, &["stable_row_ids"], none)?;
/// // Row ids have to be assigned first, so an overwrite cannot enable them.
/// assert!(validate_feature_change(Some(current), &change, ConcreteFileVersion::V2_2).is_err());
/// # Ok(())
/// # }
/// ```
pub fn validate_feature_change(
    current: Option<&Manifest>,
    change: &FeatureChange,
    file_version: ConcreteFileVersion,
) -> Result<()> {
    let mut features = current.map(|table| table.feature_set).unwrap_or_default();
    if file_version == ConcreteFileVersion::V1 {
        features = drop_mixed_file_versions(features)?;
        if change
            .apply(features)?
            .is_enabled(Feature::MixedDataFileVersions)
        {
            return Err(Error::invalid_input(
                "Data files with the legacy version 0.1 cannot be written into a table with \
                 feature 'mixed_data_file_versions'. Write a newer file version",
            ));
        }
    }
    let Some(current) = current else {
        return Ok(());
    };
    let mut next = current.clone();
    next.feature_set = features;
    apply_feature_change(&mut next, change, Some((current, &[])), None)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{empty_manifest, fragment_with_deletion_path};
    use super::super::{FeatureSet, finalize_feature_flags};
    use super::*;
    use crate::format::*;
    use ConcreteFileVersion::{V1, V2_0, V2_2, V2_3};

    #[test]
    fn test_derived_manifests_keep_enabled_features() {
        let mut source = empty_manifest();
        source.activate_non_reusable_field_ids();
        let enabled = [
            Feature::NonReusableFieldIds,
            Feature::MixedDataFileVersions,
            Feature::InlineDeletions,
        ];
        source.feature_set = source
            .feature_set
            .with(&enabled)
            .and_then(|set| set.with(&[Feature::DeletionFiles]))
            .unwrap();
        let mut next =
            Manifest::new_from_previous(&source, source.schema.clone(), Default::default());
        finalize_feature_flags(&mut next, &[], false).unwrap();
        // Deletion files are part of every table, so their bit follows the content.
        assert_eq!(
            next.feature_set,
            FeatureSet::default().with(&enabled).unwrap()
        );
    }

    #[rstest::rstest]
    #[case::unused(&[], None)]
    #[case::used(&["a/b.bin"], Some("because the table uses it"))]
    fn test_disabling_is_refused_while_in_use(
        #[case] paths: &[&'static str],
        #[case] refusal: Option<&str>,
    ) {
        let mut current = empty_manifest();
        current.feature_set = current
            .feature_set
            .with(&[Feature::DeletionFilePaths])
            .unwrap();
        current.fragments = std::sync::Arc::new(
            paths
                .iter()
                .map(|path| fragment_with_deletion_path(Some(path)))
                .collect(),
        );
        let change = FeatureChange::parse(None, &[] as &[&str], &["deletion_file_paths"]).unwrap();
        let mut next = Manifest::new_from_previous(
            &current,
            current.schema.clone(),
            current.fragments.clone(),
        );
        let result = apply_feature_change(
            &mut next,
            &change,
            Some((&current, &[])),
            Some(current.version),
        );
        match refusal {
            None => {
                result.unwrap();
                assert!(!next.feature_set.is_enabled(Feature::DeletionFilePaths));
            }
            Some(message) => {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }));
                assert!(error.to_string().contains(message), "{error}");
            }
        }
    }

    #[rstest::rstest]
    #[case::permanent(&[Feature::StableRowIds], &[], &["stable_row_ids"], "cannot be disabled")]
    #[case::creation_only(&[], &["table_uuid"], &[], "only be enabled when a table is created")]
    fn test_changes_that_an_existing_table_refuses(
        #[case] enabled: &[Feature],
        #[case] enable: &[&str],
        #[case] disable: &[&str],
        #[case] message: &str,
    ) {
        let mut current = empty_manifest();
        current.feature_set = current.feature_set.with(enabled).unwrap();
        let mut next = current.clone();
        let change = FeatureChange::parse(None, enable, disable).unwrap();
        let error = apply_feature_change(
            &mut next,
            &change,
            Some((&current, &[])),
            Some(current.version),
        )
        .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }

    /// The schema metadata alone makes every later write managed.
    #[test]
    fn test_managed_blobs_is_in_use_while_the_schema_asks_for_it() {
        let mut current = empty_manifest();
        current.feature_set = current.feature_set.with(&[Feature::ManagedBlobs]).unwrap();
        current
            .schema
            .metadata
            .insert("lance.blob.managed".into(), "true".into());
        let change = FeatureChange::parse(None, &[] as &[&str], &["managed_blobs"]).unwrap();
        let disable = |current: &Manifest| {
            apply_feature_change(
                &mut current.clone(),
                &change,
                Some((current, &[])),
                Some(current.version),
            )
        };
        let error = disable(&current).unwrap_err();
        assert!(error.to_string().contains("managed_blobs"), "{error}");
        current.schema.metadata.clear();
        disable(&current).unwrap();
    }

    fn manifest_with_files(
        default: ConcreteFileVersion,
        files: &[ConcreteFileVersion],
    ) -> Manifest {
        let mut manifest = empty_manifest();
        manifest.data_storage_format = DataStorageFormat::new(default);
        manifest.fragments = std::sync::Arc::new(
            files
                .iter()
                .enumerate()
                .map(|(id, version)| {
                    let mut fragment = Fragment::new(id as u64);
                    let name = format!("{id}.lance");
                    fragment.files.push(DataFile::new(
                        name,
                        vec![0],
                        vec![0],
                        *version,
                        None,
                        None,
                    ));
                    fragment
                })
                .collect(),
        );
        manifest
    }

    #[rstest::rstest]
    #[case::raises_and_mixes(V2_0, &[V2_0], Ok(V2_2))]
    #[case::newer_version_is_kept(V2_3, &[V2_3], Ok(V2_3))]
    #[case::legacy_without_files(V1, &[], Ok(V2_2))]
    #[case::legacy_files(V1, &[V1], Err("legacy version 0.1"))]
    fn test_an_edition_raises_the_default_file_version(
        #[case] before: ConcreteFileVersion,
        #[case] files: &[ConcreteFileVersion],
        #[case] expected: std::result::Result<ConcreteFileVersion, &str>,
    ) {
        let mut manifest = manifest_with_files(before, files);
        let result = raise_default_file_version(&mut manifest, &Edition::ALL[0]);
        match expected {
            Ok(version) => {
                result.unwrap();
                assert_eq!(manifest.data_storage_format.lance_file_format(), version);
            }
            Err(message) => {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }));
                assert!(error.to_string().contains(message), "{error}");
                assert_eq!(manifest.data_storage_format.lance_file_format(), before);
            }
        }
    }
}
