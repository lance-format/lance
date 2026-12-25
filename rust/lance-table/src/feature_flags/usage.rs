// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Which features a table uses, and whether it may start or stop having one.

use lance_arrow::BLOB_META_KEY;
use lance_core::datatypes::first_decimal32_or_decimal64_field;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;

use super::{
    DisableRule, Edition, EnableRule, FEATURES_URL, Feature, FeatureChange, managed_blobs_enabled,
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
    let in_use = features_in_use(manifest, indices)?;
    let is_missing = |(feature, _): &&(Feature, &str)| !manifest.feature_set.is_enabled(*feature);
    let Some((_, operation)) = in_use.iter().find(is_missing) else {
        return Ok(());
    };
    // One object can need several features, so name everything that is missing.
    let features: Vec<_> = Feature::KNOWN
        .iter()
        .copied()
        .filter(|feature| in_use.iter().any(|(used, _)| used == feature))
        .collect();
    manifest.feature_set.ensure_enabled(&features, operation)
}

/// Enable what `manifest` uses and `current`, the version before it, already used. Older
/// releases could write such content without setting the flag.
pub fn enable_features_already_in_use(
    manifest: &mut Manifest,
    indices: &[IndexMetadata],
    current: &Manifest,
    current_indices: &[IndexMetadata],
) -> Result<()> {
    let is_missing = |feature: &Feature| !manifest.feature_set.is_enabled(*feature);
    let mut missing: Vec<_> = features_in_use(manifest, indices)?
        .into_iter()
        .map(|(feature, _)| feature)
        .filter(is_missing)
        .collect();
    if !missing.is_empty() {
        let before = features_in_use(current, current_indices)?;
        missing.retain(|feature| before.iter().any(|(used, _)| used == feature));
        manifest.feature_set = manifest.feature_set.with(&missing)?;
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
                let hint = if Edition::ALL
                    .iter()
                    .any(|e| e.features().any(|f| f == feature))
                {
                    format!("Keep it with enable=[\"{name}\"], or copy")
                } else {
                    "Copy".to_string()
                };
                return Err(Error::invalid_input(format!(
                    "Feature '{name}' cannot be disabled. {hint} the data into a new table \
                     without it"
                )));
            }
            if is_feature_in_use(current, indices, feature)? {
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

/// Give `manifest` the default data file version of `edition`, when it moves there from
/// edition `current`. Existing data files stay as they are.
///
/// Editions are a floor, so a move to a newer one keeps a newer file version. A table
/// with legacy blob columns stays below version 2.2, which cannot store them.
pub fn change_default_file_version(
    manifest: &mut Manifest,
    current: &Edition,
    edition: &Edition,
) -> Result<()> {
    let before = manifest.data_storage_format.lance_file_format();
    let after = edition.file_version();
    let is_older = |a: ConcreteFileVersion, b: ConcreteFileVersion| {
        a.to_data_file_numbers() < b.to_data_file_numbers()
    };
    let position = |edition: &Edition| Edition::ALL.iter().position(|e| e.name() == edition.name());
    let moves_back = position(edition) < position(current);
    if after == before || (is_older(after, before) && !moves_back) {
        return Ok(());
    }

    // Version 2.2 cannot store legacy blob columns, so writes that name no version would
    // start to fail.
    if before != ConcreteFileVersion::V1
        && !is_older(after, ConcreteFileVersion::V2_2)
        && manifest
            .schema
            .fields_pre_order()
            .any(|field| field.metadata.contains_key(BLOB_META_KEY))
    {
        return Ok(());
    }

    let refuse = |reason: String| {
        Err(Error::invalid_input(format!(
            "Cannot move this table to edition {}, which writes file version {after}: {reason}",
            edition.name()
        )))
    };
    if is_older(after, before) {
        if is_older(after, ConcreteFileVersion::V2_2)
            && manifest.schema.fields_pre_order().any(|f| f.is_blob_v2())
        {
            return refuse("its blob columns need file version 2.2".to_string());
        }
        if first_decimal32_or_decimal64_field(&manifest.schema).is_some() {
            return refuse("its decimal32 or decimal64 columns need file version 2.3".to_string());
        }
    }
    let allows_mixed = manifest
        .feature_set
        .is_enabled(Feature::MixedDataFileVersions);
    for file in manifest
        .fragments
        .iter()
        .flat_map(|frag| frag.referenced_lance_files())
    {
        let existing = file.file_version()?;
        if existing == ConcreteFileVersion::V1 {
            return refuse(
                "its data files have the legacy version 0.1, which cannot be mixed with others. \
                 Rewrite the table first"
                    .to_string(),
            );
        }
        if existing != after && !allows_mixed {
            return refuse(format!(
                "it has data files of version {existing}, and mixing versions needs feature \
                 mixed_data_file_versions. Move to edition 12 or later, or rewrite the table"
            ));
        }
    }
    manifest.data_storage_format = DataStorageFormat::new(after);
    Ok(())
}

/// Whether `change` would change the table whose latest version is `current`. Fails if
/// the table cannot move to the edition that it names.
///
/// ```
/// # use lance_table::feature_flags::{FeatureChange, changes_table};
/// # fn check(current: &lance_table::format::Manifest) -> lance_core::Result<()> {
/// let none: &[&str] = &[];
/// let change = FeatureChange::parse(Some("15"), none, none)?;
/// if changes_table(current, &change)? {
///     println!("{} is not at edition 15 yet", current.table_features());
/// }
/// # Ok(())
/// # }
/// ```
pub fn changes_table(current: &Manifest, change: &FeatureChange) -> Result<bool> {
    let mut next = current.clone();
    next.feature_set = change.apply(current.feature_set)?;
    if let Some(edition) = change.edition() {
        change_default_file_version(&mut next, current.table_features().edition(), edition)?;
    }
    Ok(next.table_features() != current.table_features())
}

/// Check that a write which replaces `current` could make `change`, without making it.
/// Writers call this before they write data; the commit checks again.
///
/// ```
/// # use lance_table::feature_flags::{FeatureChange, validate_feature_change};
/// # fn check(current: &lance_table::format::Manifest) -> lance_core::Result<()> {
/// let none: &[&str] = &[];
/// let change = FeatureChange::parse(None, &["stable_row_ids"], none)?;
/// // Row ids have to be assigned first, so an overwrite cannot enable them.
/// assert!(validate_feature_change(current, &change).is_err());
/// # Ok(())
/// # }
/// ```
pub fn validate_feature_change(current: &Manifest, change: &FeatureChange) -> Result<()> {
    apply_feature_change(&mut current.clone(), change, Some((current, &[])), None)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{empty_manifest, fragment_with_deletion_path};
    use super::super::{FeatureSet, finalize_feature_flags};
    use super::*;
    use crate::format::*;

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

    use ConcreteFileVersion::{V1, V2_0, V2_1, V2_2, V2_3};

    #[rstest::rstest]
    #[case::no_files(V2_0, &[], "6", Ok(V2_1))]
    #[case::same_version(V2_0, &[V2_0], "1", Ok(V2_0))]
    #[case::cannot_mix(V2_0, &[V2_0], "6", Err("Move to edition 12 or later, or rewrite"))]
    #[case::mixes(V2_0, &[V2_0], "12", Ok(V2_2))]
    #[case::newer_version_is_kept(V2_3, &[V2_3], "15", Ok(V2_3))]
    #[case::back_with_newer_files(V2_2, &[V2_2], "1", Err("has data files of version 2.2"))]
    #[case::back_without_files(V2_1, &[], "1", Ok(V2_0))]
    #[case::legacy_files(V1, &[V1], "12", Err("legacy version 0.1"))]
    fn test_moving_editions_changes_the_default_file_version(
        #[case] before: ConcreteFileVersion,
        #[case] files: &[ConcreteFileVersion],
        #[case] edition: &str,
        #[case] expected: std::result::Result<ConcreteFileVersion, &str>,
    ) {
        let mut manifest = manifest_with_files(before, files);
        let from = manifest.table_features().edition();
        let none: &[&str] = &[];
        let change = FeatureChange::parse(Some(edition), none, none).unwrap();
        manifest.feature_set = change.apply(manifest.feature_set).unwrap();
        let result =
            change_default_file_version(&mut manifest, from, Edition::from_name(edition).unwrap());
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
