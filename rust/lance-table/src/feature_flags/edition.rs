// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Editions: named presets of table features.

use std::fmt::{Display, Formatter};

use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;

use super::{EnableRule, FEATURES_URL, Feature, FeatureSet};

/// A named set of features and a default data file version for a table.
///
/// An edition is the minimum a table has: features can be added on top of it, but
/// the ones it includes cannot be left out. Tables do not record an edition, only
/// the features it stands for. A table that lacks one of them has no edition.
///
/// ```
/// use lance_table::feature_flags::{Edition, Feature};
///
/// let edition = Edition::from_name("17")?;
/// assert!(edition.features().contains(&Feature::InlineDeletions));
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct Edition {
    name: &'static str,
    features: &'static [Feature],
    file_version: ConcreteFileVersion,
}

impl Edition {
    /// Every edition, oldest first.
    ///
    /// They start at the first release that keeps the features a table has enabled.
    /// Older writers drop the ones that a version does not use, so each edition has
    /// [`Feature::PinnedFeatures`], which makes them refuse the table instead.
    pub const ALL: &'static [Self] = &[Self {
        name: "17",
        features: &[
            Feature::CoveredIndexMetadata,
            Feature::MixedDataFileVersions,
            Feature::FragmentReuseIndex,
            Feature::SpilledRowLineage,
            Feature::IndependentCoveringFields,
            Feature::ManagedBlobs,
            Feature::NonReusableFieldIds,
            Feature::ZoneWriteSeeds,
            Feature::ObjectMetadata,
            Feature::RowAddrIndices,
            Feature::InlineDeletions,
            Feature::LocalFragmentAliases,
            Feature::DeletionFilePaths,
            Feature::IndexMinorVersions,
            Feature::PinnedFeatures,
        ],
        file_version: ConcreteFileVersion::V2_2,
    }];

    /// The edition called `name`.
    pub fn from_name(name: &str) -> Result<&'static Self> {
        Self::ALL
            .iter()
            .find(|edition| edition.name == name)
            .ok_or_else(|| {
                let known: Vec<_> = Self::ALL.iter().map(|edition| edition.name).collect();
                Error::invalid_input(format!(
                    "Unknown edition '{name}'. This is Lance {}, which knows these editions: {}; \
                     see {FEATURES_URL}",
                    env!("CARGO_PKG_VERSION"),
                    known.join(", ")
                ))
            })
    }

    /// The oldest edition that has all of `features`. `None` if one of them is not part
    /// of any edition.
    ///
    /// ```
    /// use lance_table::feature_flags::{Edition, Feature};
    ///
    /// let edition = Edition::including(&[Feature::ObjectMetadata]).unwrap();
    /// assert_eq!(edition.name(), "17");
    /// assert!(Edition::including(&[Feature::StableRowIds]).is_none());
    /// ```
    pub fn including(features: &[Feature]) -> Option<&'static Self> {
        Self::ALL
            .iter()
            .find(|edition| features.iter().all(|f| edition.features.contains(f)))
    }

    /// The public name, such as `"17"`.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// The features that a table needs for this edition.
    pub const fn features(&self) -> &'static [Feature] {
        self.features
    }

    /// The data file version of new tables created with the edition.
    pub const fn file_version(&self) -> ConcreteFileVersion {
        self.file_version
    }
}

impl FeatureSet {
    /// The newest edition whose features are all enabled, if any.
    pub fn edition(&self) -> Option<&'static Edition> {
        Edition::ALL
            .iter()
            .rev()
            .find(|edition| edition.features.iter().all(|f| self.is_enabled(*f)))
    }

    /// The oldest Lance release that can read and write a table with these
    /// features, such as `"17.0"`. `None` when this build does not know, because
    /// the set has a feature that no release supports or that this build does not
    /// know.
    ///
    /// The data file version can require a newer release.
    pub fn min_lance_version(&self) -> Option<String> {
        if self.unknown_bits().next().is_some() {
            return None;
        }
        self.known()
            .try_fold(1, |oldest, feature| {
                Some(oldest.max(feature.min_lance_major()?))
            })
            .map(|major| format!("{major}.0"))
    }

    /// The names of the enabled features, with those of the edition. Leaves out the
    /// features that every table has.
    ///
    /// ```
    /// use lance_table::feature_flags::{Feature, FeatureChange, FeatureSet};
    ///
    /// let change = FeatureChange::enabling([Feature::ObjectMetadata]);
    /// let features = change.apply(FeatureSet::default())?;
    /// assert_eq!(features.names().collect::<Vec<_>>(), ["object_metadata"]);
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.beyond_baseline().map(Feature::name)
    }

    fn beyond_baseline(&self) -> impl Iterator<Item = Feature> + '_ {
        self.known()
            .filter(|f| !f.is_baseline() && *f != Feature::UseV2FormatDeprecated)
    }

    fn unknown_bits(&self) -> impl Iterator<Item = u32> + '_ {
        (Feature::KNOWN.len() as u32..u64::BITS)
            .filter(|bit| (self.reader | self.writer) & (1 << bit) != 0)
    }
}

/// The edition and the features on top of it, such as `17 +stable_row_ids`. Leaves out
/// the features that every table has.
impl Display for FeatureSet {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let edition = self.edition();
        f.write_str(edition.map_or("no edition", Edition::name))?;
        let in_edition =
            |feature: &Feature| edition.is_some_and(|edition| edition.features.contains(feature));
        for feature in self.beyond_baseline().filter(|f| !in_edition(f)) {
            write!(f, " +{}", feature.name())?;
        }
        for bit in self.unknown_bits() {
            write!(f, " +unknown bit {bit}")?;
        }
        Ok(())
    }
}

fn parse_names(names: &[impl AsRef<str>]) -> Result<Vec<Feature>> {
    names
        .iter()
        .map(|name| Feature::from_name(name.as_ref()))
        .collect()
}

/// A user's request to change the features of a table.
///
/// ```
/// use lance_table::feature_flags::FeatureChange;
///
/// let change = FeatureChange::parse(Some("17"), &["stable_row_ids"], &[] as &[&str])?;
/// assert!(!change.is_empty());
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FeatureChange {
    edition: Option<&'static Edition>,
    enable: Vec<Feature>,
    disable: Vec<Feature>,
}

impl FeatureChange {
    /// Parse the names a user gave, refusing features that cannot be chosen.
    ///
    /// Also enables [`Feature::PinnedFeatures`] with a feature that older writers would
    /// drop, unless the user disables it.
    pub fn parse(
        edition: Option<&str>,
        enable: &[impl AsRef<str>],
        disable: &[impl AsRef<str>],
    ) -> Result<Self> {
        let mut enable = parse_names(enable)?;
        let disable = parse_names(disable)?;
        for feature in enable.iter().chain(&disable) {
            if feature.enable_rule() == EnableRule::NotSelectable {
                return Err(Error::invalid_input(format!(
                    "Feature '{}' cannot be enabled or disabled directly; see {FEATURES_URL}",
                    feature.name()
                )));
            }
        }
        if let Some(feature) = enable.iter().find(|feature| disable.contains(feature)) {
            return Err(Error::invalid_input(format!(
                "Feature '{}' is both enabled and disabled",
                feature.name()
            )));
        }
        let pinned = Feature::PinnedFeatures;
        if enable.iter().any(|f| f.is_dropped_by_older_writers())
            && !enable.contains(&pinned)
            && !disable.contains(&pinned)
        {
            enable.push(pinned);
        }
        Ok(Self {
            edition: edition.map(Edition::from_name).transpose()?,
            enable,
            disable,
        })
    }

    /// Enable `features` and change nothing else. Unlike [`Self::parse`], this does not add
    /// [`Feature::PinnedFeatures`].
    ///
    /// ```
    /// use lance_table::feature_flags::{Feature, FeatureChange, FeatureSet};
    ///
    /// let change = FeatureChange::enabling([Feature::ObjectMetadata]);
    /// let features = change.apply(FeatureSet::default())?;
    /// assert_eq!(features.to_string(), "no edition +object_metadata");
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn enabling(features: impl IntoIterator<Item = Feature>) -> Self {
        Self {
            enable: features.into_iter().collect(),
            ..Default::default()
        }
    }

    /// Whether the request asks for nothing.
    pub fn is_empty(&self) -> bool {
        self == &Self::default()
    }

    /// The edition named in the request.
    pub fn edition(&self) -> Option<&'static Edition> {
        self.edition
    }

    /// The set this change turns `current` into. Whether the table's content
    /// allows it is checked separately, when the change is committed.
    ///
    /// Some features bring others along: `stable_row_ids` brings `row_addr_indices`,
    /// which most new indexes on such a table need, and that brings
    /// `index_minor_versions`.
    pub fn apply(&self, current: FeatureSet) -> Result<FeatureSet> {
        let mut enable = self.enable.clone();
        enable.extend(self.edition.iter().flat_map(|edition| edition.features));
        let mut next = 0;
        while let Some(feature) = enable.get(next).copied() {
            enable.extend(feature.requires().iter().chain(feature.brings()));
            next += 1;
        }
        let edition = self.edition.or(current.edition());
        for feature in &self.disable {
            if feature.is_baseline() {
                return Err(Error::invalid_input(format!(
                    "Feature '{}' is part of every table and cannot be disabled",
                    feature.name()
                )));
            }
            if let Some(edition) = edition.filter(|edition| edition.features.contains(feature)) {
                return Err(Error::invalid_input(format!(
                    "Feature '{}' is part of edition {}, so it cannot be disabled",
                    feature.name(),
                    edition.name
                )));
            }
            let is_kept = |f: &Feature| !self.disable.contains(f);
            if let Some(dependent) = current.known().chain(enable.iter().copied()).find(|f| {
                is_kept(f) && (f.requires().contains(feature) || f.brings().contains(feature))
            }) {
                return Err(Error::invalid_input(format!(
                    "Feature '{}' cannot be disabled because feature '{}' requires it",
                    feature.name(),
                    dependent.name()
                )));
            }
        }
        // The baseline is recorded only while in use.
        enable.retain(|feature| !feature.is_baseline());
        current.without(&self.disable)?.with(&enable)
    }
}

#[cfg(test)]
mod tests {
    use super::super::DisableRule;
    use super::*;
    use rstest::rstest;

    fn set(edition: Option<&str>, extras: &[&str]) -> FeatureSet {
        FeatureChange::parse(edition, extras, &[] as &[&str])
            .unwrap()
            .apply(FeatureSet::default())
            .unwrap()
    }

    #[rstest]
    #[case::empty(None, &[], "no edition", Some("1.0"))]
    #[case::edition(Some("17"), &[], "17", Some("17.0"))]
    #[case::extra(Some("17"), &["stable_row_ids"], "17 +stable_row_ids", Some("17.0"))]
    #[case::stable_row_ids(
        None,
        &["stable_row_ids"],
        "no edition +stable_row_ids +row_addr_indices +index_minor_versions",
        Some("16.0")
    )]
    #[case::pins(
        None,
        &["inline_deletions"],
        "no edition +inline_deletions +pinned_features",
        Some("17.0")
    )]
    #[case::kept_by_older_writers(
        None,
        &["mixed_data_file_versions"],
        "no edition +mixed_data_file_versions",
        Some("12.0")
    )]
    fn test_display_is_relative_to_the_edition(
        #[case] edition: Option<&str>,
        #[case] extras: &[&str],
        #[case] display: &str,
        #[case] min_lance: Option<&str>,
    ) {
        let features = set(edition, extras);
        assert_eq!(features.to_string(), display);
        assert_eq!(features.min_lance_version().as_deref(), min_lance);
    }

    #[test]
    fn test_unknown_bits_are_shown_and_have_no_minimum_version() {
        let features = FeatureSet {
            reader: 0,
            writer: 1 << 40,
        };
        assert_eq!(features.to_string(), "no edition +unknown bit 40");
        assert_eq!(features.min_lance_version(), None);
    }

    /// Without the pin, one write from an older release could undo the edition.
    #[test]
    fn test_editions_are_pinned_and_name_their_minimum_version() {
        for edition in Edition::ALL {
            assert!(edition.features.contains(&Feature::PinnedFeatures));
            assert_eq!(
                set(Some(edition.name), &[]).min_lance_version(),
                Some(format!("{}.0", edition.name))
            );
            for feature in edition.features {
                assert_ne!(feature.enable_rule(), EnableRule::NotSelectable);
            }
        }
    }

    /// Someone whose older clients never write can leave the pin out.
    #[test]
    fn test_pin_can_be_left_out_of_a_single_feature() {
        let none: &[&str] = &[];
        let unpinned =
            FeatureChange::parse(None, &["inline_deletions"], &["pinned_features"]).unwrap();
        let features = unpinned.apply(FeatureSet::default()).unwrap();
        assert_eq!(features.to_string(), "no edition +inline_deletions");
        // An operation that uses the feature at once does not pin either.
        let used = FeatureChange::enabling([Feature::InlineDeletions]);
        assert_eq!(used.apply(FeatureSet::default()).unwrap(), features);

        let edition = FeatureChange::parse(Some("17"), none, &["pinned_features"]).unwrap();
        let error = edition.apply(FeatureSet::default()).unwrap_err();
        assert!(error.to_string().contains("part of edition 17"), "{error}");
    }

    #[test]
    fn test_moving_to_an_edition_keeps_added_features() {
        let none: &[&str] = &[];
        let change = FeatureChange::parse(Some("17"), none, none).unwrap();
        let moved = change.apply(set(None, &["stable_row_ids"])).unwrap();
        assert_eq!(moved.to_string(), "17 +stable_row_ids");
    }

    /// Tables from before editions can have stable row IDs without the features that
    /// enabling them brings now.
    #[test]
    fn test_older_stable_row_id_tables_can_catch_up() {
        let old = FeatureSet::default()
            .with(&[Feature::StableRowIds])
            .unwrap();
        for feature in [Feature::StableRowIds, Feature::RowAddrIndices] {
            let change = FeatureChange::enabling([feature]);
            assert_eq!(change.apply(old).unwrap(), set(None, &["stable_row_ids"]));
        }
    }

    #[rstest]
    #[case::stored("independent_covering_fields", "covered_index_metadata")]
    #[case::brought("stable_row_ids", "row_addr_indices")]
    fn test_a_required_feature_cannot_be_disabled(#[case] dependent: &str, #[case] required: &str) {
        let refusal = format!("feature '{dependent}' requires it");
        let enabled = set(None, &[dependent]);
        assert!(enabled.is_enabled(Feature::from_name(required).unwrap()));
        let later = FeatureChange::parse(None, &[] as &[&str], &[required]).unwrap();
        let together = FeatureChange::parse(None, &[dependent], &[required]).unwrap();
        for (change, current) in [(later, enabled), (together, FeatureSet::default())] {
            let error = change.apply(current).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(&refusal), "{error}");
        }
    }

    #[rstest]
    #[case::baseline(None, "deletion_files", "part of every table")]
    #[case::in_edition(Some("17"), "inline_deletions", "part of edition 17")]
    fn test_features_of_the_edition_cannot_be_disabled(
        #[case] edition: Option<&str>,
        #[case] feature: &str,
        #[case] message: &str,
    ) {
        let change = FeatureChange::parse(None, &[] as &[&str], &[feature]).unwrap();
        let error = change.apply(set(edition, &[])).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[rstest]
    #[case::unknown_edition(Some("13"), &[], &[], "Unknown edition '13'")]
    #[case::unknown_feature(None, &["row_lineage_v2"], &[], "Unknown feature 'row_lineage_v2'")]
    #[case::reserved(None, &["fragment_tree"], &[], "cannot be enabled")]
    #[case::contradiction(None, &["stable_row_ids"], &["stable_row_ids"], "both enabled and")]
    fn test_parse_refuses(
        #[case] edition: Option<&str>,
        #[case] enable: &[&str],
        #[case] disable: &[&str],
        #[case] message: &str,
    ) {
        let error = FeatureChange::parse(edition, enable, disable).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn feature_reference_matches_the_registry() {
        let page = include_str!("../../../../docs/src/format/features.md");
        for feature in Feature::KNOWN {
            let edition = Edition::including(&[*feature]);
            let enable = match feature.enable_rule() {
                _ if feature.is_baseline() => "always",
                EnableRule::Metadata => "yes",
                EnableRule::Migration => "migration",
                EnableRule::AtCreation => "at creation",
                EnableRule::NotSelectable => "no",
            };
            let disable = match feature.disable_rule() {
                _ if matches!(enable, "always" | "no") => "—",
                DisableRule::WhenUnused => "when unused",
                DisableRule::WhenUnusedInHistory => "when no retained version uses it",
                DisableRule::Never => "never",
            };
            let lance = feature
                .min_lance_major()
                .map_or("—".to_string(), |major| major.to_string());
            let row = format!(
                "| `{}` | {} |{} | {enable} | {disable} | {lance} | ",
                feature.name(),
                *feature as u32,
                edition.map_or(String::new(), |e| format!(" {}", e.name)),
            );
            assert!(
                page.contains(&row),
                "docs/src/format/features.md lacks: {row}"
            );
        }
    }
}
