// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Editions: named presets of table features.

use std::fmt::{Display, Formatter};
use std::ops::Deref;

use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;

use super::{EnableRule, FEATURES_URL, Feature, FeatureSet};

/// A named set of features and a default data file version for a table.
///
/// An edition is the minimum a table has: features can be added on top of it, but
/// the ones it includes cannot be left out. Tables do not record an edition, only
/// the features it stands for.
///
/// ```
/// use lance_table::feature_flags::{Edition, Feature};
///
/// let edition = Edition::from_name("15")?;
/// assert!(edition.features().any(|feature| feature == Feature::InlineDeletions));
/// // Editions build on each other.
/// assert!(edition.features().any(|feature| feature == Feature::DeletionFiles));
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct Edition {
    name: &'static str,
    /// The features this edition has and the one before it does not.
    pub(super) adds: &'static [Feature],
    file_version: ConcreteFileVersion,
    min_lance_major: u32,
}

impl Edition {
    /// Every edition, oldest first.
    pub const ALL: &'static [Self] = &[
        Self {
            name: "1",
            adds: &[
                Feature::DeletionFiles,
                Feature::TableConfig,
                Feature::BasePaths,
            ],
            file_version: ConcreteFileVersion::V2_0,
            min_lance_major: 1,
        },
        Self {
            name: "6",
            adds: &[],
            file_version: ConcreteFileVersion::V2_1,
            min_lance_major: 6,
        },
        Self {
            name: "12",
            adds: &[
                Feature::CoveredIndexMetadata,
                Feature::MixedDataFileVersions,
            ],
            file_version: ConcreteFileVersion::V2_2,
            min_lance_major: 12,
        },
        Self {
            name: "15",
            adds: &[
                Feature::InlineDeletions,
                Feature::ObjectMetadata,
                Feature::ManagedBlobs,
                Feature::ZoneWriteSeeds,
                Feature::FragmentReuseIndex,
                Feature::SpilledRowLineage,
                Feature::RowAddrIndices,
                Feature::IndependentCoveringFields,
            ],
            file_version: ConcreteFileVersion::V2_2,
            min_lance_major: 15,
        },
        Self {
            name: "16",
            adds: &[
                Feature::DeletionFilePaths,
                Feature::LocalFragmentAliases,
                Feature::IndexMinorVersions,
                Feature::NonReusableFieldIds,
            ],
            file_version: ConcreteFileVersion::V2_2,
            min_lance_major: 16,
        },
    ];

    /// The edition whose features every table has. It never moves, so that a new
    /// release does not change what an existing table may use.
    pub(crate) const BASELINE: &'static Self = &Self::ALL[0];

    /// The edition of new tables that do not name one.
    ///
    /// A stable release at least three months old must be able to read it, so
    /// changing it is a breaking change.
    pub const DEFAULT: &'static Self = &Self::ALL[2];

    /// The edition called `name`.
    pub fn from_name(name: &str) -> Result<&'static Self> {
        Self::ALL
            .iter()
            .find(|edition| edition.name == name)
            .ok_or_else(|| {
                let known: Vec<_> = Self::ALL.iter().map(|edition| edition.name).collect();
                Error::invalid_input(format!(
                    "Unknown edition '{name}'. This is Lance {}, which knows editions {}; see {FEATURES_URL}",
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
    /// assert_eq!(edition.name(), "15");
    /// assert!(Edition::including(&[Feature::StableRowIds]).is_none());
    /// ```
    pub fn including(features: &[Feature]) -> Option<&'static Self> {
        Self::ALL.iter().find(|edition| {
            features
                .iter()
                .all(|feature| edition.features().any(|f| f == *feature))
        })
    }

    /// The public name, such as `"15"`.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Every feature of the edition, including those of the editions before it.
    pub fn features(&self) -> impl Iterator<Item = Feature> + '_ {
        Self::ALL
            .iter()
            .take_while(|edition| edition.min_lance_major <= self.min_lance_major)
            .flat_map(|edition| edition.adds.iter().copied())
    }

    /// The data file version of new tables created with the edition.
    pub const fn file_version(&self) -> ConcreteFileVersion {
        self.file_version
    }

    /// The newest edition that a table with these features and this default data file
    /// version includes.
    ///
    /// The file version only matters between editions with the same features: editions 1
    /// and 6.
    fn nearest(features: &FeatureSet, file_version: ConcreteFileVersion) -> &'static Self {
        Self::ALL
            .iter()
            .rev()
            .filter(|edition| {
                !edition.adds.is_empty()
                    || !matches!(
                        file_version,
                        ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0
                    )
            })
            .find(|edition| edition.features().all(|f| features.is_enabled(f)))
            .unwrap_or(Self::BASELINE)
    }
}

/// What a table has enabled, shown relative to the nearest edition, such as
/// `15 +stable_row_ids`.
///
/// Holds the default data file version too, because some editions differ in nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableFeatures {
    enabled: FeatureSet,
    file_version: ConcreteFileVersion,
}

impl TableFeatures {
    pub(crate) fn new(enabled: FeatureSet, file_version: ConcreteFileVersion) -> Self {
        Self {
            enabled,
            file_version,
        }
    }

    /// The newest edition the table includes.
    pub fn edition(&self) -> &'static Edition {
        Edition::nearest(&self.enabled, self.file_version)
    }

    /// The oldest Lance release that can read and write a table with these
    /// features, such as `"15.0"`. `None` when this build does not know, because
    /// the set has a feature that no release supports or that this build does not
    /// know.
    ///
    /// The data file version can require a newer release.
    pub fn min_lance_version(&self) -> Option<String> {
        if self.enabled.unknown_bits().next().is_some() {
            return None;
        }
        self.known()
            .try_fold(self.edition().min_lance_major, |oldest, feature| {
                Some(oldest.max(feature.min_lance_major()?))
            })
            .map(|major| format!("{major}.0"))
    }
}

impl Deref for TableFeatures {
    type Target = FeatureSet;

    fn deref(&self) -> &FeatureSet {
        &self.enabled
    }
}

impl Display for TableFeatures {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let edition = self.edition();
        f.write_str(edition.name)?;
        for feature in self.enabled.extras(edition) {
            write!(f, " +{}", feature.name())?;
        }
        for bit in self.enabled.unknown_bits() {
            write!(f, " +unknown bit {bit}")?;
        }
        Ok(())
    }
}

impl FeatureSet {
    /// The features on top of `edition`.
    fn extras(&self, edition: &'static Edition) -> impl Iterator<Item = Feature> + '_ {
        self.known().filter(move |feature| {
            *feature != Feature::UseV2FormatDeprecated
                && !edition.features().any(|included| included == *feature)
        })
    }

    fn unknown_bits(&self) -> impl Iterator<Item = u32> + '_ {
        (Feature::KNOWN.len() as u32..u64::BITS)
            .filter(|bit| (self.reader | self.writer) & (1 << bit) != 0)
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
/// let change = FeatureChange::parse(Some("15"), &["stable_row_ids"], &[] as &[&str])?;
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
    /// Whether a new table with these features stores Blob v2 values in managed files
    /// unless its schema says otherwise. An edition that a user names says what the table
    /// has; without one, new tables keep the storage they always had.
    ///
    /// ```
    /// use lance_table::feature_flags::FeatureChange;
    ///
    /// assert!(FeatureChange::default().manages_new_blobs()?);
    /// let named = FeatureChange::parse(Some("12"), &[] as &[&str], &[] as &[&str])?;
    /// assert!(!named.manages_new_blobs()?);
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn manages_new_blobs(&self) -> Result<bool> {
        Ok(self.edition().is_none()
            || self
                .apply(FeatureSet::default())?
                .is_enabled(Feature::ManagedBlobs))
    }

    /// Parse the names a user gave, refusing features that cannot be chosen.
    pub fn parse(
        edition: Option<&str>,
        enable: &[impl AsRef<str>],
        disable: &[impl AsRef<str>],
    ) -> Result<Self> {
        let enable = parse_names(enable)?;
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
        Ok(Self {
            edition: edition.map(Edition::from_name).transpose()?,
            enable,
            disable,
        })
    }

    /// Enable `features` and change nothing else.
    pub fn enabling(features: impl IntoIterator<Item = Feature>) -> Self {
        Self {
            enable: features.into_iter().collect(),
            ..Default::default()
        }
    }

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
    /// Naming an edition replaces the features of the current one and keeps the
    /// features added on top of it, so an older edition is how a table drops the
    /// features of a newer one.
    ///
    /// Enabling stable row IDs also enables `row_addr_indices`, which scalar indexes on
    /// such a table need, unless the request disables it. Tables that got stable row IDs
    /// without it stay that way until asked.
    pub fn apply(&self, current: FeatureSet) -> Result<FeatureSet> {
        // Editions with the same features need not be told apart here.
        let mut floor = Edition::nearest(&current, ConcreteFileVersion::V2_0);
        let mut wanted: Vec<Feature> = current.extras(floor).collect();
        if let Some(edition) = self.edition {
            floor = edition;
        }
        wanted.extend(floor.features());
        wanted.extend(&self.enable);
        if wanted.contains(&Feature::StableRowIds)
            && (!current.is_enabled(Feature::StableRowIds)
                || current.is_enabled(Feature::RowAddrIndices))
        {
            wanted.push(Feature::RowAddrIndices);
        }
        for feature in &self.disable {
            if feature.is_baseline() {
                return Err(Error::invalid_input(format!(
                    "Feature '{}' is part of every table and cannot be disabled",
                    feature.name()
                )));
            }
            if floor.features().any(|included| included == *feature) {
                return Err(Error::invalid_input(format!(
                    "Feature '{}' is part of edition {}. To drop it, move the table to an older edition",
                    feature.name(),
                    floor.name
                )));
            }
            wanted.retain(|kept| kept != feature);
            if let Some(dependent) = wanted.iter().find(|f| f.requires().contains(feature)) {
                return Err(Error::invalid_input(format!(
                    "Feature '{}' cannot be disabled because feature '{}' requires it",
                    feature.name(),
                    dependent.name()
                )));
            }
        }
        let required: Vec<_> = wanted.iter().flat_map(|f| f.requires()).copied().collect();
        wanted.extend(required);
        // The baseline is recorded only while in use.
        wanted.retain(|feature| !feature.is_baseline());
        let dropped: Vec<_> = current
            .known()
            .filter(|feature| !feature.is_derived() && !wanted.contains(feature))
            .collect();
        // One step, since a feature and the one it requires can be dropped together.
        current.without(&dropped)?.with(&wanted)
    }
}

#[cfg(test)]
mod tests {
    use super::super::DisableRule;
    use super::*;
    use rstest::rstest;

    fn set(edition: &str, extras: &[&str]) -> FeatureSet {
        FeatureChange::parse(Some(edition), extras, &[] as &[&str])
            .unwrap()
            .apply(FeatureSet::default())
            .unwrap()
    }

    fn shown(set: FeatureSet) -> TableFeatures {
        TableFeatures::new(set, ConcreteFileVersion::V2_2)
    }

    #[rstest]
    #[case::oldest(ConcreteFileVersion::V2_0, "1", "1.0")]
    #[case::newer_files(ConcreteFileVersion::V2_1, "6", "6.0")]
    #[case::newest_files(ConcreteFileVersion::V2_2, "6", "6.0")]
    fn test_file_version_tells_editions_with_the_same_features_apart(
        #[case] file_version: ConcreteFileVersion,
        #[case] edition: &str,
        #[case] min_lance: &str,
    ) {
        let features = TableFeatures::new(FeatureSet::default(), file_version);
        assert_eq!(features.to_string(), edition);
        assert_eq!(features.min_lance_version().as_deref(), Some(min_lance));
    }

    #[rstest]
    #[case::empty("12", &[], "12", Some("12.0"))]
    #[case::newer("15", &[], "15", Some("15.0"))]
    #[case::extra("15", &["stable_row_ids"], "15 +stable_row_ids", Some("15.0"))]
    #[case::newer_extra("12", &["pinned_features"], "12 +pinned_features", Some("17.0"))]
    #[case::stable_row_ids(
        "12",
        &["stable_row_ids"],
        "12 +stable_row_ids +row_addr_indices",
        Some("15.0")
    )]
    #[case::partial("12", &["inline_deletions"], "12 +inline_deletions", Some("15.0"))]
    fn test_display_is_relative_to_nearest_edition(
        #[case] edition: &str,
        #[case] extras: &[&str],
        #[case] display: &str,
        #[case] min_lance: Option<&str>,
    ) {
        let features = shown(set(edition, extras));
        assert_eq!(features.to_string(), display);
        assert_eq!(features.min_lance_version().as_deref(), min_lance);
    }

    #[test]
    fn test_unknown_bits_are_shown_and_have_no_minimum_version() {
        let features = shown(FeatureSet {
            reader: 0,
            writer: 1 << 40,
        });
        assert_eq!(features.to_string(), "6 +unknown bit 40");
        assert_eq!(features.min_lance_version(), None);
    }

    /// No edition may need a newer release than it says, except through a
    /// baseline feature, which only counts once a table uses it.
    #[test]
    fn test_editions_need_no_more_than_their_minimum_version() {
        for edition in Edition::ALL {
            for feature in edition.features().filter(|f| !f.is_baseline()) {
                assert!(
                    feature.min_lance_major().unwrap() <= edition.min_lance_major,
                    "edition {} includes {}",
                    edition.name,
                    feature.name()
                );
                assert_ne!(feature.enable_rule(), EnableRule::NotSelectable);
            }
        }
    }

    #[test]
    fn test_moving_editions_keeps_added_features() {
        let to = |edition| FeatureChange::parse(Some(edition), &[] as &[&str], &[] as &[&str]);
        let newer = to("15").unwrap().apply(set("12", &["stable_row_ids"]));
        assert_eq!(shown(newer.unwrap()).to_string(), "15 +stable_row_ids");
        let older = to("12").unwrap().apply(set("15", &["stable_row_ids"]));
        assert_eq!(
            shown(older.unwrap()).to_string(),
            "12 +stable_row_ids +row_addr_indices"
        );
        // An added feature keeps what it requires.
        let covering = set("12", &["independent_covering_fields"]);
        let oldest = to("1").unwrap().apply(covering).unwrap();
        assert!(oldest.is_enabled(Feature::IndependentCoveringFields));
        assert!(oldest.is_enabled(Feature::CoveredIndexMetadata));
        assert!(!oldest.is_enabled(Feature::MixedDataFileVersions));
    }

    /// Tables from before editions can have stable row IDs without `row_addr_indices`.
    #[test]
    fn test_older_stable_row_id_tables_do_not_gain_row_addr_indices() {
        let old = FeatureSet::default()
            .with(&[Feature::StableRowIds])
            .unwrap();
        let change = FeatureChange::parse(Some("12"), &[] as &[&str], &[] as &[&str]).unwrap();
        let moved = change.apply(old).unwrap();
        assert!(!moved.is_enabled(Feature::RowAddrIndices));
        assert_eq!(shown(moved).to_string(), "12 +stable_row_ids");
    }

    #[test]
    fn test_a_required_feature_cannot_be_disabled() {
        let covering = set("1", &["independent_covering_fields"]);
        let change =
            FeatureChange::parse(None, &[] as &[&str], &["covered_index_metadata"]).unwrap();
        let error = change.apply(covering).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("feature 'independent_covering_fields' requires it"),
            "{error}"
        );
    }

    #[rstest]
    #[case::baseline("12", "deletion_files", "part of every table")]
    #[case::in_edition("15", "inline_deletions", "part of edition 15")]
    fn test_features_of_the_edition_cannot_be_disabled(
        #[case] edition: &str,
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
            let edition = Edition::ALL.iter().find(|e| e.adds.contains(feature));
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
