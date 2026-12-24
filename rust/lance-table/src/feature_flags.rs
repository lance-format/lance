// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Feature flags

use std::collections::{BTreeMap, HashMap};

use crate::format::index_seed::ROWS_PER_ZONE_DEFAULT;
use crate::format::{IndexMetadata, Manifest, WriterVersion};
use crate::system_index::frag_reuse::metadata::has_frag_reuse_with_stable_row_ids;
use lance_core::{
    Error, Result,
    datatypes::{Schema, first_decimal32_or_decimal64_field},
};
use lance_file::version::ConcreteFileVersion;

mod edition;
mod feature;

pub use edition::{Edition, FeatureChange};
pub use feature::{DisableRule, EnableRule, Feature, FeatureSet, describe_feature_flags};
#[cfg(any(test, feature = "test-util"))]
pub mod test_util;

/// Lists every feature, what it does and which releases support it.
pub const FEATURES_URL: &str = "https://lance.org/format/features";

/// Mask of [`Feature::DeletionFiles`].
#[deprecated(since = "17.0.0", note = "use Feature::DeletionFiles instead")]
pub const FLAG_DELETION_FILES: u64 = Feature::DeletionFiles.mask();
/// Mask of [`Feature::StableRowIds`].
#[deprecated(since = "17.0.0", note = "use Feature::StableRowIds instead")]
pub const FLAG_STABLE_ROW_IDS: u64 = Feature::StableRowIds.mask();
/// Mask of [`Feature::UseV2FormatDeprecated`].
#[deprecated(since = "17.0.0", note = "use Feature::UseV2FormatDeprecated instead")]
pub const FLAG_USE_V2_FORMAT_DEPRECATED: u64 = Feature::UseV2FormatDeprecated.mask();
/// Mask of [`Feature::TableConfig`].
#[deprecated(since = "17.0.0", note = "use Feature::TableConfig instead")]
pub const FLAG_TABLE_CONFIG: u64 = Feature::TableConfig.mask();
/// Mask of [`Feature::BasePaths`].
#[deprecated(since = "17.0.0", note = "use Feature::BasePaths instead")]
pub const FLAG_BASE_PATHS: u64 = Feature::BasePaths.mask();
/// Mask of [`Feature::DisableTransactionFile`].
#[deprecated(since = "17.0.0", note = "use Feature::DisableTransactionFile instead")]
pub const FLAG_DISABLE_TRANSACTION_FILE: u64 = Feature::DisableTransactionFile.mask();
/// Mask of [`Feature::UnstableDataOverlayFiles`].
#[deprecated(
    since = "17.0.0",
    note = "use Feature::UnstableDataOverlayFiles instead"
)]
pub const FLAG_UNSTABLE_DATA_OVERLAY_FILES: u64 = Feature::UnstableDataOverlayFiles.mask();
/// Mask of [`Feature::CoveredIndexMetadata`].
#[deprecated(since = "17.0.0", note = "use Feature::CoveredIndexMetadata instead")]
pub const FLAG_COVERED_INDEX_METADATA: u64 = Feature::CoveredIndexMetadata.mask();
/// Mask of [`Feature::MixedDataFileVersions`].
#[deprecated(since = "17.0.0", note = "use Feature::MixedDataFileVersions instead")]
pub const FLAG_MIXED_DATA_FILE_VERSIONS: u64 = Feature::MixedDataFileVersions.mask();
/// Mask of [`Feature::FragReuseWithStableRowIds`].
#[deprecated(
    since = "17.0.0",
    note = "use Feature::FragReuseWithStableRowIds instead"
)]
pub const FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS: u64 = Feature::FragReuseWithStableRowIds.mask();
/// Mask of [`Feature::FragmentReuseIndex`].
#[deprecated(since = "17.0.0", note = "use Feature::FragmentReuseIndex instead")]
pub const FLAG_FRAGMENT_REUSE_INDEX: u64 = Feature::FragmentReuseIndex.mask();
/// Mask of [`Feature::SpilledRowLineage`].
#[deprecated(since = "17.0.0", note = "use Feature::SpilledRowLineage instead")]
pub const FLAG_SPILLED_ROW_LINEAGE: u64 = Feature::SpilledRowLineage.mask();
/// Deprecated name for [`FLAG_SPILLED_ROW_LINEAGE`].
#[deprecated(since = "14.0.0", note = "use Feature::SpilledRowLineage instead")]
pub const FLAG_UNSTABLE_SPILLED_ROW_LINEAGE: u64 = Feature::SpilledRowLineage.mask();
/// Mask of [`Feature::FragmentTree`].
#[deprecated(since = "17.0.0", note = "use Feature::FragmentTree instead")]
pub const FLAG_FRAGMENT_TREE: u64 = Feature::FragmentTree.mask();
/// Mask of [`Feature::IndependentCoveringFields`].
#[deprecated(
    since = "17.0.0",
    note = "use Feature::IndependentCoveringFields instead"
)]
pub const FLAG_INDEPENDENT_COVERING_FIELDS: u64 = Feature::IndependentCoveringFields.mask();
/// Mask of [`Feature::ManagedBlobs`].
#[deprecated(since = "17.0.0", note = "use Feature::ManagedBlobs instead")]
pub const FLAG_MANAGED_BLOBS: u64 = Feature::ManagedBlobs.mask();

/// Schema metadata controlling Managed blob storage for Blob v2 writes and compaction.
/// Newly created v2.2+ tables containing Blob v2 fields set this to `"true"` by
/// default unless `"false"` is explicitly supplied. On existing tables, absent or
/// `"false"` keeps Packed/Dedicated sidecars, while committing `"true"` immediately
/// activates [`FLAG_MANAGED_BLOBS`], even without new blob files.
pub const MANAGED_BLOBS_META_KEY: &str = "lance.blob.managed";

/// Mask of [`Feature::NonReusableFieldIds`].
#[deprecated(since = "17.0.0", note = "use Feature::NonReusableFieldIds instead")]
pub const FLAG_NON_REUSABLE_FIELD_IDS: u64 = Feature::NonReusableFieldIds.mask();
/// Mask of [`Feature::ZoneWriteSeeds`].
#[deprecated(since = "17.0.0", note = "use Feature::ZoneWriteSeeds instead")]
pub const FLAG_ZONE_WRITE_SEEDS: u64 = Feature::ZoneWriteSeeds.mask();

/// Dataset config key that opts a table into version 1 zone write seeds
/// ([`FLAG_ZONE_WRITE_SEEDS`]).
///
/// Valid values are `"0"` and `"1"`. When absent or `"0"`, writers continue to
/// emit version 0 zone write seeds without setting [`FLAG_ZONE_WRITE_SEEDS`],
/// keeping the table readable and writable by Lance `< 15`. A commit that
/// itself writes this key as `"1"` atomically activates
/// [`FLAG_ZONE_WRITE_SEEDS`] in both feature flag words; an inherited `"1"`
/// alone does not, because a writer that did not know the flag could have
/// stored it. Once activated, the capability is sticky and later writes emit
/// version 1 seeds unless this key explicitly pins the table back to `"0"`.
pub const ZONE_WRITE_SEEDS_VERSION_KEY: &str = "lance.zone_write_seeds.version";
/// Mask of [`Feature::ObjectMetadata`].
#[deprecated(since = "17.0.0", note = "use Feature::ObjectMetadata instead")]
pub const FLAG_OBJECT_METADATA: u64 = Feature::ObjectMetadata.mask();
/// Mask of [`Feature::RowAddrIndices`].
#[deprecated(since = "17.0.0", note = "use Feature::RowAddrIndices instead")]
pub const FLAG_ROW_ADDR_INDICES: u64 = Feature::RowAddrIndices.mask();
/// Mask of [`Feature::InlineDeletions`].
#[deprecated(since = "17.0.0", note = "use Feature::InlineDeletions instead")]
pub const FLAG_INLINE_DELETIONS: u64 = Feature::InlineDeletions.mask();
/// Mask of [`Feature::LocalFragmentAliases`].
#[deprecated(since = "17.0.0", note = "use Feature::LocalFragmentAliases instead")]
pub const FLAG_LOCAL_FRAGMENT_ALIASES: u64 = Feature::LocalFragmentAliases.mask();
/// Mask of [`Feature::DeletionFilePaths`].
#[deprecated(since = "17.0.0", note = "use Feature::DeletionFilePaths instead")]
pub const FLAG_DELETION_FILE_PATHS: u64 = Feature::DeletionFilePaths.mask();
/// Mask of [`Feature::BtreeKeyLayout`].
#[deprecated(since = "17.0.0", note = "use Feature::BtreeKeyLayout instead")]
pub const FLAG_BTREE_KEY_LAYOUT: u64 = Feature::BtreeKeyLayout.mask();
/// Mask of [`Feature::Decimal32AndDecimal64`].
#[deprecated(since = "17.0.0", note = "use Feature::Decimal32AndDecimal64 instead")]
pub const FLAG_DECIMAL32_AND_DECIMAL64: u64 = Feature::Decimal32AndDecimal64.mask();
/// Mask of [`Feature::IndexFeatureFlags`].
#[deprecated(since = "17.0.0", note = "use Feature::IndexFeatureFlags instead")]
pub const FLAG_INDEX_FEATURE_FLAGS: u64 = Feature::IndexFeatureFlags.mask();
/// Mask of [`Feature::IndexMinorVersions`].
#[deprecated(since = "17.0.0", note = "use Feature::IndexMinorVersions instead")]
pub const FLAG_INDEX_MINOR_VERSIONS: u64 = Feature::IndexMinorVersions.mask();
/// Mask of [`Feature::TableUuid`].
#[deprecated(since = "17.0.0", note = "use Feature::TableUuid instead")]
pub const FLAG_TABLE_UUID: u64 = Feature::TableUuid.mask();
/// The first bit that is unknown as a feature flag
#[deprecated(
    since = "17.0.0",
    note = "use Feature::is_supported or FeatureSet to check for support"
)]
pub const FLAG_UNKNOWN: u64 = 1 << Feature::KNOWN.len();

// The fence needs a bit the current released build already refuses, which means
// at or above the boundary that build shipped with (bit 7).
const _: () = assert!(Feature::CoveredIndexMetadata.mask() >= 1 << 7);
// Same fence for this bit: v12.0.0 refuses bit 9 and up.
const _: () = assert!(Feature::FragReuseWithStableRowIds.mask() >= 1 << 9);
// Released builds refuse bit 20 and above, so they cannot read this format.
const _: () = assert!(Feature::DeletionFilePaths.mask() >= 1 << 20);
// Same fence for this bit: v15.0.0-beta.7 refuses bit 19 and up.
const _: () = assert!(Feature::BtreeKeyLayout.mask() >= 1 << 19);
// Same fence for this bit: v16.0.0-beta.5 refuses bit 23 and up.
const _: () = assert!(Feature::Decimal32AndDecimal64.mask() >= 1 << 23);
// The fence only works if every released build already refuses this bit, which
// the previous `FLAG_UNKNOWN` boundary guarantees.
const _: () = assert!(Feature::IndexFeatureFlags.mask() >= 1 << 24);
// Same fence for this bit: v16.0.0-beta.10 refuses bit 24 and up.
const _: () = assert!(Feature::IndexMinorVersions.mask() >= 1 << 24);

/// How a manifest's index section lays out each index's key and carried
/// fields. [`FLAG_INDEPENDENT_COVERING_FIELDS`] selects it for every entry at
/// once, so a reader picks it before it decodes any `IndexMetadata`.
///
/// The same entry reads differently under each:
///
/// ```
/// use lance_table::feature_flags::CoveringContract;
/// use lance_table::format::{IndexMetadata, pb};
///
/// let entry = pb::IndexMetadata {
///     uuid: Some((&uuid::Uuid::new_v4()).into()),
///     fields: vec![7, 11],
///     covering_fields: vec![11],
///     ..Default::default()
/// };
/// let suffix = IndexMetadata::from_manifest_proto(entry.clone(), CoveringContract::Suffix)?;
/// assert_eq!(suffix.keyed_fields(), &[7]);
/// let independent = IndexMetadata::from_manifest_proto(entry, CoveringContract::Independent)?;
/// assert_eq!(independent.keyed_fields(), &[7, 11]);
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoveringContract {
    /// The carried fields are the trailing entries of `IndexMetadata.fields`.
    Suffix,
    /// `IndexMetadata.fields` holds only key fields, and `covering_fields` is a
    /// separate list that may repeat a key.
    Independent,
}

impl CoveringContract {
    /// The contract `manifest`'s index section uses.
    pub fn of(manifest: &Manifest) -> Self {
        if manifest
            .feature_set()
            .contains(Feature::IndependentCoveringFields)
        {
            Self::Independent
        } else {
            Self::Suffix
        }
    }
}

/// Environment variable that opts a release build into reading and writing data
/// overlay files before the feature is generally released.
pub const ENABLE_UNSTABLE_DATA_OVERLAY_FILES_ENV: &str = "LANCE_ENABLE_UNSTABLE_DATA_OVERLAY_FILES";

pub(crate) const AUTO_CLEANUP_INTERVAL_KEY: &str = "lance.auto_cleanup.interval";

/// Validate a change to automatic cleanup configuration.
///
/// Retention rules use `lance.auto_cleanup.policy_interval`; the legacy interval
/// must be absent. Call before publishing a change to table configuration, not
/// when rewriting inherited configuration from another client.
///
/// ```
/// # use lance_table::{feature_flags::validate_auto_cleanup_config, format::Manifest};
/// # fn check(manifest: &Manifest) -> lance_core::Result<()> {
/// validate_auto_cleanup_config(manifest)?;
/// # Ok(())
/// # }
/// ```
pub fn validate_auto_cleanup_config(manifest: &Manifest) -> Result<()> {
    let has_policy = manifest.config.contains_key("lance.auto_cleanup.policy");
    let has_keep_one = manifest
        .config
        .keys()
        .any(|key| key.starts_with("lance.auto_cleanup.keep_one."));
    let has_retention_config = has_policy
        || manifest
            .config
            .keys()
            .any(|key| key.starts_with("lance.auto_cleanup.keep_one."));
    let has_policy_interval = manifest
        .config
        .contains_key("lance.auto_cleanup.policy_interval");
    if (has_retention_config || has_policy_interval)
        && manifest.config.contains_key(AUTO_CLEANUP_INTERVAL_KEY)
    {
        return Err(Error::invalid_input(
            "retention rules require lance.auto_cleanup.policy_interval; remove lance.auto_cleanup.interval and lance.auto_cleanup.older_than before activating retention cleanup",
        ));
    }
    if has_policy
        && (has_keep_one
            || manifest
                .config
                .contains_key("lance.auto_cleanup.older_than"))
    {
        return Err(Error::invalid_input(
            "lance.auto_cleanup.policy cannot be combined with lance.auto_cleanup.older_than or keep_one settings",
        ));
    }
    for key in manifest.config.keys() {
        if key.starts_with("lance.auto_cleanup.keep_one.")
            && key != "lance.auto_cleanup.keep_one.per_interval"
            && key != "lance.auto_cleanup.keep_one.older_than"
        {
            return Err(Error::invalid_input(format!(
                "Unknown retention configuration key: {key}"
            )));
        }
    }
    let has_rules = manifest.config.contains_key("lance.auto_cleanup.policy")
        || manifest
            .config
            .contains_key("lance.auto_cleanup.keep_one.per_interval");
    if has_policy_interval && !has_rules {
        return Err(Error::invalid_input(
            "lance.auto_cleanup.policy_interval requires a cleanup policy or keep_one rules",
        ));
    }
    Ok(())
}

/// Validate the final legacy interval when a transaction writes the key.
/// Inherited values may be malformed and must remain repairable.
pub(crate) fn validate_written_auto_cleanup_interval(
    manifest: &Manifest,
    written: bool,
) -> Result<()> {
    if written && let Some(value) = manifest.config.get(AUTO_CLEANUP_INTERVAL_KEY) {
        value.parse::<u64>().map_err(|_| {
            Error::invalid_input(format!(
                "{AUTO_CLEANUP_INTERVAL_KEY} must be an unsigned 64-bit integer, got {value:?}. Set a valid interval or remove the key to disable legacy automatic cleanup."
            ))
        })?;
    }
    Ok(())
}

/// Prefix of the dataset config keys that control zone write seeds.
pub const ZONE_WRITE_SEEDS_CONFIG_PREFIX: &str = "lance.zone_write_seeds.";
/// Table config key that opts a table into [`FLAG_INDEX_MINOR_VERSIONS`] when
/// set to `"true"`. Removing it later does not clear the flag.
pub const INDEX_MINOR_VERSIONS_KEY: &str = "lance.index.track_minor_versions";
/// Table config key: the largest bitmap encoding, in bytes, of a deletion
/// vector that writers keep in the manifest rather than in a file under
/// `_deletions/`. Unset or `0` always writes a file. Setting it to another value
/// enables [`Feature::InlineDeletions`].
///
/// A reader pays one request per deletion file it needs, so a table whose
/// fragments each lost a few rows pays one request per fragment on its first
/// take; inline vectors come with the manifest instead.
pub const INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY: &str = "lance.deletions.inline_max_bytes";
/// Table config key that turns spilling on: `"true"` lets compaction and
/// update move the oversized lineage sequences they carry over from existing
/// rows out of the manifest -- row ids and created-at versions, and at
/// compaction last-updated-at versions too; an update's last-updated-at
/// version is the commit's and stays inline. Absent or anything else, every
/// sequence stays inline however large it grows. This affects new writes only;
/// readers still load any sequences the table has already spilled. Setting it to
/// `"true"` enables [`Feature::SpilledRowLineage`].
pub const SPILL_ROW_LINEAGE_CONFIG_KEY: &str = "lance.row_lineage.spill";
/// Dataset config key that enables zone map seeds for columns without a
/// seeded ZoneMap index (`"true"` / `"false"`).
pub const ZONE_WRITE_SEEDS_ENABLED_KEY: &str = "lance.zone_write_seeds.enabled";
/// Dataset config key for the rows per seed zone of those columns.
pub const ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY: &str = "lance.zone_write_seeds.rows_per_zone";
/// Dataset config key that makes those seeds record null positions, so they
/// can serve a ZoneMap index that stores a null bitmap (`"true"` / `"false"`,
/// absent means `"true"`).
pub const ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY: &str = "lance.zone_write_seeds.store_null_bitmap";

/// The settings in `config` whose keys start with `prefix`. A commit validates
/// every setting under a prefix whenever it changes any of them; a commit that
/// leaves them as they were (including rewriting an inherited value unchanged)
/// is not blocked by a value that was already invalid.
pub(crate) fn settings_with_prefix<'a>(
    config: &'a HashMap<String, String>,
    prefix: &str,
) -> BTreeMap<&'a str, &'a str> {
    config
        .iter()
        .filter(|(key, _)| key.starts_with(prefix))
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect()
}

/// Validate a change to the zone write seed configuration.
///
/// `lance.zone_write_seeds.enabled` and
/// `lance.zone_write_seeds.store_null_bitmap` must be `"true"` or `"false"`,
/// and `lance.zone_write_seeds.rows_per_zone` an integer in `1..=u32::MAX`:
/// per-zone null and NaN counts are 32-bit, as are the row offsets a zone
/// spans within a fragment. [`ZONE_WRITE_SEEDS_VERSION_KEY`] is checked by
/// [`validate_zone_write_seeds_version_config`]. Keys under the prefix that
/// this build does not know are left alone, so settings added by later
/// releases do not block changes here. Call before publishing a change to
/// these keys.
pub fn validate_zone_write_seeds_config(manifest: &Manifest) -> Result<()> {
    for (key, value) in manifest.config.iter() {
        if !key.starts_with(ZONE_WRITE_SEEDS_CONFIG_PREFIX) {
            continue;
        }
        match key.as_str() {
            ZONE_WRITE_SEEDS_ENABLED_KEY | ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY => {
                if parse_zone_write_seeds_bool(value).is_none() {
                    return Err(Error::invalid_input(format!(
                        "{key} must be \"true\" or \"false\", got {value:?}"
                    )));
                }
            }
            ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY => {
                if parse_zone_write_seeds_rows_per_zone(value).is_none() {
                    return Err(Error::invalid_input(format!(
                        "{key} must be an integer between 1 and {}, got {value:?}",
                        u32::MAX
                    )));
                }
            }
            ZONE_WRITE_SEEDS_VERSION_KEY => validate_zone_write_seeds_version_config(manifest)?,
            _ => {}
        }
    }
    Ok(())
}

/// A zone write seed boolean value: exactly `"true"` or `"false"`.
fn parse_zone_write_seeds_bool(value: &str) -> Option<bool> {
    value.parse::<bool>().ok()
}

/// A zone write seed `rows_per_zone` value: an integer in `1..=u32::MAX`,
/// since per-zone counts and in-fragment row offsets are 32-bit.
fn parse_zone_write_seeds_rows_per_zone(value: &str) -> Option<u64> {
    value
        .parse::<u64>()
        .ok()
        .filter(|rows| (1..=u64::from(u32::MAX)).contains(rows))
}

/// The dataset-level zone write seed setting, parsed from the dataset config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZoneWriteSeedsConfig {
    /// Rows per seed zone for columns without a seeded ZoneMap index.
    pub rows_per_zone: u64,
    /// Whether those seeds record null positions.
    pub store_null_bitmap: bool,
}

impl ZoneWriteSeedsConfig {
    /// The setting in `config`, or `None` when it is disabled.
    ///
    /// Values are validated when they are set
    /// ([`validate_zone_write_seeds_config`]), so this read is lenient: an
    /// unparsable `enabled` disables the setting, an invalid `rows_per_zone`
    /// falls back to [`ROWS_PER_ZONE_DEFAULT`] and an unparsable
    /// `store_null_bitmap` records null positions, each with a warning. That
    /// only matters for a manifest written by a build that did not validate
    /// them.
    pub fn from_config(config: &HashMap<String, String>) -> Option<Self> {
        let enabled = config.get(ZONE_WRITE_SEEDS_ENABLED_KEY)?;
        match parse_zone_write_seeds_bool(enabled) {
            Some(true) => {}
            Some(false) => return None,
            None => {
                log::warn!(
                    "ignoring {ZONE_WRITE_SEEDS_ENABLED_KEY}={enabled:?}: expected \"true\" or \
                     \"false\"; zone write seeds stay disabled"
                );
                return None;
            }
        }
        let rows_per_zone = match config.get(ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY) {
            None => ROWS_PER_ZONE_DEFAULT,
            Some(value) => parse_zone_write_seeds_rows_per_zone(value).unwrap_or_else(|| {
                log::warn!(
                    "ignoring {ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY}={value:?}: expected an \
                     integer between 1 and {}; using {ROWS_PER_ZONE_DEFAULT}",
                    u32::MAX
                );
                ROWS_PER_ZONE_DEFAULT
            }),
        };
        let store_null_bitmap = match config.get(ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY) {
            None => true,
            Some(value) => parse_zone_write_seeds_bool(value).unwrap_or_else(|| {
                log::warn!(
                    "ignoring {ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY}={value:?}: expected \
                     \"true\" or \"false\"; zone write seeds record null positions"
                );
                true
            }),
        };
        Some(Self {
            rows_per_zone,
            store_null_bitmap,
        })
    }
}

/// Validate a change to [`ZONE_WRITE_SEEDS_VERSION_KEY`].
///
/// Accepts absent, `"0"`, or `"1"`. Call before publishing a commit that
/// writes or deletes this key, not when carrying inherited configuration
/// across an unrelated commit.
///
/// ```
/// # use lance_table::{feature_flags::validate_zone_write_seeds_version_config, format::Manifest};
/// # fn check(manifest: &Manifest) -> lance_core::Result<()> {
/// validate_zone_write_seeds_version_config(manifest)?;
/// # Ok(())
/// # }
/// ```
pub fn validate_zone_write_seeds_version_config(manifest: &Manifest) -> Result<()> {
    if let Some(value) = manifest.config.get(ZONE_WRITE_SEEDS_VERSION_KEY) {
        match value.as_str() {
            "0" | "1" => {}
            _ => {
                return Err(Error::invalid_input(format!(
                    "{ZONE_WRITE_SEEDS_VERSION_KEY} must be \"0\" or \"1\", got {value:?}"
                )));
            }
        }
    }
    Ok(())
}

/// Whether the manifest's config asks for version 1 zone write seeds
/// (`lance.zone_write_seeds.version = "1"`).
///
/// This only reads the resulting config. It does not activate
/// [`FLAG_ZONE_WRITE_SEEDS`]: a table can inherit `"1"` from a build that did
/// not know the flag (for example, a v14 `update_config`), and that inherited
/// value must not turn an ordinary commit into an opt-in.
pub fn zone_write_seeds_v1_enabled(manifest: &Manifest) -> bool {
    manifest
        .config
        .get(ZONE_WRITE_SEEDS_VERSION_KEY)
        .is_some_and(|value| value == "1")
}

/// Validate and apply an explicit commit write of
/// [`ZONE_WRITE_SEEDS_VERSION_KEY`].
///
/// `written` must be true only when this commit itself sets or deletes the key,
/// even if the resulting value equals the inherited one. An explicit `"1"`
/// activates [`FLAG_ZONE_WRITE_SEEDS`] in both feature words; explicit `"0"` or
/// deletion leaves the flag alone, so an activated table stays sticky while
/// future writes use version 0. When `written` is false, inherited config is
/// left untouched and never activates the flag.
pub fn apply_zone_write_seeds_version_config(manifest: &mut Manifest, written: bool) -> Result<()> {
    if !written {
        return Ok(());
    }
    validate_zone_write_seeds_version_config(manifest)?;
    if zone_write_seeds_v1_enabled(manifest) {
        manifest.feature_set = manifest.feature_set.with(&[Feature::ZoneWriteSeeds])?;
    }
    Ok(())
}

/// Enable the features whose settings a commit writes. `is_written` tells whether
/// the commit itself writes a config key.
///
/// A key inherited from an earlier version is not a request: a table can have one
/// from a release that did not know the feature, and writers then fall back.
pub(crate) fn apply_config_opt_ins(
    manifest: &mut Manifest,
    is_written: impl Fn(&str) -> bool,
) -> Result<()> {
    let written = |key| manifest.config.get(key).filter(|_| is_written(key));
    let mut features = Vec::new();
    if written(INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY).is_some_and(|value| value.trim() != "0") {
        features.push(Feature::InlineDeletions);
    }
    if written(SPILL_ROW_LINEAGE_CONFIG_KEY).is_some_and(|value| value.eq_ignore_ascii_case("true"))
    {
        features.push(Feature::SpilledRowLineage);
    }
    manifest.feature_set = manifest.feature_set.with(&features)?;
    apply_zone_write_seeds_version_config(manifest, is_written(ZONE_WRITE_SEEDS_VERSION_KEY))
}

/// Whether writers targeting `manifest` should emit version 1 zone write seeds
/// rather than version 0.
///
/// Version 1 seeds require [`FLAG_ZONE_WRITE_SEEDS`] to already be active on
/// the snapshot. Once activated, writers emit version 1 unless
/// [`ZONE_WRITE_SEEDS_VERSION_KEY`] explicitly pins the table back to `"0"`.
pub fn write_v1_zone_write_seeds(manifest: &Manifest) -> bool {
    manifest.has_zone_write_seeds()
        && manifest
            .config
            .get(ZONE_WRITE_SEEDS_VERSION_KEY)
            .map(String::as_str)
            != Some("0")
}

/// Settle the features of a manifest that is about to be written: derive the ones
/// that follow from its content, then refuse content that needs a feature the table
/// has not enabled.
///
/// Every path that writes a manifest calls this last, because the check covers the
/// whole table. `indices` is the index section written with the manifest, or `None`
/// to leave the features that depend on it as they are.
///
/// ```
/// # use lance_table::format::{IndexMetadata, Manifest};
/// # use lance_table::feature_flags::finalize_feature_flags;
/// # fn publish(manifest: &mut Manifest, indices: &[IndexMetadata]) -> lance_core::Result<()> {
/// finalize_feature_flags(manifest, Some(indices), false)?;
/// // Write the manifest.
/// # Ok(())
/// # }
/// ```
pub fn finalize_feature_flags(
    manifest: &mut Manifest,
    indices: Option<&[IndexMetadata]>,
    disable_transaction_file: bool,
) -> Result<()> {
    let stable_row_ids = manifest.uses_stable_row_ids();
    derive_feature_flags(manifest, stable_row_ids, disable_transaction_file)?;
    if let Some(indices) = indices {
        derive_index_feature_flags(manifest, indices)?;
    }
    ensure_features_enabled(manifest, indices.unwrap_or_default())
}

/// Like [`finalize_feature_flags`] for a manifest without its index section.
/// `enable_stable_row_id` turns on stable row IDs, which every fragment must have.
pub fn apply_feature_flags(
    manifest: &mut Manifest,
    enable_stable_row_id: bool,
    disable_transaction_file: bool,
) -> Result<()> {
    derive_feature_flags(manifest, enable_stable_row_id, disable_transaction_file)?;
    ensure_features_enabled(manifest, &[])
}

/// Record the features that follow from what `manifest` itself holds. Does not check
/// that the others it uses are enabled, so a commit can still enable them.
pub(crate) fn derive_feature_flags(
    manifest: &mut Manifest,
    enable_stable_row_id: bool,
    disable_transaction_file: bool,
) -> Result<()> {
    validate_table_uuid_flag(manifest)?;
    let mut features = Vec::new();
    if manifest.max_allocated_field_id.is_some() {
        features.push(Feature::NonReusableFieldIds);
        manifest.feature_set = manifest.feature_set.with(&features)?;
    }
    validate_non_reusable_field_id_flags(manifest)?;

    // A Manifest only points at its index section, so keep the derived features
    // that depend on it.
    let index_features: Vec<_> = [Feature::CoveredIndexMetadata, Feature::RowAddrIndices]
        .into_iter()
        .filter(|feature| manifest.feature_set.contains(*feature))
        .collect();
    let kept = manifest
        .feature_set
        .without_derived()
        .with(&index_features)?;

    if manifest
        .fragments
        .iter()
        .any(|frag| frag.deletion_file.is_some())
    {
        features.push(Feature::DeletionFiles);
    }
    // Older releases cleared the reader bit of a table that stopped using paths.
    let has_deletion_paths = manifest.fragments.iter().any(|frag| {
        frag.deletion_file
            .as_ref()
            .is_some_and(|file| file.path.is_some())
    });
    if has_deletion_paths && kept.is_enabled(Feature::DeletionFilePaths) {
        features.push(Feature::DeletionFilePaths);
    }

    // If any fragment has row ids, they must all have row ids.
    let has_row_ids = manifest
        .fragments
        .iter()
        .any(|frag| frag.row_id_meta.is_some());
    if has_row_ids || enable_stable_row_id {
        if !manifest
            .fragments
            .iter()
            .all(|frag| frag.row_id_meta.is_some())
        {
            return Err(Error::invalid_input("All fragments must have row ids"));
        }
        features.push(Feature::StableRowIds);
    }

    // Test whether any table metadata has been set
    if !manifest.config.is_empty() {
        features.push(Feature::TableConfig);
    }

    // Check if this dataset uses multiple base paths (for shallow clones or multi-base datasets)
    if !manifest.base_paths.is_empty() {
        features.push(Feature::BasePaths);
    }

    // Overlay files change cell values on read, so a reader that ignores them
    // would return stale base values. Both readers and writers must understand
    // them.
    let has_overlays = manifest
        .fragments
        .iter()
        .any(|frag| !frag.overlays.is_empty());
    if has_overlays {
        features.push(Feature::UnstableDataOverlayFiles);
    }

    if disable_transaction_file {
        features.push(Feature::DisableTransactionFile);
    }
    if manifest.table_uuid.is_some() {
        features.push(Feature::TableUuid);
    }

    manifest.feature_set = kept.with(&features)?;
    Ok(())
}

/// Record the features that follow from the index section of `manifest`. Like
/// [`derive_feature_flags`], does not check the others.
pub(crate) fn derive_index_feature_flags(
    manifest: &mut Manifest,
    indices: &[IndexMetadata],
) -> Result<()> {
    // Both words: a reader that selects a vector index by membership of `fields`
    // would answer a query on a merely carried column with an index keyed on
    // another one, and a writer that treats every entry of `fields` as keyed would
    // mismaintain it.
    let is_covered = manifest
        .feature_set
        .contains(Feature::IndependentCoveringFields)
        || indices
            .iter()
            .any(|index| !index.covering_fields.is_empty());
    set_or_clear(manifest, Feature::CoveredIndexMetadata, is_covered)?;
    let has_row_addrs =
        manifest.uses_stable_row_ids() && indices.iter().any(IndexMetadata::results_are_row_addrs);
    set_or_clear(manifest, Feature::RowAddrIndices, has_row_addrs)?;
    apply_frag_reuse_with_stable_row_ids_flag(manifest, indices)
}

/// The features a table has to enable that `manifest` and its `indices` use, each
/// with the operation that uses it, for error messages.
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
pub(crate) fn ensure_features_enabled(
    manifest: &Manifest,
    indices: &[IndexMetadata],
) -> Result<()> {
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

/// Whether `manifest` or its `indices` use `feature`, as far as they record it.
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
    // Fragments do not record that a file holds a blob descriptor, so any column
    // that can is counted.
    Ok(match feature {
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
        _ => features_in_use(manifest, indices)?
            .iter()
            .any(|(used, _)| *used == feature),
    })
}

/// Apply a user's request to `manifest`, the next version of a table whose current
/// version is `current`, with its indices. `current` is `None` for a new table.
///
/// The checks run against the version the commit lands on, so a concurrent write
/// that starts to use a feature makes disabling it fail. `history_checked_through` is
/// the last version of the table that the caller checked, with every version before it,
/// for features that [`DisableRule::WhenUnusedInHistory`] covers.
pub(crate) fn apply_feature_change(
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
                     See {FEATURES_URL} for how to stop using it"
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

/// Set both [`FLAG_DECIMAL32_AND_DECIMAL64`] bits when the schema holds a
/// `decimal:32` or `decimal:64` field at any depth. The schema spec requires them
/// on every such commit, so publishing calls this even when it skips the rest of
/// the flag recomputation. It never clears them: the bits are sticky.
///
/// ```
/// # use lance_table::format::Manifest;
/// # use lance_table::feature_flags::apply_decimal32_and_decimal64_feature_flag;
/// # fn prepare(manifest: &mut Manifest) -> lance_core::Result<()> {
/// apply_decimal32_and_decimal64_feature_flag(manifest)?;
/// # Ok(())
/// # }
/// ```
pub fn apply_decimal32_and_decimal64_feature_flag(manifest: &mut Manifest) -> Result<()> {
    if first_decimal32_or_decimal64_field(&manifest.schema).is_some() {
        manifest.feature_set = manifest
            .feature_set
            .with(&[Feature::Decimal32AndDecimal64])?;
    }
    Ok(())
}

/// Enable the feature of a table that uses stable row ids and carries a fragment
/// reuse index, from the final index list. An empty fragment reuse index counts.
/// Compacting with deferred remapping is the request for it.
///
/// ```
/// # use lance_table::format::{IndexMetadata, Manifest};
/// # use lance_table::feature_flags::apply_frag_reuse_with_stable_row_ids_flag;
/// # fn prepare(manifest: &mut Manifest, indices: &[IndexMetadata]) -> lance_core::Result<()> {
/// apply_frag_reuse_with_stable_row_ids_flag(manifest, indices)?;
/// # Ok(())
/// # }
/// ```
pub fn apply_frag_reuse_with_stable_row_ids_flag(
    manifest: &mut Manifest,
    indices: &[IndexMetadata],
) -> Result<()> {
    if has_frag_reuse_with_stable_row_ids(manifest, indices) {
        manifest.feature_set = manifest
            .feature_set
            .with(&[Feature::FragReuseWithStableRowIds])?;
    }
    Ok(())
}

fn set_or_clear(manifest: &mut Manifest, feature: Feature, present: bool) -> Result<()> {
    manifest.feature_set = if present {
        manifest.feature_set.with(&[feature])?
    } else {
        manifest.feature_set.without(&[feature])?
    };
    Ok(())
}

/// Whether writers record index minor versions in `manifest`'s table.
pub fn tracks_index_minor_versions(manifest: &Manifest) -> bool {
    manifest.feature_set().contains(Feature::IndexMinorVersions)
}

/// Set [`FLAG_INDEX_MINOR_VERSIONS`] when the operation itself (`written`) sets
/// [`INDEX_MINOR_VERSIONS_KEY`]; an inherited key is not an opt-in. Drops every
/// minor version from a table that has not opted in. Runs on every path that
/// publishes an index section.
pub fn apply_index_minor_versions(
    manifest: &mut Manifest,
    indices: &mut [crate::format::IndexMetadata],
    written: bool,
) -> Result<()> {
    if written
        && manifest
            .config
            .get(INDEX_MINOR_VERSIONS_KEY)
            .map(String::as_str)
            == Some("true")
    {
        manifest.feature_set = manifest.feature_set.with(&[Feature::IndexMinorVersions])?;
    }
    if !tracks_index_minor_versions(manifest) {
        for index in indices {
            index.minor_version = 0;
        }
    }
    Ok(())
}

/// Refuse a manifest whose features disagree with the fields they govern, before
/// deriving another from it.
pub(crate) fn validate_feature_state(manifest: &Manifest) -> Result<()> {
    validate_table_uuid_flag(manifest)?;
    validate_non_reusable_field_id_flags(manifest)
}

/// Whether a schema enables Managed blob storage. `"true"` enables Managed
/// blobs; absent or `"false"` keeps Inline/Packed/Dedicated storage. Newly
/// created v2.2+ Blob v2 tables automatically set `lance.blob.managed = "true"`
/// via [`enable_managed_blobs_for_new_table`] unless the caller explicitly sets
/// `"false"`.
///
/// ```
/// use lance_core::datatypes::Schema;
/// use lance_table::feature_flags::{MANAGED_BLOBS_META_KEY, managed_blobs_enabled};
/// let mut schema = Schema::default();
/// assert!(!managed_blobs_enabled(&schema)?);
/// schema.metadata.insert(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string());
/// assert!(managed_blobs_enabled(&schema)?);
/// # Ok::<(), lance_core::Error>(())
/// ```
pub fn managed_blobs_enabled(schema: &Schema) -> Result<bool> {
    match schema
        .metadata
        .get(MANAGED_BLOBS_META_KEY)
        .map(String::as_str)
    {
        None | Some("false") => Ok(false),
        Some("true") => Ok(true),
        Some(value) => Err(Error::invalid_input(format!(
            "Schema metadata {MANAGED_BLOBS_META_KEY} must be true or false, got {value:?}"
        ))),
    }
}

/// Enable Managed blob storage by default on a newly created v2.2+ table whose
/// schema contains Blob v2 fields, unless the caller already specified
/// [`MANAGED_BLOBS_META_KEY`] (for example `"false"` to opt out).
pub fn enable_managed_blobs_for_new_table(
    schema: &mut Schema,
    version: ConcreteFileVersion,
) -> Result<()> {
    let _ = managed_blobs_enabled(schema)?;
    if matches!(
        version,
        ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
    ) && !schema.metadata.contains_key(MANAGED_BLOBS_META_KEY)
        && schema.fields_pre_order().any(|field| field.is_blob_v2())
    {
        schema
            .metadata
            .insert(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string());
    }
    Ok(())
}

/// Whether this build understands data overlay files: always in debug builds,
/// and in release builds only when [`ENABLE_UNSTABLE_DATA_OVERLAY_FILES_ENV`] is set.
fn data_overlay_files_enabled() -> bool {
    cfg!(debug_assertions) || std::env::var_os(ENABLE_UNSTABLE_DATA_OVERLAY_FILES_ENV).is_some()
}

/// Refuse to publish a manifest that carries data overlay files from a build that
/// does not understand them: every later open of the dataset by this build would
/// be refused.
///
/// # Examples
///
/// ```
/// # use lance_core::Result;
/// # use lance_table::feature_flags::validate_data_overlay_files;
/// # use lance_table::format::Manifest;
/// # fn publish(manifest: &Manifest) -> Result<()> {
/// validate_data_overlay_files(manifest)?;
/// // Publish the manifest only after this check succeeds.
/// # Ok(())
/// # }
/// ```
pub fn validate_data_overlay_files(manifest: &Manifest) -> Result<()> {
    validate_data_overlay_files_when(manifest, data_overlay_files_enabled())
}

/// Split out so the release-build refusal is testable from a debug build.
fn validate_data_overlay_files_when(manifest: &Manifest, enabled: bool) -> Result<()> {
    if enabled
        || manifest
            .fragments
            .iter()
            .all(|fragment| fragment.overlays.is_empty())
    {
        return Ok(());
    }
    Err(Error::not_supported(format!(
        "Cannot commit version {}: it carries data overlay files, an unreleased format that \
         may still change; set {ENABLE_UNSTABLE_DATA_OVERLAY_FILES_ENV} to read and write \
         them with this build of Lance",
        manifest.version
    )))
}

/// The feature-flag bits this build understands, given which unstable features
/// are enabled. Split out from [`unsupported_flags`] so the policy is testable
/// without toggling the build profile or environment.
fn supported_flags_when(overlay_enabled: bool) -> u64 {
    Feature::KNOWN
        .iter()
        .filter(|feature| feature.is_supported_when(overlay_enabled))
        .fold(0, |flags, feature| flags | feature.mask())
}

fn unsupported_flags(flags: u64) -> u64 {
    flags & !supported_flags_when(data_overlay_files_enabled())
}

#[deprecated(
    since = "17.0.0",
    note = "use Feature::is_supported or ensure_can_read_manifest instead"
)]
pub fn can_read_dataset(reader_flags: u64) -> bool {
    unsupported_flags(reader_flags) == 0
}

#[deprecated(
    since = "17.0.0",
    note = "use Feature::is_supported or ensure_can_write_manifest instead"
)]
pub fn can_write_dataset(writer_flags: u64) -> bool {
    unsupported_flags(writer_flags) == 0
}

/// Refuse a table that needs features this build does not have. `last_writer` is the
/// release that wrote the version, when known.
fn ensure_supported_flags(
    flags: u64,
    access: Access,
    last_writer: Option<&WriterVersion>,
) -> Result<()> {
    let unsupported = unsupported_flags(flags);
    if unsupported == 0 {
        return Ok(());
    }

    let names: Vec<_> = (0..u64::BITS)
        .filter(|bit| unsupported & (1 << bit) != 0)
        .map(|bit| match Feature::KNOWN.get(bit as usize) {
            Some(feature) => format!("{} (bit {bit})", feature.name()),
            None => format!("bit {bit}"),
        })
        .collect();
    let last_writer = last_writer
        .map(|writer| {
            let prerelease = writer.prerelease.iter().map(|tag| format!("-{tag}"));
            let version: String = std::iter::once(writer.version.clone())
                .chain(prerelease)
                .collect();
            format!(" Last written by {} {version}.", writer.library)
        })
        .unwrap_or_default();
    let (done, needed, client) = match access {
        Access::Read => ("read", "read", "reader"),
        Access::Write => ("written", "write", "writer"),
    };
    Err(Error::not_supported(format!(
        "This dataset cannot be {done} by this version of Lance. Please upgrade Lance to \
         {needed} this dataset. Requires {client} features not supported by Lance {}: {}.\
         {last_writer} See {FEATURES_URL}",
        env!("CARGO_PKG_VERSION"),
        names.join(", ")
    )))
}

#[derive(Debug, Clone, Copy)]
enum Access {
    Read,
    Write,
}

/// Refuse reads from manifests whose required reader features this build does
/// not support or whose features disagree with the rest of the manifest.
pub fn ensure_can_read_manifest(manifest: &Manifest) -> Result<()> {
    validate_table_uuid_flag(manifest)?;
    validate_non_reusable_field_id_flags(manifest)?;
    ensure_supported_flags(
        manifest.feature_set.reader,
        Access::Read,
        manifest.writer_version.as_ref(),
    )?;
    validate_decimal32_and_decimal64_manifest(manifest)
}

/// Check only the writer requirements of an already opened table before staging data.
#[deprecated(since = "17.0.0", note = "use FeatureSet::ensure_writable instead")]
pub fn ensure_supported_writer_flags(writer_flags: u64) -> Result<()> {
    FeatureSet {
        reader: 0,
        writer: writer_flags,
    }
    .ensure_writable()
}

/// Refuse writes to manifests whose required writer features this build does
/// not support or whose features disagree with the rest of the manifest.
pub fn ensure_can_write_manifest(manifest: &Manifest) -> Result<()> {
    validate_table_uuid_flag(manifest)?;
    validate_non_reusable_field_id_flags(manifest)?;
    ensure_supported_flags(
        manifest.feature_set.writer,
        Access::Write,
        manifest.writer_version.as_ref(),
    )?;
    validate_decimal32_and_decimal64_manifest(manifest)
}

/// Reject a manifest whose schema holds a `decimal:32` or `decimal:64` field, at
/// any depth, unless both feature words carry [`FLAG_DECIMAL32_AND_DECIMAL64`] and
/// the data storage version is 2.3. The schema spec makes such a manifest invalid.
///
/// Reads the stored logical type strings, so the common case of a schema without
/// these fields costs a few prefix comparisons per field.
///
/// ```
/// # use lance_table::format::Manifest;
/// # use lance_table::feature_flags::validate_decimal32_and_decimal64_manifest;
/// # fn check(manifest: &Manifest) -> lance_core::Result<()> {
/// validate_decimal32_and_decimal64_manifest(manifest)?;
/// # Ok(())
/// # }
/// ```
pub fn validate_decimal32_and_decimal64_manifest(manifest: &Manifest) -> Result<()> {
    let Some(field) = first_decimal32_or_decimal64_field(&manifest.schema) else {
        return Ok(());
    };
    let (reader, writer) = manifest.feature_set.words();
    if !manifest
        .feature_set
        .contains(Feature::Decimal32AndDecimal64)
    {
        return Err(Error::corrupt_file_named(
            "manifest",
            format!(
                "Manifest schema has field '{}' of logical type '{}' but does not set both \
                 FLAG_DECIMAL32_AND_DECIMAL64 bits (reader flags {reader}, writer flags {writer})",
                field.name,
                field.logical_type.as_str(),
            ),
        ));
    }
    let version = manifest.data_storage_format.lance_file_format();
    match version {
        ConcreteFileVersion::V2_3 => Ok(()),
        ConcreteFileVersion::V1
        | ConcreteFileVersion::V2_0
        | ConcreteFileVersion::V2_1
        | ConcreteFileVersion::V2_2 => Err(Error::corrupt_file_named(
            "manifest",
            format!(
                "Manifest schema has field '{}' of logical type '{}', which requires data \
                 storage version 2.3 or later, got {version}",
                field.name,
                field.logical_type.as_str()
            ),
        )),
    }
}

#[deprecated(
    since = "17.0.0",
    note = "use FeatureSet::contains(Feature::UseV2FormatDeprecated) instead"
)]
pub fn has_deprecated_v2_feature_flag(writer_flags: u64) -> bool {
    writer_flags & Feature::UseV2FormatDeprecated.mask() != 0
}

/// Refuse a manifest whose table UUID and [`Feature::TableUuid`] disagree.
///
/// ```
/// # use lance_table::{feature_flags::validate_table_uuid_flag, format::Manifest};
/// # fn check(manifest: &Manifest) -> lance_core::Result<()> {
/// validate_table_uuid_flag(manifest)?;
/// # Ok(())
/// # }
/// ```
pub fn validate_table_uuid_flag(manifest: &Manifest) -> Result<()> {
    let (reader, _) = manifest.feature_set.words();
    if manifest.table_uuid.is_some_and(|uuid| uuid.is_nil())
        || manifest.table_uuid.is_some() != manifest.feature_set.contains(Feature::TableUuid)
        || reader & Feature::TableUuid.mask() != 0
    {
        return Err(Error::corrupt_file_named(
            "manifest",
            "A non-nil table_uuid and its writer flag must occur together, without a reader flag",
        ));
    }
    Ok(())
}

/// Refuse a manifest whose table UUID and its flag disagree. A manifest cannot
/// hold inconsistent reader and writer flags, so there is no pairing left to check.
#[deprecated(since = "17.0.0", note = "use validate_table_uuid_flag instead")]
pub fn validate_paired_feature_flags(manifest: &Manifest) -> Result<()> {
    validate_table_uuid_flag(manifest)
}

/// Refuse a manifest whose non-reusable-field-ID marker and required flags disagree.
///
/// The high-water mark is the activation marker and always requires the writer
/// bit. Non-reusable field IDs do not change read semantics, so the reader bit is not
/// a valid activation mode.
pub fn validate_non_reusable_field_id_flags(manifest: &Manifest) -> Result<()> {
    let activated = manifest.max_allocated_field_id.is_some();
    let (reader, _) = manifest.feature_set.words();
    if activated != manifest.feature_set.contains(Feature::NonReusableFieldIds) {
        return Err(Error::corrupt_file_named(
            "manifest",
            "Manifest non-reusable-field-ID high-water mark and writer feature flag disagree",
        ));
    }
    if reader & Feature::NonReusableFieldIds.mask() != 0 {
        return Err(Error::corrupt_file_named(
            "manifest",
            "Manifest has a non-reusable-field-ID reader feature flag, but non-reusable field IDs only require writer support",
        ));
    }
    Ok(())
}

#[cfg(test)]
// The deprecated checks stay covered until they are removed.
#[allow(deprecated)]
mod tests {
    use super::test_util::UNKNOWN_FEATURE_MASK;
    use super::*;
    use crate::format::{BasePath, DataStorageFormat, DeletionFile, DeletionFileType, Fragment};
    use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
    use std::collections::HashMap;
    use std::sync::Arc;
    use uuid::Uuid;

    const COVERING_FLAGS: u64 =
        Feature::CoveredIndexMetadata.mask() | Feature::IndependentCoveringFields.mask();

    #[rstest::rstest]
    #[case::missing_flag(Some(Uuid::new_v4()), 0, 0)]
    #[case::missing_uuid(None, 0, Feature::TableUuid.mask())]
    #[case::nil_uuid(Some(Uuid::nil()), 0, Feature::TableUuid.mask())]
    #[case::reader_flag(Some(Uuid::new_v4()), Feature::TableUuid.mask(), Feature::TableUuid.mask())]
    fn test_invalid_table_uuid_flags(
        #[case] uuid: Option<Uuid>,
        #[case] reader: u64,
        #[case] writer: u64,
    ) {
        let mut manifest = empty_manifest();
        manifest.table_uuid = uuid;
        *manifest.reader_feature_word_mut() = reader;
        *manifest.writer_feature_word_mut() = writer;
        for result in [
            ensure_can_read_manifest(&manifest),
            ensure_can_write_manifest(&manifest),
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }));
            assert!(error.to_string().contains("table_uuid"));
        }
    }

    #[rstest::rstest]
    #[case::true_("true", Some(true))]
    #[case::false_("false", Some(false))]
    #[case::uppercase("TRUE", None)]
    #[case::capitalized("False", None)]
    #[case::number("1", None)]
    #[case::padded(" true", None)]
    #[case::empty("", None)]
    fn test_parse_zone_write_seeds_bool(#[case] value: &str, #[case] expected: Option<bool>) {
        assert_eq!(parse_zone_write_seeds_bool(value), expected);
    }

    #[rstest::rstest]
    #[case::one("1", Some(1))]
    #[case::typical("8192", Some(8192))]
    #[case::max("4294967295", Some(u64::from(u32::MAX)))]
    #[case::zero("0", None)]
    #[case::above_max("4294967296", None)]
    #[case::negative("-1", None)]
    #[case::not_a_number("abc", None)]
    #[case::empty("", None)]
    fn test_parse_zone_write_seeds_rows_per_zone(
        #[case] value: &str,
        #[case] expected: Option<u64>,
    ) {
        assert_eq!(parse_zone_write_seeds_rows_per_zone(value), expected);
    }

    #[rstest::rstest]
    #[case::missing(None, "requires a cleanup policy")]
    #[case::age_only(
        Some("lance.auto_cleanup.keep_one.older_than"),
        "requires a cleanup policy"
    )]
    #[case::typo(
        Some("lance.auto_cleanup.keep_one.per_intervl"),
        "Unknown retention configuration key"
    )]
    fn retention_activation_requires_valid_rule_keys(
        #[case] key: Option<&str>,
        #[case] message: &str,
    ) {
        let mut manifest = empty_manifest();
        manifest
            .config
            .insert("lance.auto_cleanup.policy_interval".into(), "1".into());
        if let Some(key) = key {
            manifest.config.insert(key.into(), "2days".into());
        }
        let error = validate_auto_cleanup_config(&manifest).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message));
    }

    #[rstest::rstest]
    #[case::policy(
        "lance.auto_cleanup.policy",
        r#"{"rules":[{"type":"remove_all","older_than":"30days"}]}"#
    )]
    #[case::shorthand("lance.auto_cleanup.keep_one.per_interval", "1day")]
    fn retention_auto_cleanup_rejects_legacy_activation(#[case] key: &str, #[case] value: &str) {
        let mut manifest = empty_manifest();
        manifest.config.insert(key.into(), value.into());
        manifest
            .config
            .insert("lance.auto_cleanup.interval".into(), "1".into());
        let error = validate_auto_cleanup_config(&manifest).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("policy_interval"));
        manifest.config.remove("lance.auto_cleanup.interval");
        apply_feature_flags(&mut manifest, false, false).unwrap();
        manifest
            .config
            .insert("lance.auto_cleanup.policy_interval".into(), "1".into());
        apply_feature_flags(&mut manifest, false, false).unwrap();
        manifest.config.remove(key);
        let error = validate_auto_cleanup_config(&manifest).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("requires a cleanup policy"));
    }

    #[rstest::rstest]
    #[case::older_than("lance.auto_cleanup.older_than", "7days")]
    #[case::keep_one("lance.auto_cleanup.keep_one.per_interval", "1day")]
    fn retention_policy_conflicts_with_legacy_filters(#[case] key: &str, #[case] value: &str) {
        let mut manifest = empty_manifest();
        manifest
            .config
            .insert("lance.auto_cleanup.policy_interval".into(), "1".into());
        manifest.config.insert(
            "lance.auto_cleanup.policy".into(),
            r#"{"rules":[{"type":"remove_all","older_than":"30days"}]}"#.into(),
        );
        manifest.config.insert(key.into(), value.into());
        let error = validate_auto_cleanup_config(&manifest).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("cannot be combined"));
    }

    #[test]
    fn apply_feature_flags_accepts_inherited_mixed_cleanup_config() {
        let mut manifest = empty_manifest();
        manifest
            .config
            .insert("lance.auto_cleanup.interval".into(), "1".into());
        manifest
            .config
            .insert("lance.auto_cleanup.policy_interval".into(), "1".into());
        manifest.config.insert(
            "lance.auto_cleanup.policy".into(),
            r#"{"rules":[{"type":"remove_all","older_than":"30days"}]}"#.into(),
        );
        assert!(validate_auto_cleanup_config(&manifest).is_err());
        apply_feature_flags(&mut manifest, false, false).unwrap();
    }

    #[rstest::rstest]
    #[case::absent(None, false)]
    #[case::disabled(Some("false"), false)]
    #[case::enabled(Some("true"), true)]
    fn managed_blobs_enabled_parses_schema_metadata(
        #[case] value: Option<&str>,
        #[case] enabled: bool,
    ) {
        let mut schema = empty_manifest().schema;
        if let Some(value) = value {
            schema
                .metadata
                .insert(MANAGED_BLOBS_META_KEY.to_string(), value.to_string());
        }
        assert_eq!(managed_blobs_enabled(&schema).unwrap(), enabled);
    }

    #[test]
    fn managed_blobs_reject_invalid_opt_in() {
        let mut schema = empty_manifest().schema;
        schema
            .metadata
            .insert(MANAGED_BLOBS_META_KEY.to_string(), "invalid".to_string());
        let error = managed_blobs_enabled(&schema).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("lance.blob.managed must be true or false")
        );
    }

    #[test]
    fn enable_managed_blobs_for_new_table_sets_default_only_for_new_v2_2_blob_v2_tables() {
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME};
        use lance_core::datatypes::BLOB_V2_DESC_FIELDS;

        let blob_schema = || {
            let field =
                ArrowField::new("blob", DataType::Struct(BLOB_V2_DESC_FIELDS.clone()), true)
                    .with_metadata(HashMap::from([(
                        ARROW_EXT_NAME_KEY.to_string(),
                        BLOB_V2_EXT_NAME.to_string(),
                    )]));
            Schema::try_from(&ArrowSchema::new(vec![field])).unwrap()
        };

        // 1. Non-Blob table stays untouched.
        let mut non_blob = empty_manifest().schema;
        enable_managed_blobs_for_new_table(&mut non_blob, ConcreteFileVersion::V2_2).unwrap();
        assert!(!non_blob.metadata.contains_key(MANAGED_BLOBS_META_KEY));

        // 2. New v2.2 / v2.3 Blob v2 table gets lance.blob.managed = "true".
        for version in [ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3] {
            let mut schema = blob_schema();
            enable_managed_blobs_for_new_table(&mut schema, version).unwrap();
            assert_eq!(
                schema
                    .metadata
                    .get(MANAGED_BLOBS_META_KEY)
                    .map(String::as_str),
                Some("true")
            );
            assert!(managed_blobs_enabled(&schema).unwrap());
        }

        // 3. v2.1 stays untouched.
        let mut v21 = blob_schema();
        enable_managed_blobs_for_new_table(&mut v21, ConcreteFileVersion::V2_1).unwrap();
        assert!(!v21.metadata.contains_key(MANAGED_BLOBS_META_KEY));

        // 4. Explicit opt-out ("false") is preserved.
        let mut opted_out = blob_schema();
        opted_out
            .metadata
            .insert(MANAGED_BLOBS_META_KEY.to_string(), "false".to_string());
        enable_managed_blobs_for_new_table(&mut opted_out, ConcreteFileVersion::V2_2).unwrap();
        assert_eq!(
            opted_out
                .metadata
                .get(MANAGED_BLOBS_META_KEY)
                .map(String::as_str),
            Some("false")
        );
        assert!(!managed_blobs_enabled(&opted_out).unwrap());

        // 5. Invalid metadata value is rejected.
        let mut invalid = blob_schema();
        invalid
            .metadata
            .insert(MANAGED_BLOBS_META_KEY.to_string(), "maybe".to_string());
        assert!(
            enable_managed_blobs_for_new_table(&mut invalid, ConcreteFileVersion::V2_2).is_err()
        );
    }

    #[test]
    fn tagged_fri_flag_is_supported_and_sticky() {
        let flag = super::Feature::FragmentReuseIndex.mask();
        assert!(super::can_read_dataset(flag));
        assert!(super::can_write_dataset(flag));
        let mut manifest = empty_manifest();
        assert!(FeatureSet::parse(flag, 0).is_err());
        *manifest.reader_feature_word_mut() = flag;
        *manifest.writer_feature_word_mut() = flag;
        super::apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_eq!(manifest.reader_feature_word() & flag, flag);
        assert_eq!(manifest.writer_feature_word() & flag, flag);
    }

    /// The covering fence only works if the bit is one the current released
    /// build already rejects. That build's unknown boundary is 128, so the bit
    /// has to be 128 and this build has to have moved its own boundary past it
    /// -- otherwise either that build accepts a covering dataset, or we refuse
    /// our own.
    #[test]
    fn test_covered_index_metadata_fences_older_builds_only() {
        assert_eq!(
            Feature::CoveredIndexMetadata.mask(),
            128,
            "the fence must sit on the boundary the released build shipped with"
        );
        assert!(
            can_read_dataset(Feature::CoveredIndexMetadata.mask()),
            "this build implements covering, so it must accept its own datasets"
        );
        assert!(can_write_dataset(Feature::CoveredIndexMetadata.mask()));
        // A build whose boundary is still 128 refuses the bit, which is the fence;
        // the module-level `const _` assertion keeps it at or above that boundary.
    }

    #[test]
    fn test_index_feature_flags_flag_is_reserved_and_paired() {
        assert_eq!(Feature::IndexFeatureFlags.mask(), 1 << 24);
        assert!(!can_read_dataset(Feature::IndexFeatureFlags.mask()));
        assert!(!can_write_dataset(Feature::IndexFeatureFlags.mask()));
        let mut manifest = empty_manifest();
        *manifest.reader_feature_word_mut() = Feature::IndexFeatureFlags.mask();
        *manifest.writer_feature_word_mut() = Feature::IndexFeatureFlags.mask();
        for result in [
            ensure_can_read_manifest(&manifest),
            ensure_can_write_manifest(&manifest),
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
            let message = error.to_string();
            assert!(message.contains("index_feature_flags (bit 24)"), "{error}");
            assert!(message.contains(FEATURES_URL), "{error}");
        }

        for (reader, writer) in [
            (Feature::IndexFeatureFlags.mask(), 0),
            (0, Feature::IndexFeatureFlags.mask()),
        ] {
            let error = FeatureSet::parse(reader, writer).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
            assert!(error.to_string().contains("index_feature_flags"), "{error}");
        }
    }

    #[test]
    fn test_btree_key_layout_flag_fences_writes_without_blocking_reads() {
        let mut manifest = empty_manifest();
        *manifest.writer_feature_word_mut() = Feature::BtreeKeyLayout.mask();
        ensure_can_read_manifest(&manifest).unwrap();
        let error = ensure_can_write_manifest(&manifest).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("cannot be written"));
        assert!(!can_read_dataset(Feature::BtreeKeyLayout.mask()));
        assert!(!can_write_dataset(Feature::BtreeKeyLayout.mask()));
        assert_eq!(Feature::BtreeKeyLayout.mask(), 1 << 22);
    }

    /// Content that needs a feature is refused until the table enables it, and the
    /// message names the feature and how to enable it.
    #[rstest::rstest]
    #[case::allocated_clustering(Feature::ObjectMetadata, |m: &mut Manifest| m.max_clustering_id = 3)]
    #[case::fragment_metadata(Feature::ObjectMetadata, |m: &mut Manifest| {
        let mut fragment = crate::format::Fragment::new(0);
        fragment.metadata.insert("org.example.unknown".into(), "opaque".into());
        m.fragments = std::sync::Arc::new(vec![fragment]);
    })]
    #[case::spilled_lineage(Feature::SpilledRowLineage, |m: &mut Manifest| {
        let mut fragment = crate::format::Fragment::new(0);
        fragment.row_id_meta = Some(crate::format::RowIdMeta::Column);
        m.fragments = std::sync::Arc::new(vec![fragment]);
    })]
    #[case::deletion_path(Feature::DeletionFilePaths, |m: &mut Manifest| {
        m.fragments = std::sync::Arc::new(vec![fragment_with_deletion_path(Some("a/b.bin"))]);
    })]
    fn test_content_needs_its_feature_enabled(
        #[case] feature: Feature,
        #[case] add_content: fn(&mut Manifest),
    ) {
        let mut manifest = empty_manifest();
        assert!(!is_feature_in_use(&manifest, &[], feature).unwrap());
        add_content(&mut manifest);
        assert!(is_feature_in_use(&manifest, &[], feature).unwrap());

        let error = finalize_feature_flags(&mut manifest, None, false).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let fix = format!("update_features(enable=[\"{}\"])", feature.name());
        assert!(error.to_string().contains(&fix), "{error}");

        manifest.feature_set = manifest.feature_set.with(&[feature]).unwrap();
        finalize_feature_flags(&mut manifest, None, false).unwrap();
        assert!(manifest.feature_set.contains(feature));

        // It stays enabled when the content that used it is gone.
        let mut emptied = empty_manifest();
        emptied.feature_set = manifest.feature_set;
        finalize_feature_flags(&mut emptied, Some(&[]), false).unwrap();
        assert!(emptied.feature_set.contains(feature));
    }

    #[test]
    fn covering_fts_membership_needs_object_metadata() {
        let mut index = crate::transaction::test_support::sample_index_metadata("fts");
        index.index_details = Some(std::sync::Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/lance.table.InvertedIndexDetails".into(),
            value: vec![],
        }));
        index.index_version = 4;
        let mut manifest = empty_manifest();
        finalize_feature_flags(&mut manifest, Some(std::slice::from_ref(&index)), false).unwrap();
        index.covering_fields.push(1);
        let error = finalize_feature_flags(&mut manifest, Some(&[index]), false).unwrap_err();
        assert!(error.to_string().contains("object_metadata"), "{error}");
    }

    #[test]
    fn test_row_addr_index_writer_fence_is_supported() {
        assert_eq!(Feature::RowAddrIndices.mask(), 1 << 18);
        assert!(can_write_dataset(Feature::RowAddrIndices.mask()));
        let mut manifest = empty_manifest();
        *manifest.writer_feature_word_mut() = Feature::RowAddrIndices.mask();
        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_eq!(
            manifest.reader_feature_word() & Feature::RowAddrIndices.mask(),
            0
        );
        assert_ne!(
            manifest.writer_feature_word() & Feature::RowAddrIndices.mask(),
            0
        );
    }

    #[test]
    fn test_zone_write_seed_flag_is_supported_and_sticky() {
        assert_eq!(Feature::ZoneWriteSeeds.mask(), 1 << 16);
        // This build implements version 1 seeds: flagged datasets stay
        // readable and writable here, while pre-flag builds refuse them.
        assert!(can_read_dataset(Feature::ZoneWriteSeeds.mask()));
        assert!(can_write_dataset(Feature::ZoneWriteSeeds.mask()));

        let mut manifest = empty_manifest();
        *manifest.reader_feature_word_mut() = Feature::ZoneWriteSeeds.mask();
        *manifest.writer_feature_word_mut() = Feature::ZoneWriteSeeds.mask();
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_eq!(
            manifest.reader_feature_word(),
            Feature::ZoneWriteSeeds.mask()
        );
        assert_eq!(
            manifest.writer_feature_word(),
            Feature::ZoneWriteSeeds.mask()
        );

        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();
    }

    #[rstest::rstest]
    #[case::absent(&[])]
    #[case::enabled(&[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true")])]
    #[case::disabled(&[(ZONE_WRITE_SEEDS_ENABLED_KEY, "false")])]
    #[case::size(&[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true"), (ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "8")])]
    #[case::size_without_enabled(&[(ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "1")])]
    #[case::largest_size(&[(ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "4294967295")])]
    #[case::null_bitmap(&[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true"), (ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY, "true")])]
    #[case::no_null_bitmap(&[(ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY, "false")])]
    #[case::unrelated_key(&[("lance.zone_write_seedsx", "1"), ("other.key", "x")])]
    #[case::version_0(&[(ZONE_WRITE_SEEDS_VERSION_KEY, "0")])]
    #[case::unknown_key(&[("lance.zone_write_seeds.rows_per_zonee", "8")])]
    #[case::unknown_key_with_enabled_change(&[
        ("lance.zone_write_seeds.future_setting", "anything"),
        (ZONE_WRITE_SEEDS_ENABLED_KEY, "false"),
    ])]
    #[case::all_keys_with_version(&[
        (ZONE_WRITE_SEEDS_ENABLED_KEY, "true"),
        (ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "16"),
        (ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY, "false"),
        (ZONE_WRITE_SEEDS_VERSION_KEY, "1"),
    ])]
    fn test_zone_write_seeds_config_accepts_valid_values(#[case] entries: &[(&str, &str)]) {
        let mut manifest = empty_manifest();
        for (key, value) in entries {
            manifest.config.insert(key.to_string(), value.to_string());
        }
        validate_zone_write_seeds_config(&manifest).unwrap();
    }

    #[rstest::rstest]
    #[case::enabled_yes(ZONE_WRITE_SEEDS_ENABLED_KEY, "yes")]
    #[case::enabled_uppercase(ZONE_WRITE_SEEDS_ENABLED_KEY, "TRUE")]
    #[case::enabled_empty(ZONE_WRITE_SEEDS_ENABLED_KEY, "")]
    #[case::null_bitmap_yes(ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY, "yes")]
    #[case::null_bitmap_empty(ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY, "")]
    #[case::zero_size(ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "0")]
    #[case::negative_size(ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "-4")]
    #[case::garbage_size(ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "many")]
    #[case::too_large_size(ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "4294967296")]
    #[case::version_2(ZONE_WRITE_SEEDS_VERSION_KEY, "2")]
    #[case::version_bool(ZONE_WRITE_SEEDS_VERSION_KEY, "true")]
    fn test_zone_write_seeds_config_rejects_invalid_values(#[case] key: &str, #[case] value: &str) {
        let mut manifest = empty_manifest();
        manifest.config.insert(key.to_string(), value.to_string());
        let error = validate_zone_write_seeds_config(&manifest).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let message = error.to_string();
        assert!(message.contains(key), "{message}");
        assert!(message.contains(&format!("{value:?}")), "{message}");
    }

    #[test]
    fn test_zone_write_seeds_config_rejects_invalid_value_beside_unknown_key() {
        let mut manifest = empty_manifest();
        manifest.config.insert(
            "lance.zone_write_seeds.future_setting".to_string(),
            "anything".to_string(),
        );
        manifest
            .config
            .insert(ZONE_WRITE_SEEDS_ENABLED_KEY.to_string(), "yes".to_string());
        let error = validate_zone_write_seeds_config(&manifest).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains(ZONE_WRITE_SEEDS_ENABLED_KEY),
            "{error}"
        );
    }

    #[rstest::rstest]
    #[case::absent(&[], None)]
    #[case::disabled(&[(ZONE_WRITE_SEEDS_ENABLED_KEY, "false")], None)]
    #[case::size_without_enabled(&[(ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "16")], None)]
    #[case::unparsable_enabled(
        &[(ZONE_WRITE_SEEDS_ENABLED_KEY, "yes"), (ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "16")],
        None
    )]
    #[case::default_size(&[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true")], Some((ROWS_PER_ZONE_DEFAULT, true)))]
    #[case::explicit_size(
        &[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true"), (ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "16")],
        Some((16, true))
    )]
    #[case::zero_size(
        &[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true"), (ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "0")],
        Some((ROWS_PER_ZONE_DEFAULT, true))
    )]
    #[case::negative_size(
        &[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true"), (ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "-4")],
        Some((ROWS_PER_ZONE_DEFAULT, true))
    )]
    #[case::unparsable_size(
        &[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true"), (ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "many")],
        Some((ROWS_PER_ZONE_DEFAULT, true))
    )]
    #[case::too_large_size(
        &[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true"), (ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY, "4294967296")],
        Some((ROWS_PER_ZONE_DEFAULT, true))
    )]
    #[case::null_bitmap(
        &[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true"), (ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY, "true")],
        Some((ROWS_PER_ZONE_DEFAULT, true))
    )]
    #[case::no_null_bitmap(
        &[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true"), (ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY, "false")],
        Some((ROWS_PER_ZONE_DEFAULT, false))
    )]
    #[case::unparsable_null_bitmap(
        &[(ZONE_WRITE_SEEDS_ENABLED_KEY, "true"), (ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY, "yes")],
        Some((ROWS_PER_ZONE_DEFAULT, true))
    )]
    #[case::null_bitmap_without_enabled(&[(ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY, "true")], None)]
    fn test_zone_write_seeds_config_from_config(
        #[case] entries: &[(&str, &str)],
        #[case] expected: Option<(u64, bool)>,
    ) {
        let config: HashMap<String, String> = entries
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        assert_eq!(
            ZoneWriteSeedsConfig::from_config(&config),
            expected.map(|(rows_per_zone, store_null_bitmap)| ZoneWriteSeedsConfig {
                rows_per_zone,
                store_null_bitmap,
            })
        );
    }

    #[test]
    fn test_decimal32_and_decimal64_flag_is_supported_paired_and_sticky() {
        assert_eq!(Feature::Decimal32AndDecimal64.mask(), 1 << 23);
        assert_eq!(UNKNOWN_FEATURE_MASK, 1 << 28);
        assert!(can_read_dataset(Feature::Decimal32AndDecimal64.mask()));
        assert!(can_write_dataset(Feature::Decimal32AndDecimal64.mask()));

        let mut manifest = empty_manifest();
        *manifest.reader_feature_word_mut() = Feature::Decimal32AndDecimal64.mask();
        *manifest.writer_feature_word_mut() = Feature::Decimal32AndDecimal64.mask();
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_eq!(
            manifest.reader_feature_word(),
            Feature::Decimal32AndDecimal64.mask()
        );
        assert_eq!(
            manifest.writer_feature_word(),
            Feature::Decimal32AndDecimal64.mask()
        );

        let flag = Feature::Decimal32AndDecimal64.mask();
        for (reader, writer) in [(flag, 0), (0, flag)] {
            let error = FeatureSet::parse(reader, writer).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }));
            assert!(
                error.to_string().contains("decimal32_and_decimal64"),
                "{error}"
            );
        }
    }

    fn decimal_manifest(
        data_type: arrow_schema::DataType,
        version: lance_file::version::ConcreteFileVersion,
        flags: u64,
    ) -> Manifest {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("i", arrow_schema::DataType::Int32, false),
            ArrowField::new("d", data_type, true),
        ]);
        let mut manifest = Manifest::new(
            Schema::try_from(&arrow_schema).unwrap(),
            Arc::new(vec![]),
            DataStorageFormat::new(version),
            HashMap::new(),
        );
        *manifest.reader_feature_word_mut() = flags;
        *manifest.writer_feature_word_mut() = flags;
        manifest
    }

    /// The schema spec makes readers reject a manifest whose schema holds a
    /// `decimal:32` or `decimal:64` field, at any depth, without both bits or
    /// below data storage version 2.3.
    #[rstest::rstest]
    #[case::decimal32_with_bits(
        arrow_schema::DataType::Decimal32(9, 2),
        lance_file::version::ConcreteFileVersion::V2_3,
        Feature::Decimal32AndDecimal64.mask(),
        None
    )]
    #[case::decimal32_without_bits(
        arrow_schema::DataType::Decimal32(9, 2),
        lance_file::version::ConcreteFileVersion::V2_3,
        0,
        Some("does not set both FLAG_DECIMAL32_AND_DECIMAL64 bits")
    )]
    #[case::decimal64_below_v2_3(
        arrow_schema::DataType::Decimal64(18, 2),
        lance_file::version::ConcreteFileVersion::V2_2,
        Feature::Decimal32AndDecimal64.mask(),
        Some("requires data storage version 2.3 or later")
    )]
    #[case::nested_fixed_size_list_without_bits(
        arrow_schema::DataType::FixedSizeList(
            std::sync::Arc::new(arrow_schema::Field::new(
                "item",
                arrow_schema::DataType::FixedSizeList(
                    std::sync::Arc::new(arrow_schema::Field::new(
                        "item",
                        arrow_schema::DataType::Decimal64(18, 2),
                        true
                    )),
                    2
                ),
                true
            )),
            3
        ),
        lance_file::version::ConcreteFileVersion::V2_3,
        0,
        Some("does not set both FLAG_DECIMAL32_AND_DECIMAL64 bits")
    )]
    #[case::struct_child_without_bits(
        arrow_schema::DataType::Struct(arrow_schema::Fields::from(vec![
            arrow_schema::Field::new("price", arrow_schema::DataType::Decimal32(9, 2), true)
        ])),
        lance_file::version::ConcreteFileVersion::V2_3,
        0,
        Some("does not set both FLAG_DECIMAL32_AND_DECIMAL64 bits")
    )]
    #[case::decimal128_on_v2_2(
        arrow_schema::DataType::Decimal128(10, 2),
        lance_file::version::ConcreteFileVersion::V2_2,
        0,
        None
    )]
    fn test_decimal32_and_decimal64_manifest_requires_bits_and_v2_3(
        #[case] data_type: arrow_schema::DataType,
        #[case] version: lance_file::version::ConcreteFileVersion,
        #[case] flags: u64,
        #[case] expected: Option<&str>,
    ) {
        let manifest = decimal_manifest(data_type, version, flags);
        for (name, result) in [
            ("read", ensure_can_read_manifest(&manifest)),
            ("write", ensure_can_write_manifest(&manifest)),
        ] {
            match expected {
                None => result.unwrap(),
                Some(expected) => {
                    let error = result.unwrap_err();
                    assert!(
                        matches!(error, Error::CorruptFile { .. }),
                        "{name}: {error}"
                    );
                    assert!(error.to_string().contains(expected), "{name}: {error}");
                }
            }
        }
    }

    #[test]
    fn test_zone_write_seeds_require_both_feature_bits() {
        let flag = Feature::ZoneWriteSeeds.mask();
        for (reader, writer) in [(flag, 0), (0, flag)] {
            let error = FeatureSet::parse(reader, writer).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }));
            assert!(error.to_string().contains("zone_write_seeds"));
        }
    }

    #[rstest::rstest]
    #[case::absent(None, true)]
    #[case::v0(Some("0"), true)]
    #[case::v1(Some("1"), true)]
    #[case::v2(Some("2"), false)]
    #[case::bool_true(Some("true"), false)]
    #[case::empty(Some(""), false)]
    fn test_validate_zone_write_seeds_version_config(
        #[case] value: Option<&str>,
        #[case] valid: bool,
    ) {
        let mut manifest = empty_manifest();
        if let Some(value) = value {
            manifest
                .config
                .insert(ZONE_WRITE_SEEDS_VERSION_KEY.to_string(), value.to_string());
        }
        let result = validate_zone_write_seeds_version_config(&manifest);
        assert_eq!(result.is_ok(), valid, "{value:?}: {result:?}");
        if !valid {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(
                error.to_string().contains(ZONE_WRITE_SEEDS_VERSION_KEY),
                "{error}"
            );
        }
    }

    #[rstest::rstest]
    #[case::unflagged_absent(false, None, false)]
    #[case::unflagged_v0(false, Some("0"), false)]
    #[case::unflagged_v1_without_flag(false, Some("1"), false)]
    #[case::flagged_absent(true, None, true)]
    #[case::flagged_v1(true, Some("1"), true)]
    #[case::flagged_pinned_v0(true, Some("0"), false)]
    fn test_write_v1_zone_write_seeds_policy(
        #[case] flagged: bool,
        #[case] config_value: Option<&str>,
        #[case] expected_v1: bool,
    ) {
        let mut manifest = empty_manifest();
        if flagged {
            *manifest.reader_feature_word_mut() = Feature::ZoneWriteSeeds.mask();
            *manifest.writer_feature_word_mut() = Feature::ZoneWriteSeeds.mask();
        }
        if let Some(value) = config_value {
            manifest
                .config
                .insert(ZONE_WRITE_SEEDS_VERSION_KEY.to_string(), value.to_string());
        }
        assert_eq!(write_v1_zone_write_seeds(&manifest), expected_v1);
        assert_eq!(
            zone_write_seeds_v1_enabled(&manifest),
            config_value == Some("1")
        );
    }

    #[test]
    fn test_local_fragment_aliases_are_paired_and_stay_enabled() {
        assert_eq!(Feature::LocalFragmentAliases.mask(), 1 << 20);
        assert!(can_read_dataset(Feature::LocalFragmentAliases.mask()));
        assert!(can_write_dataset(Feature::LocalFragmentAliases.mask()));

        for (reader, writer) in [
            (Feature::LocalFragmentAliases.mask(), 0),
            (0, Feature::LocalFragmentAliases.mask()),
        ] {
            let error = FeatureSet::parse(reader, writer).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
            assert!(
                error.to_string().contains("local_fragment_aliases"),
                "{error}"
            );
        }

        let mut manifest = empty_manifest();
        *manifest.reader_feature_word_mut() = Feature::LocalFragmentAliases.mask();
        *manifest.writer_feature_word_mut() = Feature::LocalFragmentAliases.mask();
        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();

        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(
            manifest.reader_feature_word() & Feature::LocalFragmentAliases.mask(),
            0
        );
        assert_ne!(
            manifest.writer_feature_word() & Feature::LocalFragmentAliases.mask(),
            0
        );
        // Enabled is not the same as used: losing the last aliased segment keeps it.
        finalize_feature_flags(&mut manifest, Some(&[]), false).unwrap();
        assert!(manifest.feature_set.contains(Feature::LocalFragmentAliases));
    }

    #[test]
    fn test_fragment_tree_flag_is_reserved_not_supported() {
        assert_eq!(Feature::FragmentTree.mask(), 4096);
        assert_eq!(
            Feature::FragmentTree.mask()
                & (Feature::FragReuseWithStableRowIds.mask() | Feature::FragmentReuseIndex.mask()),
            0
        );
        assert!(!can_read_dataset(Feature::FragmentTree.mask()));
        assert!(!can_write_dataset(Feature::FragmentTree.mask()));
    }

    #[test]
    fn test_frag_reuse_with_stable_row_ids_flag_is_supported() {
        // v12.0.0's unknown boundary, so clients released before this support refuse it.
        assert_eq!(Feature::FragReuseWithStableRowIds.mask(), 512);
        // Support must not depend on enabling unrelated experimental formats.
        let supported = supported_flags_when(false);
        let flags = Feature::StableRowIds.mask() | Feature::FragReuseWithStableRowIds.mask();
        assert_eq!(flags & !supported, 0);
        assert!(can_read_dataset(flags));
        assert!(can_write_dataset(flags));
    }

    #[test]
    fn test_independent_covering_fields_flag_is_supported() {
        assert_eq!(Feature::IndependentCoveringFields.mask(), 8192);
        assert_eq!(COVERING_FLAGS & !supported_flags_when(false), 0);
        let mut manifest = empty_manifest();
        assert_eq!(CoveringContract::of(&manifest), CoveringContract::Suffix);
        *manifest.reader_feature_word_mut() = COVERING_FLAGS;
        *manifest.writer_feature_word_mut() = COVERING_FLAGS;
        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();
        assert_eq!(
            CoveringContract::of(&manifest),
            CoveringContract::Independent
        );
    }

    /// The independent bit changes how every index entry reads, so it is only
    /// meaningful with itself and the covering bit in both words.
    #[rstest::rstest]
    #[case::reader_only(
        COVERING_FLAGS,
        Feature::CoveredIndexMetadata.mask(),
        "only one of the independent_covering_fields"
    )]
    #[case::writer_only(
        Feature::CoveredIndexMetadata.mask(),
        COVERING_FLAGS,
        "only one of the independent_covering_fields"
    )]
    #[case::without_covering_bit(
        Feature::IndependentCoveringFields.mask(),
        Feature::IndependentCoveringFields.mask(),
        "without the covered_index_metadata feature"
    )]
    #[case::covering_bit_in_one_word(
        COVERING_FLAGS,
        Feature::IndependentCoveringFields.mask(),
        "only one of the covered_index_metadata"
    )]
    fn independent_covering_fields_require_both_bits_in_both_words(
        #[case] reader: u64,
        #[case] writer: u64,
        #[case] expected: &str,
    ) {
        let error = FeatureSet::parse(reader, writer).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
        assert!(error.to_string().contains(expected), "{error}");
    }

    #[rstest::rstest]
    #[case::suffix(Feature::CoveredIndexMetadata.mask())]
    #[case::independent(COVERING_FLAGS)]
    fn apply_feature_flags_carries_the_covering_bits_across_its_reset(#[case] flags: u64) {
        let mut manifest = empty_manifest();
        *manifest.reader_feature_word_mut() = flags;
        *manifest.writer_feature_word_mut() = flags;

        apply_feature_flags(&mut manifest, false, false).unwrap();

        assert_eq!(manifest.reader_feature_word(), flags);
        assert_eq!(manifest.writer_feature_word(), flags);
    }

    #[test]
    fn test_read_check() {
        assert!(can_read_dataset(0));
        assert!(can_read_dataset(super::Feature::DeletionFiles.mask()));
        assert!(can_read_dataset(super::Feature::StableRowIds.mask()));
        assert!(can_read_dataset(
            super::Feature::UseV2FormatDeprecated.mask()
        ));
        assert!(can_read_dataset(super::Feature::TableConfig.mask()));
        assert!(can_read_dataset(super::Feature::BasePaths.mask()));
        assert!(can_read_dataset(
            super::Feature::DisableTransactionFile.mask()
        ));
        assert!(can_read_dataset(super::Feature::NonReusableFieldIds.mask()));
        assert!(can_read_dataset(
            super::Feature::MixedDataFileVersions.mask()
        ));
        // Overlay support is gated on the build profile / env opt-in, so the
        // flag is readable exactly when overlays are enabled (see
        // test_data_overlay_flag_release_gating for the full policy).
        assert_eq!(
            can_read_dataset(super::Feature::UnstableDataOverlayFiles.mask()),
            data_overlay_files_enabled()
        );
        assert!(can_read_dataset(
            super::Feature::DeletionFiles.mask()
                | super::Feature::StableRowIds.mask()
                | super::Feature::UseV2FormatDeprecated.mask()
        ));
        assert!(!can_read_dataset(UNKNOWN_FEATURE_MASK));
    }

    #[test]
    fn test_data_overlay_flag_release_gating() {
        // Release default (overlays disabled): the overlay flag is treated as
        // unknown so the dataset is refused, while other known flags still pass.
        let supported = supported_flags_when(false);
        assert_eq!(supported & Feature::UnstableDataOverlayFiles.mask(), 0);
        assert_eq!(Feature::DeletionFiles.mask() & !supported, 0);
        assert_ne!(Feature::UnstableDataOverlayFiles.mask() & !supported, 0);
        // Enabled (debug or env opt-in): the overlay flag is understood.
        let supported = supported_flags_when(true);
        assert_eq!(Feature::UnstableDataOverlayFiles.mask() & !supported, 0);
    }

    #[test]
    fn test_spilled_row_lineage_flag_is_stable() {
        assert_eq!(Feature::SpilledRowLineage.mask(), 2048);
        // Support must not depend on enabling unrelated experimental formats.
        let supported = supported_flags_when(false);
        let flags = Feature::StableRowIds.mask() | Feature::SpilledRowLineage.mask();
        assert_eq!(flags & !supported, 0);
        assert!(can_read_dataset(flags));
        assert!(can_write_dataset(flags));
        for unsupported in [
            Feature::UnstableDataOverlayFiles.mask(),
            Feature::FragmentTree.mask(),
            UNKNOWN_FEATURE_MASK,
        ] {
            assert_ne!(unsupported & !supported, 0);
        }
    }

    #[test]
    fn test_apply_feature_flags_sets_overlay_flag() {
        use crate::format::overlay::{DataOverlayFile, OverlayCoverage};
        use crate::format::{DataFile, DataStorageFormat, Fragment};
        use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
        use lance_core::datatypes::Schema;
        use roaring::RoaringBitmap;
        use std::collections::HashMap;
        use std::sync::Arc;

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "id",
            arrow_schema::DataType::Int64,
            false,
        )]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let mut fragment = Fragment::new(0);
        fragment.overlays = vec![DataOverlayFile {
            data_file: DataFile::new_legacy_from_fields("o.lance", vec![0], None),
            coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
            committed_version: 1,
        }];
        let mut manifest = Manifest::new(
            schema,
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(
            manifest.reader_feature_word() & Feature::UnstableDataOverlayFiles.mask(),
            0
        );
        assert_ne!(
            manifest.writer_feature_word() & Feature::UnstableDataOverlayFiles.mask(),
            0
        );

        // A build that does not understand overlays refuses to publish them.
        let err = validate_data_overlay_files_when(&manifest, false).unwrap_err();
        assert!(
            err.to_string()
                .contains(ENABLE_UNSTABLE_DATA_OVERLAY_FILES_ENV),
            "{err}"
        );
        validate_data_overlay_files_when(&manifest, true).unwrap();
        manifest.fragments = Arc::new(vec![Fragment::new(0)]);
        validate_data_overlay_files_when(&manifest, false).unwrap();
    }

    #[test]
    fn test_write_check() {
        assert!(can_write_dataset(0));
        assert!(can_write_dataset(super::Feature::DeletionFiles.mask()));
        assert!(can_write_dataset(super::Feature::StableRowIds.mask()));
        assert!(can_write_dataset(
            super::Feature::UseV2FormatDeprecated.mask()
        ));
        assert!(can_write_dataset(super::Feature::TableConfig.mask()));
        assert!(can_write_dataset(super::Feature::BasePaths.mask()));
        assert!(can_write_dataset(
            super::Feature::DisableTransactionFile.mask()
        ));
        assert!(can_write_dataset(
            super::Feature::NonReusableFieldIds.mask()
        ));
        assert!(can_write_dataset(
            super::Feature::MixedDataFileVersions.mask()
        ));
        // Overlay support is gated on the build profile / env opt-in, so the
        // flag is writable exactly when overlays are enabled (see
        // test_data_overlay_flag_release_gating for the full policy).
        assert_eq!(
            can_write_dataset(super::Feature::UnstableDataOverlayFiles.mask()),
            data_overlay_files_enabled()
        );
        assert!(can_write_dataset(
            super::Feature::DeletionFiles.mask()
                | super::Feature::StableRowIds.mask()
                | super::Feature::UseV2FormatDeprecated.mask()
                | super::Feature::TableConfig.mask()
                | super::Feature::BasePaths.mask()
        ));
        assert!(!can_write_dataset(UNKNOWN_FEATURE_MASK));
    }

    #[test]
    fn test_base_paths_feature_flags() {
        use crate::format::{DataStorageFormat, Manifest};
        use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
        use lance_core::datatypes::Schema;
        use std::collections::HashMap;
        use std::sync::Arc;
        // Create a basic schema for testing
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "test_field",
            arrow_schema::DataType::Int64,
            false,
        )]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        // Test 1: Normal dataset (no base_paths) should not have FLAG_BASE_PATHS
        let mut normal_manifest = Manifest::new(
            schema.clone(),
            Arc::new(vec![]),
            DataStorageFormat::default(),
            HashMap::new(), // Empty base_paths
        );
        apply_feature_flags(&mut normal_manifest, false, false).unwrap();
        assert_eq!(
            normal_manifest.reader_feature_word() & Feature::BasePaths.mask(),
            0
        );
        assert_eq!(
            normal_manifest.writer_feature_word() & Feature::BasePaths.mask(),
            0
        );
        // Test 2: Dataset with base_paths (shallow clone or multi-base) should have FLAG_BASE_PATHS
        let mut base_paths: HashMap<u32, BasePath> = HashMap::new();
        base_paths.insert(
            1,
            BasePath::new(
                1,
                "file:///path/to/original".to_string(),
                Some("test_ref".to_string()),
                true,
            ),
        );
        let mut multi_base_manifest = Manifest::new(
            schema,
            Arc::new(vec![]),
            DataStorageFormat::default(),
            base_paths,
        );
        apply_feature_flags(&mut multi_base_manifest, false, false).unwrap();
        assert_ne!(
            multi_base_manifest.reader_feature_word() & Feature::BasePaths.mask(),
            0
        );
        assert_ne!(
            multi_base_manifest.writer_feature_word() & Feature::BasePaths.mask(),
            0
        );
    }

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
        finalize_feature_flags(&mut next, Some(&[]), false).unwrap();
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

    #[test]
    fn test_refusal_names_features_versions_and_the_docs() {
        let mut manifest = empty_manifest();
        manifest.writer_version = Some(WriterVersion {
            library: "lance".into(),
            version: "99.2.0".into(),
            prerelease: Some("beta.1".into()),
            build_metadata: None,
        });
        *manifest.reader_feature_word_mut() = UNKNOWN_FEATURE_MASK | Feature::FragmentTree.mask();
        let error = ensure_can_read_manifest(&manifest).unwrap_err().to_string();
        let expected = format!(
            "Requires reader features not supported by Lance {}: fragment_tree (bit 12), bit 28. \
             Last written by lance 99.2.0-beta.1. See {FEATURES_URL}",
            env!("CARGO_PKG_VERSION")
        );
        assert!(error.contains(&expected), "{error}");
    }

    fn fragment_with_deletion_path(path: Option<&str>) -> Fragment {
        let mut fragment = Fragment::new(1);
        fragment.deletion_file = Some(DeletionFile {
            read_version: 1,
            id: 1,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: path.map(str::to_owned),
            inline: None,
        });
        fragment
    }

    #[test]
    fn apply_feature_flags_carries_sticky_paired_bits_across_its_reset() {
        let mut manifest = empty_manifest();
        *manifest.reader_feature_word_mut() = Feature::MixedDataFileVersions.mask();
        *manifest.writer_feature_word_mut() = Feature::MixedDataFileVersions.mask();

        apply_feature_flags(&mut manifest, false, false).unwrap();

        assert_ne!(
            manifest.reader_feature_word() & Feature::MixedDataFileVersions.mask(),
            0
        );
        assert_ne!(
            manifest.writer_feature_word() & Feature::MixedDataFileVersions.mask(),
            0
        );
    }

    #[test]
    fn paired_validation_rejects_half_set_mixed_version_capability() {
        for (reader, writer) in [
            (Feature::MixedDataFileVersions.mask(), 0),
            (0, Feature::MixedDataFileVersions.mask()),
        ] {
            let err = FeatureSet::parse(reader, writer).unwrap_err();

            assert!(
                err.to_string().contains("mixed_data_file_versions"),
                "{err}"
            );
        }
    }

    #[test]
    fn writer_gate_accepts_mixed_capability_and_rejects_unknown_flags() {
        let mut manifest = empty_manifest();
        *manifest.reader_feature_word_mut() = Feature::MixedDataFileVersions.mask();
        *manifest.writer_feature_word_mut() = Feature::MixedDataFileVersions.mask();
        ensure_can_write_manifest(&manifest).unwrap();

        *manifest.writer_feature_word_mut() |= UNKNOWN_FEATURE_MASK;
        let err = ensure_can_write_manifest(&manifest).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
        assert!(err.to_string().contains("cannot be written"), "{err}");
    }

    #[rstest::rstest]
    fn apply_feature_flags_sets_writer_gate_for_explicit_non_reusable_field_id_activation(
        #[values(false, true)] managed_blobs: bool,
    ) {
        let mut manifest = empty_manifest();
        let managed_blob_flags = if managed_blobs {
            Feature::ManagedBlobs.mask()
        } else {
            0
        };
        *manifest.reader_feature_word_mut() = managed_blob_flags;
        *manifest.writer_feature_word_mut() = managed_blob_flags;
        manifest.activate_non_reusable_field_ids();

        apply_feature_flags(&mut manifest, false, false).unwrap();

        assert_eq!(
            manifest.reader_feature_word() & Feature::NonReusableFieldIds.mask(),
            0
        );
        assert_ne!(
            manifest.writer_feature_word() & Feature::NonReusableFieldIds.mask(),
            0
        );
        assert_eq!(
            manifest.reader_feature_word() & Feature::ManagedBlobs.mask(),
            managed_blob_flags
        );
        assert_eq!(
            manifest.writer_feature_word() & Feature::ManagedBlobs.mask(),
            managed_blob_flags
        );
    }

    #[test]
    fn apply_feature_flags_rejects_non_reusable_field_id_reader_flag() {
        let mut manifest = empty_manifest();
        manifest.activate_non_reusable_field_ids();
        *manifest.reader_feature_word_mut() |= Feature::NonReusableFieldIds.mask();
        *manifest.writer_feature_word_mut() |= Feature::NonReusableFieldIds.mask();

        let err = apply_feature_flags(&mut manifest, false, false).unwrap_err();

        assert!(
            err.to_string().contains("only require writer support"),
            "{err}"
        );
    }

    #[test]
    fn non_reusable_field_id_marker_and_writer_gate_must_agree() {
        let mut activated_without_gate = empty_manifest();
        activated_without_gate.activate_non_reusable_field_ids();
        assert!(validate_non_reusable_field_id_flags(&activated_without_gate).is_err());

        let mut gate_without_marker = empty_manifest();
        *gate_without_marker.writer_feature_word_mut() |= Feature::NonReusableFieldIds.mask();
        assert!(validate_non_reusable_field_id_flags(&gate_without_marker).is_err());

        let mut writer_only = empty_manifest();
        writer_only.activate_non_reusable_field_ids();
        *writer_only.writer_feature_word_mut() |= Feature::NonReusableFieldIds.mask();
        validate_non_reusable_field_id_flags(&writer_only).unwrap();

        let mut paired = writer_only.clone();
        *paired.reader_feature_word_mut() |= Feature::NonReusableFieldIds.mask();
        assert!(validate_non_reusable_field_id_flags(&paired).is_err());

        let mut reader_without_activation = empty_manifest();
        *reader_without_activation.reader_feature_word_mut() |= Feature::NonReusableFieldIds.mask();
        assert!(validate_non_reusable_field_id_flags(&reader_without_activation).is_err());
    }

    #[test]
    fn managed_capability_is_paired_and_sticky() {
        let flag = Feature::ManagedBlobs.mask();
        for (reader, writer) in [(flag, 0), (0, flag)] {
            let error = FeatureSet::parse(reader, writer).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }));
            assert!(error.to_string().contains("managed_blobs"));
        }

        let mut source = empty_manifest();
        *source.reader_feature_word_mut() = flag;
        *source.writer_feature_word_mut() = flag;
        ensure_can_read_manifest(&source).unwrap();
        ensure_can_write_manifest(&source).unwrap();
        let mut destination = empty_manifest();
        destination.feature_set = source.feature_set;
        apply_feature_flags(&mut destination, false, false).unwrap();
        assert!(destination.has_managed_blobs());
        assert_eq!(
            destination.writer_feature_word() & Feature::ManagedBlobs.mask(),
            Feature::ManagedBlobs.mask()
        );
        // The released v11.0.0 client only accepts bits below 128.
        assert_ne!(destination.reader_feature_word() & !(128 - 1), 0);
    }

    #[test]
    fn test_index_minor_versions_are_opt_in_and_sticky() {
        assert_eq!(Feature::IndexMinorVersions.mask(), 1 << 25);
        let segment = || crate::format::IndexMetadata {
            uuid: uuid::Uuid::new_v4(),
            fields: vec![0],
            covering_fields: vec![],
            name: "idx".to_string(),
            dataset_version: 1,
            fragment_bitmap: None,
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 2,
        };
        let mut manifest = empty_manifest();
        let mut indices = [segment()];
        apply_index_minor_versions(&mut manifest, &mut indices, false).unwrap();
        assert_eq!(
            manifest.writer_feature_word() & Feature::IndexMinorVersions.mask(),
            0
        );
        assert_eq!(indices[0].minor_version, 0);

        // An inherited key, e.g. written by an older client, is not an opt-in.
        manifest
            .config
            .insert(INDEX_MINOR_VERSIONS_KEY.to_string(), "true".to_string());
        let mut indices = [segment()];
        apply_index_minor_versions(&mut manifest, &mut indices, false).unwrap();
        assert_eq!(
            manifest.writer_feature_word() & Feature::IndexMinorVersions.mask(),
            0
        );
        assert_eq!(indices[0].minor_version, 0);

        let mut indices = [segment()];
        apply_index_minor_versions(&mut manifest, &mut indices, true).unwrap();
        assert_eq!(indices[0].minor_version, 2);
        assert_eq!(
            manifest.writer_feature_word(),
            Feature::IndexMinorVersions.mask()
        );

        // Later operations keep recording without writing the key again.
        let mut indices = [segment()];
        apply_index_minor_versions(&mut manifest, &mut indices, false).unwrap();
        assert_eq!(indices[0].minor_version, 2);
        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();

        // Removing the key does not clear the flag.
        manifest.config.clear();
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(
            manifest.writer_feature_word() & Feature::IndexMinorVersions.mask(),
            0
        );
        assert_eq!(
            manifest.reader_feature_word() & Feature::IndexMinorVersions.mask(),
            0
        );
    }

    fn empty_manifest() -> Manifest {
        use crate::format::DataStorageFormat;
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_core::datatypes::Schema;
        use std::collections::HashMap;
        use std::sync::Arc;

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("i", DataType::Int32, false)]);
        Manifest::new(
            Schema::try_from(&arrow_schema).unwrap(),
            Arc::new(vec![]),
            DataStorageFormat::default(),
            HashMap::new(),
        )
    }

    #[test]
    fn paired_capabilities_are_below_the_unknown_boundary() {
        assert!(can_read_dataset(Feature::CoveredIndexMetadata.mask()));
        assert!(can_write_dataset(Feature::CoveredIndexMetadata.mask()));
        assert!(can_read_dataset(Feature::MixedDataFileVersions.mask()));
        assert!(can_write_dataset(Feature::MixedDataFileVersions.mask()));
        assert!(can_read_dataset(Feature::ManagedBlobs.mask()));
        assert!(can_write_dataset(Feature::ManagedBlobs.mask()));
        assert!(!can_read_dataset(UNKNOWN_FEATURE_MASK));
        assert!(!can_write_dataset(UNKNOWN_FEATURE_MASK));
    }

    #[test]
    fn test_deletion_file_paths_flag() {
        assert_eq!(Feature::LocalFragmentAliases.mask(), 1 << 20);
        assert!(can_read_dataset(Feature::LocalFragmentAliases.mask()));
        assert!(can_write_dataset(Feature::LocalFragmentAliases.mask()));
        assert_eq!(Feature::DeletionFilePaths.mask(), 1 << 21);
        assert!(can_read_dataset(Feature::DeletionFilePaths.mask()));
        assert!(can_write_dataset(Feature::DeletionFilePaths.mask()));
        assert_eq!(UNKNOWN_FEATURE_MASK, 1 << 28);
        assert!(!can_read_dataset(UNKNOWN_FEATURE_MASK));
        assert!(!can_write_dataset(UNKNOWN_FEATURE_MASK));
    }

    /// Releases before editions left only the writer bit once no fragment had a path.
    #[test]
    fn test_deletion_file_paths_reader_bit_returns_with_the_next_path() {
        let mut manifest = empty_manifest();
        *manifest.writer_feature_word_mut() = Feature::DeletionFilePaths.mask();
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_eq!(manifest.reader_feature_word(), 0);

        manifest.fragments =
            std::sync::Arc::new(vec![fragment_with_deletion_path(Some("a/b.bin"))]);
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert!(manifest.feature_set.contains(Feature::DeletionFilePaths));
    }
}
