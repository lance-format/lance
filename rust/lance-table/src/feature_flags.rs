// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Feature flags

use std::collections::{BTreeMap, HashMap};

use crate::format::index_seed::ROWS_PER_ZONE_DEFAULT;
use crate::format::{IndexMetadata, Manifest};
use lance_core::{
    Error, Result,
    datatypes::{Schema, first_decimal32_or_decimal64_field},
};
use lance_file::version::ConcreteFileVersion;

/// Fragments may contain deletion files, which record the tombstones of
/// soft-deleted rows.
pub const FLAG_DELETION_FILES: u64 = 1 << 0;
/// Row ids are stable for both moves and updates. Fragments contain an index
/// mapping row ids to row addresses.
pub const FLAG_STABLE_ROW_IDS: u64 = 1 << 1;
/// Files are written with the new v2 format (this flag is no longer used)
pub const FLAG_USE_V2_FORMAT_DEPRECATED: u64 = 1 << 2;
/// Table config is present
pub const FLAG_TABLE_CONFIG: u64 = 1 << 3;
/// Dataset uses multiple base paths (for shallow clones or multi-base datasets)
pub const FLAG_BASE_PATHS: u64 = 1 << 4;
/// Disable writing transaction file under _transaction/, this flag is set when we only want to write inline transaction in manifest
pub const FLAG_DISABLE_TRANSACTION_FILE: u64 = 1 << 5;
/// Fragments contain data overlay files, which supply new values for a subset of
/// cells without rewriting base data files. A reader that does not understand
/// overlays must refuse the dataset, since ignoring an overlay would silently
/// return stale base values.
///
/// Data overlay files are not yet a released feature: in release builds this flag
/// is treated as unknown (so a release reader/writer refuses an overlay dataset)
/// unless [`ENABLE_UNSTABLE_DATA_OVERLAY_FILES_ENV`] is set, which lets benchmarks opt in.
/// Debug builds always understand it so tests exercise the path.
pub const FLAG_UNSTABLE_DATA_OVERLAY_FILES: u64 = 1 << 6;
/// Some index declares covering columns: `IndexMetadata.covering_fields` names
/// columns the index carries values for, whether or not it is also keyed on
/// them.
///
/// Without [`FLAG_INDEPENDENT_COVERING_FIELDS`], the carried columns form the
/// trailing suffix of `fields` in emission order. A reader without this bit still selects
/// a vector index by testing membership of `fields`, so it would answer a query
/// on a merely-carried column with an index keyed on a different column and
/// return wrong neighbours with no error. A writer without it would maintain the
/// index as though every entry of `fields` were keyed. Both must refuse the table.
///
/// This takes the bit reclaimed from the retired MemWAL index-catchup flag
/// (<https://github.com/lance-format/lance/pull/8680>), which is the boundary the
/// current released build treats as unknown -- so that build refuses a covering
/// dataset without needing a change of its own. Builds from the window where the
/// bit was allocated to index catch-up (v11.0.0-beta.4 through beta.17) still
/// count it as supported and will open a covering dataset rather than refuse it;
/// that exposure comes with the reclamation and is inherited by whichever flag
/// takes the bit.
pub const FLAG_COVERED_INDEX_METADATA: u64 = 1 << 7;
/// A dataset may reference recognized V2 data files with different exact
/// versions. Readers and writers must both understand the per-file version
/// contract before either can safely access the dataset.
pub const FLAG_MIXED_DATA_FILE_VERSIONS: u64 = 1 << 8;
/// The table uses stable row ids and carries a fragment reuse index.
pub const FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS: u64 = 1 << 9;
/// Tagged FRI requires a reader that interprets its mappings and a writer that
/// preserves them during maintenance. Legacy-only FRI does not set this bit.
/// Bit 9 is taken by the stable-row-id FRI compatibility flag.
pub const FLAG_FRAGMENT_REUSE_INDEX: u64 = 1 << 10;
/// Some fragment stores a row lineage sequence -- its row ids, or its
/// created-at or last-updated-at versions -- as a hidden column of a data file
/// rather than inline in the manifest (`RowIdMeta::Column`,
/// `RowDatasetVersionMeta::Column`).
///
/// A reader without this bit sees an unset `row_id_sequence` oneof and would
/// take the fragment to have no row ids at all, on a table whose manifest says
/// every fragment has them; a writer without it would carry the fragment
/// forward and drop the sequence. Both must refuse the table.
///
/// Supported in every build. Table configuration controls whether a writer
/// spills sequences; readers must understand existing spilled sequences even
/// when spilling is disabled for subsequent writes.
///
/// ```
/// use lance_table::feature_flags::{FLAG_SPILLED_ROW_LINEAGE, can_read_dataset};
///
/// assert!(can_read_dataset(FLAG_SPILLED_ROW_LINEAGE));
/// ```
pub const FLAG_SPILLED_ROW_LINEAGE: u64 = 1 << 11;
/// Deprecated name for [`FLAG_SPILLED_ROW_LINEAGE`].
#[deprecated(since = "14.0.0", note = "use FLAG_SPILLED_ROW_LINEAGE instead")]
pub const FLAG_UNSTABLE_SPILLED_ROW_LINEAGE: u64 = FLAG_SPILLED_ROW_LINEAGE;
/// Reserved for fragment trees. Readers and writers reject it until implemented.
///
/// Bit 11 is spilled row lineage, so this takes the next free bit.
pub const FLAG_FRAGMENT_TREE: u64 = 1 << 12;
/// Index key fields and covering fields are declared independently.
///
/// When this flag is set, `IndexMetadata.fields` contains only the columns the
/// index is keyed on and `IndexMetadata.covering_fields` separately contains
/// the columns whose values the index carries. A field may occur in both lists.
/// The flag requires [`FLAG_COVERED_INDEX_METADATA`] in both feature words, and
/// the two are retained together while the independent bit is set.
///
/// A reader decodes the index section under [`CoveringContract::Independent`]
/// when this bit is set. A commit sets it only while some index
/// [`requires_independent_contract`](crate::format::IndexMetadata::requires_independent_contract).
pub const FLAG_INDEPENDENT_COVERING_FIELDS: u64 = 1 << 13;
/// Blob v2 descriptors may independently address Lance-owned objects. Readers
/// must resolve their explicit bases and writers/GC must preserve those references.
/// This capability is sticky, including across restore, and requires both words.
pub const FLAG_MANAGED_BLOBS: u64 = 1 << 14;

/// Schema metadata controlling Managed blob storage for Blob v2 writes and compaction.
/// Newly created v2.2+ tables containing Blob v2 fields set this to `"true"` by
/// default unless `"false"` is explicitly supplied. On existing tables, absent or
/// `"false"` keeps Packed/Dedicated sidecars, while committing `"true"` immediately
/// activates [`FLAG_MANAGED_BLOBS`], even without new blob files.
pub const MANAGED_BLOBS_META_KEY: &str = "lance.blob.managed";

/// Field IDs are allocated from a persistent high-water mark and are never reused.
/// Writers must understand this allocation contract. It does not change how
/// readers interpret the schema or data files.
pub const FLAG_NON_REUSABLE_FIELD_IDS: u64 = 1 << 15;
/// Required for data files containing version 1 zone-level statistics seeds.
/// Their min/max exclude NaNs, which are counted separately by sign. Set in
/// both reader and writer feature flags and preserve across commits.
pub const FLAG_ZONE_WRITE_SEEDS: u64 = 1 << 16;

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
/// Writer-only protection for clustering definitions, ID allocation, references,
/// and generic fragment/index segment metadata maintenance.
/// Set whenever a manifest carries any of them; a writer that does not preserve
/// them must refuse the dataset. Ordinary readers can ignore this metadata; all
/// covered features share this one bit.
pub const FLAG_OBJECT_METADATA: u64 = 1 << 17;
/// A stable-row-ID table contains an index that stores physical row addresses.
/// Older writers may treat its entries as stable row IDs and extend coverage to
/// rewritten fragments without indexing them, silently losing query results.
/// Readers can still skip an unsupported index version and scan the data.
/// This writer-only flag is cleared when the last row-address index is removed.
pub const FLAG_ROW_ADDR_INDICES: u64 = 1 << 18;
/// Some fragment stores its deletion vector in the manifest
/// (`DeletionFile.inline`) rather than in a file under `_deletions/`. A reader
/// without this flag would look for a file that does not exist.
pub const FLAG_INLINE_DELETIONS: u64 = 1 << 19;
/// Local fragment aliases (`IndexMetadata.local_fragment_aliases`).
/// Both reader and writer bits are required while any retained index segment
/// has aliases. The flag is non-sticky and currently supported for scalar
/// indexes that implement batch row-id remapping.
pub const FLAG_LOCAL_FRAGMENT_ALIASES: u64 = 1 << 20;
/// Some fragment sets `DeletionFile.path` instead of deriving the path from `fragment_id`.
/// The reader bit is set while any fragment sets `path`, and the writer bit remains set
/// on subsequent versions so cleanup preserves files referenced by retained versions.
pub const FLAG_DELETION_FILE_PATHS: u64 = 1 << 21;
/// Keeps released writers away from BTree segments whose `BTreeIndexDetails`
/// sets `key_layout`.
///
/// Writer-only. The
/// [key layout writer rules](https://lance.org/format/index/scalar/btree/#key-layout-writer-rules)
/// say when a writer sets this bit and how it treats a `key_layout` segment
/// from a manifest that lacks it.
///
/// Reserved ahead of its implementation. This build masks the bit out in
/// `supported_flags_when`, so it refuses to write a table that sets it.
pub const FLAG_BTREE_KEY_LAYOUT: u64 = 1 << 22;
/// The schema contains, or a snapshot this one derives from contained, a
/// `decimal:32` or `decimal:64` field, or a `fixed_size_list` of them. Released
/// builds cannot parse these logical types, and this bit makes them refuse the
/// table instead of failing on the schema or appending rows that leave the
/// fields null. Paired and sticky.
pub const FLAG_DECIMAL32_AND_DECIMAL64: u64 = 1 << 23;
/// Some index segment retained by the manifest declares a nonzero
/// `IndexMetadata.index_feature_flags`, the segment-level word naming the
/// capabilities a client needs to use that segment.
///
/// A client that predates the field ignores it, so it would answer queries from
/// a segment whose requirements it cannot honor. Both feature words carry this
/// bit while any retained segment declares flags, and both are cleared when
/// none do. A client that knows this bit refuses only the individual segments
/// whose declared flags it does not recognize, falling back to a scan of the
/// fragments they cover.
///
/// Reserved ahead of its implementation. This build masks the bit out in
/// `supported_flags_when`, so it refuses to read or write a table that sets it.
pub const FLAG_INDEX_FEATURE_FLAGS: u64 = 1 << 24;
/// The table records `IndexMetadata.minor_version`; set only on request
/// ([`INDEX_MINOR_VERSIONS_KEY`]), never cleared. Writer-only: writers that do
/// not record minor versions would drop or misstate them.
pub const FLAG_INDEX_MINOR_VERSIONS: u64 = 1 << 25;
/// The manifest has a persistent table UUID. Older writers would discard it.
pub const FLAG_TABLE_UUID: u64 = 1 << 26;
/// Bit reserved for upstream `#12768` (`FLAG_TYPE_PROMOTION`, Manifest field
/// 28 `field_promotions`). This build does not implement type promotion, so
/// [`supported_flags_when`] masks the bit out and a manifest that sets it is
/// refused.
///
/// A bare bit 27 (with or without [`FLAG_COLUMN_GROUP_LAYOUT`]) is not evidence
/// of the retired 7A column-group prototype. Once `#12768` lands, this bit
/// becomes supported and column-group classification relies on the B
/// fields/invariants instead.
pub const FLAG_TYPE_PROMOTION: u64 = 1 << 27;
/// Unassigned gap bit 28 in the column-group layout budget.
///
/// The default support mask starts at `FLAG_UNKNOWN - 1`, which would include
/// this bit. [`supported_flags_when`] masks it out explicitly so reads and
/// writes of a manifest that sets bit 28 are refused instead of being treated
/// as understood.
pub const FLAG_RESERVED_GAP: u64 = 1 << 28;
/// The manifest uses the B column-group layout: explicit group definitions,
/// group ownership and high-water state, per-group manifests
/// ([`ColumnManifestRef`](crate::format::ColumnManifestRef)s), group-owned
/// index metadata, and (optionally) a sharded root schema directory.
///
/// This is the only layout-recognition bit; the retired per-aspect
/// manifest/schema/index flags are not supported. It is **paired** (set in
/// both feature words) and **sticky**: removing every group leaves an empty B
/// layout rather than silently downgrading the table to the legacy (L0)
/// layout, so builds that predate the layout keep refusing it.
///
/// Bit 29 sits above the retired prototype's unknown boundary (`1<<29`), so an
/// old-prototype reader refuses a B table outright. Bit 27 is reserved for
/// `#12768` and bit 28 is an unassigned gap; neither is supported by this
/// build.
///
/// Provisional allocation: upstream allocated bit 26 to [`FLAG_TABLE_UUID`];
/// the B layout requests bit 29 pending maintainer confirmation.
pub const FLAG_COLUMN_GROUP_LAYOUT: u64 = 1 << 29;
/// The first bit that is unknown as a feature flag
pub const FLAG_UNKNOWN: u64 = 1 << 30;

const _: () = assert!(FLAG_COVERED_INDEX_METADATA < FLAG_UNKNOWN);
// The fence needs a bit the current released build already refuses, which means
// at or above the boundary that build shipped with (bit 7).
const _: () = assert!(FLAG_COVERED_INDEX_METADATA >= 1 << 7);
const _: () = assert!(FLAG_MIXED_DATA_FILE_VERSIONS < FLAG_UNKNOWN);
const _: () = assert!(FLAG_NON_REUSABLE_FIELD_IDS < FLAG_UNKNOWN);
// Same fence for this bit: v12.0.0 refuses bit 9 and up.
const _: () = assert!(FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS >= 1 << 9);
const _: () = assert!(FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS < FLAG_UNKNOWN);
const _: () = assert!(FLAG_FRAGMENT_REUSE_INDEX < FLAG_UNKNOWN);
const _: () = assert!(FLAG_SPILLED_ROW_LINEAGE < FLAG_UNKNOWN);
const _: () = assert!(FLAG_FRAGMENT_TREE < FLAG_UNKNOWN);
const _: () = assert!(FLAG_INDEPENDENT_COVERING_FIELDS < FLAG_UNKNOWN);

const _: () = assert!(FLAG_MANAGED_BLOBS < FLAG_UNKNOWN);
const _: () = assert!(FLAG_ZONE_WRITE_SEEDS < FLAG_UNKNOWN);
const _: () = assert!(FLAG_OBJECT_METADATA < FLAG_UNKNOWN);
const _: () = assert!(FLAG_ROW_ADDR_INDICES < FLAG_UNKNOWN);
const _: () = assert!(FLAG_INLINE_DELETIONS < FLAG_UNKNOWN);
const _: () = assert!(FLAG_LOCAL_FRAGMENT_ALIASES < FLAG_DELETION_FILE_PATHS);
// Released builds refuse bit 20 and above, so they cannot read this format.
const _: () = assert!(FLAG_DELETION_FILE_PATHS >= 1 << 20);
const _: () = assert!(FLAG_DELETION_FILE_PATHS < FLAG_UNKNOWN);
// Same fence for this bit: v15.0.0-beta.7 refuses bit 19 and up.
const _: () = assert!(FLAG_BTREE_KEY_LAYOUT >= 1 << 19);
const _: () = assert!(FLAG_BTREE_KEY_LAYOUT < FLAG_UNKNOWN);
// Same fence for this bit: v16.0.0-beta.5 refuses bit 23 and up.
const _: () = assert!(FLAG_DECIMAL32_AND_DECIMAL64 >= 1 << 23);
const _: () = assert!(FLAG_DECIMAL32_AND_DECIMAL64 < FLAG_UNKNOWN);
// The fence only works if every released build already refuses this bit, which
// the previous `FLAG_UNKNOWN` boundary guarantees.
const _: () = assert!(FLAG_INDEX_FEATURE_FLAGS >= 1 << 24);
const _: () = assert!(FLAG_INDEX_FEATURE_FLAGS < FLAG_UNKNOWN);
// Same fence for this bit: v16.0.0-beta.10 refuses bit 24 and up.
const _: () = assert!(FLAG_INDEX_MINOR_VERSIONS >= 1 << 24);
const _: () = assert!(FLAG_INDEX_MINOR_VERSIONS < FLAG_UNKNOWN);
// Bit 26 is the table UUID; the column-group budget starts above it.
const _: () = assert!(FLAG_TABLE_UUID < FLAG_TYPE_PROMOTION);
const _: () = assert!(FLAG_TYPE_PROMOTION < FLAG_RESERVED_GAP);
const _: () = assert!(FLAG_RESERVED_GAP < FLAG_COLUMN_GROUP_LAYOUT);
const _: () = assert!(FLAG_TYPE_PROMOTION < FLAG_UNKNOWN);
const _: () = assert!(FLAG_RESERVED_GAP < FLAG_UNKNOWN);
const _: () = assert!(FLAG_COLUMN_GROUP_LAYOUT < FLAG_UNKNOWN);
// The layout flag must sit at or above the retired prototype's unknown
// boundary (1<<29), so an old-prototype reader refuses a B table outright.
const _: () = assert!(FLAG_COLUMN_GROUP_LAYOUT >= 1 << 29);
// The unknown boundary sits directly above the highest allocated bit.
const _: () = assert!(FLAG_UNKNOWN == FLAG_COLUMN_GROUP_LAYOUT << 1);

pub(crate) const STICKY_PAIRED_FLAGS: u64 = FLAG_MIXED_DATA_FILE_VERSIONS
    | FLAG_FRAGMENT_REUSE_INDEX
    | FLAG_MANAGED_BLOBS
    | FLAG_ZONE_WRITE_SEEDS
    | FLAG_DECIMAL32_AND_DECIMAL64
    | FLAG_COLUMN_GROUP_LAYOUT;
pub(crate) const STICKY_READER_FLAGS: u64 = STICKY_PAIRED_FLAGS;
pub(crate) const STICKY_WRITER_FLAGS: u64 = STICKY_PAIRED_FLAGS
    | FLAG_NON_REUSABLE_FIELD_IDS
    | FLAG_DELETION_FILE_PATHS
    | FLAG_INDEX_MINOR_VERSIONS
    | FLAG_TABLE_UUID;
pub(crate) const COVERING_FLAGS: u64 =
    FLAG_COVERED_INDEX_METADATA | FLAG_INDEPENDENT_COVERING_FIELDS;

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
        if manifest.reader_feature_flags & FLAG_INDEPENDENT_COVERING_FIELDS != 0 {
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
/// Environment variable that opts a release build into reading and writing the
/// provisional column-group layout before the format is frozen.
///
/// Debug builds always support [`FLAG_COLUMN_GROUP_LAYOUT`]; release builds
/// require this variable to be set, mirroring
/// [`ENABLE_UNSTABLE_DATA_OVERLAY_FILES_ENV`]. Existing test harnesses that set
/// it keep working unchanged.
pub const ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST_ENV: &str =
    "LANCE_ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST";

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
        manifest.reader_feature_flags |= FLAG_ZONE_WRITE_SEEDS;
        manifest.writer_feature_flags |= FLAG_ZONE_WRITE_SEEDS;
    }
    Ok(())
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

/// Set the reader and writer feature flags in the manifest based on the contents of the manifest.
pub fn apply_feature_flags(
    manifest: &mut Manifest,
    enable_stable_row_id: bool,
    disable_transaction_file: bool,
) -> Result<()> {
    // A Manifest only points at its index section, so index-dependent flags
    // cannot be derived here. Carry them across the reset so a second call from
    // write_manifest_file preserves the flags already derived from the index list.
    let covering_flags =
        (manifest.reader_feature_flags | manifest.writer_feature_flags) & COVERING_FLAGS;
    let row_addr_indices = manifest.writer_feature_flags & FLAG_ROW_ADDR_INDICES;
    // Same carry for the index section's clustering references and generic
    // metadata, which `build_manifest` derives from the index list.
    let object_metadata = manifest.writer_feature_flags & FLAG_OBJECT_METADATA;
    let deletion_file_paths_writer = manifest.writer_feature_flags & FLAG_DELETION_FILE_PATHS;
    let index_minor_versions = manifest.writer_feature_flags & FLAG_INDEX_MINOR_VERSIONS;
    let sticky_paired_flags = validated_sticky_paired_flags(manifest)?;
    let local_fragment_aliases = manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES;
    let non_reusable_field_ids = manifest.max_allocated_field_id.is_some();
    if non_reusable_field_ids {
        manifest.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
    }
    validate_non_reusable_field_id_flags(manifest)?;
    // Reset flags
    manifest.reader_feature_flags = 0;
    manifest.writer_feature_flags = 0;

    let has_deletion_files = manifest
        .fragments
        .iter()
        .any(|frag| frag.deletion_file.is_some());
    if has_deletion_files {
        // Both readers and writers need to be able to read deletion files
        manifest.reader_feature_flags |= FLAG_DELETION_FILES;
        manifest.writer_feature_flags |= FLAG_DELETION_FILES;
    }
    let has_inline_deletions = manifest
        .fragments
        .iter()
        .any(|frag| frag.deletion_file.as_ref().is_some_and(|f| f.is_inline()));
    if has_inline_deletions {
        manifest.reader_feature_flags |= FLAG_INLINE_DELETIONS;
        manifest.writer_feature_flags |= FLAG_INLINE_DELETIONS;
    }
    let has_deletion_file_paths = manifest.fragments.iter().any(|frag| {
        frag.deletion_file
            .as_ref()
            .is_some_and(|deletion_file| deletion_file.path.is_some())
    });
    if has_deletion_file_paths {
        manifest.reader_feature_flags |= FLAG_DELETION_FILE_PATHS;
        manifest.writer_feature_flags |= FLAG_DELETION_FILE_PATHS;
    }
    manifest.writer_feature_flags |= deletion_file_paths_writer;

    apply_decimal32_and_decimal64_feature_flag(manifest);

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
        manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest.writer_feature_flags |= FLAG_STABLE_ROW_IDS;
    }

    // Test whether any table metadata has been set
    if !manifest.config.is_empty() {
        manifest.writer_feature_flags |= FLAG_TABLE_CONFIG;
    }

    // Check if this dataset uses multiple base paths (for shallow clones or multi-base datasets)
    if !manifest.base_paths.is_empty() {
        manifest.reader_feature_flags |= FLAG_BASE_PATHS;
        manifest.writer_feature_flags |= FLAG_BASE_PATHS;
    }

    // Overlay files change cell values on read, so a reader that ignores them
    // would return stale base values. Both readers and writers must understand
    // them.
    let has_overlays = manifest
        .fragments
        .iter()
        .any(|frag| !frag.overlays.is_empty());
    if has_overlays {
        manifest.reader_feature_flags |= FLAG_UNSTABLE_DATA_OVERLAY_FILES;
        manifest.writer_feature_flags |= FLAG_UNSTABLE_DATA_OVERLAY_FILES;
    }

    // A root manifest with definitions, a group-id high-water mark, group refs
    // or a sharded schema directory carries B column-group state, so both
    // feature words must declare the layout. The high-water mark counts even
    // with no definitions: an empty B layout keeps it after a fallback or a
    // restore onto a pre-group snapshot. The flag is also sticky:
    // `validated_sticky_paired_flags` carries it across this reset, so a
    // manifest whose groups are all removed stays an empty B layout instead of
    // silently downgrading to the legacy layout.
    if !manifest.column_groups.is_empty()
        || manifest.max_column_group_id.is_some()
        || !manifest.column_manifests.is_empty()
        || !manifest.schema_directory.is_empty()
    {
        manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
    }

    let has_spilled_row_lineage = manifest
        .fragments
        .iter()
        .any(|frag| frag.has_spilled_row_lineage());
    if has_spilled_row_lineage {
        manifest.reader_feature_flags |= FLAG_SPILLED_ROW_LINEAGE;
        manifest.writer_feature_flags |= FLAG_SPILLED_ROW_LINEAGE;
    }

    if disable_transaction_file {
        manifest.writer_feature_flags |= FLAG_DISABLE_TRANSACTION_FILE;
    }

    if non_reusable_field_ids {
        manifest.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
    }
    if manifest.table_uuid.is_some() {
        manifest.writer_feature_flags |= FLAG_TABLE_UUID;
    }

    // Clustering definitions, the allocation high-water mark, and object
    // references or generic metadata on fragments all need a writer that
    // preserves them. Readers may ignore them, so this is a writer-only bit.
    let has_object_metadata = manifest.max_clustering_id != 0
        || !manifest.clustering.is_empty()
        || manifest
            .fragments
            .iter()
            .any(|frag| frag.clustering_id.is_some() || !frag.metadata.is_empty());
    if has_object_metadata {
        manifest.writer_feature_flags |= FLAG_OBJECT_METADATA;
    }
    manifest.writer_feature_flags |= object_metadata;

    manifest.reader_feature_flags |= covering_flags;
    manifest.writer_feature_flags |= covering_flags;
    manifest.reader_feature_flags |= local_fragment_aliases;
    manifest.writer_feature_flags |= local_fragment_aliases;
    manifest.writer_feature_flags |= row_addr_indices;
    manifest.writer_feature_flags |= index_minor_versions;
    manifest.reader_feature_flags |= sticky_paired_flags;
    manifest.writer_feature_flags |= sticky_paired_flags;

    Ok(())
}

/// Set both [`FLAG_DECIMAL32_AND_DECIMAL64`] bits when the schema holds a
/// `decimal:32` or `decimal:64` field at any depth. The schema spec requires them
/// on every such commit, so publishing calls this even when it skips the rest of
/// the flag recomputation. It never clears them: the bits are sticky.
///
/// ```
/// # use lance_table::format::Manifest;
/// # use lance_table::feature_flags::apply_decimal32_and_decimal64_feature_flag;
/// # fn prepare(manifest: &mut Manifest) {
/// apply_decimal32_and_decimal64_feature_flag(manifest);
/// # }
/// ```
pub fn apply_decimal32_and_decimal64_feature_flag(manifest: &mut Manifest) {
    if first_decimal32_or_decimal64_field(&manifest.schema).is_some() {
        manifest.reader_feature_flags |= FLAG_DECIMAL32_AND_DECIMAL64;
        manifest.writer_feature_flags |= FLAG_DECIMAL32_AND_DECIMAL64;
    }
}

/// Set or clear the local-fragment-alias bit from the index list.
///
/// Call this after [`apply_feature_flags`]. The reset keeps a bit already
/// present, so a later write without the index list does not drop it. This
/// call clears the bit when the last aliased segment is gone.
pub fn apply_local_fragment_alias_flag(manifest: &mut Manifest, indices: &[IndexMetadata]) {
    manifest.reader_feature_flags &= !FLAG_LOCAL_FRAGMENT_ALIASES;
    manifest.writer_feature_flags &= !FLAG_LOCAL_FRAGMENT_ALIASES;
    if indices
        .iter()
        .any(|index| !index.local_fragment_aliases.is_empty())
    {
        manifest.reader_feature_flags |= FLAG_LOCAL_FRAGMENT_ALIASES;
        manifest.writer_feature_flags |= FLAG_LOCAL_FRAGMENT_ALIASES;
    }
}

/// Derive the writer fence from the final index list, including unsupported
/// index versions. Call after [`apply_feature_flags`] when committing indices;
/// restore and clone must also derive it for snapshots written before the fence.
///
/// ```
/// # use lance_table::format::{IndexMetadata, Manifest};
/// # use lance_table::feature_flags::apply_row_addr_index_feature_flag;
/// # fn prepare(manifest: &mut Manifest, indices: &[IndexMetadata]) {
/// apply_row_addr_index_feature_flag(manifest, indices);
/// # }
/// ```
pub fn apply_row_addr_index_feature_flag(manifest: &mut Manifest, indices: &[IndexMetadata]) {
    manifest.writer_feature_flags &= !FLAG_ROW_ADDR_INDICES;
    if manifest.uses_stable_row_ids() && indices.iter().any(IndexMetadata::results_are_row_addrs) {
        manifest.writer_feature_flags |= FLAG_ROW_ADDR_INDICES;
    }
}

/// Set the writer-only object-metadata bit for an index section that carries a
/// clustering reference or generic metadata on any segment.
///
/// `apply_feature_flags` derives the bit from what the manifest itself holds
/// (definitions, the allocation high-water mark, fragment references and maps),
/// but a `Manifest` only points at its index section. Every path that publishes
/// a manifest together with its indices calls this after `apply_feature_flags`:
/// `build_manifest` for ordinary commits, and `write_manifest_file` for the
/// clone and restore paths that bypass it. Readers may ignore the metadata, so
/// the reader word is untouched.
pub fn apply_index_object_metadata_flag(
    manifest: &mut Manifest,
    indices: &[crate::format::IndexMetadata],
) {
    if indices.iter().any(|index| {
        index.clustering_id.is_some()
            || !index.metadata.is_empty()
            || index.stores_fts_fragment_membership()
    }) {
        manifest.writer_feature_flags |= FLAG_OBJECT_METADATA;
    }
}

/// Whether writers record index minor versions in `manifest`'s table.
pub fn tracks_index_minor_versions(manifest: &Manifest) -> bool {
    manifest.writer_feature_flags & FLAG_INDEX_MINOR_VERSIONS != 0
}

/// Set [`FLAG_INDEX_MINOR_VERSIONS`] when the operation itself (`written`) sets
/// [`INDEX_MINOR_VERSIONS_KEY`]; an inherited key is not an opt-in. Drops every
/// minor version from a table that has not opted in. Runs beside
/// [`apply_index_object_metadata_flag`] on every path that publishes an index section.
pub fn apply_index_minor_versions(
    manifest: &mut Manifest,
    indices: &mut [crate::format::IndexMetadata],
    written: bool,
) {
    if written
        && manifest
            .config
            .get(INDEX_MINOR_VERSIONS_KEY)
            .map(String::as_str)
            == Some("true")
    {
        manifest.writer_feature_flags |= FLAG_INDEX_MINOR_VERSIONS;
    }
    if !tracks_index_minor_versions(manifest) {
        for index in indices {
            index.minor_version = 0;
        }
    }
}

/// Carry sticky capabilities from the manifest a new one is derived from.
///
/// [`apply_feature_flags`] carries these bits across its own reset, but it only
/// ever sees one manifest. Constructors preserve these flags, and this helper
/// also validates that the source is not half-set before a derived manifest is
/// committed.
///
/// Non-reusable field IDs are activated explicitly and only require writer support.
pub fn inherit_sticky_feature_flags(destination: &mut Manifest, source: &Manifest) -> Result<()> {
    let sticky_flags = validated_sticky_paired_flags(source)?;
    validate_non_reusable_field_id_flags(source)?;
    destination.reader_feature_flags |= sticky_flags;
    destination.writer_feature_flags |= source.writer_feature_flags & STICKY_WRITER_FLAGS;
    Ok(())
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

/// Clear `flag` from `flags` when its gating feature is not enabled in this
/// build; leave it set otherwise. One call per unstable flag, so support for
/// several unstable features chains cleanly.
fn mark_supported(flags: &mut u64, flag: u64, feature_enabled: bool) {
    if !feature_enabled {
        *flags &= !flag;
    }
}

/// The feature-flag bits this build understands, given which unstable features
/// are enabled. Split out from [`unsupported_flags`] so the policy is testable
/// without toggling the build profile or environment.
fn supported_flags_when(overlay_enabled: bool, column_group_enabled: bool) -> u64 {
    let mut supported = FLAG_UNKNOWN - 1;
    mark_supported(
        &mut supported,
        FLAG_UNSTABLE_DATA_OVERLAY_FILES,
        overlay_enabled,
    );
    mark_supported(&mut supported, FLAG_LOCAL_FRAGMENT_ALIASES, true);
    // Bit 27 is reserved for upstream #12768; this build does not implement
    // type promotion, so refuse it instead of treating it as supported. It is
    // deliberately not classified as a retired prototype signature.
    mark_supported(&mut supported, FLAG_TYPE_PROMOTION, false);
    // Bit 28 is an unassigned gap in the column-group layout budget. The
    // default mask would include it, so it must be masked explicitly.
    mark_supported(&mut supported, FLAG_RESERVED_GAP, false);
    // Bit 29 is the provisional B layout flag: debug builds always understand
    // it and release builds require the unstable-env opt-in below.
    mark_supported(
        &mut supported,
        FLAG_COLUMN_GROUP_LAYOUT,
        column_group_enabled,
    );
    mark_supported(&mut supported, FLAG_ZONE_WRITE_SEEDS, true);
    mark_supported(&mut supported, FLAG_OBJECT_METADATA, true);
    // Reserved, not implemented: see the flag's doc comment.
    mark_supported(&mut supported, FLAG_FRAGMENT_TREE, false);
    mark_supported(&mut supported, FLAG_BTREE_KEY_LAYOUT, false);
    mark_supported(&mut supported, FLAG_INDEX_FEATURE_FLAGS, false);
    mark_supported(&mut supported, FLAG_INDEX_MINOR_VERSIONS, true);
    supported
}

/// Whether this build understands the provisional column-group layout: always
/// in debug builds, and in release builds only when
/// [`ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST_ENV`] is set.
fn column_group_layout_enabled() -> bool {
    cfg!(debug_assertions) || std::env::var_os(ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST_ENV).is_some()
}

fn unsupported_flags(flags: u64) -> u64 {
    flags & !supported_flags_when(data_overlay_files_enabled(), column_group_layout_enabled())
}

pub fn can_read_dataset(reader_flags: u64) -> bool {
    unsupported_flags(reader_flags) == 0
}

pub fn can_write_dataset(writer_flags: u64) -> bool {
    unsupported_flags(writer_flags) == 0
}

fn ensure_supported_flags(flags: u64, message: &str) -> Result<()> {
    ensure_supported_flags_when(
        flags,
        message,
        data_overlay_files_enabled(),
        column_group_layout_enabled(),
    )
}

fn ensure_supported_flags_when(
    flags: u64,
    message: &str,
    overlay_enabled: bool,
    column_group_enabled: bool,
) -> Result<()> {
    let unsupported = flags & !supported_flags_when(overlay_enabled, column_group_enabled);
    if unsupported == 0 {
        return Ok(());
    }

    // Use the same bit notation as the spec, even for flags newer than this build.
    let mut details = Vec::with_capacity(unsupported.count_ones() as usize);
    for bit in 0..u64::BITS {
        let flag = 1_u64 << bit;
        if unsupported & flag == 0 {
            continue;
        }
        let name = match flag {
            FLAG_UNSTABLE_DATA_OVERLAY_FILES => " (FLAG_UNSTABLE_DATA_OVERLAY_FILES)",
            FLAG_FRAGMENT_TREE => " (FLAG_FRAGMENT_TREE)",
            FLAG_BTREE_KEY_LAYOUT => " (FLAG_BTREE_KEY_LAYOUT)",
            FLAG_INDEX_FEATURE_FLAGS => " (FLAG_INDEX_FEATURE_FLAGS)",
            FLAG_TYPE_PROMOTION => " (FLAG_TYPE_PROMOTION, reserved for #12768)",
            FLAG_RESERVED_GAP => " (reserved column-group layout gap bit)",
            FLAG_COLUMN_GROUP_LAYOUT => " (provisional column-group layout)",
            _ => "",
        };
        details.push(format!("2^{bit}{name}"));
    }
    // Keep every unsupported bit in the report (a manifest may carry reserved
    // bits alongside the layout flag) and append the release opt-in guidance
    // when the provisional layout itself is what this build is refusing.
    let layout_guidance = if unsupported & FLAG_COLUMN_GROUP_LAYOUT != 0 && !column_group_enabled {
        format!(
            " This build does not read or write the provisional column-group layout: the format \
             is not frozen and may still change. Debug builds enable it automatically; release \
             builds require setting {ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST_ENV}=1."
        )
    } else {
        String::new()
    };
    Err(Error::not_supported(format!(
        "{message} Flags: {flags}. Unsupported flags: {}.{layout_guidance} \
         See https://lance.org/format/table/versioning/#current-feature-flags",
        details.join(", ")
    )))
}

/// Refuse reads from manifests whose required reader features this build does
/// not support or whose paired capabilities are inconsistent.
pub fn ensure_can_read_manifest(manifest: &Manifest) -> Result<()> {
    validate_paired_feature_flags(manifest)?;
    validate_non_reusable_field_id_flags(manifest)?;
    validate_column_group_manifest(manifest)?;
    ensure_supported_flags(
        manifest.reader_feature_flags,
        "This dataset cannot be read by this version of Lance. Please upgrade \
         Lance to read this dataset.",
    )?;
    validate_decimal32_and_decimal64_manifest(manifest)
}

/// Refuse a manifest whose B column-group state and layout flag disagree, whose
/// definitions, references and high-water mark are inconsistent, or whose refs
/// do not name a committed group object.
fn validate_column_group_manifest(manifest: &Manifest) -> Result<()> {
    // The B layout uses the group definitions as its single placement
    // authority; a manifest that also carries the #12148 placement policy would
    // have two authorities that can disagree. A legacy (L0) manifest that
    // carries the key is left to #12148 and not interpreted here.
    crate::format::column_manifest::validate_column_group_placement_policy(manifest)?;
    let layout_reader = manifest.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT != 0;
    let layout_writer = manifest.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT != 0;
    let has_definitions = !manifest.column_groups.is_empty();
    let has_high_water = manifest.max_column_group_id.is_some();
    let has_refs = !manifest.column_manifests.is_empty();
    let has_directory = !manifest.schema_directory.is_empty();
    let has_group_state = has_definitions || has_high_water || has_refs || has_directory;
    if has_group_state && (!layout_reader || !layout_writer) {
        return Err(Error::invalid_input(
            "manifest carries column-group state without setting FLAG_COLUMN_GROUP_LAYOUT in both \
             feature words",
        ));
    }
    // The layout flag is sticky, so a paired layout flag with no refs or
    // directory is a legal empty B layout (for example after a restore onto a
    // pre-group snapshot, or after the all-spanning fallback retired the refs).
    if has_directory && !has_refs {
        return Err(Error::invalid_input(
            "manifest carries a column-group schema directory without column manifests",
        ));
    }
    // Definitions are authoritative for group identity, membership and data
    // base: when present they must point one-to-one at the refs and be covered
    // by the high-water mark. Definitions without refs are invalid, and refs
    // without definitions are invalid as well: a ref carries only a pointer.
    crate::format::column_group::validate_column_group_state(manifest)?;
    if has_refs {
        for reference in &manifest.column_manifests {
            if reference.manifest_path.is_empty() {
                return Err(Error::invalid_input(format!(
                    "column group {} has no manifest path",
                    reference.group_id
                )));
            }
        }
    }
    Ok(())
}

/// Check only the writer requirements of an already opened table before staging data.
/// Use [`ensure_can_write_manifest`] to also validate the manifest's consistency.
///
/// ```
/// use lance_table::feature_flags::{FLAG_TABLE_CONFIG, FLAG_UNKNOWN, ensure_supported_writer_flags};
///
/// assert!(ensure_supported_writer_flags(FLAG_TABLE_CONFIG).is_ok());
/// assert!(ensure_supported_writer_flags(FLAG_TABLE_CONFIG | FLAG_UNKNOWN).is_err());
/// ```
pub fn ensure_supported_writer_flags(writer_flags: u64) -> Result<()> {
    ensure_supported_flags(
        writer_flags,
        "This dataset cannot be written by this version of Lance. Please upgrade \
         Lance to write this dataset.",
    )
}

/// Refuse writes to manifests whose required writer features this build does
/// not support or whose paired capabilities are inconsistent.
pub fn ensure_can_write_manifest(manifest: &Manifest) -> Result<()> {
    validate_paired_feature_flags(manifest)?;
    validate_non_reusable_field_id_flags(manifest)?;
    validate_column_group_manifest(manifest)?;
    ensure_supported_writer_flags(manifest.writer_feature_flags)?;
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
    let has_both_bits = manifest.reader_feature_flags & FLAG_DECIMAL32_AND_DECIMAL64 != 0
        && manifest.writer_feature_flags & FLAG_DECIMAL32_AND_DECIMAL64 != 0;
    if !has_both_bits {
        return Err(Error::corrupt_file_named(
            "manifest",
            format!(
                "Manifest schema has field '{}' of logical type '{}' but does not set both \
                 FLAG_DECIMAL32_AND_DECIMAL64 bits (reader flags {}, writer flags {})",
                field.name,
                field.logical_type.as_str(),
                manifest.reader_feature_flags,
                manifest.writer_feature_flags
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

pub fn has_deprecated_v2_feature_flag(writer_flags: u64) -> bool {
    writer_flags & FLAG_USE_V2_FORMAT_DEPRECATED != 0
}

/// Refuse a manifest whose paired reader and writer capability bits disagree.
///
/// One word set and the other not is neither mode: it would let a legacy reader
/// or a legacy writer through on a table where the other half is enforcing. The
/// commit path refuses to *produce* this, so seeing it on read means the
/// manifest was written by something that did not.
pub fn validate_paired_feature_flags(manifest: &Manifest) -> Result<()> {
    if manifest.table_uuid.is_some_and(|uuid| uuid.is_nil())
        || manifest.table_uuid.is_some() != (manifest.writer_feature_flags & FLAG_TABLE_UUID != 0)
        || manifest.reader_feature_flags & FLAG_TABLE_UUID != 0
    {
        return Err(Error::corrupt_file_named(
            "manifest",
            "A non-nil table_uuid and its writer flag must occur together, without a reader flag. \
             A manifest written by the retired column-group prototype also sets bit 26 in its \
             reader word; that layout is not supported and must be rebuilt",
        ));
    }
    if (manifest.reader_feature_flags ^ manifest.writer_feature_flags) & FLAG_FRAGMENT_REUSE_INDEX
        != 0
    {
        return Err(Error::corrupt_file_named(
            "manifest",
            "FRI requires both reader and writer feature flags",
        ));
    }

    if (manifest.reader_feature_flags | manifest.writer_feature_flags)
        & FLAG_INDEPENDENT_COVERING_FIELDS
        != 0
        && (manifest.reader_feature_flags & COVERING_FLAGS != COVERING_FLAGS
            || manifest.writer_feature_flags & COVERING_FLAGS != COVERING_FLAGS)
    {
        return Err(Error::corrupt_file_named(
            "manifest",
            "Independent covering fields require their bit and the covered index metadata bit \
             in both reader and writer feature flags",
        ));
    }

    for (flag, name) in [
        (FLAG_MIXED_DATA_FILE_VERSIONS, "mixed data-file-version"),
        (FLAG_MANAGED_BLOBS, "Managed Blob"),
        (FLAG_ZONE_WRITE_SEEDS, "zone write seed"),
        (FLAG_LOCAL_FRAGMENT_ALIASES, "local fragment aliases"),
        (FLAG_DECIMAL32_AND_DECIMAL64, "Decimal32/Decimal64"),
        (FLAG_INDEX_FEATURE_FLAGS, "index segment feature flag"),
        (FLAG_COLUMN_GROUP_LAYOUT, "column-group layout"),
    ] {
        let reader = manifest.reader_feature_flags & flag != 0;
        let writer = manifest.writer_feature_flags & flag != 0;
        if reader != writer {
            return Err(Error::corrupt_file_named(
                "manifest",
                format!(
                    "Manifest has only one of the {name} reader and writer feature bits set, so its semantics are undefined"
                ),
            ));
        }
    }
    if manifest.reader_feature_flags & FLAG_DELETION_FILE_PATHS != 0
        && manifest.writer_feature_flags & FLAG_DELETION_FILE_PATHS == 0
    {
        return Err(Error::corrupt_file_named(
            "manifest",
            "Manifest has the deletion file paths reader feature bit set without the writer feature bit",
        ));
    }
    Ok(())
}

/// Refuse a manifest whose non-reusable-field-ID marker and required flags disagree.
///
/// The high-water mark is the activation marker and always requires the writer
/// bit. Non-reusable field IDs do not change read semantics, so the reader bit is not
/// a valid activation mode.
pub fn validate_non_reusable_field_id_flags(manifest: &Manifest) -> Result<()> {
    let activated = manifest.max_allocated_field_id.is_some();
    let reader = manifest.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS != 0;
    let writer = manifest.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS != 0;
    if activated != writer {
        return Err(Error::corrupt_file_named(
            "manifest",
            "Manifest non-reusable-field-ID high-water mark and writer feature flag disagree",
        ));
    }
    if reader {
        return Err(Error::corrupt_file_named(
            "manifest",
            "Manifest has a non-reusable-field-ID reader feature flag, but non-reusable field IDs only require writer support",
        ));
    }
    Ok(())
}

fn validated_sticky_paired_flags(manifest: &Manifest) -> Result<u64> {
    validate_paired_feature_flags(manifest)?;
    Ok(manifest.reader_feature_flags & STICKY_PAIRED_FLAGS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        BasePath, ColumnManifestRef, DataStorageFormat, DeletionFile, DeletionFileType, Fragment,
    };
    use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
    use std::collections::HashMap;
    use std::sync::Arc;
    use uuid::Uuid;

    #[rstest::rstest]
    #[case::missing_flag(Some(Uuid::new_v4()), 0, 0)]
    #[case::missing_uuid(None, 0, FLAG_TABLE_UUID)]
    #[case::nil_uuid(Some(Uuid::nil()), 0, FLAG_TABLE_UUID)]
    #[case::reader_flag(Some(Uuid::new_v4()), FLAG_TABLE_UUID, FLAG_TABLE_UUID)]
    fn test_invalid_table_uuid_flags(
        #[case] uuid: Option<Uuid>,
        #[case] reader: u64,
        #[case] writer: u64,
    ) {
        let mut manifest = empty_manifest();
        manifest.table_uuid = uuid;
        manifest.reader_feature_flags = reader;
        manifest.writer_feature_flags = writer;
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
        let flag = super::FLAG_FRAGMENT_REUSE_INDEX;
        assert!(super::can_read_dataset(flag));
        assert!(super::can_write_dataset(flag));
        let mut manifest = empty_manifest();
        manifest.reader_feature_flags = flag;
        assert!(super::ensure_can_read_manifest(&manifest).is_err());
        manifest.writer_feature_flags = flag;
        super::apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_eq!(manifest.reader_feature_flags & flag, flag);
        assert_eq!(manifest.writer_feature_flags & flag, flag);
    }

    /// The covering fence only works if the bit is one the current released
    /// build already rejects. That build's unknown boundary is 128, so the bit
    /// has to be 128 and this build has to have moved its own boundary past it
    /// -- otherwise either that build accepts a covering dataset, or we refuse
    /// our own.
    #[test]
    fn test_covered_index_metadata_fences_older_builds_only() {
        assert_eq!(
            FLAG_COVERED_INDEX_METADATA, 128,
            "the fence must sit on the boundary the released build shipped with"
        );
        assert!(
            can_read_dataset(FLAG_COVERED_INDEX_METADATA),
            "this build implements covering, so it must accept its own datasets"
        );
        assert!(can_write_dataset(FLAG_COVERED_INDEX_METADATA));
        // A build whose boundary is still 128 refuses the bit, which is the fence;
        // the module-level `const _` assertion keeps it at or above that boundary.
    }

    #[test]
    fn test_index_feature_flags_flag_is_reserved_and_paired() {
        assert_eq!(FLAG_INDEX_FEATURE_FLAGS, 1 << 24);
        assert!(!can_read_dataset(FLAG_INDEX_FEATURE_FLAGS));
        assert!(!can_write_dataset(FLAG_INDEX_FEATURE_FLAGS));
        let mut manifest = empty_manifest();
        manifest.reader_feature_flags = FLAG_INDEX_FEATURE_FLAGS;
        manifest.writer_feature_flags = FLAG_INDEX_FEATURE_FLAGS;
        for result in [
            ensure_can_read_manifest(&manifest),
            ensure_can_write_manifest(&manifest),
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
            let message = error.to_string();
            assert!(
                message.contains("2^24 (FLAG_INDEX_FEATURE_FLAGS)"),
                "{error}"
            );
            assert!(
                message
                    .contains("https://lance.org/format/table/versioning/#current-feature-flags"),
                "{error}"
            );
        }

        for (reader, writer) in [(FLAG_INDEX_FEATURE_FLAGS, 0), (0, FLAG_INDEX_FEATURE_FLAGS)] {
            let mut manifest = empty_manifest();
            manifest.reader_feature_flags = reader;
            manifest.writer_feature_flags = writer;
            let error = validate_paired_feature_flags(&manifest).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
            assert!(
                error.to_string().contains("index segment feature flag"),
                "{error}"
            );
        }

        // Not sticky: the bit follows the retained segments, and a derived
        // manifest need not retain the ones that required it.
        let mut source = empty_manifest();
        source.reader_feature_flags = FLAG_INDEX_FEATURE_FLAGS;
        source.writer_feature_flags = FLAG_INDEX_FEATURE_FLAGS;
        let mut destination = empty_manifest();
        inherit_sticky_feature_flags(&mut destination, &source).unwrap();
        assert_eq!(
            destination.reader_feature_flags | destination.writer_feature_flags,
            0
        );
    }

    #[test]
    fn test_btree_key_layout_flag_fences_writes_without_blocking_reads() {
        let mut manifest = empty_manifest();
        manifest.writer_feature_flags = FLAG_BTREE_KEY_LAYOUT;
        ensure_can_read_manifest(&manifest).unwrap();
        let error = ensure_can_write_manifest(&manifest).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("cannot be written"));
        assert!(!can_read_dataset(FLAG_BTREE_KEY_LAYOUT));
        assert!(!can_write_dataset(FLAG_BTREE_KEY_LAYOUT));
        assert_eq!(FLAG_BTREE_KEY_LAYOUT, 1 << 22);
    }

    #[test]
    fn test_object_metadata_flag_is_supported_and_derived() {
        assert_eq!(FLAG_OBJECT_METADATA, 1 << 17);
        assert!(can_read_dataset(FLAG_OBJECT_METADATA));
        assert!(can_write_dataset(FLAG_OBJECT_METADATA));
        assert_eq!(FLAG_INLINE_DELETIONS, 1 << 19);
        assert!(can_read_dataset(FLAG_INLINE_DELETIONS));
        assert!(can_write_dataset(FLAG_INLINE_DELETIONS));
        const { assert!(FLAG_INLINE_DELETIONS < FLAG_UNKNOWN) };
        assert!(!can_read_dataset(FLAG_UNKNOWN));
        assert!(!can_write_dataset(FLAG_UNKNOWN));

        // Nothing clustering-related: no bit, and a stale bit is cleared.
        let mut manifest = empty_manifest();
        manifest.writer_feature_flags = 0;
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_eq!(manifest.writer_feature_flags & FLAG_OBJECT_METADATA, 0);
        assert_eq!(manifest.reader_feature_flags & FLAG_OBJECT_METADATA, 0);

        // Allocation alone (ids handed out, definitions since removed).
        let mut manifest = empty_manifest();
        manifest.max_clustering_id = 3;
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(manifest.writer_feature_flags & FLAG_OBJECT_METADATA, 0);
        assert_eq!(manifest.reader_feature_flags & FLAG_OBJECT_METADATA, 0);

        // A definition.
        let mut manifest = empty_manifest();
        manifest.clustering = vec![crate::format::ClusteringDefinition {
            id: 1,
            columns: vec![0],
            provider: "org.example.cluster".into(),
            version: 1,
        }];
        manifest.max_clustering_id = 1;
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(manifest.writer_feature_flags & FLAG_OBJECT_METADATA, 0);

        // Generic metadata on a fragment with no clustering reference at all.
        let mut manifest = empty_manifest();
        let mut fragment = crate::format::Fragment::new(0);
        fragment
            .metadata
            .insert("org.example.unknown".into(), "opaque".into());
        manifest.fragments = std::sync::Arc::new(vec![fragment]);
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(manifest.writer_feature_flags & FLAG_OBJECT_METADATA, 0);

        // The bit `build_manifest` derives from the index section is carried
        // across the reset, like the covering bit.
        let mut manifest = empty_manifest();
        manifest.writer_feature_flags = FLAG_OBJECT_METADATA;
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(manifest.writer_feature_flags & FLAG_OBJECT_METADATA, 0);
        assert_eq!(manifest.reader_feature_flags & FLAG_OBJECT_METADATA, 0);
    }

    #[test]
    fn covering_fts_membership_sets_the_object_metadata_flag() {
        let mut index = crate::transaction::test_support::sample_index_metadata("fts");
        index.index_details = Some(std::sync::Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/lance.table.InvertedIndexDetails".into(),
            value: vec![],
        }));
        index.index_version = 4;
        let mut manifest = empty_manifest();
        apply_index_object_metadata_flag(&mut manifest, std::slice::from_ref(&index));
        assert_eq!(manifest.writer_feature_flags & FLAG_OBJECT_METADATA, 0);
        index.covering_fields.push(1);
        apply_index_object_metadata_flag(&mut manifest, &[index]);
        assert_ne!(manifest.writer_feature_flags & FLAG_OBJECT_METADATA, 0);
    }

    #[test]
    fn test_row_addr_index_writer_fence_is_supported() {
        assert_eq!(FLAG_ROW_ADDR_INDICES, 1 << 18);
        assert!(can_write_dataset(FLAG_ROW_ADDR_INDICES));
        let mut manifest = empty_manifest();
        manifest.writer_feature_flags = FLAG_ROW_ADDR_INDICES;
        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_eq!(manifest.reader_feature_flags & FLAG_ROW_ADDR_INDICES, 0);
        assert_ne!(manifest.writer_feature_flags & FLAG_ROW_ADDR_INDICES, 0);
    }

    #[test]
    fn test_zone_write_seed_flag_is_supported_and_sticky() {
        assert_eq!(FLAG_ZONE_WRITE_SEEDS, 1 << 16);
        // This build implements version 1 seeds: flagged datasets stay
        // readable and writable here, while pre-flag builds refuse them.
        assert!(can_read_dataset(FLAG_ZONE_WRITE_SEEDS));
        assert!(can_write_dataset(FLAG_ZONE_WRITE_SEEDS));

        let mut manifest = empty_manifest();
        manifest.reader_feature_flags = FLAG_ZONE_WRITE_SEEDS;
        manifest.writer_feature_flags = FLAG_ZONE_WRITE_SEEDS;
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_eq!(manifest.reader_feature_flags, FLAG_ZONE_WRITE_SEEDS);
        assert_eq!(manifest.writer_feature_flags, FLAG_ZONE_WRITE_SEEDS);

        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();

        let mut destination = empty_manifest();
        inherit_sticky_feature_flags(&mut destination, &manifest).unwrap();
        assert_eq!(destination.reader_feature_flags, FLAG_ZONE_WRITE_SEEDS);
        assert_eq!(destination.writer_feature_flags, FLAG_ZONE_WRITE_SEEDS);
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
        assert_eq!(FLAG_DECIMAL32_AND_DECIMAL64, 1 << 23);
        const { assert!(FLAG_DECIMAL32_AND_DECIMAL64 < FLAG_UNKNOWN) };
        assert!(can_read_dataset(FLAG_DECIMAL32_AND_DECIMAL64));
        assert!(can_write_dataset(FLAG_DECIMAL32_AND_DECIMAL64));

        let mut manifest = empty_manifest();
        manifest.reader_feature_flags = FLAG_DECIMAL32_AND_DECIMAL64;
        manifest.writer_feature_flags = FLAG_DECIMAL32_AND_DECIMAL64;
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_eq!(manifest.reader_feature_flags, FLAG_DECIMAL32_AND_DECIMAL64);
        assert_eq!(manifest.writer_feature_flags, FLAG_DECIMAL32_AND_DECIMAL64);
        let mut destination = empty_manifest();
        inherit_sticky_feature_flags(&mut destination, &manifest).unwrap();
        assert_eq!(
            destination.reader_feature_flags,
            FLAG_DECIMAL32_AND_DECIMAL64
        );
        assert_eq!(
            destination.writer_feature_flags,
            FLAG_DECIMAL32_AND_DECIMAL64
        );

        for (reader, writer) in [(true, false), (false, true)] {
            let mut manifest = empty_manifest();
            manifest.reader_feature_flags = if reader {
                FLAG_DECIMAL32_AND_DECIMAL64
            } else {
                0
            };
            manifest.writer_feature_flags = if writer {
                FLAG_DECIMAL32_AND_DECIMAL64
            } else {
                0
            };
            let error = validate_paired_feature_flags(&manifest).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }));
            assert!(error.to_string().contains("Decimal32/Decimal64"), "{error}");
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
        manifest.reader_feature_flags = flags;
        manifest.writer_feature_flags = flags;
        manifest
    }

    /// The schema spec makes readers reject a manifest whose schema holds a
    /// `decimal:32` or `decimal:64` field, at any depth, without both bits or
    /// below data storage version 2.3.
    #[rstest::rstest]
    #[case::decimal32_with_bits(
        arrow_schema::DataType::Decimal32(9, 2),
        lance_file::version::ConcreteFileVersion::V2_3,
        FLAG_DECIMAL32_AND_DECIMAL64,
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
        FLAG_DECIMAL32_AND_DECIMAL64,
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
        for (reader, writer) in [(true, false), (false, true)] {
            let mut manifest = empty_manifest();
            manifest.reader_feature_flags = if reader { FLAG_ZONE_WRITE_SEEDS } else { 0 };
            manifest.writer_feature_flags = if writer { FLAG_ZONE_WRITE_SEEDS } else { 0 };
            let error = validate_paired_feature_flags(&manifest).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }));
            assert!(error.to_string().contains("zone write seed"));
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
            manifest.reader_feature_flags = FLAG_ZONE_WRITE_SEEDS;
            manifest.writer_feature_flags = FLAG_ZONE_WRITE_SEEDS;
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
    fn test_local_fragment_aliases_are_paired_and_not_sticky() {
        assert_eq!(FLAG_LOCAL_FRAGMENT_ALIASES, 1 << 20);
        assert!(can_read_dataset(FLAG_LOCAL_FRAGMENT_ALIASES));
        assert!(can_write_dataset(FLAG_LOCAL_FRAGMENT_ALIASES));
        assert_eq!(STICKY_PAIRED_FLAGS & FLAG_LOCAL_FRAGMENT_ALIASES, 0);

        for (reader, writer) in [
            (FLAG_LOCAL_FRAGMENT_ALIASES, 0),
            (0, FLAG_LOCAL_FRAGMENT_ALIASES),
        ] {
            let mut manifest = empty_manifest();
            manifest.reader_feature_flags = reader;
            manifest.writer_feature_flags = writer;
            let error = validate_paired_feature_flags(&manifest).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
            assert!(
                error.to_string().contains("local fragment aliases"),
                "{error}"
            );
        }

        let mut manifest = empty_manifest();
        manifest.reader_feature_flags = FLAG_LOCAL_FRAGMENT_ALIASES;
        manifest.writer_feature_flags = FLAG_LOCAL_FRAGMENT_ALIASES;
        validate_paired_feature_flags(&manifest).unwrap();
        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();

        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(
            manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );
        assert_ne!(
            manifest.writer_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );
        apply_local_fragment_alias_flag(&mut manifest, &[]);
        assert_eq!(
            manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );
        assert_eq!(
            manifest.writer_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );

        let mut source = empty_manifest();
        source.reader_feature_flags = FLAG_LOCAL_FRAGMENT_ALIASES;
        source.writer_feature_flags = FLAG_LOCAL_FRAGMENT_ALIASES;
        let mut destination = empty_manifest();
        inherit_sticky_feature_flags(&mut destination, &source).unwrap();
        assert_eq!(
            destination.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );
        assert_eq!(
            destination.writer_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );
    }

    #[test]
    fn test_fragment_tree_flag_is_reserved_not_supported() {
        assert_eq!(FLAG_FRAGMENT_TREE, 4096);
        assert_eq!(
            FLAG_FRAGMENT_TREE & (FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS | FLAG_FRAGMENT_REUSE_INDEX),
            0
        );
        assert!(!can_read_dataset(FLAG_FRAGMENT_TREE));
        assert!(!can_write_dataset(FLAG_FRAGMENT_TREE));
    }

    #[test]
    fn test_frag_reuse_with_stable_row_ids_flag_is_supported() {
        // v12.0.0's unknown boundary, so clients released before this support refuse it.
        assert_eq!(FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS, 512);
        // Support must not depend on enabling unrelated experimental formats.
        let supported = supported_flags_when(false, true);
        let flags = FLAG_STABLE_ROW_IDS | FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS;
        assert_eq!(flags & !supported, 0);
        assert!(can_read_dataset(flags));
        assert!(can_write_dataset(flags));
    }

    #[test]
    fn test_independent_covering_fields_flag_is_supported() {
        assert_eq!(FLAG_INDEPENDENT_COVERING_FIELDS, 8192);
        assert_eq!(COVERING_FLAGS & !supported_flags_when(false, true), 0);
        let mut manifest = empty_manifest();
        assert_eq!(CoveringContract::of(&manifest), CoveringContract::Suffix);
        manifest.reader_feature_flags = COVERING_FLAGS;
        manifest.writer_feature_flags = COVERING_FLAGS;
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
    #[case::reader_only(COVERING_FLAGS, FLAG_COVERED_INDEX_METADATA)]
    #[case::writer_only(FLAG_COVERED_INDEX_METADATA, COVERING_FLAGS)]
    #[case::without_covering_bit(
        FLAG_INDEPENDENT_COVERING_FIELDS,
        FLAG_INDEPENDENT_COVERING_FIELDS
    )]
    #[case::covering_bit_in_one_word(COVERING_FLAGS, FLAG_INDEPENDENT_COVERING_FIELDS)]
    fn independent_covering_fields_require_both_bits_in_both_words(
        #[case] reader: u64,
        #[case] writer: u64,
    ) {
        let mut manifest = empty_manifest();
        manifest.reader_feature_flags = reader;
        manifest.writer_feature_flags = writer;
        for error in [
            ensure_can_read_manifest(&manifest).unwrap_err(),
            ensure_can_write_manifest(&manifest).unwrap_err(),
            apply_feature_flags(&mut manifest.clone(), false, false).unwrap_err(),
        ] {
            assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
            assert!(
                error
                    .to_string()
                    .contains("Independent covering fields require"),
                "{error}"
            );
        }
    }

    #[rstest::rstest]
    #[case::suffix(FLAG_COVERED_INDEX_METADATA)]
    #[case::independent(COVERING_FLAGS)]
    fn apply_feature_flags_carries_the_covering_bits_across_its_reset(#[case] flags: u64) {
        let mut manifest = empty_manifest();
        manifest.reader_feature_flags = flags;
        manifest.writer_feature_flags = flags;

        apply_feature_flags(&mut manifest, false, false).unwrap();

        assert_eq!(manifest.reader_feature_flags, flags);
        assert_eq!(manifest.writer_feature_flags, flags);
    }

    #[test]
    fn test_read_check() {
        assert!(can_read_dataset(0));
        assert!(can_read_dataset(super::FLAG_DELETION_FILES));
        assert!(can_read_dataset(super::FLAG_STABLE_ROW_IDS));
        assert!(can_read_dataset(super::FLAG_USE_V2_FORMAT_DEPRECATED));
        assert!(can_read_dataset(super::FLAG_TABLE_CONFIG));
        assert!(can_read_dataset(super::FLAG_BASE_PATHS));
        assert!(can_read_dataset(super::FLAG_DISABLE_TRANSACTION_FILE));
        assert!(can_read_dataset(super::FLAG_NON_REUSABLE_FIELD_IDS));
        assert!(can_read_dataset(super::FLAG_MIXED_DATA_FILE_VERSIONS));
        // Overlay support is gated on the build profile / env opt-in, so the
        // flag is readable exactly when overlays are enabled (see
        // test_data_overlay_flag_release_gating for the full policy).
        assert_eq!(
            can_read_dataset(super::FLAG_UNSTABLE_DATA_OVERLAY_FILES),
            data_overlay_files_enabled()
        );
        assert!(can_read_dataset(
            super::FLAG_DELETION_FILES
                | super::FLAG_STABLE_ROW_IDS
                | super::FLAG_USE_V2_FORMAT_DEPRECATED
        ));
        assert!(!can_read_dataset(super::FLAG_UNKNOWN));
    }

    #[test]
    fn test_column_group_layout_flag_release_gating() {
        // Release default: bit 29 is treated as unknown and the refusal names
        // the unstable opt-in variable instead of telling the user to upgrade.
        let error = ensure_supported_flags_when(
            FLAG_COLUMN_GROUP_LAYOUT,
            "This dataset cannot be read by this version of Lance.",
            false,
            false,
        )
        .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains(ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST_ENV),
            "the refusal must name the release opt-in variable: {error}"
        );
        // Debug builds or an explicit opt-in accept the provisional layout.
        ensure_supported_flags_when(FLAG_COLUMN_GROUP_LAYOUT, "read failed", false, true).unwrap();
        ensure_supported_flags_when(FLAG_COLUMN_GROUP_LAYOUT, "read failed", true, true).unwrap();
        // The gate must not affect unrelated flags.
        ensure_supported_flags_when(FLAG_DELETION_FILES, "read failed", false, false).unwrap();
        // Reserved bits stay refused regardless of the gate.
        for bit in [FLAG_TYPE_PROMOTION, FLAG_RESERVED_GAP, FLAG_UNKNOWN] {
            assert!(
                ensure_supported_flags_when(bit, "read failed", true, true).is_err(),
                "bit {bit:#x} must stay refused"
            );
        }
    }

    #[test]
    fn test_column_group_layout_gate_matches_actual_build_environment() {
        let mut manifest = empty_manifest();
        manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;

        let read = ensure_can_read_manifest(&manifest);
        let write = ensure_can_write_manifest(&manifest);
        let enabled = column_group_layout_enabled();
        assert_eq!(read.is_ok(), enabled, "read gate mismatch: {read:?}");
        assert_eq!(write.is_ok(), enabled, "write gate mismatch: {write:?}");
        if !enabled {
            let error = read.unwrap_err();
            assert!(
                matches!(error, Error::NotSupported { .. }),
                "release refusal must be NotSupported: {error:?}"
            );
            assert!(
                error
                    .to_string()
                    .contains(ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST_ENV),
                "the refusal must name the release opt-in variable: {error}"
            );
            let error = write.unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
            assert!(
                error
                    .to_string()
                    .contains(ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST_ENV),
                "the write refusal must name the release opt-in variable: {error}"
            );
        }
    }

    #[test]
    fn test_data_overlay_flag_release_gating() {
        // Release default (overlays disabled): the overlay flag is treated as
        // unknown so the dataset is refused, while other known flags still pass.
        let supported = supported_flags_when(false, true);
        assert_eq!(supported & FLAG_UNSTABLE_DATA_OVERLAY_FILES, 0);
        assert_eq!(FLAG_DELETION_FILES & !supported, 0);
        assert_ne!(FLAG_UNSTABLE_DATA_OVERLAY_FILES & !supported, 0);
        // Enabled (debug or env opt-in): the overlay flag is understood.
        let supported = supported_flags_when(true, true);
        assert_eq!(FLAG_UNSTABLE_DATA_OVERLAY_FILES & !supported, 0);
    }

    #[test]
    fn test_column_group_layout_flag_budget_and_support() {
        assert_eq!(FLAG_COLUMN_GROUP_LAYOUT, 1 << 29);
        assert_eq!(FLAG_UNKNOWN, 1 << 30);
        assert_eq!(FLAG_TYPE_PROMOTION, 1 << 27);
        assert_eq!(FLAG_RESERVED_GAP, 1 << 28);
        assert_eq!(FLAG_TABLE_UUID, 1 << 26);
        // The layout flag must fence every older reader: a released legacy
        // reader's unknown boundary is 1<<27 and the retired prototype's is
        // 1<<29.
        const RELEASED_UNKNOWN_BOUNDARY: u64 = 1 << 27;
        const PROTOTYPE_UNKNOWN_BOUNDARY: u64 = 1 << 29;
        const { assert!(FLAG_COLUMN_GROUP_LAYOUT >= RELEASED_UNKNOWN_BOUNDARY) };
        const { assert!(FLAG_COLUMN_GROUP_LAYOUT >= PROTOTYPE_UNKNOWN_BOUNDARY) };
        // Bits below an old reader's boundary are its known mask; bit 29 is
        // outside both, so R0 and RP refuse a B table regardless of RP's env
        // gate on bit 28.
        assert_eq!(
            (RELEASED_UNKNOWN_BOUNDARY - 1) & FLAG_COLUMN_GROUP_LAYOUT,
            0
        );
        assert_eq!(
            (PROTOTYPE_UNKNOWN_BOUNDARY - 1) & FLAG_COLUMN_GROUP_LAYOUT,
            0
        );
        assert_eq!(FLAG_UNKNOWN, FLAG_COLUMN_GROUP_LAYOUT << 1);
        const { assert!(FLAG_TYPE_PROMOTION < FLAG_RESERVED_GAP) };
        const { assert!(FLAG_RESERVED_GAP < FLAG_COLUMN_GROUP_LAYOUT) };
        const { assert!(FLAG_COLUMN_GROUP_LAYOUT < FLAG_UNKNOWN) };

        // The layout flag is gated on the build profile / env opt-in (debug
        // builds enable it; release builds need the unstable env variable).
        let supported = supported_flags_when(false, true);
        assert_ne!(supported & FLAG_COLUMN_GROUP_LAYOUT, 0);
        let enabled = column_group_layout_enabled();
        assert_eq!(can_read_dataset(FLAG_COLUMN_GROUP_LAYOUT), enabled);
        assert_eq!(can_write_dataset(FLAG_COLUMN_GROUP_LAYOUT), enabled);
        let disabled = supported_flags_when(false, false);
        assert_eq!(disabled & FLAG_COLUMN_GROUP_LAYOUT, 0);

        // Bit 27 is reserved for #12768 and bit 28 is a gap; both sit below
        // FLAG_UNKNOWN, so the support mask must exclude them explicitly.
        assert_eq!(supported & FLAG_TYPE_PROMOTION, 0);
        assert_eq!(supported & FLAG_RESERVED_GAP, 0);
        for bit in [
            FLAG_TYPE_PROMOTION,
            FLAG_RESERVED_GAP,
            FLAG_UNKNOWN,
            1_u64 << 31,
        ] {
            assert!(!can_read_dataset(bit), "bit {bit:#x} must be refused");
            assert!(!can_write_dataset(bit), "bit {bit:#x} must be refused");
        }

        // Sticky/paired bookkeeping includes the layout flag.
        assert_ne!(STICKY_PAIRED_FLAGS & FLAG_COLUMN_GROUP_LAYOUT, 0);
        assert_ne!(STICKY_READER_FLAGS & FLAG_COLUMN_GROUP_LAYOUT, 0);
        assert_ne!(STICKY_WRITER_FLAGS & FLAG_COLUMN_GROUP_LAYOUT, 0);
    }

    #[test]
    fn test_column_group_layout_is_derived_paired_and_sticky() {
        use crate::format::ColumnGroupDefinition;

        // A table with group refs derives the layout flag in both words.
        let mut manifest = empty_manifest();
        manifest.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
        manifest.column_manifests = vec![column_group_ref(0, "_column_manifests/ab/x.manifest")];
        manifest.max_column_group_id = Some(0);
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(manifest.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        assert_ne!(manifest.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();

        // A sharded schema directory is column-group state as well.
        let mut sharded = empty_manifest();
        sharded.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
        sharded.column_manifests = vec![column_group_ref(0, "_column_manifests/ab/x.manifest")];
        sharded.max_column_group_id = Some(0);
        sharded.schema_directory = vec![("i".to_string(), 0)];
        apply_feature_flags(&mut sharded, false, false).unwrap();
        assert_ne!(sharded.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        assert_ne!(sharded.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        ensure_can_read_manifest(&sharded).unwrap();
        ensure_can_write_manifest(&sharded).unwrap();

        // The layout flag is sticky: dropping every group (for example the
        // all-spanning fallback or a restore onto a pre-group snapshot) leaves
        // a legal empty B layout instead of downgrading the table to L0.
        manifest.column_manifests.clear();
        manifest.column_groups.clear();
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(manifest.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        assert_ne!(manifest.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        assert!(manifest.column_manifests.is_empty());
        assert!(manifest.column_groups.is_empty());
        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();

        // Writing an ungrouped table keeps it L0: no layout bit is derived.
        let mut l0 = empty_manifest();
        apply_feature_flags(&mut l0, false, false).unwrap();
        assert_eq!(l0.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        assert_eq!(l0.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        ensure_can_read_manifest(&l0).unwrap();
        ensure_can_write_manifest(&l0).unwrap();
    }

    #[test]
    fn test_column_group_layout_is_sticky_across_restore_and_derivation() {
        use crate::format::ColumnGroupDefinition;

        let mut source = empty_manifest();
        source.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
        source.column_manifests = vec![column_group_ref(0, "_column_manifests/ab/x.manifest")];
        source.max_column_group_id = Some(0);
        apply_feature_flags(&mut source, false, false).unwrap();
        assert_ne!(source.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);

        // Restore onto a pre-group (L0) target: the target has no group state,
        // but the B layout is sticky, so the restored table publishes as an
        // empty LB (layout flag, no refs) instead of reverting to L0.
        let mut restored = empty_manifest();
        inherit_sticky_feature_flags(&mut restored, &source).unwrap();
        assert_eq!(
            restored.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
            FLAG_COLUMN_GROUP_LAYOUT
        );
        assert_eq!(
            restored.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
            FLAG_COLUMN_GROUP_LAYOUT
        );
        apply_feature_flags(&mut restored, false, false).unwrap();
        assert!(restored.column_manifests.is_empty());
        ensure_can_read_manifest(&restored).unwrap();
        ensure_can_write_manifest(&restored).unwrap();

        // A manifest derived from a B table keeps the layout before its own
        // flags are recomputed.
        let next = Manifest::new_from_previous(&source, source.schema.clone(), Arc::new(vec![]));
        assert_ne!(next.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        assert_ne!(next.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);

        // A shallow clone keeps the sticky pair (and the refs it cloned).
        let cloned = source.shallow_clone(
            None,
            "file:///source".to_string(),
            1,
            None,
            "tx.txn".to_string(),
        );
        assert_ne!(cloned.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        assert_ne!(cloned.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);

        // A half-set source is refused before any inheritance.
        let mut half = empty_manifest();
        half.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        let mut destination = empty_manifest();
        let error = inherit_sticky_feature_flags(&mut destination, &half).unwrap_err();
        assert!(error.to_string().contains("column-group layout"), "{error}");
    }

    #[test]
    fn test_column_group_layout_rejects_half_set_and_old_layouts() {
        use crate::format::ColumnGroupDefinition;

        // Half-set layout: paired validation refuses it with a clear message.
        for (reader, writer) in [(FLAG_COLUMN_GROUP_LAYOUT, 0), (0, FLAG_COLUMN_GROUP_LAYOUT)] {
            let mut manifest = empty_manifest();
            manifest.reader_feature_flags = reader;
            manifest.writer_feature_flags = writer;
            let error = validate_paired_feature_flags(&manifest).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
            assert!(error.to_string().contains("column-group layout"), "{error}");
            assert!(ensure_can_read_manifest(&manifest).is_err());
            assert!(ensure_can_write_manifest(&manifest).is_err());
        }

        // Retired prototype (LP) bits: manifest/schema/index lived at bits
        // 26-28 (bit 26 is now the writer-only table UUID flag). Every
        // combination fails closed, with or without refs, and with empty refs
        // it is never mistaken for L0 or an empty LB.
        let lp_flags = (1 << 26) | (1 << 27) | (1 << 28);
        for flags in [lp_flags, (1 << 27) | (1 << 28)] {
            for with_refs in [false, true] {
                let mut manifest = empty_manifest();
                if with_refs {
                    manifest.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
                    manifest.column_manifests =
                        vec![column_group_ref(0, "_column_manifests/00/a.manifest")];
                    manifest.max_column_group_id = Some(0);
                }
                manifest.reader_feature_flags = flags;
                manifest.writer_feature_flags = flags;
                assert!(ensure_can_read_manifest(&manifest).is_err());
                assert!(ensure_can_write_manifest(&manifest).is_err());
            }
        }

        // A local 7A port used the retired bits 27-29 (old manifest/schema/index
        // semantics) with old field numbers and hash. Bits 27 and 28 are
        // reserved/gap here, so every port combination fails closed instead of
        // decoding as L0 or an empty LB.
        for flags in [
            (1 << 27) | (1 << 28) | (1 << 29),
            (1 << 27) | (1 << 29),
            (1 << 28) | (1 << 29),
        ] {
            for with_refs in [false, true] {
                let mut manifest = empty_manifest();
                if with_refs {
                    manifest.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
                    manifest.column_manifests =
                        vec![column_group_ref(0, "_column_manifests/00/a.manifest")];
                    manifest.max_column_group_id = Some(0);
                }
                manifest.reader_feature_flags = flags;
                manifest.writer_feature_flags = flags;
                let error = ensure_can_read_manifest(&manifest).unwrap_err();
                assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
                let message = error.to_string();
                assert!(
                    message.contains("2^27") || message.contains("2^28"),
                    "{message}"
                );
                assert!(ensure_can_write_manifest(&manifest).is_err());
            }
        }

        // Bit 27 alone is reserved for #12768, not a port signature: it is
        // refused as unsupported and the error names the reserved bit.
        let mut future = empty_manifest();
        future.reader_feature_flags = FLAG_TYPE_PROMOTION;
        future.writer_feature_flags = FLAG_TYPE_PROMOTION;
        let error = ensure_can_read_manifest(&future).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        assert!(error.to_string().contains("FLAG_TYPE_PROMOTION"), "{error}");

        // Gap bit 28 alongside the layout flag is refused explicitly.
        let mut gap = empty_manifest();
        gap.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT | FLAG_RESERVED_GAP;
        gap.writer_feature_flags = FLAG_COLUMN_GROUP_LAYOUT | FLAG_RESERVED_GAP;
        let error = ensure_can_read_manifest(&gap).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        assert!(error.to_string().contains("2^28"), "{error}");
        assert!(error.to_string().contains("gap"), "{error}");

        // Unknown bits at or above FLAG_UNKNOWN are refused even alongside the
        // layout flag.
        for unknown in [FLAG_UNKNOWN, 1_u64 << 31] {
            let mut manifest = empty_manifest();
            manifest.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT | unknown;
            manifest.writer_feature_flags = FLAG_COLUMN_GROUP_LAYOUT | unknown;
            assert!(ensure_can_read_manifest(&manifest).is_err());
            assert!(ensure_can_write_manifest(&manifest).is_err());
        }

        // A paired layout flag with empty refs and no directory is a legal
        // empty LB.
        let mut empty_lb = empty_manifest();
        empty_lb.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        empty_lb.writer_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        ensure_can_read_manifest(&empty_lb).unwrap();
        ensure_can_write_manifest(&empty_lb).unwrap();
    }

    #[test]
    fn column_group_layout_and_refs_must_agree() {
        use crate::format::ColumnGroupDefinition;

        // Layout-only (sticky flag, no refs) is a legal empty B layout.
        let mut empty_layout = empty_manifest();
        empty_layout.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        empty_layout.writer_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        validate_column_group_manifest(&empty_layout).unwrap();
        ensure_can_read_manifest(&empty_layout).unwrap();
        ensure_can_write_manifest(&empty_layout).unwrap();

        // Refs without the layout flag are invalid: a reader could otherwise
        // miss group-owned files. Half-set layout is refused as well.
        let mut manifest = empty_manifest();
        manifest.column_manifests = vec![column_group_ref(0, "_column_manifests/x.manifest")];
        let error = validate_column_group_manifest(&manifest).unwrap_err();
        assert!(
            error.to_string().contains("FLAG_COLUMN_GROUP_LAYOUT"),
            "{error}"
        );
        assert!(ensure_can_read_manifest(&manifest).is_err());
        assert!(ensure_can_write_manifest(&manifest).is_err());

        manifest.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        manifest.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
        manifest.max_column_group_id = Some(0);
        validate_column_group_manifest(&manifest).unwrap();
        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();

        // A ref without a committed object path is invalid.
        manifest.column_manifests[0].manifest_path.clear();
        let error = validate_column_group_manifest(&manifest).unwrap_err();
        assert!(error.to_string().contains("no manifest path"), "{error}");
        manifest.column_manifests[0].manifest_path = "_column_manifests/x.manifest".to_string();

        // A sharded directory without refs is invalid, with or without the
        // layout flag.
        let mut directory_only = empty_manifest();
        directory_only.schema_directory = vec![("i".to_string(), 0)];
        assert!(validate_column_group_manifest(&directory_only).is_err());
        directory_only.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        directory_only.writer_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        let error = validate_column_group_manifest(&directory_only).unwrap_err();
        assert!(error.to_string().contains("schema directory"), "{error}");

        // A sharded root (directory + refs + layout) is valid and skips ref
        // validation against the root schema, which is empty on the wire.
        let mut sharded = empty_manifest();
        sharded.schema_directory = vec![("i".to_string(), 0)];
        sharded.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
        sharded.column_manifests = vec![column_group_ref(0, "_column_manifests/ab/x.manifest")];
        sharded.max_column_group_id = Some(0);
        sharded.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        sharded.writer_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        validate_column_group_manifest(&sharded).unwrap();
        ensure_can_read_manifest(&sharded).unwrap();
        ensure_can_write_manifest(&sharded).unwrap();
    }

    #[test]
    fn column_group_layout_refuses_the_12148_placement_policy() {
        use crate::format::ColumnGroupDefinition;
        use crate::format::column_manifest::COLUMN_GROUP_PLACEMENT_POLICY_KEY;

        // Legacy (L0) + policy: #12148's own semantics, not interpreted here.
        let mut l0 = empty_manifest();
        l0.table_metadata
            .insert(COLUMN_GROUP_PLACEMENT_POLICY_KEY.into(), "{}".into());
        validate_column_group_manifest(&l0).unwrap();
        ensure_can_read_manifest(&l0).unwrap();
        ensure_can_write_manifest(&l0).unwrap();

        // Grouped B layout + policy: two placement authorities.
        let mut grouped = empty_manifest();
        grouped.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
        grouped.column_manifests = vec![column_group_ref(0, "_column_manifests/ab/x.manifest")];
        grouped.max_column_group_id = Some(0);
        grouped.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        grouped.writer_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        grouped
            .table_metadata
            .insert(COLUMN_GROUP_PLACEMENT_POLICY_KEY.into(), "{}".into());
        for builder in [
            validate_column_group_manifest as fn(&Manifest) -> Result<()>,
            ensure_can_read_manifest,
            ensure_can_write_manifest,
        ] {
            let error = builder(&grouped).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(
                error
                    .to_string()
                    .contains(COLUMN_GROUP_PLACEMENT_POLICY_KEY)
            );
            assert!(
                error.to_string().contains("only placement authority"),
                "{error}"
            );
        }
        // Removing the policy makes the B manifest valid again.
        grouped
            .table_metadata
            .remove(COLUMN_GROUP_PLACEMENT_POLICY_KEY);
        validate_column_group_manifest(&grouped).unwrap();

        // An empty B layout (sticky flag + high-water mark) + policy is refused
        // as well: it is still a B-layout table.
        let mut empty_b = empty_manifest();
        empty_b.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        empty_b.writer_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        empty_b.max_column_group_id = Some(0);
        empty_b
            .table_metadata
            .insert(COLUMN_GROUP_PLACEMENT_POLICY_KEY.into(), "{}".into());
        let error = validate_column_group_manifest(&empty_b).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains(COLUMN_GROUP_PLACEMENT_POLICY_KEY)
        );
    }

    #[test]
    fn column_group_definitions_and_high_water_are_layout_state() {
        use crate::format::ColumnGroupDefinition;

        // The layout flag is derived from definitions alone and from a preserved
        // high-water mark alone.
        let mut by_definitions = empty_manifest();
        by_definitions.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
        apply_feature_flags(&mut by_definitions, false, false).unwrap();
        assert_ne!(
            by_definitions.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
            0
        );
        assert_ne!(
            by_definitions.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
            0
        );
        // Definitions without refs are invalid even though the flag derived.
        assert!(ensure_can_read_manifest(&by_definitions).is_err());

        let mut empty_lb = empty_manifest();
        empty_lb.max_column_group_id = Some(5);
        apply_feature_flags(&mut empty_lb, false, false).unwrap();
        assert_ne!(empty_lb.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        assert_ne!(empty_lb.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
        ensure_can_read_manifest(&empty_lb).unwrap();
        ensure_can_write_manifest(&empty_lb).unwrap();

        // State without the paired layout flags is refused even when it would
        // otherwise be valid.
        let mut no_flags = empty_manifest();
        no_flags.max_column_group_id = Some(0);
        let error = ensure_can_read_manifest(&no_flags).unwrap_err();
        assert!(
            error.to_string().contains("FLAG_COLUMN_GROUP_LAYOUT"),
            "{error}"
        );

        // A complete definitions/refs/high-water state is accepted.
        let mut grouped = empty_lb.clone();
        grouped.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
        grouped.column_manifests = vec![column_group_ref(0, "_column_manifests/ab/x.manifest")];
        ensure_can_read_manifest(&grouped).unwrap();
        ensure_can_write_manifest(&grouped).unwrap();

        let mut no_mark = grouped.clone();
        no_mark.max_column_group_id = None;
        let error = ensure_can_read_manifest(&no_mark).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("without a column-group high-water mark"),
            "{error}"
        );
        let mut no_refs = grouped.clone();
        no_refs.column_manifests.clear();
        let error = ensure_can_write_manifest(&no_refs).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("definitions without column-manifest references"),
            "{error}"
        );
        // A reference whose group_id does not match any definition is refused.
        let mut wrong_ref = grouped.clone();
        wrong_ref.column_manifests[0].group_id = 1;
        let error = ensure_can_read_manifest(&wrong_ref).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("has no column-manifest reference"),
            "{error}"
        );
        // Duplicate reference ids are refused by the pointer validation.
        let mut duplicate_ref = grouped.clone();
        duplicate_ref
            .column_manifests
            .push(column_group_ref(0, "_column_manifests/ab/y.manifest"));
        let error = ensure_can_read_manifest(&duplicate_ref).unwrap_err();
        assert!(
            error.to_string().contains("duplicate column group id 0"),
            "{error}"
        );
        // References without definitions are refused rather than synthesized
        // from legacy ref fields that no longer exist.
        let mut refs_only = grouped;
        refs_only.column_groups.clear();
        let error = ensure_can_read_manifest(&refs_only).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("without column-group definitions"),
            "{error}"
        );

        // The mark must cover every definition id.
        let mut low_mark = empty_lb;
        low_mark.max_column_group_id = Some(4);
        low_mark.column_groups = vec![ColumnGroupDefinition::anonymous(5, vec![0])];
        low_mark.column_manifests = vec![column_group_ref(5, "_column_manifests/ab/y.manifest")];
        let error = ensure_can_read_manifest(&low_mark).unwrap_err();
        assert!(
            error.to_string().contains("below the highest group id 5"),
            "{error}"
        );
    }

    #[test]
    fn test_spilled_row_lineage_flag_is_stable() {
        assert_eq!(FLAG_SPILLED_ROW_LINEAGE, 2048);
        // Support must not depend on enabling unrelated experimental formats.
        let supported = supported_flags_when(false, true);
        let flags = FLAG_STABLE_ROW_IDS | FLAG_SPILLED_ROW_LINEAGE;
        assert_eq!(flags & !supported, 0);
        assert!(can_read_dataset(flags));
        assert!(can_write_dataset(flags));
        for unsupported in [
            FLAG_UNSTABLE_DATA_OVERLAY_FILES,
            FLAG_FRAGMENT_TREE,
            FLAG_UNKNOWN,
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
            manifest.reader_feature_flags & FLAG_UNSTABLE_DATA_OVERLAY_FILES,
            0
        );
        assert_ne!(
            manifest.writer_feature_flags & FLAG_UNSTABLE_DATA_OVERLAY_FILES,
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
    fn test_apply_feature_flags_sets_spilled_row_lineage_flag() {
        use crate::format::{DataFile, DataStorageFormat, Fragment, ROW_ID_FIELD_ID, RowIdMeta};
        use crate::rowids::version::RowDatasetVersionMeta;
        use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
        use lance_core::datatypes::Schema;
        use std::collections::HashMap;
        use std::sync::Arc;

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "id",
            arrow_schema::DataType::Int64,
            false,
        )]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let spilled =
            DataFile::new_legacy_from_fields("lineage.lance", vec![ROW_ID_FIELD_ID], None);
        // Each of the three sequences on its own is enough to require the flag.
        let mut spilled_fragments = Vec::new();
        for kind in 0..3 {
            let mut fragment = Fragment::new(kind);
            fragment.files.push(spilled.clone());
            // Every fragment of a stable-row-id table carries row ids; the
            // version-only cases keep theirs inline.
            fragment.row_id_meta = Some(RowIdMeta::Inline(vec![].into()));
            match kind {
                0 => fragment.row_id_meta = Some(RowIdMeta::Column),
                1 => fragment.created_at_version_meta = Some(RowDatasetVersionMeta::Column),
                _ => fragment.last_updated_at_version_meta = Some(RowDatasetVersionMeta::Column),
            }
            spilled_fragments.push(fragment);
        }
        for fragment in spilled_fragments {
            let mut manifest = Manifest::new(
                schema.clone(),
                Arc::new(vec![fragment]),
                DataStorageFormat::default(),
                HashMap::new(),
            );
            apply_feature_flags(&mut manifest, true, false).unwrap();
            assert_ne!(manifest.reader_feature_flags & FLAG_SPILLED_ROW_LINEAGE, 0);
            assert_ne!(manifest.writer_feature_flags & FLAG_SPILLED_ROW_LINEAGE, 0);
        }

        // An inline sequence does not, so a table whose sequences all fit in
        // the manifest stays readable by builds without the flag.
        let mut fragment = Fragment::new(0);
        fragment.row_id_meta = Some(RowIdMeta::Inline(vec![].into()));
        let mut manifest = Manifest::new(
            schema,
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        apply_feature_flags(&mut manifest, true, false).unwrap();
        assert_eq!(manifest.reader_feature_flags & FLAG_SPILLED_ROW_LINEAGE, 0);
    }

    #[test]
    fn test_write_check() {
        assert!(can_write_dataset(0));
        assert!(can_write_dataset(super::FLAG_DELETION_FILES));
        assert!(can_write_dataset(super::FLAG_STABLE_ROW_IDS));
        assert!(can_write_dataset(super::FLAG_USE_V2_FORMAT_DEPRECATED));
        assert!(can_write_dataset(super::FLAG_TABLE_CONFIG));
        assert!(can_write_dataset(super::FLAG_BASE_PATHS));
        assert!(can_write_dataset(super::FLAG_DISABLE_TRANSACTION_FILE));
        assert!(can_write_dataset(super::FLAG_NON_REUSABLE_FIELD_IDS));
        assert!(can_write_dataset(super::FLAG_MIXED_DATA_FILE_VERSIONS));
        // Overlay support is gated on the build profile / env opt-in, so the
        // flag is writable exactly when overlays are enabled (see
        // test_data_overlay_flag_release_gating for the full policy).
        assert_eq!(
            can_write_dataset(super::FLAG_UNSTABLE_DATA_OVERLAY_FILES),
            data_overlay_files_enabled()
        );
        assert!(can_write_dataset(
            super::FLAG_DELETION_FILES
                | super::FLAG_STABLE_ROW_IDS
                | super::FLAG_USE_V2_FORMAT_DEPRECATED
                | super::FLAG_TABLE_CONFIG
                | super::FLAG_BASE_PATHS
        ));
        assert!(!can_write_dataset(super::FLAG_UNKNOWN));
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
        assert_eq!(normal_manifest.reader_feature_flags & FLAG_BASE_PATHS, 0);
        assert_eq!(normal_manifest.writer_feature_flags & FLAG_BASE_PATHS, 0);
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
            multi_base_manifest.reader_feature_flags & FLAG_BASE_PATHS,
            0
        );
        assert_ne!(
            multi_base_manifest.writer_feature_flags & FLAG_BASE_PATHS,
            0
        );
    }
    #[test]
    fn inheriting_carries_sticky_paired_bits_from_the_source() {
        let mut source = empty_manifest();
        source.reader_feature_flags = FLAG_MIXED_DATA_FILE_VERSIONS;
        source.writer_feature_flags = FLAG_MIXED_DATA_FILE_VERSIONS;
        // A fresh destination models any derived manifest before inheritance.
        let mut destination = empty_manifest();

        inherit_sticky_feature_flags(&mut destination, &source).unwrap();

        assert_ne!(
            destination.reader_feature_flags & FLAG_MIXED_DATA_FILE_VERSIONS,
            0
        );
        assert_ne!(
            destination.writer_feature_flags & FLAG_MIXED_DATA_FILE_VERSIONS,
            0
        );
    }

    #[test]
    fn inheriting_preserves_non_reusable_field_id_writer_gate() {
        let mut source = empty_manifest();
        source.activate_non_reusable_field_ids();
        source.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
        let mut destination = empty_manifest();

        inherit_sticky_feature_flags(&mut destination, &source).unwrap();

        assert_eq!(
            destination.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
            0
        );
        assert_ne!(
            destination.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
            0
        );
    }

    #[test]
    fn inheriting_refuses_a_half_set_source() {
        for (reader, writer) in [
            (FLAG_MIXED_DATA_FILE_VERSIONS, 0),
            (0, FLAG_MIXED_DATA_FILE_VERSIONS),
        ] {
            let mut source = empty_manifest();
            source.reader_feature_flags = reader;
            source.writer_feature_flags = writer;
            let mut destination = empty_manifest();

            let err = inherit_sticky_feature_flags(&mut destination, &source).unwrap_err();

            assert!(err.to_string().contains("only one of"), "{err}");
        }
    }

    #[test]
    fn apply_feature_flags_carries_sticky_paired_bits_across_its_reset() {
        let mut manifest = empty_manifest();
        manifest.reader_feature_flags = FLAG_MIXED_DATA_FILE_VERSIONS;
        manifest.writer_feature_flags = FLAG_MIXED_DATA_FILE_VERSIONS;

        apply_feature_flags(&mut manifest, false, false).unwrap();

        assert_ne!(
            manifest.reader_feature_flags & FLAG_MIXED_DATA_FILE_VERSIONS,
            0
        );
        assert_ne!(
            manifest.writer_feature_flags & FLAG_MIXED_DATA_FILE_VERSIONS,
            0
        );
    }

    #[test]
    fn apply_feature_flags_rejects_half_set_sticky_bits() {
        let mut manifest = empty_manifest();
        manifest.reader_feature_flags = FLAG_MIXED_DATA_FILE_VERSIONS;

        let err = apply_feature_flags(&mut manifest, false, false).unwrap_err();

        assert!(matches!(err, Error::CorruptFile { .. }));
        assert!(err.to_string().contains("only one of"), "{err}");
    }

    #[test]
    fn paired_validation_rejects_half_set_mixed_version_capability() {
        for (reader, writer) in [
            (FLAG_MIXED_DATA_FILE_VERSIONS, 0),
            (0, FLAG_MIXED_DATA_FILE_VERSIONS),
        ] {
            let mut manifest = empty_manifest();
            manifest.reader_feature_flags = reader;
            manifest.writer_feature_flags = writer;

            let err = validate_paired_feature_flags(&manifest).unwrap_err();

            assert!(err.to_string().contains("mixed data-file-version"), "{err}");
        }
    }

    #[test]
    fn writer_gate_accepts_mixed_capability_and_rejects_unknown_flags() {
        let mut manifest = empty_manifest();
        manifest.reader_feature_flags = FLAG_MIXED_DATA_FILE_VERSIONS;
        manifest.writer_feature_flags = FLAG_MIXED_DATA_FILE_VERSIONS;
        ensure_can_write_manifest(&manifest).unwrap();

        manifest.writer_feature_flags |= FLAG_UNKNOWN;
        let err = ensure_can_write_manifest(&manifest).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
        assert!(err.to_string().contains("cannot be written"), "{err}");
    }

    #[rstest::rstest]
    fn apply_feature_flags_sets_writer_gate_for_explicit_non_reusable_field_id_activation(
        #[values(false, true)] managed_blobs: bool,
    ) {
        let mut manifest = empty_manifest();
        let managed_blob_flags = if managed_blobs { FLAG_MANAGED_BLOBS } else { 0 };
        manifest.reader_feature_flags = managed_blob_flags;
        manifest.writer_feature_flags = managed_blob_flags;
        manifest.activate_non_reusable_field_ids();

        apply_feature_flags(&mut manifest, false, false).unwrap();

        assert_eq!(
            manifest.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
            0
        );
        assert_ne!(
            manifest.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
            0
        );
        assert_eq!(
            manifest.reader_feature_flags & FLAG_MANAGED_BLOBS,
            managed_blob_flags
        );
        assert_eq!(
            manifest.writer_feature_flags & FLAG_MANAGED_BLOBS,
            managed_blob_flags
        );
    }

    #[test]
    fn apply_feature_flags_rejects_non_reusable_field_id_reader_flag() {
        let mut manifest = empty_manifest();
        manifest.activate_non_reusable_field_ids();
        manifest.reader_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
        manifest.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;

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
        gate_without_marker.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
        assert!(validate_non_reusable_field_id_flags(&gate_without_marker).is_err());

        let mut writer_only = empty_manifest();
        writer_only.activate_non_reusable_field_ids();
        writer_only.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
        validate_non_reusable_field_id_flags(&writer_only).unwrap();

        let mut paired = writer_only.clone();
        paired.reader_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
        assert!(validate_non_reusable_field_id_flags(&paired).is_err());

        let mut reader_without_activation = empty_manifest();
        reader_without_activation.reader_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
        assert!(validate_non_reusable_field_id_flags(&reader_without_activation).is_err());
    }

    #[rstest::rstest]
    #[case::reader_only(true, false)]
    #[case::writer_only(false, true)]
    #[case::paired(true, true)]
    fn managed_capability_is_paired_and_sticky(#[case] reader: bool, #[case] writer: bool) {
        let mut source = empty_manifest();
        source.reader_feature_flags = if reader { FLAG_MANAGED_BLOBS } else { 0 };
        source.writer_feature_flags = if writer { FLAG_MANAGED_BLOBS } else { 0 };
        if reader != writer {
            for error in [
                ensure_can_read_manifest(&source).unwrap_err(),
                ensure_can_write_manifest(&source).unwrap_err(),
            ] {
                assert!(matches!(error, Error::CorruptFile { .. }));
                assert!(error.to_string().contains("Managed Blob"));
            }
            return;
        }
        ensure_can_read_manifest(&source).unwrap();
        ensure_can_write_manifest(&source).unwrap();
        let mut destination = empty_manifest();
        inherit_sticky_feature_flags(&mut destination, &source).unwrap();
        apply_feature_flags(&mut destination, false, false).unwrap();
        assert!(destination.has_managed_blobs());
        assert_eq!(
            destination.writer_feature_flags & FLAG_MANAGED_BLOBS,
            FLAG_MANAGED_BLOBS
        );
        // The released v11.0.0 client only accepts bits below 128.
        assert_ne!(destination.reader_feature_flags & !(128 - 1), 0);
    }

    #[test]
    fn test_index_minor_versions_are_opt_in_and_sticky() {
        assert_eq!(FLAG_INDEX_MINOR_VERSIONS, 1 << 25);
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
            column_group_id: None,
            content_digest: None,
        };
        let mut manifest = empty_manifest();
        let mut indices = [segment()];
        apply_index_minor_versions(&mut manifest, &mut indices, false);
        assert_eq!(manifest.writer_feature_flags & FLAG_INDEX_MINOR_VERSIONS, 0);
        assert_eq!(indices[0].minor_version, 0);

        // An inherited key, e.g. written by an older client, is not an opt-in.
        manifest
            .config
            .insert(INDEX_MINOR_VERSIONS_KEY.to_string(), "true".to_string());
        let mut indices = [segment()];
        apply_index_minor_versions(&mut manifest, &mut indices, false);
        assert_eq!(manifest.writer_feature_flags & FLAG_INDEX_MINOR_VERSIONS, 0);
        assert_eq!(indices[0].minor_version, 0);

        let mut indices = [segment()];
        apply_index_minor_versions(&mut manifest, &mut indices, true);
        assert_eq!(indices[0].minor_version, 2);
        assert_eq!(manifest.writer_feature_flags, FLAG_INDEX_MINOR_VERSIONS);

        // Later operations keep recording without writing the key again.
        let mut indices = [segment()];
        apply_index_minor_versions(&mut manifest, &mut indices, false);
        assert_eq!(indices[0].minor_version, 2);
        ensure_can_read_manifest(&manifest).unwrap();
        ensure_can_write_manifest(&manifest).unwrap();

        // Removing the key does not clear the flag.
        manifest.config.clear();
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(manifest.writer_feature_flags & FLAG_INDEX_MINOR_VERSIONS, 0);
        assert_eq!(manifest.reader_feature_flags & FLAG_INDEX_MINOR_VERSIONS, 0);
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

    fn column_group_ref(group_id: u32, path: &str) -> ColumnManifestRef {
        ColumnManifestRef {
            group_id,
            manifest_path: path.to_string(),
            manifest_size: Some(1),
            has_indices: None,
        }
    }

    #[test]
    fn paired_capabilities_are_below_the_unknown_boundary() {
        assert!(can_read_dataset(FLAG_COVERED_INDEX_METADATA));
        assert!(can_write_dataset(FLAG_COVERED_INDEX_METADATA));
        assert!(can_read_dataset(FLAG_MIXED_DATA_FILE_VERSIONS));
        assert!(can_write_dataset(FLAG_MIXED_DATA_FILE_VERSIONS));
        assert!(can_read_dataset(FLAG_MANAGED_BLOBS));
        assert!(can_write_dataset(FLAG_MANAGED_BLOBS));
        assert!(can_read_dataset(FLAG_COLUMN_GROUP_LAYOUT));
        assert!(can_write_dataset(FLAG_COLUMN_GROUP_LAYOUT));
        // Reserved/gap bits below the unknown boundary are still unsupported.
        assert!(!can_read_dataset(FLAG_TYPE_PROMOTION));
        assert!(!can_write_dataset(FLAG_TYPE_PROMOTION));
        assert!(!can_read_dataset(FLAG_RESERVED_GAP));
        assert!(!can_write_dataset(FLAG_RESERVED_GAP));
        assert!(!can_read_dataset(FLAG_UNKNOWN));
        assert!(!can_write_dataset(FLAG_UNKNOWN));
    }

    #[test]
    fn test_deletion_file_paths_flag() {
        assert_eq!(FLAG_LOCAL_FRAGMENT_ALIASES, 1 << 20);
        assert!(can_read_dataset(FLAG_LOCAL_FRAGMENT_ALIASES));
        assert!(can_write_dataset(FLAG_LOCAL_FRAGMENT_ALIASES));
        assert_eq!(FLAG_DELETION_FILE_PATHS, 1 << 21);
        assert!(can_read_dataset(FLAG_DELETION_FILE_PATHS));
        assert!(can_write_dataset(FLAG_DELETION_FILE_PATHS));
        // The unknown boundary sits above the allocated flags; the dedicated
        // layout test pins the current column-group budget.
        const { assert!(FLAG_DELETION_FILE_PATHS < FLAG_UNKNOWN) };
        assert!(!can_read_dataset(FLAG_UNKNOWN));
        assert!(!can_write_dataset(FLAG_UNKNOWN));
    }

    #[test]
    fn test_deletion_file_paths_reader_is_conditional_and_writer_is_sticky() {
        let deletion_file = |stored_path| DeletionFile {
            read_version: 1,
            id: 1,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: stored_path,
            inline: None,
        };
        let manifest_with = |stored_path| {
            let mut fragment = Fragment::new(1);
            fragment.deletion_file = Some(deletion_file(stored_path));
            let mut manifest = empty_manifest();
            manifest.fragments = std::sync::Arc::new(vec![fragment]);
            manifest
        };

        let mut v10 = manifest_with(None);
        apply_feature_flags(&mut v10, false, false).unwrap();
        assert_eq!(v10.reader_feature_flags & FLAG_DELETION_FILE_PATHS, 0);
        assert_eq!(v10.writer_feature_flags & FLAG_DELETION_FILE_PATHS, 0);

        let mut v11 = Manifest::new_from_previous(
            &v10,
            v10.schema.clone(),
            manifest_with(Some("_deletions/ab/file.bin".to_string())).fragments,
        );
        apply_feature_flags(&mut v11, false, false).unwrap();
        assert_eq!(
            v11.reader_feature_flags & FLAG_DELETION_FILE_PATHS,
            FLAG_DELETION_FILE_PATHS
        );
        assert_eq!(
            v11.writer_feature_flags & FLAG_DELETION_FILE_PATHS,
            FLAG_DELETION_FILE_PATHS
        );
        ensure_can_read_manifest(&v11).unwrap();
        ensure_can_write_manifest(&v11).unwrap();

        let mut v13 =
            Manifest::new_from_previous(&v11, v11.schema.clone(), manifest_with(None).fragments);
        apply_feature_flags(&mut v13, false, false).unwrap();
        assert_eq!(v13.reader_feature_flags & FLAG_DELETION_FILE_PATHS, 0);
        assert_eq!(
            v13.writer_feature_flags & FLAG_DELETION_FILE_PATHS,
            FLAG_DELETION_FILE_PATHS
        );
        ensure_can_read_manifest(&v13).unwrap();
        ensure_can_write_manifest(&v13).unwrap();

        let mut v14 =
            Manifest::new_from_previous(&v13, v13.schema.clone(), std::sync::Arc::new(vec![]));
        apply_feature_flags(&mut v14, false, false).unwrap();
        assert_eq!(v14.reader_feature_flags & FLAG_DELETION_FILE_PATHS, 0);
        assert_eq!(
            v14.writer_feature_flags & FLAG_DELETION_FILE_PATHS,
            FLAG_DELETION_FILE_PATHS
        );

        let mut restored = v10.clone();
        inherit_sticky_feature_flags(&mut restored, &v13).unwrap();
        apply_feature_flags(&mut restored, false, false).unwrap();
        assert_eq!(restored.reader_feature_flags & FLAG_DELETION_FILE_PATHS, 0);
        assert_eq!(
            restored.writer_feature_flags & FLAG_DELETION_FILE_PATHS,
            FLAG_DELETION_FILE_PATHS
        );

        let mut cloned = v13.shallow_clone(
            Some("main".to_string()),
            "file:///source".to_string(),
            1,
            None,
            "tx.txn".to_string(),
        );
        apply_feature_flags(&mut cloned, false, false).unwrap();
        assert_eq!(cloned.reader_feature_flags & FLAG_DELETION_FILE_PATHS, 0);
        assert_eq!(
            cloned.writer_feature_flags & FLAG_DELETION_FILE_PATHS,
            FLAG_DELETION_FILE_PATHS
        );

        let mut invalid = empty_manifest();
        invalid.reader_feature_flags = FLAG_DELETION_FILE_PATHS;
        let error = validate_paired_feature_flags(&invalid).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
        assert!(error.to_string().contains("deletion file paths"), "{error}");
    }
}
