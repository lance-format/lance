// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The table features this build knows, and the set of them a manifest records.

use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

#[cfg(doc)]
use super::{
    CoveringContract, ENABLE_UNSTABLE_DATA_OVERLAY_FILES_ENV, INDEX_MINOR_VERSIONS_KEY,
    ensure_can_write_manifest,
};
use super::{FEATURES_URL, data_overlay_files_enabled, ensure_supported_flags};

/// Defines [`Feature`] and [`Feature::KNOWN`] from one list, so a variant cannot
/// be missing from `KNOWN`.
macro_rules! define_features {
    ($($(#[$meta:meta])* $variant:ident = $bit:literal,)+) => {
        /// A table feature that a manifest's feature flags can require of the
        /// clients that read or write the table.
        ///
        /// Each discriminant is the bit position the format assigns to the feature.
        /// Bits are permanent: never renumber or reuse one. Reserved and deprecated
        /// features are listed too, so knowing a feature does not imply supporting
        /// it; see [`Feature::is_supported`].
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        #[repr(u8)]
        pub enum Feature {
            $($(#[$meta])* $variant = $bit,)+
        }

        impl Feature {
            /// Every feature this build knows, in bit order.
            pub(crate) const KNOWN: &'static [Self] = &[$(Self::$variant,)+];
        }
    };
}

define_features! {
    /// Fragments may contain deletion files, which record the tombstones of
    /// soft-deleted rows.
    DeletionFiles = 0,
    /// Row ids are stable for both moves and updates. Fragments contain an index
    /// mapping row ids to row addresses.
    StableRowIds = 1,
    /// Files are written with the new v2 format (this flag is no longer used)
    UseV2FormatDeprecated = 2,
    /// Table config is present
    TableConfig = 3,
    /// Dataset uses multiple base paths (for shallow clones or multi-base datasets)
    BasePaths = 4,
    /// Disable writing transaction file under _transaction/, this flag is set when we only want to write inline transaction in manifest
    DisableTransactionFile = 5,
    /// Fragments contain data overlay files, which supply new values for a subset of
    /// cells without rewriting base data files. A reader that does not understand
    /// overlays must refuse the dataset, since ignoring an overlay would silently
    /// return stale base values.
    ///
    /// Data overlay files are not yet a released feature: in release builds this flag
    /// is treated as unknown (so a release reader/writer refuses an overlay dataset)
    /// unless [`ENABLE_UNSTABLE_DATA_OVERLAY_FILES_ENV`] is set, which lets benchmarks opt in.
    /// Debug builds always understand it so tests exercise the path.
    UnstableDataOverlayFiles = 6,
    /// Some index declares covering columns: `IndexMetadata.covering_fields` names
    /// columns the index carries values for, whether or not it is also keyed on
    /// them.
    ///
    /// Without [`Feature::IndependentCoveringFields`], the carried columns form the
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
    CoveredIndexMetadata = 7,
    /// A dataset may reference recognized V2 data files with different exact
    /// versions. Readers and writers must both understand the per-file version
    /// contract before either can safely access the dataset.
    MixedDataFileVersions = 8,
    /// The table uses stable row ids and carries a fragment reuse index.
    FragReuseWithStableRowIds = 9,
    /// Tagged FRI requires a reader that interprets its mappings and a writer that
    /// preserves them during maintenance. Legacy-only FRI does not set this bit.
    /// Bit 9 is taken by the stable-row-id FRI compatibility flag.
    FragmentReuseIndex = 10,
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
    /// use lance_table::feature_flags::Feature;
    ///
    /// assert!(Feature::SpilledRowLineage.is_supported());
    /// ```
    SpilledRowLineage = 11,
    /// Reserved for fragment trees. Readers and writers reject it until implemented.
    ///
    /// Bit 11 is spilled row lineage, so this takes the next free bit.
    FragmentTree = 12,
    /// Index key fields and covering fields are declared independently.
    ///
    /// When this flag is set, `IndexMetadata.fields` contains only the columns the
    /// index is keyed on and `IndexMetadata.covering_fields` separately contains
    /// the columns whose values the index carries. A field may occur in both lists.
    /// The flag requires [`Feature::CoveredIndexMetadata`] in both feature words, and
    /// the two are retained together while the independent bit is set.
    ///
    /// A reader decodes the index section under [`CoveringContract::Independent`]
    /// when this bit is set. A commit sets it only while some index
    /// [`requires_independent_contract`](crate::format::IndexMetadata::requires_independent_contract).
    IndependentCoveringFields = 13,
    /// Blob v2 descriptors may independently address Lance-owned objects. Readers
    /// must resolve their explicit bases and writers/GC must preserve those references.
    /// This capability is sticky, including across restore, and requires both words.
    ManagedBlobs = 14,
    /// Field IDs are allocated from a persistent high-water mark and are never reused.
    /// Writers must understand this allocation contract. It does not change how
    /// readers interpret the schema or data files.
    NonReusableFieldIds = 15,
    /// Required for data files containing version 1 zone-level statistics seeds.
    /// Their min/max exclude NaNs, which are counted separately by sign. Set in
    /// both reader and writer feature flags and preserve across commits.
    ZoneWriteSeeds = 16,
    /// Writer-only protection for clustering definitions, ID allocation, references,
    /// and generic fragment/index segment metadata maintenance.
    /// Set whenever a manifest carries any of them; a writer that does not preserve
    /// them must refuse the dataset. Ordinary readers can ignore this metadata; all
    /// covered features share this one bit.
    ObjectMetadata = 17,
    /// A stable-row-ID table contains an index that stores physical row addresses.
    /// Older writers may treat its entries as stable row IDs and extend coverage to
    /// rewritten fragments without indexing them, silently losing query results.
    /// Readers can still skip an unsupported index version and scan the data.
    /// This writer-only flag is cleared when the last row-address index is removed.
    RowAddrIndices = 18,
    /// Some fragment stores its deletion vector in the manifest
    /// (`DeletionFile.inline`) rather than in a file under `_deletions/`. A reader
    /// without this flag would look for a file that does not exist.
    InlineDeletions = 19,
    /// Local fragment aliases (`IndexMetadata.local_fragment_aliases`).
    /// Both reader and writer bits are required while any retained index segment
    /// has aliases. The flag is non-sticky and currently supported for scalar
    /// indexes that implement batch row-id remapping.
    LocalFragmentAliases = 20,
    /// Some fragment sets `DeletionFile.path` instead of deriving the path from `fragment_id`.
    /// The reader bit is set while any fragment sets `path`, and the writer bit remains set
    /// on subsequent versions so cleanup preserves files referenced by retained versions.
    DeletionFilePaths = 21,
    /// Keeps released writers away from BTree segments whose `BTreeIndexDetails`
    /// sets `key_layout`.
    ///
    /// Writer-only. The
    /// [key layout writer rules](https://lance.org/format/index/scalar/btree/#key-layout-writer-rules)
    /// say when a writer sets this bit and how it treats a `key_layout` segment
    /// from a manifest that lacks it.
    ///
    /// Reserved ahead of its implementation. This build does not support
    /// the feature, so it refuses to write a table that sets the bit.
    BtreeKeyLayout = 22,
    /// The schema contains, or a snapshot this one derives from contained, a
    /// `decimal:32` or `decimal:64` field, or a `fixed_size_list` of them. Released
    /// builds cannot parse these logical types, and this bit makes them refuse the
    /// table instead of failing on the schema or appending rows that leave the
    /// fields null. Paired and sticky.
    Decimal32AndDecimal64 = 23,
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
    /// Reserved ahead of its implementation. This build does not support
    /// the feature, so it refuses to read or write a table that sets the bit.
    IndexFeatureFlags = 24,
    /// The table records `IndexMetadata.minor_version`. Never cleared. Writer-only:
    /// writers that do not record minor versions would drop or misstate them.
    ///
    /// Set on request ([`INDEX_MINOR_VERSIONS_KEY`]), and also whenever a table with
    /// stable row ids holds an inverted or vector segment that stores row addresses.
    /// v15 accepts [`Self::RowAddrIndices`] but treats those segments as storing row
    /// ids, so its compactions and updates extend their coverage to rewritten rows
    /// without remapping them, and queries silently lose those rows. This is a bit
    /// that v15 refuses and v16 accepts, so it keeps v15 writers out without
    /// spending another one.
    IndexMinorVersions = 25,
    /// The manifest has a persistent table UUID. Older writers would discard it.
    TableUuid = 26,
    /// Only writers that keep the enabled feature set exactly as the user chose it
    /// may write the table. Writers that predate [editions](super::Edition)
    /// recompute the set from the table's content; they do not know this bit, so
    /// they refuse the table instead of changing its set.
    PinnedFeatures = 27,
}

// `FLAG_UNKNOWN` is derived from the length of `KNOWN`, which is only the first
// unassigned bit while the assigned bits have no gaps.
const _: () = {
    let mut position = 0;
    while position < Feature::KNOWN.len() {
        assert!(
            Feature::KNOWN[position] as usize == position,
            "features must be listed in bit order without gaps"
        );
        position += 1;
    }
};

/// How a table comes to have a feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnableRule {
    /// Recording the feature is enough.
    Metadata,
    /// Enabling rewrites table metadata in the same commit, so that commit does
    /// not retry over concurrent writes.
    Migration,
    /// Only a new table can have it.
    AtCreation,
    /// Users cannot choose it: it is reserved, deprecated or unstable, or it is
    /// controlled by another setting.
    NotSelectable,
}

/// When a feature can be disabled again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisableRule {
    /// When the version being replaced does not use it.
    WhenUnused,
    /// When no retained version uses it. A client that does not know the feature
    /// could otherwise clean up files that an earlier version still needs.
    WhenUnusedInHistory,
    /// Never. Rewrite the table instead.
    Never,
}

/// Which clients must understand a feature to use a table that has it.
///
/// There is no readers-only scope: a writer that does not understand a feature
/// readers depend on could break it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FeatureScope {
    ReadersAndWriters,
    WritersOnly,
}

impl Feature {
    /// The stable, public name of the feature.
    ///
    /// ```
    /// use lance_table::feature_flags::Feature;
    ///
    /// assert_eq!(Feature::DeletionFiles.name(), "deletion_files");
    /// ```
    pub const fn name(self) -> &'static str {
        match self {
            Self::DeletionFiles => "deletion_files",
            Self::StableRowIds => "stable_row_ids",
            Self::UseV2FormatDeprecated => "use_v2_format_deprecated",
            Self::TableConfig => "table_config",
            Self::BasePaths => "base_paths",
            Self::DisableTransactionFile => "disable_transaction_file",
            Self::UnstableDataOverlayFiles => "unstable_data_overlay_files",
            Self::CoveredIndexMetadata => "covered_index_metadata",
            Self::MixedDataFileVersions => "mixed_data_file_versions",
            Self::FragReuseWithStableRowIds => "frag_reuse_with_stable_row_ids",
            Self::FragmentReuseIndex => "fragment_reuse_index",
            Self::SpilledRowLineage => "spilled_row_lineage",
            Self::FragmentTree => "fragment_tree",
            Self::IndependentCoveringFields => "independent_covering_fields",
            Self::ManagedBlobs => "managed_blobs",
            Self::NonReusableFieldIds => "non_reusable_field_ids",
            Self::ZoneWriteSeeds => "zone_write_seeds",
            Self::ObjectMetadata => "object_metadata",
            Self::RowAddrIndices => "row_addr_indices",
            Self::InlineDeletions => "inline_deletions",
            Self::LocalFragmentAliases => "local_fragment_aliases",
            Self::DeletionFilePaths => "deletion_file_paths",
            Self::BtreeKeyLayout => "btree_key_layout",
            Self::Decimal32AndDecimal64 => "decimal32_and_decimal64",
            Self::IndexFeatureFlags => "index_feature_flags",
            Self::IndexMinorVersions => "index_minor_versions",
            Self::TableUuid => "table_uuid",
            Self::PinnedFeatures => "pinned_features",
        }
    }

    /// Whether this build can use tables that have the feature.
    ///
    /// False for features that are only reserved. Data overlay files are
    /// supported in debug builds, and in release builds only when
    /// [`ENABLE_UNSTABLE_DATA_OVERLAY_FILES_ENV`] is set.
    ///
    /// ```
    /// use lance_table::feature_flags::Feature;
    ///
    /// assert!(Feature::StableRowIds.is_supported());
    /// assert!(!Feature::FragmentTree.is_supported());
    /// ```
    pub fn is_supported(self) -> bool {
        self.is_supported_when(data_overlay_files_enabled())
    }

    /// [`Self::is_supported`] with the overlay opt-in passed in, so the
    /// release-build policy is testable from a debug build.
    pub(super) const fn is_supported_when(self, overlay_enabled: bool) -> bool {
        match self {
            Self::UnstableDataOverlayFiles => overlay_enabled,
            // Reserved, not implemented: see the variants' doc comments.
            Self::FragmentTree | Self::BtreeKeyLayout | Self::IndexFeatureFlags => false,
            _ => true,
        }
    }

    /// The feature called `name`.
    ///
    /// ```
    /// use lance_table::feature_flags::Feature;
    ///
    /// assert_eq!(Feature::from_name("stable_row_ids")?, Feature::StableRowIds);
    /// assert!(Feature::from_name("row_lineage_v2").is_err());
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn from_name(name: &str) -> Result<Self> {
        Self::KNOWN
            .iter()
            .copied()
            .find(|feature| feature.name() == name)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "Unknown feature '{name}'. This is Lance {}; see {FEATURES_URL}",
                    env!("CARGO_PKG_VERSION")
                ))
            })
    }

    /// How a table comes to have the feature.
    pub const fn enable_rule(self) -> EnableRule {
        match self {
            Self::StableRowIds => EnableRule::Migration,
            Self::TableUuid => EnableRule::AtCreation,
            Self::UseV2FormatDeprecated
            | Self::DisableTransactionFile
            | Self::UnstableDataOverlayFiles
            | Self::FragmentTree
            | Self::BtreeKeyLayout
            | Self::IndexFeatureFlags => EnableRule::NotSelectable,
            Self::DeletionFiles
            | Self::TableConfig
            | Self::BasePaths
            | Self::CoveredIndexMetadata
            | Self::MixedDataFileVersions
            | Self::FragReuseWithStableRowIds
            | Self::FragmentReuseIndex
            | Self::SpilledRowLineage
            | Self::IndependentCoveringFields
            | Self::ManagedBlobs
            | Self::NonReusableFieldIds
            | Self::ZoneWriteSeeds
            | Self::ObjectMetadata
            | Self::RowAddrIndices
            | Self::InlineDeletions
            | Self::LocalFragmentAliases
            | Self::DeletionFilePaths
            | Self::Decimal32AndDecimal64
            | Self::IndexMinorVersions
            | Self::PinnedFeatures => EnableRule::Metadata,
        }
    }

    /// When the feature can be disabled again.
    pub const fn disable_rule(self) -> DisableRule {
        match self {
            Self::StableRowIds
            | Self::NonReusableFieldIds
            | Self::IndexMinorVersions
            | Self::TableUuid
            // The manifest does not record which data files hold seeds.
            | Self::ZoneWriteSeeds => DisableRule::Never,
            Self::FragmentReuseIndex
            | Self::ManagedBlobs
            | Self::DeletionFilePaths
            | Self::Decimal32AndDecimal64 => DisableRule::WhenUnusedInHistory,
            Self::DeletionFiles
            | Self::UseV2FormatDeprecated
            | Self::TableConfig
            | Self::BasePaths
            | Self::DisableTransactionFile
            | Self::UnstableDataOverlayFiles
            | Self::CoveredIndexMetadata
            | Self::MixedDataFileVersions
            | Self::FragReuseWithStableRowIds
            | Self::SpilledRowLineage
            | Self::FragmentTree
            | Self::IndependentCoveringFields
            | Self::ObjectMetadata
            | Self::RowAddrIndices
            | Self::InlineDeletions
            | Self::LocalFragmentAliases
            | Self::BtreeKeyLayout
            | Self::IndexFeatureFlags
            | Self::PinnedFeatures => DisableRule::WhenUnused,
        }
    }

    /// The first Lance major version that can use a table with the feature.
    /// `None` when no release can. `1` means 1 or earlier.
    pub(super) const fn min_lance_major(self) -> Option<u32> {
        match self {
            Self::UnstableDataOverlayFiles
            | Self::FragmentTree
            | Self::BtreeKeyLayout
            | Self::IndexFeatureFlags => None,
            Self::IndependentCoveringFields
            | Self::ZoneWriteSeeds
            | Self::ObjectMetadata
            | Self::RowAddrIndices
            | Self::InlineDeletions
            | Self::DeletionFilePaths => Some(15),
            Self::LocalFragmentAliases | Self::Decimal32AndDecimal64 | Self::IndexMinorVersions => {
                Some(16)
            }
            // Bit 9 was behind an environment variable until 17.
            Self::FragReuseWithStableRowIds | Self::TableUuid | Self::PinnedFeatures => Some(17),
            Self::SpilledRowLineage | Self::ManagedBlobs | Self::NonReusableFieldIds => Some(14),
            Self::FragmentReuseIndex => Some(13),
            Self::MixedDataFileVersions => Some(12),
            Self::CoveredIndexMetadata => Some(11),
            Self::DeletionFiles
            | Self::StableRowIds
            | Self::UseV2FormatDeprecated
            | Self::TableConfig
            | Self::BasePaths
            | Self::DisableTransactionFile => Some(1),
        }
    }

    /// Whether every table has the feature without asking for it. Its bits are
    /// written only while the table uses it, so older clients see no change.
    pub(crate) const fn is_baseline(self) -> bool {
        matches!(
            self,
            Self::DeletionFiles | Self::TableConfig | Self::BasePaths
        )
    }

    /// Whether writers before Lance 17 clear the feature on a table that does not use
    /// it, instead of keeping it or refusing the table.
    ///
    /// They keep stable row IDs once the table has them.
    pub(super) const fn is_dropped_by_older_writers(self) -> bool {
        matches!(
            self,
            Self::CoveredIndexMetadata
                | Self::SpilledRowLineage
                | Self::IndependentCoveringFields
                | Self::ObjectMetadata
                | Self::RowAddrIndices
                | Self::InlineDeletions
                | Self::LocalFragmentAliases
        )
    }

    /// Whether the feature follows what a manifest holds instead of what the user
    /// enabled.
    pub(super) fn is_derived(self) -> bool {
        self.is_baseline()
            || matches!(
                self,
                Self::UseV2FormatDeprecated
                    | Self::DisableTransactionFile
                    | Self::UnstableDataOverlayFiles
            )
    }

    pub(crate) const fn mask(self) -> u64 {
        1 << self as u8
    }

    const fn scope(self) -> FeatureScope {
        match self {
            Self::DeletionFiles
            | Self::StableRowIds
            | Self::BasePaths
            | Self::UnstableDataOverlayFiles
            | Self::CoveredIndexMetadata
            | Self::MixedDataFileVersions
            | Self::FragReuseWithStableRowIds
            | Self::FragmentReuseIndex
            | Self::SpilledRowLineage
            | Self::FragmentTree
            | Self::IndependentCoveringFields
            | Self::ManagedBlobs
            | Self::ZoneWriteSeeds
            | Self::InlineDeletions
            | Self::LocalFragmentAliases
            | Self::DeletionFilePaths
            | Self::Decimal32AndDecimal64
            | Self::IndexFeatureFlags => FeatureScope::ReadersAndWriters,
            // Bit 2 is no longer written; only the writer word was ever consulted.
            Self::UseV2FormatDeprecated
            | Self::TableConfig
            | Self::DisableTransactionFile
            | Self::NonReusableFieldIds
            | Self::ObjectMetadata
            | Self::RowAddrIndices
            | Self::BtreeKeyLayout
            | Self::IndexMinorVersions
            | Self::TableUuid
            | Self::PinnedFeatures => FeatureScope::WritersOnly,
        }
    }

    /// The features that must accompany this one. Lists only what
    /// [`FeatureSet::parse`] enforces, since adding an entry makes it reject
    /// tables that open today.
    pub(super) const fn requires(self) -> &'static [Self] {
        match self {
            Self::IndependentCoveringFields => &[Self::CoveredIndexMetadata],
            _ => &[],
        }
    }

    /// Whether a new manifest keeps the feature once any ancestor had it.
    ///
    /// Sticky features cannot be derived from what the manifest holds, because an
    /// earlier version that cleanup still has to handle, or a file that outlives
    /// the data that needed the feature, may depend on them.
    const fn is_sticky(self) -> bool {
        matches!(
            self,
            Self::MixedDataFileVersions
                | Self::FragmentReuseIndex
                | Self::ManagedBlobs
                | Self::NonReusableFieldIds
                | Self::ZoneWriteSeeds
                | Self::DeletionFilePaths
                | Self::Decimal32AndDecimal64
                | Self::IndexMinorVersions
                | Self::TableUuid
        )
    }

    /// The bits, as `(reader, writer)`, that a manifest derived from another one
    /// inherits when it keeps this feature.
    const fn inherited_masks(self) -> (u64, u64) {
        match (self, self.scope()) {
            // Only cleanup needs the feature once no fragment sets a path, so the
            // reader bit is derived afresh from the fragments.
            (Self::DeletionFilePaths, _) | (_, FeatureScope::WritersOnly) => (0, self.mask()),
            (_, FeatureScope::ReadersAndWriters) => (self.mask(), self.mask()),
        }
    }

    /// The feature's bit, for tests that check or corrupt the stored flag words.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub const fn test_mask(self) -> u64 {
        self.mask()
    }
}

/// The features a manifest records in its reader and writer feature flags.
///
/// Holding one means the two flag words are consistent with each other. It does
/// not mean this build supports every feature in them: bits this build does not
/// know are kept, so that a client can still refuse the table because of them.
///
/// ```
/// # use lance_table::{feature_flags::Feature, format::Manifest};
/// # fn check(manifest: &Manifest) {
/// if manifest.feature_set().contains(Feature::StableRowIds) {
///     // Row ids survive moves and updates.
/// }
/// # }
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, DeepSizeOf)]
pub struct FeatureSet {
    pub(super) reader: u64,
    pub(super) writer: u64,
}

impl FeatureSet {
    /// Parse a manifest's flag words, refusing a combination that has no defined
    /// meaning.
    ///
    /// One bit of a [`FeatureScope::ReadersAndWriters`] feature set and the other
    /// not would let a legacy reader or writer through on a table where the other
    /// half is enforcing. The commit path never produces that, so it means
    /// something else wrote the manifest.
    pub(crate) fn parse(reader: u64, writer: u64) -> Result<Self> {
        for &feature in Feature::KNOWN {
            let in_reader = reader & feature.mask() != 0;
            let in_writer = writer & feature.mask() != 0;
            // Lenient: the writer bit for deletion file paths is sticky, so it
            // outlives the reader bit, which clears with the last path. This is a
            // historical accident, not a precedent: do not exempt other features.
            let is_sticky_writer_bit = feature == Feature::DeletionFilePaths && in_writer;
            if feature.scope() == FeatureScope::ReadersAndWriters
                && in_reader != in_writer
                && !is_sticky_writer_bit
            {
                return Err(Error::corrupt_file_named(
                    "manifest",
                    format!(
                        "Manifest has only one of the {} reader and writer feature bits set, so its semantics are undefined",
                        feature.name()
                    ),
                ));
            }
        }

        let features = Self { reader, writer };
        for &feature in Feature::KNOWN {
            for &required in feature.requires() {
                if features.contains(feature) && !features.contains(required) {
                    return Err(Error::corrupt_file_named(
                        "manifest",
                        format!(
                            "Manifest has the {} feature without the {} feature it requires",
                            feature.name(),
                            required.name()
                        ),
                    ));
                }
            }
        }
        Ok(features)
    }

    /// Whether the table has `feature`.
    ///
    /// Reads the word that governs the feature: the writer word when only
    /// writers must understand it, and the reader word otherwise.
    pub fn contains(&self, feature: Feature) -> bool {
        let word = match feature.scope() {
            FeatureScope::ReadersAndWriters => self.reader,
            FeatureScope::WritersOnly => self.writer,
        };
        word & feature.mask() != 0
    }

    /// Whether a commit to the table may use `feature`.
    ///
    /// Differs from [`Self::contains`] for the features every table may use, which
    /// are recorded only while in use.
    ///
    /// ```
    /// # use lance_table::{feature_flags::Feature, format::Manifest};
    /// # fn check(manifest: &Manifest) {
    /// // Every table may gain deletion files, whether or not it has any now.
    /// assert!(manifest.feature_set().is_enabled(Feature::DeletionFiles));
    /// # }
    /// ```
    pub fn is_enabled(&self, feature: Feature) -> bool {
        // Every feature has a writer bit, and older writers left the one for
        // deletion file paths set alone.
        feature.is_baseline() || self.writer & feature.mask() != 0
    }

    /// The features recorded in the set that this build knows, in bit order.
    ///
    /// ```
    /// use lance_table::feature_flags::{Feature, FeatureChange, FeatureSet};
    ///
    /// let change = FeatureChange::enabling([Feature::InlineDeletions]);
    /// let features = change.apply(FeatureSet::default())?;
    /// assert!(features.known().any(|feature| feature.name() == "inline_deletions"));
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn known(&self) -> impl Iterator<Item = Feature> + '_ {
        Feature::KNOWN
            .iter()
            .copied()
            .filter(|feature| (self.reader | self.writer) & feature.mask() != 0)
    }

    /// Refuse to write a table that has a writer feature this build does not
    /// support. Checks only the features: [`ensure_can_write_manifest`] also
    /// checks that the manifest is consistent with them.
    ///
    /// ```
    /// # use lance_table::format::Manifest;
    /// # fn stage(manifest: &Manifest) -> lance_core::Result<()> {
    /// manifest.feature_set().ensure_writable()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn ensure_writable(&self) -> Result<()> {
        ensure_supported_flags(
            self.writer,
            "This dataset cannot be written by this version of Lance. Please upgrade \
             Lance to write this dataset.",
        )
    }

    /// Refuse to read a table that has a reader feature this build does not support.
    pub(super) fn ensure_readable(&self) -> Result<()> {
        ensure_supported_flags(
            self.reader,
            "This dataset cannot be read by this version of Lance. Please upgrade \
             Lance to read this dataset.",
        )
    }

    /// The stored `(reader, writer)` flag words.
    pub(crate) const fn words(&self) -> (u64, u64) {
        (self.reader, self.writer)
    }

    /// This set plus `features`. Fails if one of them requires a feature that is
    /// in neither.
    pub(crate) fn with(self, features: &[Feature]) -> Result<Self> {
        let Self {
            mut reader,
            mut writer,
        } = self;
        for feature in features {
            writer |= feature.mask();
            if feature.scope() == FeatureScope::ReadersAndWriters {
                reader |= feature.mask();
            }
        }
        Self::parse(reader, writer)
    }

    /// This set minus `features`. Fails if a remaining feature requires one of them.
    pub(crate) fn without(self, features: &[Feature]) -> Result<Self> {
        let removed = features
            .iter()
            .fold(0, |bits, feature| bits | feature.mask());
        Self::parse(self.reader & !removed, self.writer & !removed)
    }

    /// This set minus the features every commit derives again from the content of
    /// the new manifest. The rest are the user's choice and stay until disabled.
    pub(crate) fn without_derived(self) -> Self {
        let derived = Feature::KNOWN
            .iter()
            .filter(|feature| feature.is_derived())
            .fold(0, |bits, feature| bits | feature.mask());
        Self {
            reader: self.reader & !derived,
            writer: self.writer & !derived,
        }
    }

    /// The features a manifest derived from this one starts with: the sticky ones,
    /// plus `also` where this set has them. Everything else is dropped, including
    /// bits this build does not know.
    ///
    /// Keeping a feature keeps what it requires, so the result is always valid.
    ///
    /// A table with [`Feature::PinnedFeatures`] keeps everything its user enabled.
    pub(crate) fn carry_forward(self, also: &[Feature]) -> Self {
        if self.contains(Feature::PinnedFeatures) {
            return self.without_derived();
        }
        let (mut reader, mut writer) = (0, 0);
        let kept = Feature::KNOWN
            .iter()
            .filter(|feature| feature.is_sticky() || also.contains(feature));
        for feature in kept {
            for feature in std::iter::once(feature).chain(feature.requires()) {
                let (reader_mask, writer_mask) = feature.inherited_masks();
                reader |= reader_mask;
                writer |= writer_mask;
            }
        }
        Self {
            reader: self.reader & reader,
            writer: self.writer & writer,
        }
    }

    /// The features in either set. Valid because both are.
    pub(crate) const fn union(self, other: Self) -> Self {
        Self {
            reader: self.reader | other.reader,
            writer: self.writer | other.writer,
        }
    }
}

/// Render a stored flag word as its value and the features it names, for tools
/// that inspect the manifest protobuf without decoding it.
///
/// ```
/// use lance_table::feature_flags::describe_feature_flags;
///
/// assert_eq!(describe_feature_flags(0), "0 (none)");
/// assert_eq!(describe_feature_flags(3), "3 (deletion_files, stable_row_ids)");
/// assert_eq!(describe_feature_flags(1 << 63), "9223372036854775808 (unknown bit 63)");
/// ```
pub fn describe_feature_flags(flags: u64) -> String {
    if flags == 0 {
        return "0 (none)".to_string();
    }
    let names = (0..u64::BITS)
        .filter(|bit| flags & (1 << bit) != 0)
        .map(|bit| match Feature::KNOWN.get(bit as usize) {
            Some(feature) => feature.name().to_string(),
            None => format!("unknown bit {bit}"),
        })
        .collect::<Vec<_>>();
    format!("{flags} ({})", names.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits and names are part of the format, so changing one must be deliberate.
    #[test]
    fn test_feature_bits_and_names_are_stable() {
        let assigned = Feature::KNOWN
            .iter()
            .map(|feature| (feature.mask(), feature.name()))
            .collect::<Vec<_>>();
        assert_eq!(
            assigned,
            [
                (1 << 0, "deletion_files"),
                (1 << 1, "stable_row_ids"),
                (1 << 2, "use_v2_format_deprecated"),
                (1 << 3, "table_config"),
                (1 << 4, "base_paths"),
                (1 << 5, "disable_transaction_file"),
                (1 << 6, "unstable_data_overlay_files"),
                (1 << 7, "covered_index_metadata"),
                (1 << 8, "mixed_data_file_versions"),
                (1 << 9, "frag_reuse_with_stable_row_ids"),
                (1 << 10, "fragment_reuse_index"),
                (1 << 11, "spilled_row_lineage"),
                (1 << 12, "fragment_tree"),
                (1 << 13, "independent_covering_fields"),
                (1 << 14, "managed_blobs"),
                (1 << 15, "non_reusable_field_ids"),
                (1 << 16, "zone_write_seeds"),
                (1 << 17, "object_metadata"),
                (1 << 18, "row_addr_indices"),
                (1 << 19, "inline_deletions"),
                (1 << 20, "local_fragment_aliases"),
                (1 << 21, "deletion_file_paths"),
                (1 << 22, "btree_key_layout"),
                (1 << 23, "decimal32_and_decimal64"),
                (1 << 24, "index_feature_flags"),
                (1 << 25, "index_minor_versions"),
                (1 << 26, "table_uuid"),
                (1 << 27, "pinned_features"),
            ]
        );
    }

    #[test]
    fn test_reserved_features_are_known_but_unsupported() {
        let unsupported = |overlay_enabled| {
            Feature::KNOWN
                .iter()
                .copied()
                .filter(|feature| !feature.is_supported_when(overlay_enabled))
                .collect::<Vec<_>>()
        };
        let reserved = [
            Feature::FragmentTree,
            Feature::BtreeKeyLayout,
            Feature::IndexFeatureFlags,
        ];
        assert_eq!(unsupported(true), reserved);
        let mut without_overlays = vec![Feature::UnstableDataOverlayFiles];
        without_overlays.extend(reserved);
        assert_eq!(unsupported(false), without_overlays);
    }

    #[rstest::rstest]
    #[case::reader_word(Feature::StableRowIds, true, false)]
    #[case::writer_word(Feature::IndexMinorVersions, false, true)]
    #[case::sticky_writer_bit(Feature::DeletionFilePaths, true, false)]
    fn test_contains_reads_the_word_of_the_feature_scope(
        #[case] feature: Feature,
        #[case] in_reader_word: bool,
        #[case] in_writer_word: bool,
    ) {
        let reader_only = FeatureSet {
            reader: feature.mask(),
            writer: 0,
        };
        let writer_only = FeatureSet {
            reader: 0,
            writer: feature.mask(),
        };
        assert_eq!(reader_only.contains(feature), in_reader_word);
        assert_eq!(writer_only.contains(feature), in_writer_word);
    }

    /// Which bits a derived manifest inherits decides what older clients refuse.
    #[test]
    fn test_carry_forward_keeps_sticky_and_requested_features() {
        let all = FeatureSet {
            reader: u64::MAX,
            writer: !Feature::PinnedFeatures.mask(),
        };
        let paired = [
            Feature::MixedDataFileVersions,
            Feature::FragmentReuseIndex,
            Feature::ManagedBlobs,
            Feature::ZoneWriteSeeds,
            Feature::Decimal32AndDecimal64,
        ];
        let writers_only = [
            Feature::NonReusableFieldIds,
            Feature::DeletionFilePaths,
            Feature::IndexMinorVersions,
            Feature::TableUuid,
        ];
        let bits = |features: &[Feature]| features.iter().fold(0, |b, f| b | f.mask());
        let sticky = all.carry_forward(&[]);
        assert_eq!(sticky.reader, bits(&paired));
        assert_eq!(sticky.writer, bits(&paired) | bits(&writers_only));

        // What a kept feature requires comes with it.
        let covering = bits(&[
            Feature::CoveredIndexMetadata,
            Feature::IndependentCoveringFields,
        ]);
        let kept = all.carry_forward(&[Feature::IndependentCoveringFields]);
        assert_eq!(kept.reader, sticky.reader | covering);
        assert_eq!(kept.writer, sticky.writer | covering);
        FeatureSet::parse(kept.reader, kept.writer).unwrap();

        // Asking to keep a feature does not add it.
        let empty = FeatureSet::default();
        assert_eq!(empty.carry_forward(Feature::KNOWN), empty);
    }

    /// A pinned table keeps what the user enabled, used or not.
    #[test]
    fn test_pinned_table_keeps_enabled_features() {
        let all = FeatureSet::default().with(Feature::KNOWN).unwrap();
        let kept = all.carry_forward(&[]);
        for &feature in Feature::KNOWN {
            assert_eq!(
                kept.contains(feature),
                !feature.is_derived(),
                "{}",
                feature.name()
            );
        }
        FeatureSet::parse(kept.reader, kept.writer).unwrap();
    }

    #[test]
    fn test_with_and_without_keep_the_set_valid() {
        let empty = FeatureSet::default();
        let missing = empty.with(&[Feature::IndependentCoveringFields]);
        assert!(matches!(missing, Err(Error::CorruptFile { .. })));

        let both = [
            Feature::IndependentCoveringFields,
            Feature::CoveredIndexMetadata,
        ];
        let covering = empty.with(&both).unwrap();
        assert!(covering.without(&both[1..]).is_err());
        assert_eq!(covering.without(&both).unwrap(), empty);

        // Each feature lands in the words of its scope.
        let mixed = empty
            .with(&[Feature::StableRowIds, Feature::TableUuid])
            .unwrap();
        let paired = Feature::StableRowIds.mask();
        assert_eq!(mixed.words(), (paired, paired | Feature::TableUuid.mask()));
    }

    #[test]
    fn test_parse_keeps_unknown_bits() {
        let unknown = 1 << 63;
        let features = FeatureSet::parse(unknown, unknown).unwrap();
        assert_eq!((features.reader, features.writer), (unknown, unknown));
    }

    #[test]
    fn test_parse_refuses_half_set_features() {
        for &feature in Feature::KNOWN {
            // Set along with its requirements, so only the pairing differs.
            let base = feature
                .requires()
                .iter()
                .fold(0, |bits, required| bits | required.mask());
            let both = base | feature.mask();
            FeatureSet::parse(both, both).unwrap();

            let is_paired = feature.scope() == FeatureScope::ReadersAndWriters;
            let writer_bit_is_sticky = feature == Feature::DeletionFilePaths;
            for (reader, writer, is_refused) in [
                (both, base, is_paired),
                (base, both, is_paired && !writer_bit_is_sticky),
            ] {
                let result = FeatureSet::parse(reader, writer);
                if is_refused {
                    let error = result.unwrap_err();
                    assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
                    assert!(error.to_string().contains(feature.name()), "{error}");
                } else {
                    let features = result.unwrap();
                    assert_eq!((features.reader, features.writer), (reader, writer));
                }
            }
        }
    }

    #[test]
    fn test_parse_refuses_a_missing_requirement() {
        let independent = Feature::IndependentCoveringFields.mask();
        let error = FeatureSet::parse(independent, independent).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
        assert!(
            error.to_string().contains(
                "independent_covering_fields feature without the covered_index_metadata feature"
            ),
            "{error}"
        );
    }
}
