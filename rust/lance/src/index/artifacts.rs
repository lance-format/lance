// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Read-only index artifact inventory and version diff.
//!
//! This module implements the cache-facing, read-only view of a dataset's index
//! artifacts described by the column-group placement design (`IndexArtifacts`
//! and `IndexArtifactDiff`, schema version 1). It is **advisory**: the listings
//! and diffs never change ownership, placement, retention or correctness, and
//! no consumer should treat them as a correctness contract.
//!
//! # Read-only guarantees
//!
//! [`Dataset::index_artifacts`] and [`Dataset::index_artifact_diff`]:
//!
//! * read only manifest metadata, column-group objects and the index metadata
//!   stored in the root index section; they never read index file contents;
//! * never write objects, commit versions, pin objects, change GC/tag/retention
//!   state, or inspect a cache;
//! * never call the query-side `load_indices` path, so they do not trigger
//!   coverage inference, index-detail inference, prewarming or index-cache
//!   population. They use the raw committed index listing
//!   (`TableState::read_index_metadata`), which for the column-group layout also
//!   applies the read-side duplicate-UUID rules;
//! * reject the retired prototype (LP) and old port layouts by running the
//!   normal read-side layout validation (`ensure_can_read_manifest`), and reject
//!   uncommitted/staged snapshots.
//!
//! Metadata caches may be populated as an ordinary side effect of reading
//! manifests and group objects, exactly as any read path does.
//!
//! # Object probing and unsupported warnings
//!
//! Listings are metadata-only and do **not** probe storage for the index files
//! they name. `object_missing` is therefore never emitted by this
//! implementation; a consumer that needs it can `head` the listed
//! `(base_id, uuid, file.path)` entries. `LP_unsupported` is likewise never a
//! warning because an LP/port dataset is rejected with an error before a
//! listing is produced.
//!
//! # Change kinds
//!
//! The diff aligns committed segments by UUID (a segment UUID is immutable on
//! the column-group layout). For one UUID pair the classification order is:
//!
//! 1. [`ChangeKind::Relocation`]: the content digest matches and only placement
//!    changed (`base_id` and/or the files materialization); metadata changes
//!    alongside a base move are still reported as a relocation so the new
//!    placement is prewarmed;
//! 2. [`ChangeKind::CoverageOnly`]: files, digest and placement are unchanged
//!    and only the fragment coverage changed (`AdjustIndexCoverage`);
//! 3. [`ChangeKind::MetadataOnly`]: files, digest and placement are unchanged
//!    and fields/type/metadata changed;
//! 4. [`ChangeKind::OwnerChanged`]: the owning column group changed; when a
//!    digest is present the content is proven unchanged, otherwise the files
//!    list must be unchanged on the same base;
//! 5. [`ChangeKind::Unknown`]: the two entries cannot be proven to be the same
//!    content (a digest-less legacy/imported segment changed, a base moved
//!    without a digest, or the same UUID carries a different content digest).
//!
//! A new UUID is represented as a removal plus an addition; when a logical
//! index keeps its name and every segment was replaced, [`IndexArtifactDiff`]
//! additionally records a [`RebuiltArtifact`] hint. Rebuilt segments are
//! prewarmed through their `added` entries.
//!
//! # Q4 intermediate versions
//!
//! Moving a column group across bases takes two commits: the data commit
//! updates the group definition's base, and the index relocation commit moves
//! the co-located indices. The version in between is a legal, readable Q4
//! intermediate version. It is reported as `q4_intermediate` (never as a
//! changed index) in two cases:
//!
//! * a group-owned segment stays at the root while its group's definition names
//!   a false base (a root group's Q4 intermediate form, or a restore of one);
//! * compared with the baseline, the group's definition base moved from `old`
//!   to `new`, and a segment that was co-located on `old` in the baseline still
//!   records `old`.
//!
//! An explicit fast placement (a group-owned index on a different registered
//! false base) is not reported as Q4: the segment is on neither the group's
//! definition base nor, in the diff case, the previous definition base it was
//! co-located on. A single version cannot distinguish a non-root group's Q4
//! intermediate version from an explicit fast placement, so single-version
//! listings only report the unambiguous root form and never guess; the diff
//! recovers the non-root case from the baseline definition.
//!
//! # Hidden lineage residual
//!
//! When a group with column-backed stable-row-id lineage moves across bases, a
//! data file that only carries hidden row-lineage slots can remain on the old
//! base. This is not an index artifact, but the listing and diff surface it as
//! `hidden_lineage_residual` by scanning manifest fragment metadata for
//! lineage-only files on registered false bases. The check is metadata-only and
//! best effort; it does not read data files.
//!
//! # Cache keys and prewarming boundary
//!
//! Lance does not persist ETags and does not execute storage warmup or
//! invalidation. [`IndexArtifacts::cache_keys`] exposes the pure fields a
//! consumer needs to build a content-addressed cache key: dataset identity
//! (`table_uuid`, or the normalized root URI as a fallback), logical index
//! name, segment UUID, relative file path, size and digest. Cache keys are
//! placement-independent, so a relocation keeps every key field; a consumer
//! whose cache is keyed by full storage URI may still miss on the new base,
//! which is why a relocation is a prewarm suggestion.
//!
//! [`IndexArtifactDiff::prewarm_plan`] maps the diff to suggested actions:
//! `added` (including rebuilt segments) and changed `relocation`,
//! `owner_changed` and `unknown` entries are prewarmed; `coverage_only` and
//! `metadata_only` are not re-prewarmed; `unchanged` entries keep their cache;
//! `removed` entries are invalidation hints. System indices
//! (`__lance_frag_reuse`, `__lance_mem_wal`) are listed separately in
//! [`IndexArtifacts::system_indices`] and excluded from cache keys and diffs.
//!
//! # JSON schema v1 contract
//!
//! Listings and diffs are public JSON documents consumed by bindings and
//! external cache tooling (`schema_version = 1`). The contract is:
//!
//! * every struct serializes with its Rust field names (snake_case), enums as
//!   their documented strings, `Option` absent values as `null`, and digests as
//!   64-character lowercase hex strings; `files` may be `null` for segments
//!   whose file list was never persisted;
//! * [`IndexArtifacts::cache_keys`], [`IndexArtifacts::cache_identity`] and
//!   [`IndexArtifactDiff::prewarm_plan`] are methods, not serialized fields;
//! * [`ArtifactWarningCode::ObjectMissing`] and
//!   [`ArtifactWarningCode::LpUnsupported`] remain in the serialized warning
//!   vocabulary but are never emitted (see above);
//! * [`BaseArtifact::fast_role`] is deployment-level metadata only and stays
//!   `null` in Lance-produced listings (no fast-role marker is persisted).
//!   Placement roles are derivable from the persisted state already present:
//!   an index with `owner.kind = "global"` is root/global, a group-owned index
//!   whose `base_id` equals its group's `base_id` is co-located, and a
//!   group-owned index on another registered false base is explicit-fast.
//!   `fast_role` is deliberately not overloaded with that per-index role, which
//!   a single base can mix;
//! * the shape is pinned by the `index::artifacts::tests` contract test. A
//!   breaking change (renaming, removing or changing the type of a field or
//!   enum string) requires bumping [`INDEX_ARTIFACTS_SCHEMA_VERSION`]; additive
//!   fields stay backward-compatible for readers that ignore unknown keys and
//!   update the contract test alongside the schema.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::num::NonZero;
use std::sync::Arc;

use chrono::{DateTime, SecondsFormat, Utc};
use lance_core::{Error, Result};
use lance_table::feature_flags::{
    FLAG_INDEPENDENT_COVERING_FIELDS, FLAG_INDEX_MINOR_VERSIONS, ensure_can_read_manifest,
};
use lance_table::format::overlay::TOMBSTONE_FIELD_ID;
use lance_table::format::{
    BasePath, ColumnGroupDefinition, IndexMetadata, Manifest, ROW_CREATED_AT_VERSION_FIELD_ID,
    ROW_ID_FIELD_ID, ROW_LAST_UPDATED_AT_VERSION_FIELD_ID, ensure_unique_index_uuids,
};
use lance_table::io::manifest::{
    merge_group_index_listing, read_manifest_indexes, read_manifest_with_groups_on_bases,
};
use lance_table::system_index::is_system_index;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::Dataset;
use crate::index::segment::segment_has_vector_details;
use crate::index::vector::details::derive_vector_index_type;

/// Version of the [`IndexArtifacts`] / [`IndexArtifactDiff`] JSON schema.
pub const INDEX_ARTIFACTS_SCHEMA_VERSION: u32 = 1;

// ---------------------------------------------------------------------------
// Listing structures
// ---------------------------------------------------------------------------

/// A read-only listing of the index artifacts of one committed dataset version.
///
/// Serializes to JSON (`schema_version = 1`). See the module documentation for
/// the read-only guarantees and the limits of the listing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexArtifacts {
    /// Structure version of this listing; currently [`INDEX_ARTIFACTS_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Identity, version, layout, bases and generation metadata of the dataset.
    pub dataset: DatasetArtifact,
    /// Column-group definitions of this version, ordered by group id.
    pub groups: Vec<GroupArtifact>,
    /// Top-level fields that belong to no column group. `None` for the legacy
    /// layout, where grouping does not apply; `Some` for the column-group
    /// layout, including an empty list when every field is grouped.
    pub ungrouped_field_ids: Option<Vec<i32>>,
    /// User logical indices, ordered by name, excluding system indices.
    pub logical_indices: Vec<LogicalIndexArtifact>,
    /// System indices (`frag_reuse`, `mem_wal`), ordered by name. They are
    /// excluded from `logical_indices`, cache keys and diffs.
    pub system_indices: Vec<SystemIndexArtifact>,
    /// Advisory warnings for this listing, in deterministic order.
    pub warnings: Vec<ArtifactWarning>,
}

/// Dataset-level identity and placement metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetArtifact {
    /// Normalized dataset root URI (trailing path slashes removed).
    pub uri: String,
    /// Persistent table UUID, when the table was written with one.
    pub table_uuid: Option<String>,
    /// Namespace a cache consumer should use when `table_uuid` is absent: the
    /// normalized dataset root URI. `None` when `table_uuid` is available.
    pub inline_fallback_namespace: Option<String>,
    /// Committed dataset version this listing describes.
    pub version: u64,
    /// `"LB"` for the column-group layout, `"L0"` for the legacy layout.
    pub layout: LayoutArtifact,
    /// Decoded manifest feature flags relevant to index placement and formats.
    pub manifest_flags: ManifestFlagsArtifact,
    /// Dataset root and every registered base, root first then ascending base id.
    pub bases: Vec<BaseArtifact>,
    /// Producer of the listing, for diagnostics.
    pub generated_by: String,
    /// RFC 3339 timestamp when the listing was produced.
    pub generated_at: String,
}

/// The persisted dataset layout of a version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayoutArtifact {
    /// Column-group layout (`FLAG_COLUMN_GROUP_LAYOUT` paired and valid).
    #[serde(rename = "LB")]
    ColumnGroup,
    /// Legacy ungrouped layout.
    #[serde(rename = "L0")]
    Legacy,
}

impl LayoutArtifact {
    /// The short layout label used in JSON (`"LB"` or `"L0"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ColumnGroup => "LB",
            Self::Legacy => "L0",
        }
    }

    /// Whether this is the column-group layout.
    pub fn is_column_group(self) -> bool {
        matches!(self, Self::ColumnGroup)
    }
}

/// Manifest feature flags decoded into the fields relevant to index artifacts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFlagsArtifact {
    /// Raw reader feature-flag word.
    pub reader_feature_flags: u64,
    /// Raw writer feature-flag word.
    pub writer_feature_flags: u64,
    /// Whether the column-group layout is enabled (paired layout flag/B state).
    pub column_group_layout: bool,
    /// Whether the index section uses the independent covering-fields contract.
    pub independent_covering_fields: bool,
    /// Whether index minor versions are persisted.
    pub index_minor_versions: bool,
    /// Whether the manifest carries a persistent `table_uuid`.
    pub table_uuid: bool,
    /// Whether the table uses stable row ids.
    pub stable_row_ids: bool,
}

/// One dataset root or registered base path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaseArtifact {
    /// `None` for the dataset root itself; `Some(id)` for a registered base.
    pub base_id: Option<u32>,
    /// Normalized base URI, or `None` when an index names an unregistered base.
    pub uri: Option<String>,
    /// Optional human-readable base name.
    pub name: Option<String>,
    /// Whether the base uses the dataset-root file layout
    /// (`<base>/data`, `<base>/_indices`). The dataset root entry is `true`.
    pub is_dataset_root: bool,
    /// Whether the base is registered in the manifest's `base_paths`.
    pub registered: bool,
    /// Deployment-level fast-role hint. Lance persists no fast-role marker, so
    /// this is always `None`; it is reserved for deployment metadata supplied by
    /// external tooling. It is not an index placement role: derive
    /// explicit-fast, co-located and root/global from `logical_indices`
    /// (`owner`, `base_id`) and [`GroupArtifact::base_id`] instead.
    pub fast_role: Option<String>,
}

/// One column-group definition with the user indices it owns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupArtifact {
    /// Stable group id (`0` is valid).
    pub group_id: u32,
    /// Business name, or `None` for an anonymous group.
    pub name: Option<String>,
    /// Business version, or `None` for an anonymous group.
    pub version: Option<String>,
    /// Data base of the group's data files and group objects (`None` = root).
    pub base_id: Option<u32>,
    /// Top-level member field ids.
    pub field_ids: Vec<i32>,
    /// Names of the user logical indices explicitly owned by this group.
    pub index_names: Vec<String>,
}

/// Who owns a logical index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OwnerArtifact {
    /// Root/global index (`column_group_id = None`).
    Global,
    /// Explicitly owned by one column group.
    Group {
        /// Owning group id.
        group_id: u32,
        /// Owning group's business name, `None` for an anonymous group.
        name: Option<String>,
        /// Owning group's business version, `None` for an anonymous group.
        version: Option<String>,
    },
}

impl OwnerArtifact {
    /// The owning column group id, or `None` for a root/global index.
    pub fn column_group_id(&self) -> Option<u32> {
        match self {
            Self::Global => None,
            Self::Group { group_id, .. } => Some(*group_id),
        }
    }
}

/// One user logical index: all committed segments sharing a name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicalIndexArtifact {
    /// Logical index name shared by every segment.
    pub name: String,
    /// Friendly index type derived from the persisted details (never opened):
    /// for example `"BTree"`, `"Bitmap"`, `"IVF_PQ"`, or `"Unknown"`.
    pub index_type: String,
    /// Explicit owner (`None` for a root/global logical index).
    pub column_group_id: Option<u32>,
    /// Structured owner; redundant with `column_group_id` for readability.
    pub owner: OwnerArtifact,
    /// Base shared by every segment when they agree, otherwise `None`.
    /// Root/global logical indices may place segments on different bases; read
    /// each segment's `base_id` for the exact placement.
    pub base_id: Option<u32>,
    /// Keyed and plugin-dependency fields as declared by the first segment.
    pub fields: Vec<i32>,
    /// Covered/carried fields as declared by the first segment.
    pub covering_fields: Vec<i32>,
    /// Complete dependency set (keys plus covering fields) resolved across the
    /// logical index's segments.
    pub dependency_fields: Vec<i32>,
    /// Index layout version of the first segment.
    pub index_version: i32,
    /// Minor layout version of the first segment.
    pub minor_version: u32,
    /// Content digest shared by every segment when they agree and record one;
    /// otherwise `None`. Each segment also records its own digest.
    pub content_digest: Option<String>,
    /// Type URL of the persisted index details, when recorded.
    pub index_details_type_url: Option<String>,
    /// Committed segments of this logical index.
    pub segments: Vec<SegmentArtifact>,
    /// Aggregate fragment coverage over the logical index's segments.
    pub coverage: CoverageArtifact,
    /// Earliest `created_at` among the segments, RFC 3339.
    pub created_at: Option<String>,
}

/// One committed index segment (one `IndexMetadata`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentArtifact {
    /// Immutable segment UUID (canonical hyphenated string).
    pub uuid: String,
    /// Base holding the segment's files (`None` = dataset root).
    pub base_id: Option<u32>,
    /// Dataset version this segment was last built or updated on.
    pub dataset_version: u64,
    /// Index layout version.
    pub index_version: i32,
    /// Minor layout version within `index_version` (`0` when unrecorded).
    pub minor_version: u32,
    /// Index details type URL, when recorded.
    pub index_details_type_url: Option<String>,
    /// BLAKE3-256 hex digest of the type URL and serialized index details, for
    /// exact metadata comparison without decoding the details. `None` when the
    /// segment records no details.
    pub index_details_digest: Option<String>,
    /// Recorded index files, or `None` when the segment predates persisted file
    /// lists (legacy/imported read-only data).
    pub files: Option<Vec<FileArtifact>>,
    /// BLAKE3-256 content digest of the segment's file list (64 hex chars), or
    /// `None` for digest-less legacy/imported segments.
    pub content_digest: Option<String>,
    /// Fragment coverage summary of this segment.
    pub coverage: SegmentCoverageArtifact,
    /// Clustering definition this segment was built under, when recorded.
    pub clustering_id: Option<u32>,
    /// Arbitrary segment metadata entries, sorted by key.
    pub metadata: BTreeMap<String, String>,
    /// Stored-fragment-id to committed-fragment-id translations, sorted.
    pub local_fragment_aliases: BTreeMap<u32, u32>,
    /// Segment creation timestamp, RFC 3339, when recorded.
    pub created_at: Option<String>,
}

/// One recorded index file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileArtifact {
    /// Path relative to the segment's index directory.
    pub path: String,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Metadata suffix size in bytes, when known.
    pub file_metadata_size_bytes: Option<u64>,
    /// BLAKE3-256 hex digest of the file's raw bytes (64 hex chars), or `None`
    /// for legacy/imported files whose bytes are not pinned.
    pub digest: Option<String>,
}

/// Fragment coverage summary of one segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentCoverageArtifact {
    /// Whether the segment records a fragment bitmap (`false` = unknown coverage).
    pub known: bool,
    /// Number of fragment ids in the recorded bitmap (`0` when unknown).
    pub fragment_count: u64,
    /// BLAKE3-256 hex digest over the sorted fragment ids, or `None` when no
    /// bitmap is recorded.
    pub fragment_bitmap_digest: Option<String>,
    /// Run-optimized serialized size of the recorded bitmap in bytes.
    pub fragment_bitmap_size_bytes: u64,
}

/// Aggregate fragment coverage summary of one logical index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageArtifact {
    /// Whether every segment records a fragment bitmap.
    pub known: bool,
    /// Number of distinct fragment ids covered by any segment (includes stale
    /// fragment ids that no longer exist in the version).
    pub covered_fragment_count: u64,
    /// Number of fragments in the dataset version.
    pub current_fragment_count: u64,
    /// Current fragments not covered by the logical index, when `known`.
    pub missing_fragment_count: Option<u64>,
    /// Covered fragment ids no longer present in the version, when `known`.
    pub stale_fragment_count: Option<u64>,
    /// Sum of the serialized bitmap sizes of the segments.
    pub fragment_bitmap_size_bytes: u64,
    /// BLAKE3-256 hex digest over the per-segment coverage (`uuid`, known flag
    /// and sorted fragment ids), for exact coverage comparison without storing
    /// every fragment id in the listing.
    pub digest: Option<String>,
}

/// One system index (`frag_reuse` or `mem_wal`), listed separately from user
/// logical indices and excluded from cache keys and diffs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemIndexArtifact {
    /// System index name (`__lance_frag_reuse` or `__lance_mem_wal`).
    pub name: String,
    /// Friendly system index type (`"FragmentReuse"` or `"MemWal"`).
    pub index_type: String,
    /// Committed segments of the system index.
    pub segments: Vec<SegmentArtifact>,
}

/// Warning codes emitted by listings and diffs.
///
/// `LP_unsupported` and `object_missing` are part of the design vocabulary but
/// are never emitted here: LP is rejected with an error, and object existence is
/// not probed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArtifactWarningCode {
    /// LP is rejected with an error before a listing exists; reserved.
    #[serde(rename = "LP_unsupported")]
    LpUnsupported,
    /// The listed version uses the legacy ungrouped (L0) layout.
    #[serde(rename = "legacy_L0")]
    LegacyL0,
    /// A legay/imported segment lacks a content digest, or a file list/digest.
    #[serde(rename = "digest_unavailable")]
    DigestUnavailable,
    /// Object existence is not probed; reserved.
    #[serde(rename = "object_missing")]
    ObjectMissing,
    /// The diff baseline could not be read; the diff degraded to a full listing.
    #[serde(rename = "version_unreachable")]
    VersionUnreachable,
    /// The version is a Q4 intermediate state between the data and index commits.
    #[serde(rename = "q4_intermediate")]
    Q4Intermediate,
    /// A lineage-only data file remains on a false base (a Q4 side effect).
    #[serde(rename = "hidden_lineage_residual")]
    HiddenLineageResidual,
}

/// One advisory warning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactWarning {
    /// Warning code from the design vocabulary.
    pub code: ArtifactWarningCode,
    /// Human-readable explanation.
    pub message: String,
    /// Logical index name the warning applies to, when applicable.
    pub index: Option<String>,
    /// Segment UUID the warning applies to, when applicable.
    pub uuid: Option<String>,
    /// Object path (relative) the warning applies to, for residual data files.
    pub path: Option<String>,
    /// Dataset version associated with the warning, when applicable.
    pub version: Option<u64>,
}

// ---------------------------------------------------------------------------
// Diff structures
// ---------------------------------------------------------------------------

/// How one committed segment changed between two versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeKind {
    /// Same UUID and content digest; only placement (base and/or files
    /// materialization) changed.
    Relocation,
    /// Files, digest, placement and owner are unchanged; only fragment coverage
    /// changed (`AdjustIndexCoverage`).
    CoverageOnly,
    /// Files, digest and placement are unchanged; fields/type/metadata changed.
    MetadataOnly,
    /// The owning column group changed.
    OwnerChanged,
    /// The two entries cannot be proven to be the same content (for example a
    /// digest-less legacy/imported segment changed, or a base moved without a
    /// digest). Treated as needing prewarm.
    Unknown,
}

impl ChangeKind {
    /// Suggested cache action for a changed segment of this kind.
    ///
    /// `relocation`, `owner_changed` and `unknown` suggest prewarming (the
    /// first two because placement/ownership changed, the last because content
    /// identity cannot be proven); `coverage_only` and `metadata_only` do not
    /// re-prewarm because the files did not change.
    pub fn prewarm_action(self) -> PrewarmAction {
        match self {
            Self::Relocation | Self::OwnerChanged | Self::Unknown => PrewarmAction::Prewarm,
            Self::CoverageOnly | Self::MetadataOnly => PrewarmAction::NoPrewarm,
        }
    }
}

/// Suggested cache action for one segment in a diff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrewarmAction {
    /// Warm the segment at its new/current placement.
    Prewarm,
    /// Update the mapping only; do not warm again (files did not change).
    NoPrewarm,
    /// Keep the existing cache entry (`unchanged`).
    Keep,
    /// Invalidation hint (`removed`); the caller disposes of the old cache when
    /// the old version is no longer needed.
    Invalidate,
}

/// Placement of one segment: its base and recorded files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementBlock {
    /// Base holding the segment's files (`None` = dataset root).
    pub base_id: Option<u32>,
    /// Recorded files, or `None` when the segment predates persisted file lists.
    pub files: Option<Vec<FileArtifact>>,
}

/// A segment added in the target version (new UUID; includes rebuilt segments).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddedArtifact {
    /// New segment UUID.
    pub uuid: String,
    /// Logical index name.
    pub name: String,
    /// Owning column group id (`None` = root/global).
    pub column_group_id: Option<u32>,
    /// Placement base (`None` = dataset root).
    pub base_id: Option<u32>,
    /// Recorded files.
    pub files: Option<Vec<FileArtifact>>,
    /// Content digest (hex), when recorded.
    pub content_digest: Option<String>,
    /// Dataset version the segment was built on.
    pub dataset_version: u64,
    /// Index layout version.
    pub index_version: i32,
    /// Minor layout version.
    pub minor_version: u32,
    /// Fragment coverage summary.
    pub coverage: SegmentCoverageArtifact,
}

/// A segment no longer referenced by the target version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemovedArtifact {
    /// Removed segment UUID.
    pub uuid: String,
    /// Logical index name it belonged to.
    pub name: String,
    /// Owning column group id (`None` = root/global).
    pub column_group_id: Option<u32>,
    /// Placement base in the baseline version.
    pub base_id: Option<u32>,
    /// Recorded files in the baseline version.
    pub files: Option<Vec<FileArtifact>>,
    /// Content digest in the baseline version, when recorded.
    pub content_digest: Option<String>,
    /// Dataset version the segment was built on.
    pub dataset_version: u64,
    /// Index layout version.
    pub index_version: i32,
    /// Minor layout version.
    pub minor_version: u32,
    /// Fragment coverage summary in the baseline version.
    pub coverage: SegmentCoverageArtifact,
}

/// A segment present in both versions with no difference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnchangedArtifact {
    /// Segment UUID.
    pub uuid: String,
    /// Logical index name.
    pub name: String,
    /// Owning column group id (`None` = root/global).
    pub column_group_id: Option<u32>,
    /// Placement base (`None` = dataset root).
    pub base_id: Option<u32>,
    /// Recorded files.
    pub files: Option<Vec<FileArtifact>>,
    /// Content digest (hex), when recorded.
    pub content_digest: Option<String>,
    /// Fragment coverage summary.
    pub coverage: SegmentCoverageArtifact,
}

/// A segment present in both versions that changed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangedArtifact {
    /// Segment UUID (aligned between the two versions).
    pub uuid: String,
    /// Logical index name in the target version.
    pub name: String,
    /// Classification of the change.
    pub change_kind: ChangeKind,
    /// Placement in the baseline version.
    pub old: PlacementBlock,
    /// Placement in the target version.
    pub new: PlacementBlock,
    /// Owning column group id in the baseline version (`None` = root/global).
    pub old_owner: Option<u32>,
    /// Owning column group id in the target version (`None` = root/global).
    pub new_owner: Option<u32>,
    /// Content digest in the baseline version, when recorded.
    pub old_content_digest: Option<String>,
    /// Content digest in the target version, when recorded.
    pub new_content_digest: Option<String>,
    /// Segment coverage in the baseline version.
    pub coverage_before: SegmentCoverageArtifact,
    /// Segment coverage in the target version.
    pub coverage_after: SegmentCoverageArtifact,
    /// Suggested cache action derived from `change_kind`.
    pub suggested_action: PrewarmAction,
    /// Optional explanation for an anomalous or conservative classification.
    pub note: Option<String>,
}

/// Hint that a logical index kept its name but every segment was replaced by a
/// new UUID (a rebuild). The old UUIDs are in `removed`, the new UUIDs in
/// `added`; this entry only makes the relationship explicit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebuiltArtifact {
    /// Logical index name.
    pub name: String,
    /// Baseline UUIDs, all removed.
    pub old_uuids: Vec<String>,
    /// Target UUIDs, all added.
    pub new_uuids: Vec<String>,
}

/// What changed in one column-group definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroupChangeKind {
    /// The group was added.
    Added,
    /// The group was removed.
    Removed,
    /// The group's `(name, version)` changed.
    Renamed,
    /// The group's data base changed (a Q4 move, or a regroup base change).
    BaseChanged,
    /// The group's member field ids changed.
    MembersChanged,
}

/// One changed column-group definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupChangeArtifact {
    /// Stable group id.
    pub group_id: u32,
    /// Every kind of change observed for this group, in a fixed order:
    /// added/removed, renamed, base_changed, members_changed.
    pub changes: Vec<GroupChangeKind>,
    /// Baseline definition, `None` when the group was added.
    pub old: Option<GroupArtifact>,
    /// Target definition, `None` when the group was removed.
    pub new: Option<GroupArtifact>,
}

/// Suggested cache actions for every segment in a diff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewarmPlan {
    /// Segment UUIDs to warm: `added` (including rebuilt) and changed
    /// `relocation`, `owner_changed` and `unknown` entries.
    pub prewarm: Vec<String>,
    /// `unchanged` segment UUIDs whose cache can be kept.
    pub keep: Vec<String>,
    /// Changed `coverage_only` and `metadata_only` UUIDs: update the mapping,
    /// do not warm again.
    pub no_prewarm: Vec<String>,
    /// `removed` segment UUIDs: invalidation hints.
    pub invalidate: Vec<String>,
}

/// Read-only diff between two committed versions of the same dataset.
///
/// Supports any pair of versions (`from > to`, ABA, restores); the diff is a
/// function of the two states and assumes no monotonic history. When the
/// baseline cannot be read, the diff degrades to a complete listing of the
/// target version: every target segment is `added`, every target group is
/// reported as added, `from_available` is `false`, and `version_unreachable` is
/// warned.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexArtifactDiff {
    /// Structure version; currently [`INDEX_ARTIFACTS_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Requested baseline version.
    pub from_version: u64,
    /// Target version.
    pub to_version: u64,
    /// Whether the baseline version was readable. `false` means the diff
    /// degraded to a complete listing of `to_version`.
    pub from_available: bool,
    /// Segments added in the target version, ordered by `(name, uuid)`.
    pub added: Vec<AddedArtifact>,
    /// Segments present in both versions that changed, ordered by `(name, uuid)`.
    pub changed: Vec<ChangedArtifact>,
    /// Segments no longer referenced by the target version, ordered by
    /// `(name, uuid)`.
    pub removed: Vec<RemovedArtifact>,
    /// Segments present in both versions with no difference, ordered by
    /// `(name, uuid)`.
    pub unchanged: Vec<UnchangedArtifact>,
    /// Rebuild hints for logical indices whose name survived but whose segments
    /// were all replaced, ordered by name.
    pub rebuilt: Vec<RebuiltArtifact>,
    /// Column-group changes, ordered by group id.
    pub group_changes: Vec<GroupChangeArtifact>,
    /// Advisory warnings for the diff.
    pub warnings: Vec<ArtifactWarning>,
}

impl IndexArtifactDiff {
    /// An empty diff (used for `from == to`).
    fn empty(from_version: u64, to_version: u64) -> Self {
        Self {
            schema_version: INDEX_ARTIFACTS_SCHEMA_VERSION,
            from_version,
            to_version,
            from_available: true,
            added: Vec::new(),
            changed: Vec::new(),
            removed: Vec::new(),
            unchanged: Vec::new(),
            rebuilt: Vec::new(),
            group_changes: Vec::new(),
            warnings: Vec::new(),
        }
    }

    /// Derive the suggested cache actions for every segment in this diff.
    pub fn prewarm_plan(&self) -> PrewarmPlan {
        let mut prewarm: Vec<String> = self.added.iter().map(|entry| entry.uuid.clone()).collect();
        prewarm.extend(
            self.changed
                .iter()
                .filter(|entry| entry.suggested_action == PrewarmAction::Prewarm)
                .map(|entry| entry.uuid.clone()),
        );
        let mut keep: Vec<String> = self
            .unchanged
            .iter()
            .map(|entry| entry.uuid.clone())
            .collect();
        let mut no_prewarm: Vec<String> = self
            .changed
            .iter()
            .filter(|entry| entry.suggested_action == PrewarmAction::NoPrewarm)
            .map(|entry| entry.uuid.clone())
            .collect();
        let mut invalidate: Vec<String> = self
            .removed
            .iter()
            .map(|entry| entry.uuid.clone())
            .collect();
        for list in [&mut prewarm, &mut keep, &mut no_prewarm, &mut invalidate] {
            list.sort();
            list.dedup();
        }
        PrewarmPlan {
            prewarm,
            keep,
            no_prewarm,
            invalidate,
        }
    }
}

// ---------------------------------------------------------------------------
// Cache key structures
// ---------------------------------------------------------------------------

/// Dataset identity for an index cache key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DatasetCacheIdentity {
    /// The persistent table UUID is the cache namespace.
    TableUuid {
        /// Canonical table UUID string.
        table_uuid: String,
    },
    /// The table has no persistent UUID; the normalized root URI is the
    /// fallback namespace. Segment UUIDs and content digests keep a rebuilt
    /// table at the same URI from reusing entries.
    RootUri {
        /// Normalized dataset root URI.
        normalized_root_uri: String,
    },
}

/// The pure fields of one file-level cache key.
///
/// The key is placement-independent: a relocation does not change any field,
/// so a content-addressed cache can reuse the entry, while a storage-path cache
/// may need a re-warm at the new base (which the diff suggests). For
/// digest-less legacy/imported files `digest` is `None` and
/// `digest_unavailable` is `true`; the consumer must fall back to storage
/// metadata (ETag/version) and cannot rule out same-size content changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileCacheKey {
    /// Dataset identity (`table_uuid` or normalized root URI fallback).
    pub dataset: DatasetCacheIdentity,
    /// Logical index name.
    pub logical_name: String,
    /// Immutable segment UUID.
    pub segment_uuid: String,
    /// File path relative to the segment's index directory.
    pub rel_path: String,
    /// File size in bytes.
    pub size_bytes: u64,
    /// File content digest (hex), when recorded.
    pub digest: Option<String>,
    /// Whether the file (or its segment) lacks a content digest.
    pub digest_unavailable: bool,
}

/// Normalize a dataset/base root URI for use as a cache namespace fallback.
///
/// Trailing slashes are removed from the path component, so
/// `file:///data/table/` and `file:///data/table` normalize alike. A URI that
/// consists only of a scheme (`memory://`) or an authority without a path
/// (`s3://bucket`) is kept as-is, and an empty-authority root (`file:///`) keeps
/// its slash. Plain local paths keep a leading `/` and drop trailing slashes.
///
/// This is a pure string normalization; it does not resolve symlinks, `.`/`..`
/// segments, or aliases such as `file://localhost`.
pub fn normalize_root_uri(uri: &str) -> String {
    let trimmed = uri.trim();
    if let Some((scheme, rest)) = trimmed.split_once("://") {
        let (authority, path) = match rest.find('/') {
            Some(position) => (&rest[..position], &rest[position..]),
            None => (rest, ""),
        };
        let path_trimmed = path.trim_end_matches('/');
        if authority.is_empty() {
            // Keep the root slash of an empty-authority URI such as `file:///`.
            let path = if path_trimmed.is_empty() {
                path
            } else {
                path_trimmed
            };
            return format!("{scheme}://{path}");
        }
        if path_trimmed.is_empty() {
            return format!("{scheme}://{authority}");
        }
        return format!("{scheme}://{authority}{path_trimmed}");
    }
    let trimmed_slashes = trimmed.trim_end_matches('/');
    if trimmed_slashes.is_empty() && trimmed.starts_with('/') {
        "/".to_string()
    } else {
        trimmed_slashes.to_string()
    }
}

// ---------------------------------------------------------------------------
// Public Dataset APIs
// ---------------------------------------------------------------------------

impl Dataset {
    /// Produce the read-only index artifact listing for the current version
    /// (`version = None`) or an explicitly checked-out committed version.
    ///
    /// The listing reads the version's manifest, its column-group objects and
    /// the complete committed index metadata. It never reads index file
    /// contents, writes nothing, pins no object, does not touch caches or GC,
    /// and neither uses nor invalidates the query-side index listing. System
    /// indices are listed separately; the retired prototype (LP), old port
    /// layouts and staged snapshots are rejected.
    ///
    /// `version` must be a committed version reachable through the dataset's
    /// commit handler; an unreachable version fails with the checkout error
    /// (typically `VersionNotFound` or `NotFound`). Use
    /// [`Self::index_artifact_diff`] when an unreachable baseline should
    /// degrade to a complete listing.
    pub async fn index_artifacts(&self, version: Option<u64>) -> Result<IndexArtifacts> {
        let snapshot = match version {
            Some(version) => self.checkout_version(version).await?,
            None => self.clone(),
        };
        let loaded = load_snapshot(&snapshot).await?;
        build_artifacts(&loaded)
    }

    /// Diff the index artifacts of two committed versions of this dataset.
    ///
    /// The diff is a function of the two versions' states, so `from` may be
    /// greater than `to`, and ABA/rollback histories are supported. When
    /// `from == to` the result is an empty diff (after verifying that `to` is
    /// readable and supported). When the baseline version is unreachable
    /// (`VersionNotFound`, `RefNotFound`, `DatasetNotFound`, or a missing
    /// object for a GC'd version), the diff degrades to a complete listing of
    /// `to`: every target segment is `added`, every target group is reported as
    /// added, `from_available` is `false`, and `version_unreachable` is warned.
    /// Layout errors (LP/port), duplicate-UUID corruption and an unreachable
    /// target version are errors, never degraded.
    ///
    /// The target version must be readable and supported; an unreachable `to`
    /// fails with the checkout error.
    pub async fn index_artifact_diff(&self, from: u64, to: u64) -> Result<IndexArtifactDiff> {
        // Resolve and validate the target first so an unsupported/corrupt target
        // is always an error, even when `from == to`.
        let to_snapshot = self.checkout_version(to).await?;
        let to_loaded = load_snapshot(&to_snapshot).await?;
        let to_artifacts = build_artifacts(&to_loaded)?;
        if from == to {
            return Ok(IndexArtifactDiff::empty(from, to));
        }
        let from_loaded = match self.checkout_version(from).await {
            Ok(snapshot) => match load_snapshot(&snapshot).await {
                Ok(loaded) => Some(loaded),
                Err(error) if baseline_unavailable(&error) => None,
                Err(error) => return Err(error),
            },
            Err(error) if baseline_unavailable(&error) => None,
            Err(error) => return Err(error),
        };
        match from_loaded {
            Some(loaded) => {
                let from_artifacts = build_artifacts(&loaded)?;
                diff_index_artifacts(&from_artifacts, &to_artifacts)
            }
            None => Ok(full_listing_diff(from, &to_artifacts)),
        }
    }
}

// ---------------------------------------------------------------------------
// Listing methods
// ---------------------------------------------------------------------------

impl IndexArtifacts {
    /// The dataset identity a cache consumer should use for this listing.
    ///
    /// Prefers `dataset.table_uuid`; falls back to the normalized root URI when
    /// the table has no persistent UUID.
    pub fn cache_identity(&self) -> DatasetCacheIdentity {
        match &self.dataset.table_uuid {
            Some(table_uuid) => DatasetCacheIdentity::TableUuid {
                table_uuid: table_uuid.clone(),
            },
            None => {
                let normalized_root_uri = self
                    .dataset
                    .inline_fallback_namespace
                    .clone()
                    .unwrap_or_else(|| normalize_root_uri(&self.dataset.uri));
                DatasetCacheIdentity::RootUri {
                    normalized_root_uri,
                }
            }
        }
    }

    /// Build the file-level cache key fields for every recorded file of every
    /// user logical index segment.
    ///
    /// System indices are excluded, and segments without a recorded file list
    /// produce no file keys (a legacy/imported segment whose files are unknown
    /// can only be addressed by its UUID after probing storage). Duplicate
    /// dimensions such as `base_id` are deliberately absent: a relocation keeps
    /// every cache key field.
    pub fn cache_keys(&self) -> Vec<FileCacheKey> {
        let dataset = self.cache_identity();
        let mut keys = Vec::new();
        for logical in &self.logical_indices {
            for segment in &logical.segments {
                let Some(files) = &segment.files else {
                    continue;
                };
                for file in files {
                    keys.push(FileCacheKey {
                        dataset: dataset.clone(),
                        logical_name: logical.name.clone(),
                        segment_uuid: segment.uuid.clone(),
                        rel_path: file.path.clone(),
                        size_bytes: file.size_bytes,
                        digest: file.digest.clone(),
                        digest_unavailable: file.digest.is_none()
                            || segment.content_digest.is_none(),
                    });
                }
            }
        }
        keys
    }

    /// Find the user logical index with this name, if present.
    pub fn logical_index(&self, name: &str) -> Option<&LogicalIndexArtifact> {
        self.logical_indices
            .iter()
            .find(|logical| logical.name == name)
    }

    /// Diff this listing (the baseline) against `to` (the target).
    ///
    /// Both listings must describe the same dataset: same `table_uuid` when both
    /// record one, otherwise the same normalized root URI. The diff is a pure
    /// function of the two listings and supports `from` later than `to`.
    pub fn diff(&self, to: &Self) -> Result<IndexArtifactDiff> {
        diff_index_artifacts(self, to)
    }
}

// ---------------------------------------------------------------------------
// Internal loading
// ---------------------------------------------------------------------------

struct LoadedSnapshot {
    uri: String,
    version: u64,
    manifest: Arc<Manifest>,
    indices: Vec<IndexMetadata>,
}

impl LoadedSnapshot {
    fn uri(&self) -> &str {
        &self.uri
    }

    fn version(&self) -> u64 {
        self.version
    }
}

/// Whether a baseline checkout/read failure means "unreachable" (degrade to a
/// complete listing) rather than a layout/corruption error (propagate).
fn baseline_unavailable(error: &Error) -> bool {
    matches!(
        error,
        Error::VersionNotFound { .. }
            | Error::RefNotFound { .. }
            | Error::DatasetNotFound { .. }
            | Error::NotFound { .. }
    )
}

async fn load_snapshot(dataset: &Dataset) -> Result<LoadedSnapshot> {
    if dataset.staged_indices.is_some()
        || dataset.manifest.version == lance_table::format::STAGED_VERSION
    {
        return Err(Error::not_supported(
            "index artifacts describe committed dataset versions; an uncommitted/staged snapshot \
             is not supported",
        ));
    }
    let state = &dataset.table_state;
    // Reject the retired prototype (LP), old port layouts, half-set flags and
    // unknown flags explicitly, so a caller cannot obtain a listing from a
    // hand-constructed or mutated handle that bypassed the open-time check.
    ensure_can_read_manifest(&dataset.manifest)?;
    // Read the persisted manifest through the snapshot's manifest location
    // instead of trusting the handle's in-memory manifest. A commit that splits
    // column groups writes the root index section to the new root manifest but
    // the in-memory handle does not retain the new `index_section` offset (it
    // keeps the pre-commit manifest state for that field), so reading the
    // in-memory manifest would silently miss root/global indices. The persisted
    // manifest is also the authoritative source for the version's schema,
    // fragments, definitions and index section.
    let location = &state.manifest_location;
    let storage = state.to_storage();
    let with_groups = read_manifest_with_groups_on_bases(
        state.storage.as_ref(),
        &location.path,
        &state.base,
        location.size,
        &storage,
    )
    .await?;
    let manifest = with_groups.manifest;
    ensure_can_read_manifest(&manifest)?;
    let root_indices = read_manifest_indexes(state.storage.as_ref(), location, &manifest).await?;
    let indices = merge_index_listings(
        root_indices,
        with_groups.group_indices,
        manifest.has_column_groups(),
    )?;
    let version = manifest.version;
    let manifest = Arc::new(manifest);
    Ok(LoadedSnapshot {
        uri: dataset.uri().to_string(),
        version,
        manifest,
        indices,
    })
}

/// Combine the root index section and the column-group object indices into the
/// single committed segment namespace of one version.
///
/// On the legacy layout the root section is the whole listing (upstream
/// behavior). On the column-group layout a UUID shared between the root section
/// and a group object is allowed only as an identical mirror of one segment
/// (same logical index, owner and base); every other duplicate or conflicting
/// reuse fails closed with the UUID. This mirrors the read-side rule used by
/// commit/index bookkeeping, implemented here so the artifact listing is read
/// directly from the persisted manifest without going through the query-side
/// listing cache.
fn merge_index_listings(
    root: Vec<IndexMetadata>,
    group_indices: Vec<IndexMetadata>,
    has_column_groups: bool,
) -> Result<Vec<IndexMetadata>> {
    if !has_column_groups {
        return Ok(root);
    }
    ensure_unique_index_uuids(&root, "the root index section")?;
    let root_len = root.len();
    let mut merged = root;
    // Share the commit/read merge rule: a root+group mirror collapses only
    // when identity and recorded content identity both agree, and a UUID
    // repeated between two group objects is corruption rather than a mirror.
    merge_group_index_listing(&mut merged, root_len, &group_indices)?;
    Ok(merged)
}

// ---------------------------------------------------------------------------
// Listing construction
// ---------------------------------------------------------------------------

fn build_artifacts(loaded: &LoadedSnapshot) -> Result<IndexArtifacts> {
    let manifest = &loaded.manifest;
    let has_groups = manifest.has_column_groups();
    let layout = if has_groups {
        LayoutArtifact::ColumnGroup
    } else {
        LayoutArtifact::Legacy
    };
    let definitions = manifest.effective_column_groups()?;
    let defs_by_id: HashMap<u32, &ColumnGroupDefinition> = definitions
        .iter()
        .map(|definition| (definition.group_id, definition))
        .collect();
    if has_groups {
        ensure_unique_index_uuids(&loaded.indices, "the combined index listing")?;
    }

    let mut user_indices: BTreeMap<String, Vec<&IndexMetadata>> = BTreeMap::new();
    let mut system_indices: BTreeMap<String, Vec<&IndexMetadata>> = BTreeMap::new();
    for index in &loaded.indices {
        if is_system_index(index) {
            system_indices
                .entry(index.name.clone())
                .or_default()
                .push(index);
        } else {
            user_indices
                .entry(index.name.clone())
                .or_default()
                .push(index);
        }
    }

    let mut warnings: Vec<ArtifactWarning> = Vec::new();
    if layout == LayoutArtifact::Legacy {
        warnings.push(ArtifactWarning {
            code: ArtifactWarningCode::LegacyL0,
            message: "this version uses the legacy ungrouped (L0) layout; column-group ownership \
                      and placement rules do not apply, and indices may predate content digests"
                .to_string(),
            index: None,
            uuid: None,
            path: None,
            version: None,
        });
    }

    let mut logical_indices = Vec::with_capacity(user_indices.len());
    for (name, segments) in &user_indices {
        let (logical, mut logical_warnings) =
            build_logical_index(name, segments, &defs_by_id, has_groups, manifest)?;
        logical_indices.push(logical);
        warnings.append(&mut logical_warnings);
    }

    let mut system_artifacts = Vec::with_capacity(system_indices.len());
    for (name, segments) in &system_indices {
        let first = segments[0];
        let mut segment_artifacts = Vec::with_capacity(segments.len());
        for segment in segments {
            segment_artifacts.push(segment_artifact(segment)?);
        }
        system_artifacts.push(SystemIndexArtifact {
            name: name.clone(),
            index_type: index_type_name(first),
            segments: segment_artifacts,
        });
    }

    // Group definitions, ordered by group id, with the names of the user logical
    // indices they own.
    let mut index_names_by_group: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
    for logical in &logical_indices {
        if let Some(group_id) = logical.column_group_id {
            index_names_by_group
                .entry(group_id)
                .or_default()
                .insert(logical.name.clone());
        }
    }
    let mut groups: Vec<GroupArtifact> = definitions
        .iter()
        .map(|definition| GroupArtifact {
            group_id: definition.group_id,
            name: non_empty(definition.name.clone()),
            version: non_empty(definition.version.clone()),
            base_id: definition.base_id,
            field_ids: definition.field_ids.clone(),
            index_names: index_names_by_group
                .get(&definition.group_id)
                .map(|names| names.iter().cloned().collect())
                .unwrap_or_default(),
        })
        .collect();
    groups.sort_by_key(|group| group.group_id);

    let ungrouped_field_ids = if has_groups {
        let grouped: HashSet<i32> = definitions
            .iter()
            .flat_map(|definition| definition.field_ids.iter().copied())
            .collect();
        Some(
            manifest
                .schema
                .fields
                .iter()
                .map(|field| field.id)
                .filter(|field_id| !grouped.contains(field_id))
                .collect(),
        )
    } else {
        None
    };

    let normalized_uri = normalize_root_uri(loaded.uri());
    let bases = base_artifacts(manifest, &loaded.indices, &normalized_uri);
    let manifest_flags = manifest_flags(manifest, has_groups);
    let table_uuid = manifest.table_uuid.map(|uuid| uuid.to_string());
    let inline_fallback_namespace = if table_uuid.is_none() {
        Some(normalized_uri.clone())
    } else {
        None
    };
    let dataset = DatasetArtifact {
        uri: normalized_uri,
        table_uuid,
        inline_fallback_namespace,
        version: loaded.version(),
        layout,
        manifest_flags,
        bases,
        generated_by: format!("lance {}", env!("CARGO_PKG_VERSION")),
        generated_at: format_timestamp(Utc::now()),
    };

    warnings.extend(hidden_lineage_residuals(manifest));
    let warnings = dedup_warnings(warnings);

    Ok(IndexArtifacts {
        schema_version: INDEX_ARTIFACTS_SCHEMA_VERSION,
        dataset,
        groups,
        ungrouped_field_ids,
        logical_indices,
        system_indices: system_artifacts,
        warnings,
    })
}

/// Build one logical index and the warnings its segments raise.
fn build_logical_index(
    name: &str,
    segments: &[&IndexMetadata],
    defs_by_id: &HashMap<u32, &ColumnGroupDefinition>,
    has_groups: bool,
    manifest: &Manifest,
) -> Result<(LogicalIndexArtifact, Vec<ArtifactWarning>)> {
    let first = segments[0];
    let owner_id = first.column_group_id;
    let owner = owner_artifact(owner_id, defs_by_id)?;

    if has_groups {
        for segment in segments.iter().skip(1) {
            if segment.column_group_id != owner_id {
                return Err(Error::invalid_input(format!(
                    "logical index '{name}' mixes column-group ownership: segment {} is owned by \
                     group {:?} while segment {} is owned by group {:?}; a logical index must have \
                     one owner",
                    segments[0].uuid, owner_id, segment.uuid, segment.column_group_id
                )));
            }
            if owner_id.is_some() && segment.base_id != first.base_id {
                return Err(Error::invalid_input(format!(
                    "group-owned logical index '{name}' places its segments on different bases: \
                     segment {} is on {:?} while segment {} is on {:?}; every segment of a \
                     group-owned logical index must share one base",
                    segments[0].uuid, first.base_id, segment.uuid, segment.base_id
                )));
            }
            if !segment.declares_same_fields(first) {
                return Err(Error::invalid_input(format!(
                    "logical index '{name}' has segments that declare different keyed or carried \
                     fields: segment {} declares {:?} (carried {:?}) while segment {} declares \
                     {:?} (carried {:?})",
                    segments[0].uuid,
                    first.fields,
                    first.covering_fields,
                    segment.uuid,
                    segment.fields,
                    segment.covering_fields
                )));
            }
        }
    }

    let mut warnings = Vec::new();
    // The unambiguous single-version Q4 intermediate predicate: a group-owned
    // segment stays at the root while its group's definition names a false base.
    if let Some(group_id) = owner_id
        && let Some(definition) = defs_by_id.get(&group_id)
        && definition.base_id.is_some()
    {
        for segment in segments {
            if segment.base_id.is_none() {
                warnings.push(ArtifactWarning {
                    code: ArtifactWarningCode::Q4Intermediate,
                    message: format!(
                        "column-group layout Q4 intermediate state: index '{name}' (segment {}) \
                         is owned by column group {group_id} and stays at the dataset root while \
                         the group's definition names {}; a root group's co-located index remains \
                         at the root only between the Q4 data commit and the index relocation \
                         commit (or when such an intermediate version is restored)",
                        segment.uuid,
                        base_label(definition.base_id)
                    ),
                    index: Some(name.to_string()),
                    uuid: Some(segment.uuid.to_string()),
                    path: None,
                    version: None,
                });
            }
        }
    }

    let mut segment_artifacts = Vec::with_capacity(segments.len());
    for segment in segments {
        if let Some(warning) = digest_unavailable_warning(name, segment, None) {
            warnings.push(warning);
        }
        segment_artifacts.push(segment_artifact(segment)?);
    }

    let index_type = index_type_name(first);
    let dependency_fields = union_dependency_fields(segments);
    let base_id = if segments
        .iter()
        .all(|segment| segment.base_id == first.base_id)
    {
        first.base_id
    } else {
        None
    };
    let content_digest = match first.content_digest.as_deref() {
        Some(digest)
            if segments
                .iter()
                .all(|segment| segment.content_digest.as_deref() == Some(digest)) =>
        {
            Some(hex::encode(digest))
        }
        _ => None,
    };
    let created_at = segments
        .iter()
        .filter_map(|segment| segment.created_at)
        .min()
        .map(format_timestamp);
    let coverage = aggregate_coverage(segments, manifest);

    Ok((
        LogicalIndexArtifact {
            name: name.to_string(),
            index_type,
            column_group_id: owner_id,
            owner,
            base_id,
            fields: first.fields.clone(),
            covering_fields: first.covering_fields.clone(),
            dependency_fields,
            index_version: first.index_version,
            minor_version: first.minor_version,
            content_digest,
            index_details_type_url: first
                .index_details
                .as_ref()
                .map(|details| details.type_url.clone()),
            segments: segment_artifacts,
            coverage,
            created_at,
        },
        warnings,
    ))
}

fn owner_artifact(
    owner: Option<u32>,
    defs_by_id: &HashMap<u32, &ColumnGroupDefinition>,
) -> Result<OwnerArtifact> {
    match owner {
        None => Ok(OwnerArtifact::Global),
        Some(group_id) => {
            let definition = defs_by_id.get(&group_id).ok_or_else(|| {
                Error::invalid_input(format!(
                    "an index segment is owned by column group {group_id}, which has no \
                     column-group definition in this version"
                ))
            })?;
            Ok(OwnerArtifact::Group {
                group_id,
                name: non_empty(definition.name.clone()),
                version: non_empty(definition.version.clone()),
            })
        }
    }
}

fn union_dependency_fields(segments: &[&IndexMetadata]) -> Vec<i32> {
    let mut fields = Vec::new();
    for segment in segments {
        for field_id in segment.dependency_fields().iter() {
            if !fields.contains(field_id) {
                fields.push(*field_id);
            }
        }
    }
    fields
}

fn segment_artifact(index: &IndexMetadata) -> Result<SegmentArtifact> {
    index.validate_content_digests()?;
    let coverage = segment_coverage_artifact(index);
    Ok(SegmentArtifact {
        uuid: index.uuid.to_string(),
        base_id: index.base_id,
        dataset_version: index.dataset_version,
        index_version: index.index_version,
        minor_version: index.minor_version,
        index_details_type_url: index
            .index_details
            .as_ref()
            .map(|details| details.type_url.clone()),
        index_details_digest: index.index_details.as_deref().map(details_digest),
        files: index.files.as_ref().map(|files| {
            files
                .iter()
                .map(|file| FileArtifact {
                    path: file.path.clone(),
                    size_bytes: file.size_bytes,
                    file_metadata_size_bytes: file.file_metadata_size_bytes.map(NonZero::get),
                    digest: file.digest.as_deref().map(hex::encode),
                })
                .collect()
        }),
        content_digest: index.content_digest.as_deref().map(hex::encode),
        coverage,
        clustering_id: index.clustering_id,
        metadata: index
            .metadata
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
        local_fragment_aliases: index.local_fragment_aliases.clone(),
        created_at: index.created_at.map(format_timestamp),
    })
}

fn segment_coverage_artifact(index: &IndexMetadata) -> SegmentCoverageArtifact {
    let known = index.fragment_bitmap.is_some();
    let fragment_count = index
        .fragment_bitmap
        .as_ref()
        .map_or(0, |bitmap| bitmap.len());
    let fragment_bitmap_digest = index.fragment_bitmap.as_ref().map(fragment_bitmap_digest);
    let fragment_bitmap_size_bytes = index
        .fragment_bitmap_serialized_size()
        .unwrap_or(0)
        .try_into()
        .unwrap_or(u64::MAX);
    SegmentCoverageArtifact {
        known,
        fragment_count,
        fragment_bitmap_digest,
        fragment_bitmap_size_bytes,
    }
}

fn aggregate_coverage(segments: &[&IndexMetadata], manifest: &Manifest) -> CoverageArtifact {
    let current: RoaringBitmap = manifest
        .fragments
        .iter()
        .filter_map(|fragment| u32::try_from(fragment.id).ok())
        .collect();
    let mut union = RoaringBitmap::new();
    let mut known = true;
    let mut fragment_bitmap_size_bytes = 0u64;
    let mut parts: Vec<(Uuid, bool, Vec<u32>)> = Vec::with_capacity(segments.len());
    for segment in segments {
        let ids: Vec<u32> = segment
            .fragment_bitmap
            .as_ref()
            .map(|bitmap| bitmap.iter().collect())
            .unwrap_or_default();
        let segment_known = segment.fragment_bitmap.is_some();
        if let Some(bitmap) = &segment.fragment_bitmap {
            union |= bitmap;
            fragment_bitmap_size_bytes = fragment_bitmap_size_bytes
                .saturating_add(segment.fragment_bitmap_serialized_size().unwrap_or(0) as u64);
        } else {
            known = false;
        }
        parts.push((segment.uuid, segment_known, ids));
    }
    parts.sort_by_key(|(uuid, _, _)| *uuid);
    let mut encoded = Vec::new();
    encoded.extend_from_slice(&(u32::try_from(parts.len()).unwrap_or(u32::MAX)).to_le_bytes());
    for (uuid, segment_known, ids) in &parts {
        encoded.extend_from_slice(uuid.as_bytes());
        encoded.push(u8::from(*segment_known));
        encoded.extend_from_slice(&(u32::try_from(ids.len()).unwrap_or(u32::MAX)).to_le_bytes());
        for id in ids {
            encoded.extend_from_slice(&id.to_le_bytes());
        }
    }
    let digest = Some(hex::encode(blake3::hash(&encoded).as_bytes()));
    let (missing_fragment_count, stale_fragment_count) = if known {
        (
            Some(current.difference_len(&union)),
            Some(union.difference_len(&current)),
        )
    } else {
        (None, None)
    };
    CoverageArtifact {
        known,
        covered_fragment_count: union.len(),
        current_fragment_count: current.len(),
        missing_fragment_count,
        stale_fragment_count,
        fragment_bitmap_size_bytes,
        digest,
    }
}

fn fragment_bitmap_digest(bitmap: &RoaringBitmap) -> String {
    let ids: Vec<u32> = bitmap.iter().collect();
    let mut encoded = Vec::with_capacity(4 + ids.len() * 4);
    encoded.extend_from_slice(&(u32::try_from(ids.len()).unwrap_or(u32::MAX)).to_le_bytes());
    for id in &ids {
        encoded.extend_from_slice(&id.to_le_bytes());
    }
    hex::encode(blake3::hash(&encoded).as_bytes())
}

fn details_digest(details: &prost_types::Any) -> String {
    let mut encoded = Vec::with_capacity(4 + details.type_url.len() + details.value.len());
    encoded.extend_from_slice(
        &(u32::try_from(details.type_url.len()).unwrap_or(u32::MAX)).to_le_bytes(),
    );
    encoded.extend_from_slice(details.type_url.as_bytes());
    encoded.extend_from_slice(&details.value);
    hex::encode(blake3::hash(&encoded).as_bytes())
}

fn index_type_name(index: &IndexMetadata) -> String {
    if let Some(system_type) = lance_index::infer_system_index_type(index) {
        return system_type.to_string();
    }
    if let Some(details) = index.index_details.as_deref() {
        if segment_has_vector_details(index) {
            return derive_vector_index_type(details);
        }
        return lance_index::registry::display_type_from_url(&details.type_url).to_string();
    }
    if segment_has_vector_details(index) {
        return "Vector".to_string();
    }
    "Unknown".to_string()
}

fn base_artifacts(
    manifest: &Manifest,
    indices: &[IndexMetadata],
    normalized_root_uri: &str,
) -> Vec<BaseArtifact> {
    let mut bases = Vec::with_capacity(manifest.base_paths.len() + 1);
    let mut registered: Vec<u32> = manifest.base_paths.keys().copied().collect();
    registered.sort_unstable();
    // The dataset root is always first.
    bases.push(BaseArtifact {
        base_id: None,
        uri: Some(normalized_root_uri.to_string()),
        name: None,
        is_dataset_root: true,
        registered: true,
        fast_role: None,
    });
    for base_id in registered {
        let base: &BasePath = &manifest.base_paths[&base_id];
        bases.push(BaseArtifact {
            base_id: Some(base_id),
            uri: Some(normalize_root_uri(&base.path)),
            name: base.name.clone(),
            is_dataset_root: base.is_dataset_root,
            registered: true,
            fast_role: None,
        });
    }
    // An index may name a base that is not registered (legacy/imported data).
    // Report it explicitly instead of silently dropping the placement.
    let mut unregistered: BTreeSet<u32> = indices
        .iter()
        .filter_map(|index| index.base_id)
        .filter(|base_id| !manifest.base_paths.contains_key(base_id))
        .collect();
    for base_id in std::mem::take(&mut unregistered) {
        bases.push(BaseArtifact {
            base_id: Some(base_id),
            uri: None,
            name: None,
            is_dataset_root: false,
            registered: false,
            fast_role: None,
        });
    }
    bases
}

fn manifest_flags(manifest: &Manifest, has_groups: bool) -> ManifestFlagsArtifact {
    ManifestFlagsArtifact {
        reader_feature_flags: manifest.reader_feature_flags,
        writer_feature_flags: manifest.writer_feature_flags,
        column_group_layout: has_groups,
        independent_covering_fields: manifest.reader_feature_flags
            & FLAG_INDEPENDENT_COVERING_FIELDS
            != 0,
        index_minor_versions: manifest.writer_feature_flags & FLAG_INDEX_MINOR_VERSIONS != 0,
        table_uuid: manifest.table_uuid.is_some(),
        stable_row_ids: manifest.uses_stable_row_ids(),
    }
}

fn non_empty(value: String) -> Option<String> {
    if value.is_empty() { None } else { Some(value) }
}

fn base_label(base_id: Option<u32>) -> String {
    match base_id {
        Some(base_id) => format!("base {base_id}"),
        None => "the dataset root".to_string(),
    }
}

fn format_timestamp(timestamp: DateTime<Utc>) -> String {
    timestamp.to_rfc3339_opts(SecondsFormat::AutoSi, true)
}

fn digest_unavailable_warning(
    name: &str,
    index: &IndexMetadata,
    version: Option<u64>,
) -> Option<ArtifactWarning> {
    let mut missing: Vec<String> = Vec::new();
    if index.content_digest.is_none() {
        missing.push("content_digest".to_string());
    }
    match &index.files {
        None => missing.push("the file list".to_string()),
        Some(files) => {
            for file in files.iter().filter(|file| file.digest.is_none()) {
                missing.push(format!("the digest of file '{}'", file.path));
            }
        }
    }
    if missing.is_empty() {
        return None;
    }
    Some(ArtifactWarning {
        code: ArtifactWarningCode::DigestUnavailable,
        message: format!(
            "index '{name}' (segment {}) does not record {}; its content identity is not pinned \
             by a digest. Digest-less legacy/imported segments are read-only and cannot be \
             relocated; a cache key for them can only fall back to storage metadata (ETag or \
             version) and cannot rule out same-size content changes",
            index.uuid,
            missing.join(", ")
        ),
        index: Some(name.to_string()),
        uuid: Some(index.uuid.to_string()),
        path: None,
        version,
    })
}

/// Whether a data file's field list carries only hidden row-lineage slots
/// (`_rowid`, `_row_created_at_version`, `_row_last_updated_at_version`), with
/// optional tombstone markers. Such a file is the old-base remnant of a Q4 move
/// that split a V2 file carrying hidden lineage columns.
fn lineage_only_fields(fields: &[i32]) -> Option<Vec<i32>> {
    let mut lineage = Vec::new();
    for field_id in fields {
        if *field_id >= 0 {
            return None;
        }
        if *field_id == TOMBSTONE_FIELD_ID {
            continue;
        }
        if matches!(
            *field_id,
            ROW_ID_FIELD_ID
                | ROW_CREATED_AT_VERSION_FIELD_ID
                | ROW_LAST_UPDATED_AT_VERSION_FIELD_ID
        ) {
            lineage.push(*field_id);
        } else {
            // An unknown reserved slot is not provably lineage-only.
            return None;
        }
    }
    if lineage.is_empty() {
        None
    } else {
        Some(lineage)
    }
}

fn hidden_lineage_residuals(manifest: &Manifest) -> Vec<ArtifactWarning> {
    if !manifest.has_column_groups() {
        return Vec::new();
    }
    let mut warnings = Vec::new();
    for fragment in manifest.fragments.iter() {
        for file in &fragment.files {
            let Some(lineage_fields) = lineage_only_fields(&file.fields) else {
                continue;
            };
            let Some(base_id) = file.base_id else {
                continue;
            };
            let Some(base) = manifest.base_paths.get(&base_id) else {
                continue;
            };
            if base.is_dataset_root {
                continue;
            }
            warnings.push(ArtifactWarning {
                code: ArtifactWarningCode::HiddenLineageResidual,
                message: format!(
                    "fragment {} keeps lineage data file '{}' on false base {base_id} whose only \
                     fields are hidden row-lineage slots {lineage_fields:?}; a Q4 move of a group \
                     with column-backed row lineage can leave such a file on the old base. It is \
                     not an index artifact and stays with the fragment until the data is rewritten",
                    fragment.id, file.path
                ),
                index: None,
                uuid: None,
                path: Some(file.path.clone()),
                version: None,
            });
        }
    }
    warnings
}

fn dedup_warnings(warnings: Vec<ArtifactWarning>) -> Vec<ArtifactWarning> {
    let mut seen = HashSet::new();
    warnings
        .into_iter()
        .filter(|warning| {
            seen.insert((
                warning.code,
                warning.index.clone(),
                warning.uuid.clone(),
                warning.path.clone(),
                warning.version,
            ))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Diff construction
// ---------------------------------------------------------------------------

/// Pure diff of two index-artifact listings of the same dataset.
///
/// See [`IndexArtifacts::diff`] and [`Dataset::index_artifact_diff`] for the
/// semantics. Both listings must describe the same dataset: the same
/// `table_uuid` when both record one, otherwise the same normalized root URI.
pub fn diff_index_artifacts(
    from: &IndexArtifacts,
    to: &IndexArtifacts,
) -> Result<IndexArtifactDiff> {
    ensure_same_dataset(from, to)?;

    let from_flat = flat_segments(from);
    let to_flat = flat_segments(to);
    let from_by_uuid = group_by_uuid(&from_flat);
    let to_by_uuid = group_by_uuid(&to_flat);

    let mut added: Vec<AddedArtifact> = Vec::new();
    let mut removed: Vec<RemovedArtifact> = Vec::new();
    let mut changed: Vec<ChangedArtifact> = Vec::new();
    let mut unchanged: Vec<UnchangedArtifact> = Vec::new();
    let mut changed_old_missing_digest: Vec<(String, String)> = Vec::new();

    let mut all_uuids: BTreeSet<&str> = from_by_uuid.keys().copied().collect();
    all_uuids.extend(to_by_uuid.keys().copied());
    for uuid in all_uuids {
        let old_segments = from_by_uuid.get(uuid).cloned().unwrap_or_default();
        let new_segments = to_by_uuid.get(uuid).cloned().unwrap_or_default();
        let paired = old_segments.len().min(new_segments.len());
        for position in 0..paired {
            let old = old_segments[position];
            let new = new_segments[position];
            let (kind, note) = classify_change(&old, &new);
            match kind {
                None => unchanged.push(UnchangedArtifact {
                    uuid: new.uuid.to_string(),
                    name: new.name.to_string(),
                    column_group_id: new.column_group_id,
                    base_id: new.segment.base_id,
                    files: new.segment.files.clone(),
                    content_digest: new.segment.content_digest.clone(),
                    coverage: new.segment.coverage.clone(),
                }),
                Some(kind) => {
                    if old.segment.content_digest.is_none() && new.segment.content_digest.is_some()
                    {
                        changed_old_missing_digest
                            .push((new.name.to_string(), new.uuid.to_string()));
                    }
                    changed.push(ChangedArtifact {
                        uuid: new.uuid.to_string(),
                        name: new.name.to_string(),
                        change_kind: kind,
                        old: placement_block(&old),
                        new: placement_block(&new),
                        old_owner: old.column_group_id,
                        new_owner: new.column_group_id,
                        old_content_digest: old.segment.content_digest.clone(),
                        new_content_digest: new.segment.content_digest.clone(),
                        coverage_before: old.segment.coverage.clone(),
                        coverage_after: new.segment.coverage.clone(),
                        suggested_action: kind.prewarm_action(),
                        note,
                    });
                }
            }
        }
        for extra in new_segments.iter().skip(paired) {
            added.push(added_artifact(extra));
        }
        for extra in old_segments.iter().skip(paired) {
            removed.push(removed_artifact(extra));
        }
    }
    added.sort_by(|left, right| {
        sort_key(&left.name, &left.uuid).cmp(&sort_key(&right.name, &right.uuid))
    });
    removed.sort_by(|left, right| {
        sort_key(&left.name, &left.uuid).cmp(&sort_key(&right.name, &right.uuid))
    });
    changed.sort_by(|left, right| {
        sort_key(&left.name, &left.uuid).cmp(&sort_key(&right.name, &right.uuid))
    });
    unchanged.sort_by(|left, right| {
        sort_key(&left.name, &left.uuid).cmp(&sort_key(&right.name, &right.uuid))
    });

    let rebuilt = rebuilt_hints(from, to, &added, &removed);
    let group_changes = group_changes(from, to);
    let mut warnings = Vec::new();
    if from.dataset.layout == LayoutArtifact::Legacy || to.dataset.layout == LayoutArtifact::Legacy
    {
        warnings.push(ArtifactWarning {
            code: ArtifactWarningCode::LegacyL0,
            message: "one endpoint of this diff uses the legacy ungrouped (L0) layout; \
                      column-group ownership and placement rules do not apply to it"
                .to_string(),
            index: None,
            uuid: None,
            path: None,
            version: None,
        });
    }
    let mut q4 = q4_warnings(from, to, &from_by_uuid, &to_flat);
    warnings.append(&mut q4);
    // Digest-less segments on the target side, plus changed segments where the
    // baseline lacked a digest and the target records one.
    for segment in &to_flat {
        if let Some(warning) = digest_unavailable_segment_warning(segment, Some(to.dataset.version))
        {
            warnings.push(warning);
        }
    }
    for (name, uuid) in changed_old_missing_digest {
        warnings.push(ArtifactWarning {
            code: ArtifactWarningCode::DigestUnavailable,
            message: format!(
                "segment {uuid} of index '{name}' has no content_digest in the baseline version \
                 ({}) while the target version records one; the baseline content identity \
                 cannot be proven and the cache for the old content is not reusable by digest",
                from.dataset.version
            ),
            index: Some(name),
            uuid: Some(uuid),
            path: None,
            version: Some(from.dataset.version),
        });
    }
    for warning in &to.warnings {
        if warning.code == ArtifactWarningCode::HiddenLineageResidual {
            let mut warning = warning.clone();
            if warning.version.is_none() {
                warning.version = Some(to.dataset.version);
            }
            warnings.push(warning);
        }
    }
    let warnings = dedup_warnings(warnings);

    Ok(IndexArtifactDiff {
        schema_version: INDEX_ARTIFACTS_SCHEMA_VERSION,
        from_version: from.dataset.version,
        to_version: to.dataset.version,
        from_available: true,
        added,
        changed,
        removed,
        unchanged,
        rebuilt,
        group_changes,
        warnings,
    })
}

fn ensure_same_dataset(from: &IndexArtifacts, to: &IndexArtifacts) -> Result<()> {
    let same = match (&from.dataset.table_uuid, &to.dataset.table_uuid) {
        (Some(left), Some(right)) => left == right,
        (None, None) => {
            normalize_root_uri(&from.dataset.uri) == normalize_root_uri(&to.dataset.uri)
        }
        _ => false,
    };
    if same {
        Ok(())
    } else {
        Err(Error::invalid_input(format!(
            "index artifact diff requires both listings to describe the same dataset: baseline \
             table_uuid {:?} at '{}' and target table_uuid {:?} at '{}' differ; diff two versions \
             of one dataset instead",
            from.dataset.table_uuid, from.dataset.uri, to.dataset.table_uuid, to.dataset.uri
        )))
    }
}

/// Full-listing fallback used when the baseline version is unreachable.
fn full_listing_diff(from_version: u64, to: &IndexArtifacts) -> IndexArtifactDiff {
    let mut added: Vec<AddedArtifact> = flat_segments(to)
        .into_iter()
        .map(|segment| added_artifact(&segment))
        .collect();
    added.sort_by(|left, right| {
        sort_key(&left.name, &left.uuid).cmp(&sort_key(&right.name, &right.uuid))
    });
    let mut group_changes: Vec<GroupChangeArtifact> = to
        .groups
        .iter()
        .map(|group| GroupChangeArtifact {
            group_id: group.group_id,
            changes: vec![GroupChangeKind::Added],
            old: None,
            new: Some(group.clone()),
        })
        .collect();
    group_changes.sort_by_key(|change| change.group_id);
    let mut warnings: Vec<ArtifactWarning> = Vec::new();
    for warning in &to.warnings {
        let mut warning = warning.clone();
        if warning.version.is_none() {
            warning.version = Some(to.dataset.version);
        }
        warnings.push(warning);
    }
    warnings.push(ArtifactWarning {
        code: ArtifactWarningCode::VersionUnreachable,
        message: format!(
            "baseline version {from_version} is unavailable (missing, garbage-collected or \
             not reachable); the diff degrades to a complete listing of version {} so every \
             target segment is reported as added and should be prewarmed",
            to.dataset.version
        ),
        index: None,
        uuid: None,
        path: None,
        version: Some(from_version),
    });
    IndexArtifactDiff {
        schema_version: INDEX_ARTIFACTS_SCHEMA_VERSION,
        from_version,
        to_version: to.dataset.version,
        from_available: false,
        added,
        changed: Vec::new(),
        removed: Vec::new(),
        unchanged: Vec::new(),
        rebuilt: Vec::new(),
        group_changes,
        warnings: dedup_warnings(warnings),
    }
}

#[derive(Debug, Clone, Copy)]
struct FlatSegment<'a> {
    uuid: &'a str,
    name: &'a str,
    column_group_id: Option<u32>,
    index_type: &'a str,
    fields: &'a [i32],
    covering_fields: &'a [i32],
    dependency_fields: &'a [i32],
    segment: &'a SegmentArtifact,
}

impl<'a> FlatSegment<'a> {
    fn files(&self) -> Option<&'a [FileArtifact]> {
        self.segment.files.as_deref()
    }

    fn base_id(&self) -> Option<u32> {
        self.segment.base_id
    }
}

fn flat_segments(artifacts: &IndexArtifacts) -> Vec<FlatSegment<'_>> {
    let mut flat = Vec::new();
    for logical in &artifacts.logical_indices {
        for segment in &logical.segments {
            flat.push(FlatSegment {
                uuid: &segment.uuid,
                name: &logical.name,
                column_group_id: logical.column_group_id,
                index_type: &logical.index_type,
                fields: &logical.fields,
                covering_fields: &logical.covering_fields,
                dependency_fields: &logical.dependency_fields,
                segment,
            });
        }
    }
    flat
}

fn group_by_uuid<'a>(flat: &[FlatSegment<'a>]) -> BTreeMap<&'a str, Vec<FlatSegment<'a>>> {
    let mut groups: BTreeMap<&'a str, Vec<FlatSegment<'a>>> = BTreeMap::new();
    for segment in flat {
        groups.entry(segment.uuid).or_default().push(*segment);
    }
    for segments in groups.values_mut() {
        segments.sort_by(|left, right| {
            let left_key = (
                left.name,
                left.column_group_id,
                left.base_id(),
                left.segment.content_digest.as_deref(),
                left.index_type,
            );
            let right_key = (
                right.name,
                right.column_group_id,
                right.base_id(),
                right.segment.content_digest.as_deref(),
                right.index_type,
            );
            left_key.cmp(&right_key)
        });
    }
    groups
}

fn sort_key(name: &str, uuid: &str) -> (String, String) {
    (name.to_string(), uuid.to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContentRelation {
    ProvenEqual,
    ProvenDifferent,
    Unproven,
}

fn content_relation(old: &FlatSegment, new: &FlatSegment) -> ContentRelation {
    match (
        old.segment.content_digest.as_deref(),
        new.segment.content_digest.as_deref(),
    ) {
        (Some(left), Some(right)) if left == right => ContentRelation::ProvenEqual,
        (Some(_), Some(_)) => ContentRelation::ProvenDifferent,
        _ => ContentRelation::Unproven,
    }
}

fn file_key(file: &FileArtifact) -> (&str, u64, Option<u64>, Option<&str>) {
    (
        file.path.as_str(),
        file.size_bytes,
        file.file_metadata_size_bytes,
        file.digest.as_deref(),
    )
}

/// Compare two recorded file lists as sets of `(path, size, metadata size,
/// digest)`; `None == None` means both segments predate persisted file lists.
fn files_equal(left: Option<&[FileArtifact]>, right: Option<&[FileArtifact]>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            if left.len() != right.len() {
                return false;
            }
            let left: BTreeSet<_> = left.iter().map(file_key).collect();
            let right: BTreeSet<_> = right.iter().map(file_key).collect();
            left == right
        }
        _ => false,
    }
}

/// Compare every field except placement (`base_id`, `files`); `compare_coverage`
/// controls whether coverage participates.
fn metadata_equal(old: &FlatSegment, new: &FlatSegment, compare_coverage: bool) -> bool {
    let coverage_equal = !compare_coverage || old.segment.coverage == new.segment.coverage;
    coverage_equal
        && old.name == new.name
        && old.column_group_id == new.column_group_id
        && old.index_type == new.index_type
        && old.fields == new.fields
        && old.covering_fields == new.covering_fields
        && old.dependency_fields == new.dependency_fields
        && old.segment.content_digest == new.segment.content_digest
        && old.segment.index_version == new.segment.index_version
        && old.segment.minor_version == new.segment.minor_version
        && old.segment.index_details_type_url == new.segment.index_details_type_url
        && old.segment.index_details_digest == new.segment.index_details_digest
        && old.segment.created_at == new.segment.created_at
        && old.segment.dataset_version == new.segment.dataset_version
        && old.segment.clustering_id == new.segment.clustering_id
        && old.segment.metadata == new.segment.metadata
        && old.segment.local_fragment_aliases == new.segment.local_fragment_aliases
}

/// Classify one aligned segment pair; see the module documentation for the
/// order. `None` means the segment is unchanged.
fn classify_change(old: &FlatSegment, new: &FlatSegment) -> (Option<ChangeKind>, Option<String>) {
    let files_same = files_equal(old.files(), new.files());
    let materialized = old.segment.files.is_none() && new.segment.files.is_some();
    let placement_changed = old.base_id() != new.base_id()
        || materialized
        || (old.segment.files.is_some() && !files_same);
    let owner_changed = old.column_group_id != new.column_group_id;
    let coverage_same = old.segment.coverage == new.segment.coverage;
    let non_coverage_equal = metadata_equal(old, new, false);
    let rest_equal = metadata_equal(old, new, true);

    match content_relation(old, new) {
        ContentRelation::ProvenEqual => {
            if owner_changed {
                (Some(ChangeKind::OwnerChanged), None)
            } else if placement_changed {
                if old.base_id() == new.base_id() && !materialized && !files_same {
                    (
                        Some(ChangeKind::Unknown),
                        Some(
                            "the recorded file list changed while base_id and content_digest \
                             stayed the same; the placement cannot be attributed to a relocation"
                                .to_string(),
                        ),
                    )
                } else {
                    let note = if rest_equal {
                        None
                    } else {
                        Some(
                            "placement changed together with metadata; classified as a relocation \
                             so the new placement is prewarmed"
                                .to_string(),
                        )
                    };
                    (Some(ChangeKind::Relocation), note)
                }
            } else if non_coverage_equal {
                if coverage_same {
                    (None, None)
                } else {
                    (Some(ChangeKind::CoverageOnly), None)
                }
            } else {
                (Some(ChangeKind::MetadataOnly), None)
            }
        }
        ContentRelation::ProvenDifferent => (
            Some(ChangeKind::Unknown),
            Some(
                "the same segment UUID carries a different content_digest; under the \
                 column-group layout a content change must use a new UUID"
                    .to_string(),
            ),
        ),
        ContentRelation::Unproven => {
            if owner_changed {
                if old.segment.content_digest.is_none()
                    && new.segment.content_digest.is_none()
                    && files_same
                    && old.base_id() == new.base_id()
                {
                    (Some(ChangeKind::OwnerChanged), None)
                } else {
                    (
                        Some(ChangeKind::Unknown),
                        Some(
                            "the owning column group changed, but without a content_digest on \
                             both sides the content identity cannot be proven"
                                .to_string(),
                        ),
                    )
                }
            } else if old.base_id() != new.base_id() {
                (
                    Some(ChangeKind::Unknown),
                    Some(
                        "base_id changed without a content_digest on both sides; a digest-less \
                         segment cannot be proven to be a relocation"
                            .to_string(),
                    ),
                )
            } else if !files_same {
                (
                    Some(ChangeKind::Unknown),
                    Some(
                        "the file list changed without a content_digest on both sides; the \
                         content identity cannot be proven"
                            .to_string(),
                    ),
                )
            } else if non_coverage_equal {
                if coverage_same {
                    (None, None)
                } else {
                    (Some(ChangeKind::CoverageOnly), None)
                }
            } else {
                (
                    Some(ChangeKind::Unknown),
                    Some(
                        "metadata changed without a content_digest on both sides; the content \
                         identity cannot be proven, so a re-warm is suggested"
                            .to_string(),
                    ),
                )
            }
        }
    }
}

fn placement_block(segment: &FlatSegment) -> PlacementBlock {
    PlacementBlock {
        base_id: segment.base_id(),
        files: segment.segment.files.clone(),
    }
}

fn added_artifact(segment: &FlatSegment) -> AddedArtifact {
    AddedArtifact {
        uuid: segment.uuid.to_string(),
        name: segment.name.to_string(),
        column_group_id: segment.column_group_id,
        base_id: segment.base_id(),
        files: segment.segment.files.clone(),
        content_digest: segment.segment.content_digest.clone(),
        dataset_version: segment.segment.dataset_version,
        index_version: segment.segment.index_version,
        minor_version: segment.segment.minor_version,
        coverage: segment.segment.coverage.clone(),
    }
}

fn removed_artifact(segment: &FlatSegment) -> RemovedArtifact {
    RemovedArtifact {
        uuid: segment.uuid.to_string(),
        name: segment.name.to_string(),
        column_group_id: segment.column_group_id,
        base_id: segment.base_id(),
        files: segment.segment.files.clone(),
        content_digest: segment.segment.content_digest.clone(),
        dataset_version: segment.segment.dataset_version,
        index_version: segment.segment.index_version,
        minor_version: segment.segment.minor_version,
        coverage: segment.segment.coverage.clone(),
    }
}

fn rebuilt_hints(
    from: &IndexArtifacts,
    to: &IndexArtifacts,
    added: &[AddedArtifact],
    removed: &[RemovedArtifact],
) -> Vec<RebuiltArtifact> {
    let mut old_by_name: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for logical in &from.logical_indices {
        for segment in &logical.segments {
            old_by_name
                .entry(&logical.name)
                .or_default()
                .push(&segment.uuid);
        }
    }
    let mut new_by_name: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for logical in &to.logical_indices {
        for segment in &logical.segments {
            new_by_name
                .entry(&logical.name)
                .or_default()
                .push(&segment.uuid);
        }
    }
    let added_uuids: HashSet<&str> = added.iter().map(|entry| entry.uuid.as_str()).collect();
    let removed_uuids: HashSet<&str> = removed.iter().map(|entry| entry.uuid.as_str()).collect();
    let mut hints = Vec::new();
    for (name, old_uuids) in &old_by_name {
        let Some(new_uuids) = new_by_name.get(name) else {
            continue;
        };
        if old_uuids.is_empty()
            || new_uuids.is_empty()
            || old_uuids.iter().any(|uuid| new_uuids.contains(uuid))
        {
            continue;
        }
        if old_uuids.iter().all(|uuid| removed_uuids.contains(uuid))
            && new_uuids.iter().all(|uuid| added_uuids.contains(uuid))
        {
            hints.push(RebuiltArtifact {
                name: (*name).to_string(),
                old_uuids: old_uuids.iter().map(|uuid| (*uuid).to_string()).collect(),
                new_uuids: new_uuids.iter().map(|uuid| (*uuid).to_string()).collect(),
            });
        }
    }
    hints.sort_by(|left, right| left.name.cmp(&right.name));
    hints
}

fn group_changes(from: &IndexArtifacts, to: &IndexArtifacts) -> Vec<GroupChangeArtifact> {
    let old_groups: BTreeMap<u32, &GroupArtifact> = from
        .groups
        .iter()
        .map(|group| (group.group_id, group))
        .collect();
    let new_groups: BTreeMap<u32, &GroupArtifact> = to
        .groups
        .iter()
        .map(|group| (group.group_id, group))
        .collect();
    let mut ids: BTreeSet<u32> = old_groups.keys().copied().collect();
    ids.extend(new_groups.keys().copied());
    let mut changes = Vec::new();
    for group_id in ids {
        match (old_groups.get(&group_id), new_groups.get(&group_id)) {
            (None, Some(new)) => changes.push(GroupChangeArtifact {
                group_id,
                changes: vec![GroupChangeKind::Added],
                old: None,
                new: Some((*new).clone()),
            }),
            (Some(old), None) => changes.push(GroupChangeArtifact {
                group_id,
                changes: vec![GroupChangeKind::Removed],
                old: Some((*old).clone()),
                new: None,
            }),
            (Some(old), Some(new)) => {
                let mut kinds = Vec::new();
                if old.name != new.name || old.version != new.version {
                    kinds.push(GroupChangeKind::Renamed);
                }
                if old.base_id != new.base_id {
                    kinds.push(GroupChangeKind::BaseChanged);
                }
                if old.field_ids != new.field_ids {
                    kinds.push(GroupChangeKind::MembersChanged);
                }
                if !kinds.is_empty() {
                    changes.push(GroupChangeArtifact {
                        group_id,
                        changes: kinds,
                        old: Some((*old).clone()),
                        new: Some((*new).clone()),
                    });
                }
            }
            (None, None) => {}
        }
    }
    changes
}

fn q4_warnings(
    from: &IndexArtifacts,
    to: &IndexArtifacts,
    from_by_uuid: &BTreeMap<&str, Vec<FlatSegment<'_>>>,
    to_flat: &[FlatSegment<'_>],
) -> Vec<ArtifactWarning> {
    let old_groups: BTreeMap<u32, &GroupArtifact> = from
        .groups
        .iter()
        .map(|group| (group.group_id, group))
        .collect();
    let new_groups: BTreeMap<u32, &GroupArtifact> = to
        .groups
        .iter()
        .map(|group| (group.group_id, group))
        .collect();
    let mut warnings = Vec::new();
    for segment in to_flat {
        let Some(group_id) = segment.column_group_id else {
            continue;
        };
        let Some(new_group) = new_groups.get(&group_id) else {
            continue;
        };
        let old_group = old_groups.get(&group_id);
        // A co-located segment from the baseline whose group definition moved
        // but which still records the old definition base.
        let moved = match old_group {
            Some(old) if old.base_id != new_group.base_id && segment.base_id() == old.base_id => {
                from_by_uuid.get(segment.uuid).is_some_and(|old_segments| {
                    old_segments.iter().any(|old_segment| {
                        old_segment.column_group_id == Some(group_id)
                            && old_segment.base_id() == old.base_id
                    })
                })
            }
            _ => false,
        };
        // The unambiguous single-version root-group form: a group-owned segment
        // at the root while the group's definition names a false base.
        let root_intermediate = segment.base_id().is_none() && new_group.base_id.is_some();
        if moved {
            let old = old_group.expect("moved requires a baseline group");
            warnings.push(ArtifactWarning {
                code: ArtifactWarningCode::Q4Intermediate,
                message: format!(
                    "column-group layout Q4 intermediate state: column group {group_id} \
                     definition base moved from {} to {}, but its co-located index '{}' \
                     (segment {}) is still on {}; the index relocation commit has not landed yet",
                    base_label(old.base_id),
                    base_label(new_group.base_id),
                    segment.name,
                    segment.uuid,
                    base_label(segment.base_id())
                ),
                index: Some(segment.name.to_string()),
                uuid: Some(segment.uuid.to_string()),
                path: None,
                version: Some(to.dataset.version),
            });
        } else if root_intermediate {
            warnings.push(ArtifactWarning {
                code: ArtifactWarningCode::Q4Intermediate,
                message: format!(
                    "column-group layout Q4 intermediate state: index '{}' (segment {}) is owned \
                     by column group {group_id} and stays at the dataset root while the group's \
                     definition names {}; a root group's co-located index remains at the root \
                     only between the Q4 data commit and the index relocation commit (or when \
                     such an intermediate version is restored)",
                    segment.name,
                    segment.uuid,
                    base_label(new_group.base_id)
                ),
                index: Some(segment.name.to_string()),
                uuid: Some(segment.uuid.to_string()),
                path: None,
                version: Some(to.dataset.version),
            });
        }
    }
    dedup_warnings(warnings)
}

fn digest_unavailable_segment_warning(
    segment: &FlatSegment,
    version: Option<u64>,
) -> Option<ArtifactWarning> {
    let mut missing: Vec<String> = Vec::new();
    if segment.segment.content_digest.is_none() {
        missing.push("content_digest".to_string());
    }
    match &segment.segment.files {
        None => missing.push("the file list".to_string()),
        Some(files) => {
            for file in files.iter().filter(|file| file.digest.is_none()) {
                missing.push(format!("the digest of file '{}'", file.path));
            }
        }
    }
    if missing.is_empty() {
        return None;
    }
    Some(ArtifactWarning {
        code: ArtifactWarningCode::DigestUnavailable,
        message: format!(
            "index '{}' (segment {}) does not record {}; its content identity is not pinned by a \
             digest, so a change cannot be classified as unchanged, relocation, coverage-only or \
             metadata-only from digests alone",
            segment.name,
            segment.uuid,
            missing.join(", ")
        ),
        index: Some(segment.name.to_string()),
        uuid: Some(segment.uuid.to_string()),
        path: None,
        version,
    })
}

#[cfg(test)]
mod tests;
