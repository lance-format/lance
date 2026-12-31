// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Metadata for index

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::num::NonZero;
use std::sync::{Arc, OnceLock};

use chrono::{DateTime, Utc};
use futures::StreamExt;
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_io::storage::Path;
use lance_io::storage::Storage;
use prost::Message;
use prost::encoding::{DecodeContext, WireType, decode_key, skip_field};
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::pb;
use crate::feature_flags::CoveringContract;
use lance_core::cache::{CacheEntryReader, CacheEntryWriter};
use lance_core::{Error, Result};

// v15 may extend an inverted index's fragment bitmap after moving stable rows,
// even if the postings contain physical addresses. It preserves segment metadata.
const FTS_V4_INDEXED_FRAGMENTS: &str = "lance.fts.v4_indexed_fragments";

/// Metadata about a single file within an index segment.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexFile {
    /// Path relative to the index directory (e.g., "index.idx", "auxiliary.idx")
    pub path: String,
    /// Size of the file in bytes
    pub size_bytes: u64,
    /// The metadata suffix size in bytes, if known.
    ///
    /// The suffix starts at global buffer 0, which holds the `FileDescriptor`,
    /// and ends at EOF. Readers treat this as an advisory hint and use the file
    /// footer as authoritative. `None` also represents legacy (0.1) Lance files
    /// and index files that use another format.
    pub file_metadata_size_bytes: Option<NonZero<u64>>,
}

impl DeepSizeOf for IndexFile {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.path.deep_size_of_children(context)
    }
}

/// Index metadata
#[derive(Debug, Clone, PartialEq)]
pub struct IndexMetadata {
    /// Unique ID across all dataset versions.
    pub uuid: Uuid,

    /// Fields used to build the index, including plugin-declared dependencies.
    ///
    /// `fields[0]` is always a column the index is keyed on. Trailing entries
    /// may be additional plugin dependencies or merely carried columns -- see
    /// [`Self::covering_fields`]. Query input routing must also consult the
    /// plugin's additional field declaration.
    pub fields: Vec<i32>,

    /// Fields whose values this index carries.
    ///
    /// Empty for an index that carries no extra columns. Otherwise the shape
    /// decides how to read it. A trailing slice of [`Self::fields`] shorter
    /// than `fields` is the suffix layout: those entries of `fields` are
    /// carried, not keyed on. Any other declaration is independent: every
    /// entry of `fields` is a key, and this list may repeat one of them.
    /// [`Self::keyed_fields`] reads the shape, and dependency checks read
    /// [`Self::dependency_fields`], which covers both layouts.
    ///
    /// A manifest stores its whole index section in one layout, selected by
    /// [`FLAG_INDEPENDENT_COVERING_FIELDS`](crate::feature_flags::FLAG_INDEPENDENT_COVERING_FIELDS).
    /// [`Self::from_manifest_proto`] and [`Self::to_manifest_proto`] convert
    /// between that layout and this shape. A transaction file always stores
    /// the suffix layout.
    pub covering_fields: Vec<i32>,

    /// Human readable index name
    pub name: String,

    /// The version of the dataset this index was last updated on
    ///
    /// This is set when the index is created (based on the version used to train the index)
    /// This is updated when the index is updated or remapped
    pub dataset_version: u64,

    /// The fragment ids this index covers.
    ///
    /// This may contain fragment ids that no longer exist in the dataset.
    ///
    /// If this is None, then this is unknown.
    pub fragment_bitmap: Option<RoaringBitmap>,

    /// Metadata specific to the index type
    ///
    /// This is an Option because older versions of Lance may not have this defined.  However, it should always
    /// be present in newer versions.
    pub index_details: Option<Arc<prost_types::Any>>,

    /// The index version.
    pub index_version: i32,

    /// Timestamp when the index was created
    ///
    /// This field is optional for backward compatibility. For existing indices created before
    /// this field was added, this will be None.
    ///
    /// An out-of-range value fails the conversion with [`Error::CorruptFile`] rather than defaulting.
    pub created_at: Option<DateTime<Utc>>,

    /// The base path index of the index files. Used when the index is imported or referred from another dataset.
    /// Lance uses it as key of the base_paths field in Manifest to determine the actual base path of the index files.
    pub base_id: Option<u32>,

    /// List of files and their sizes for this index segment.
    /// This enables skipping HEAD calls when opening indices and provides
    /// visibility into index storage size via describe_indices().
    /// This is None if the file sizes are unknown. This happens for indices created
    /// before this field was added.
    pub files: Option<Vec<IndexFile>>,

    /// The clustering definition this segment was built under, by
    /// `Manifest::clustering` id. Changes to the same segment keep it; a
    /// segment built from this one does not inherit it.
    pub clustering_id: Option<u32>,

    /// Arbitrary metadata attached to this segment, like
    /// `Manifest::table_metadata`. Changes to the same segment preserve every
    /// entry, including keys this build does not understand; new segments
    /// carry only what their creator sets.
    pub metadata: HashMap<String, String>,

    /// Fragment ids stored in this segment's files, mapped to committed
    /// fragment ids. Empty when the files already store committed ids.
    ///
    /// A reader translates each stored id once, before fragment-reuse
    /// translation. A missing id keeps its stored value. A row address keeps
    /// its row offset.
    pub local_fragment_aliases: BTreeMap<u32, u32>,
    /// The minor version of this segment's layout within `index_version`; 0
    /// when unrecorded. Written only to tables that set
    /// [`FLAG_INDEX_MINOR_VERSIONS`](crate::feature_flags::FLAG_INDEX_MINOR_VERSIONS).
    pub minor_version: u32,
}

/// Capabilities of an index details type inspected by table-layer maintenance
/// and feature flags without opening index files.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexDetailsCapabilities {
    /// Minimum `index_version` at which segments store physical row addresses
    /// instead of stable row IDs. `None` fails closed for address-domain checks.
    pub row_address_version: Option<i32>,
    /// Whether segments at or above `row_address_version` support eager remapping
    /// in place during compaction/rewrite.
    pub supports_eager_remap: bool,
}

static PLUGIN_CAPABILITIES_LOOKUP: OnceLock<fn(&str) -> Option<IndexDetailsCapabilities>> =
    OnceLock::new();

/// Register a capability resolver for index details types known to the plugin
/// registry without duplicating plugin lists in [`IndexDetailsType`].
#[doc(hidden)]
pub fn register_plugin_details_capabilities_lookup(
    lookup: fn(&str) -> Option<IndexDetailsCapabilities>,
) {
    let _ = PLUGIN_CAPABILITIES_LOOKUP.set(lookup);
}

fn plugin_details_capabilities(type_url: &str) -> Option<IndexDetailsCapabilities> {
    PLUGIN_CAPABILITIES_LOOKUP
        .get()
        .and_then(|lookup| lookup(type_url))
}

/// Built-in index details identities used by readers and rewrite operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexDetailsType {
    BTree,
    Bitmap,
    LabelList,
    NGram,
    RTree,
    MinHashLsh,
    Json,
    ZoneMap,
    BloomFilter,
    Fm,
    ListElement,
    Inverted,
    Vector,
}

impl IndexDetailsType {
    /// The type of the physical index, including the target of a JSON path index.
    pub fn backing_type(details: &prost_types::Any) -> Option<Self> {
        let kind = Self::from_url(&details.type_url)?;
        if kind != Self::Json {
            return Some(kind);
        }
        let target = JsonTargetFormat::decode(details.value.as_slice())
            .ok()?
            .target_details?;
        Self::from_url(&target.type_url)
    }

    /// Recognize the complete case-insensitive protobuf name, including
    /// explicitly supported historical spellings.
    pub fn from_url(type_url: &str) -> Option<Self> {
        use IndexDetailsType::*;

        Some(
            match index_details_type_name(type_url)?
                .to_ascii_lowercase()
                .as_str()
            {
                "lance.table.btreeindexdetails" | "lance.index.pb.btreeindexdetails" => BTree,
                "lance.table.bitmapindexdetails" | "lance.index.pb.bitmapindexdetails" => Bitmap,
                "lance.table.labellistindexdetails" | "lance.index.pb.labellistindexdetails" => {
                    LabelList
                }
                "lance.table.ngramindexdetails" | "lance.index.pb.ngramindexdetails" => NGram,
                "lance.index.pb.rtreeindexdetails" => RTree,
                "lance.index.pb.minhashlshindexdetails" => MinHashLsh,
                "lance.index.pb.jsonindexdetails" => Json,
                "lance.table.zonemapindexdetails" | "lance.index.pb.zonemapindexdetails" => ZoneMap,
                "lance.index.pb.bloomfilterindexdetails" => BloomFilter,
                "lance.index.pb.fmindexdetails" => Fm,
                "lance.index.pb.listelementindexdetails" => ListElement,
                "lance.table.invertedindexdetails" | "lance.index.pb.invertedindexdetails" => {
                    Inverted
                }
                "lance.table.vectorindexdetails"
                | "lance.index.vectorindexdetails"
                | "lance.index.pb.vectorindexdetails" => Vector,
                _ => return None,
            },
        )
    }

    /// The target version assumed by a legacy JSON wrapper for index types
    /// that migrated from row IDs to physical addresses.
    pub fn legacy_json_target_version(self) -> Option<u32> {
        match self {
            Self::BTree | Self::Bitmap | Self::NGram | Self::RTree => Some(0),
            Self::LabelList => Some(1),
            _ => None,
        }
    }

    fn row_address_version(self) -> Option<i32> {
        use IndexDetailsType::*;

        // These are the persisted format versions at which each index began
        // storing physical addresses. JSON's version reflects its target's domain.
        match self {
            ZoneMap | BloomFilter | Fm | ListElement => Some(0),
            BTree | Bitmap | NGram | RTree | MinHashLsh | Json => Some(1),
            LabelList => Some(2),
            // Inverted's versions 1-3 are posting-list format capability
            // bumps unrelated to domain; see
            // `lance_index::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION`.
            Inverted => Some(4),
            // Vector's versions 1-3 distinguished vector subtypes from one
            // another rather than tracking a domain; every subtype migrated at
            // once, so one threshold covers them all. See
            // `lance_index::VECTOR_ROW_ADDR_DOMAIN_VERSION`.
            Vector => Some(4),
        }
    }

    fn supports_eager_remap(self) -> bool {
        matches!(
            self,
            Self::BTree
                | Self::Bitmap
                | Self::Fm
                | Self::LabelList
                | Self::ListElement
                | Self::NGram
                | Self::RTree
                | Self::MinHashLsh
                | Self::Inverted
                | Self::Vector
        )
    }
}

fn details_capabilities(details: &prost_types::Any) -> Option<IndexDetailsCapabilities> {
    if let Some(kind) = IndexDetailsType::from_url(&details.type_url) {
        return Some(IndexDetailsCapabilities {
            row_address_version: kind.row_address_version(),
            supports_eager_remap: kind.supports_eager_remap(),
        });
    }
    plugin_details_capabilities(&details.type_url)
}

/// Extract the complete protobuf message name from an index details type URL.
pub fn index_details_type_name(type_url: &str) -> Option<&str> {
    let (_, name) = type_url.rsplit_once('/')?;
    (!name.is_empty() && !name.starts_with('.')).then_some(name)
}

fn is_same_details_type(left: &str, right: &str) -> bool {
    if left == right {
        return true;
    }
    if let Some(kind) = IndexDetailsType::from_url(left) {
        return IndexDetailsType::from_url(right) == Some(kind);
    }
    match (
        index_details_type_name(left),
        index_details_type_name(right),
    ) {
        (Some(left), Some(right)) => left.eq_ignore_ascii_case(right),
        _ => false,
    }
}

#[derive(Debug, PartialEq, Eq)]
enum RowIdDomain {
    StableIds,
    Addresses,
}

// The fields needed from lance.index.pb.JsonIndexDetails in protos/index.proto.
// lance-index depends on lance-table, so the transaction layer decodes only
// this wire projection of the registered message.
#[derive(prost::Message)]
struct JsonTargetFormat {
    #[prost(message, optional, tag = "2")]
    target_details: Option<prost_types::Any>,
    #[prost(uint32, optional, tag = "4")]
    target_index_version: Option<u32>,
}

fn row_id_domain(details: &prost_types::Any, mut version: i32) -> Option<RowIdDomain> {
    // Peel off v0 wrappers until the backing format supplies the domain.
    // Newer wrappers stamp the address domain in their own version.
    let mut target = None;
    loop {
        if version < 0 {
            return None;
        }
        let current = target.as_ref().unwrap_or(details);
        let kind = IndexDetailsType::from_url(&current.type_url);
        if kind != Some(IndexDetailsType::Json) || version != 0 {
            let caps = match kind {
                Some(kind) => IndexDetailsCapabilities {
                    row_address_version: kind.row_address_version(),
                    supports_eager_remap: kind.supports_eager_remap(),
                },
                None => plugin_details_capabilities(&current.type_url)?,
            };
            if kind.is_none() && caps.row_address_version.is_none() {
                return None;
            }
            return Some(
                if caps
                    .row_address_version
                    .is_some_and(|start| version >= start)
                {
                    RowIdDomain::Addresses
                } else {
                    RowIdDomain::StableIds
                },
            );
        }
        let decoded = JsonTargetFormat::decode(current.value.as_slice()).ok()?;
        let next = decoded.target_details?;
        let next_kind = IndexDetailsType::from_url(&next.type_url);
        if next_kind == Some(IndexDetailsType::Vector) {
            return None;
        }
        if next_kind.is_none() && plugin_details_capabilities(&next.type_url).is_none() {
            return None;
        }
        version = i32::try_from(
            decoded
                .target_index_version
                .or_else(|| next_kind.and_then(IndexDetailsType::legacy_json_target_version))
                .unwrap_or(0),
        )
        .ok()?;
        target = Some(next);
    }
}

/// True when an index segment with these details, persisted at `index_version`,
/// reports matches as physical row addresses rather than row ids.
///
/// See [`IndexMetadata::results_are_row_addrs`]. Exposed separately so a wrapper
/// index (e.g. JSON) can classify the target index it holds, which has details and
/// a version but no [`IndexMetadata`] of its own.
pub fn index_details_are_row_addrs(details: &prost_types::Any, index_version: i32) -> bool {
    details_capabilities(details)
        .and_then(|caps| caps.row_address_version)
        .is_some_and(|version| index_version >= version)
}

// lance-index depends on lance-table. Read just the binding in index.proto's
// CoarseRoutingIdentity so remapping also preserves unknown nested fields.
fn routing_uuid_offset(identity: &[u8], source: Uuid) -> Option<usize> {
    const SEGMENT_UUID: u32 = 1;
    const FINGERPRINT: u32 = 2;
    let mut remaining = identity;
    let mut uuid_offset = None;
    let mut has_digest = false;
    while !remaining.is_empty() {
        let (tag, wire) = decode_key(&mut remaining).ok()?;
        if !matches!(tag, SEGMENT_UUID | FINGERPRINT) {
            skip_field(wire, tag, &mut remaining, DecodeContext::default()).ok()?;
            continue;
        }
        if wire != WireType::LengthDelimited {
            return None;
        }
        let len = prost::decode_length_delimiter(&mut remaining).ok()?;
        let offset = identity.len() - remaining.len();
        let (bytes, rest) = remaining.split_at_checked(len)?;
        remaining = rest;
        match tag {
            SEGMENT_UUID if uuid_offset.is_none() && bytes == source.as_bytes() => {
                uuid_offset = Some(offset);
            }
            FINGERPRINT if !has_digest && len == 32 => has_digest = true,
            _ => return None,
        }
    }
    uuid_offset.filter(|_| has_digest)
}

impl IndexMetadata {
    /// Preserve the source details across a row-address remap. Only the UUID
    /// of a valid IVF routing identity changes. Stale or malformed identities
    /// are removed when the enclosing fields can be read. Missing details stay absent.
    ///
    /// ```
    /// # use lance_table::format::IndexMetadata;
    /// # fn example(source: &IndexMetadata) {
    /// assert_eq!(source.remapped_index_details(source.uuid), source.index_details);
    /// # }
    /// ```
    pub fn remapped_index_details(&self, new_id: Uuid) -> Option<Arc<prost_types::Any>> {
        const COARSE_ROUTING_IDENTITY: u32 = 10;
        let source = self.index_details.as_ref()?;
        if self.uuid == new_id
            || index_details_type_name(&source.type_url)
                != Some("lance.index.pb.VectorIndexDetails")
        {
            return Some(source.clone());
        }

        // Only a physical merge may replace the configuration. Keep opaque
        // details intact when their protobuf framing cannot be read.
        let mut remaining = source.value.as_slice();
        let mut identities = Vec::new();
        let mut binding = None;
        while !remaining.is_empty() {
            let start = source.value.len() - remaining.len();
            let Ok((tag, wire)) = decode_key(&mut remaining) else {
                return Some(source.clone());
            };
            if tag == COARSE_ROUTING_IDENTITY && wire == WireType::LengthDelimited {
                let Ok(len) = prost::decode_length_delimiter(&mut remaining) else {
                    return Some(source.clone());
                };
                let offset = source.value.len() - remaining.len();
                let Some((identity, rest)) = remaining.split_at_checked(len) else {
                    return Some(source.clone());
                };
                remaining = rest;
                binding = routing_uuid_offset(identity, self.uuid).map(|pos| offset + pos);
            } else if skip_field(wire, tag, &mut remaining, DecodeContext::default()).is_err() {
                return Some(source.clone());
            }
            // Include malformed wire types so they cannot survive a remap or
            // hide a duplicate binding alongside a valid identity.
            if tag == COARSE_ROUTING_IDENTITY {
                identities.push(start..source.value.len() - remaining.len());
            }
        }
        if identities.is_empty() {
            return Some(source.clone());
        }
        let mut value = Vec::with_capacity(source.value.len());
        if let Some(offset) = binding.filter(|_| identities.len() == 1) {
            value.extend_from_slice(&source.value);
            value[offset..offset + 16].copy_from_slice(new_id.as_bytes());
        } else {
            // Never make a stale binding valid by adopting its UUID.
            let mut start = 0;
            for range in identities {
                value.extend_from_slice(&source.value[start..range.start]);
                start = range.end;
            }
            value.extend_from_slice(&source.value[start..]);
        }
        Some(Arc::new(prost_types::Any {
            type_url: source.type_url.clone(),
            value,
        }))
    }

    /// Returns the run-optimized serialized size of this fragment bitmap.
    ///
    /// Fragment bitmaps are run-optimized before they are persisted. This method
    /// applies the same optimization without serializing or exporting the
    /// bitmap itself. The bitmap can be a query-time derived view, so this size
    /// need not match the original manifest bytes.
    pub fn fragment_bitmap_serialized_size(&self) -> Option<usize> {
        let mut bitmap = self.fragment_bitmap.clone()?;
        bitmap.optimize();
        Some(bitmap.serialized_size())
    }

    pub fn effective_fragment_bitmap(
        &self,
        existing_fragments: &RoaringBitmap,
    ) -> Option<RoaringBitmap> {
        let fragment_bitmap = self.fragment_bitmap.as_ref()?;
        Some(fragment_bitmap & existing_fragments)
    }

    /// Returns a map of relative file paths to their sizes.
    /// Returns an empty map if file information is not available.
    pub fn file_size_map(&self) -> HashMap<String, u64> {
        self.files
            .as_ref()
            .map(|files| {
                files
                    .iter()
                    .map(|f| (f.path.clone(), f.size_bytes))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Returns a map of relative file paths to their persisted Lance file
    /// metadata tail size hints (bytes from schema/global-buffers start to EOF).
    pub fn file_metadata_size_map(&self) -> HashMap<String, u64> {
        self.files
            .as_ref()
            .map(|files| {
                files
                    .iter()
                    .filter_map(|f| {
                        f.file_metadata_size_bytes
                            .map(|meta_size| (f.path.clone(), meta_size.get()))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Returns the total size of all files in this index segment in bytes.
    /// Returns None if file information is not available.
    pub fn total_size_bytes(&self) -> Option<u64> {
        self.files
            .as_ref()
            .map(|files| files.iter().map(|f| f.size_bytes).sum())
    }

    /// Returns the set of fragments which are part of the fragment bitmap
    /// but no longer in the dataset.
    pub fn deleted_fragment_bitmap(
        &self,
        existing_fragments: &RoaringBitmap,
    ) -> Option<RoaringBitmap> {
        let fragment_bitmap = self.fragment_bitmap.as_ref()?;
        Some(fragment_bitmap - existing_fragments)
    }

    /// True when the index reports matches as physical row addresses rather than row ids
    /// (`ScalarIndex::results_are_row_addresses`).
    ///
    /// Such an index cannot follow its data through a rewrite the way a row-id-domain
    /// index can: the addresses it stores name fragments and offsets, which a rewrite
    /// invalidates. A type whose index supports remap (BTree) can still be rewritten in
    /// place; a type that cannot (e.g. ZoneMap or BloomFilter) instead loses coverage of the
    /// rewritten fragments until it is rebuilt, or is kept in step through the fragment
    /// reuse index's read-time translation.
    ///
    /// Currently this is a rather short list.  We will soon be migrating the remaining
    /// row-id-domain indexes to use row addresses.  At that point this list will grow and
    /// likely turn from an allow-list into a block-list.
    /// A false result does not prove that an unrecognized plugin stores stable row IDs.
    pub fn results_are_row_addrs(&self) -> bool {
        self.index_details
            .as_ref()
            .is_some_and(|details| index_details_are_row_addrs(details, self.index_version))
    }

    /// Whether the metadata proves that stored identifiers survive a physical
    /// row rewrite without remapping. Unknown plugin types must lose coverage
    /// of rewritten rows instead of being assumed to store stable row IDs.
    /// Missing details retain the historical native-index behavior.
    pub fn can_follow_stable_row_ids(&self) -> bool {
        let Some(details) = &self.index_details else {
            return true;
        };
        row_id_domain(details, self.index_version) == Some(RowIdDomain::StableIds)
    }

    /// Whether this is an inverted or vector segment that stores row addresses.
    /// v15 treats these two types as storing row ids at every version.
    pub(crate) fn is_row_addr_inverted_or_vector(&self) -> bool {
        self.results_are_row_addrs()
            && self.index_details.as_ref().is_some_and(|details| {
                matches!(
                    IndexDetailsType::from_url(&details.type_url),
                    Some(IndexDetailsType::Inverted | IndexDetailsType::Vector)
                )
            })
    }

    /// Whether this segment carries a second copy of its physical fragment
    /// membership in the manifest. Only the v4 covering FTS layout uses it.
    pub(crate) fn stores_fts_fragment_membership(&self) -> bool {
        self.index_version == 4
            && !self.covering_fields.is_empty()
            && self.index_details.as_ref().is_some_and(|details| {
                IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::Inverted)
            })
    }

    /// Whether a stable-row-ID reader must verify this legacy JSON segment's
    /// bitmap against its backing index. Older writers could transfer its
    /// coverage as if the wrapper stored stable IDs.
    pub fn legacy_json_coverage_requires_verification(&self) -> bool {
        self.index_version == 0
            && self.index_details.as_ref().is_some_and(|details| {
                IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::Json)
                    && !self.can_follow_stable_row_ids()
            })
    }

    /// Whether a stable-row-ID reader must verify this ZoneMap (v0, legacy) or
    /// BloomFilter (v0, current) segment's bitmap against its index file. Lance
    /// releases before 11.0.0 could extend or rewrite `fragment_bitmap` on updates
    /// and eager compactions without writing matching zones.
    pub fn zone_coverage_requires_verification(&self) -> bool {
        self.index_version == 0
            && self
                .fragment_bitmap
                .as_ref()
                .is_some_and(|bitmap| !bitmap.is_empty())
            && self.index_details.as_ref().is_some_and(|details| {
                matches!(
                    IndexDetailsType::from_url(&details.type_url),
                    Some(IndexDetailsType::ZoneMap | IndexDetailsType::BloomFilter)
                )
            })
    }

    /// True when this index both stores row addresses ([`Self::results_are_row_addrs`])
    /// and its type actively supports being remapped in place onto a rewrite's new
    /// fragments, rather than just losing coverage of them until rebuilt.
    ///
    /// BTree, Bitmap, FMIndex, LabelList, ListElement, NGram, RTree, MinHash LSH,
    /// Inverted and the vector indexes support eager remapping in their
    /// address-domain formats (`ScalarIndexPlugin::can_remap`,
    /// `VectorIndex::remap`). This gate recognizes those formats without
    /// opening index files. A JSON segment at version 1 can also remap when
    /// it wraps a version 1 BTree or Bitmap.
    pub fn supports_eager_remap(&self) -> bool {
        let Some(details) = &self.index_details else {
            return false;
        };
        if IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::Json) {
            // Older wrappers can carry stale coverage even when the target
            // stores row addresses. Admit only the verified wrapper and target
            // layouts, with an explicit target version.
            if self.index_version != 1 {
                return false;
            }
            let Ok(JsonTargetFormat {
                target_details: Some(target),
                target_index_version: Some(1),
            }) = JsonTargetFormat::decode(details.value.as_slice())
            else {
                return false;
            };
            return matches!(
                IndexDetailsType::from_url(&target.type_url),
                Some(IndexDetailsType::BTree | IndexDetailsType::Bitmap)
            );
        }
        details_capabilities(details).is_some_and(|caps| {
            caps.supports_eager_remap
                && caps
                    .row_address_version
                    .is_some_and(|version| self.index_version >= version)
        })
    }

    /// The prefix of [`Self::fields`] this index is keyed on, with the carried
    /// columns of [`Self::covering_fields`] removed when they use the suffix
    /// layout. Under the independent layout this is all of `fields`.
    ///
    /// This is a metadata declaration and can still contain additional plugin
    /// dependencies. Query input routing resolves those through the plugin;
    /// [`Self::dependency_fields`] answers what invalidates the index without
    /// loading a plugin. Empty for a system index that declares no fields.
    pub fn keyed_fields(&self) -> &[i32] {
        Self::keyed_fields_of(&self.fields, &self.covering_fields)
    }

    /// [`Self::keyed_fields`] for a field list and covering declaration held
    /// outside an `IndexMetadata`.
    ///
    /// ```
    /// use lance_table::format::IndexMetadata;
    ///
    /// assert_eq!(IndexMetadata::keyed_fields_of(&[7, 11], &[11]), &[7]);
    /// assert_eq!(IndexMetadata::keyed_fields_of(&[7], &[7, 11]), &[7]);
    /// assert_eq!(IndexMetadata::keyed_fields_of(&[7, 11], &[7]), &[7, 11]);
    /// ```
    pub fn keyed_fields_of<'a>(fields: &'a [i32], covering_fields: &[i32]) -> &'a [i32] {
        &fields[..suffix_layout_key_count(fields, covering_fields).unwrap_or(fields.len())]
    }

    /// Whether only [`CoveringContract::Independent`] can store this entry,
    /// because its carried fields are not a shorter trailing slice of
    /// [`Self::fields`].
    pub fn requires_independent_contract(&self) -> bool {
        !self.covering_fields.is_empty()
            && suffix_layout_key_count(&self.fields, &self.covering_fields).is_none()
    }

    /// The single column this index is keyed on, or `None` when it is keyed on
    /// several fields or on none at all. A plugin may declare additional
    /// dependencies, so `None` alone does not establish composite query inputs.
    ///
    /// Most selection paths are only defined for one keyed column, so they can
    /// compare this against the column they are resolving.
    pub fn keyed_field(&self) -> Option<i32> {
        match self.keyed_fields() {
            [only] => Some(*only),
            _ => None,
        }
    }

    /// Whether `other` is keyed on the same fields and carries the same
    /// fields, whichever layout each entry uses.
    ///
    /// ```
    /// use lance_table::format::IndexMetadata;
    ///
    /// let entry = |fields: Vec<i32>, covering_fields: Vec<i32>| IndexMetadata {
    ///     uuid: uuid::Uuid::new_v4(),
    ///     name: "idx".to_string(),
    ///     fields,
    ///     covering_fields,
    ///     dataset_version: 1,
    ///     fragment_bitmap: None,
    ///     index_details: None,
    ///     index_version: 0,
    ///     created_at: None,
    ///     base_id: None,
    ///     files: None,
    ///     clustering_id: None,
    ///     metadata: Default::default(),
    ///     local_fragment_aliases: Default::default(),
    ///     minor_version: 0,
    /// };
    /// assert!(entry(vec![7, 11], vec![11]).declares_same_fields(&entry(vec![7], vec![11])));
    /// assert!(!entry(vec![7], vec![11]).declares_same_fields(&entry(vec![7], vec![13])));
    /// ```
    pub fn declares_same_fields(&self, other: &Self) -> bool {
        self.keyed_fields() == other.keyed_fields() && self.covering_fields == other.covering_fields
    }

    /// Whether `other` holds the same type of index as `self`.
    ///
    /// Compare types with this and not by type URL. Some releases wrote the
    /// details of one built-in type under another protobuf package: 0.36 wrote
    /// `lance.index.pb.BTreeIndexDetails` where others write
    /// `lance.table.BTreeIndexDetails`. An index can have segments of both.
    ///
    /// Segments without details only match each other.
    pub fn declares_same_type(&self, other: &Self) -> bool {
        match (&self.index_details, &other.index_details) {
            (Some(left), Some(right)) => is_same_details_type(&left.type_url, &right.type_url),
            (None, None) => true,
            _ => false,
        }
    }

    /// Every field whose change can leave this index stale: [`Self::fields`],
    /// then each of [`Self::covering_fields`] that `fields` does not list,
    /// once.
    ///
    /// The suffix contract repeats every carried column in `fields`, and then
    /// this borrows `fields`. A declaration whose `fields` holds only keyed
    /// columns lists the carried ones in `covering_fields` alone, so a
    /// dependency check that reads `fields` would miss them.
    ///
    /// ```
    /// use lance_table::format::IndexMetadata;
    ///
    /// let mut index = IndexMetadata {
    ///     uuid: uuid::Uuid::new_v4(),
    ///     name: "vector_idx".to_string(),
    ///     fields: vec![0, 1],
    ///     covering_fields: vec![1],
    ///     dataset_version: 1,
    ///     fragment_bitmap: None,
    ///     index_details: None,
    ///     index_version: 0,
    ///     created_at: None,
    ///     base_id: None,
    ///     files: None,
    ///     clustering_id: None,
    ///     metadata: Default::default(),
    ///     local_fragment_aliases: Default::default(),
    ///     minor_version: 0,
    /// };
    /// assert_eq!(index.dependency_fields().as_ref(), &[0, 1]);
    ///
    /// index.fields = vec![0];
    /// assert_eq!(index.dependency_fields().as_ref(), &[0, 1]);
    /// ```
    pub fn dependency_fields(&self) -> Cow<'_, [i32]> {
        if self
            .covering_fields
            .iter()
            .all(|field| self.fields.contains(field))
        {
            return Cow::Borrowed(&self.fields);
        }
        let mut fields = self.fields.clone();
        for field in &self.covering_fields {
            if !fields.contains(field) {
                fields.push(*field);
            }
        }
        Cow::Owned(fields)
    }

    /// Check the rules a covering declaration obeys in either layout.
    ///
    /// No carried column may repeat, and a covered index must be keyed on at
    /// least one field. An empty declaration is always valid, which is what
    /// keeps the system indices -- `mem_wal` and `frag_reuse`, both of which
    /// commit no fields at all -- passing this check. Whether the shape is
    /// stored as the suffix layout or the independent one is checked where a
    /// manifest is decoded or encoded, which knows the manifest's contract.
    pub fn validate_covering_fields(&self) -> Result<()> {
        if self.covering_fields.is_empty() {
            return Ok(());
        }
        self.validate_no_repeated_covering_field()?;
        if self.fields.is_empty() {
            return Err(Error::invalid_input(format!(
                "index '{}' declares covering fields {:?} but no fields; \
                 at least one field must remain indexed",
                self.name, self.covering_fields,
            )));
        }
        Ok(())
    }

    fn validate_no_repeated_covering_field(&self) -> Result<()> {
        let mut seen = HashSet::with_capacity(self.covering_fields.len());
        if let Some(duplicate) = self.covering_fields.iter().find(|f| !seen.insert(**f)) {
            return Err(Error::invalid_input(format!(
                "index '{}' declares covering field {} more than once in {:?}",
                self.name, duplicate, self.covering_fields,
            )));
        }
        Ok(())
    }

    /// Check the covering declaration against [`Self::fields`] under
    /// [`CoveringContract::Suffix`].
    ///
    /// Carried columns must be a suffix of `fields` and must not consume all of
    /// it, so `fields[0]` is always a column the index is keyed on.
    ///
    /// The rules are checked from most to least specific, because one bad
    /// declaration usually trips several: an id that is not a field at all is
    /// reported ahead of the length and ordering rules, which would otherwise
    /// name a consequence instead of the cause.
    fn validate_suffix_contract(&self) -> Result<()> {
        if self.covering_fields.is_empty() {
            return Ok(());
        }

        let missing: Vec<i32> = self
            .covering_fields
            .iter()
            .copied()
            .filter(|f| !self.fields.contains(f))
            .collect();
        if !missing.is_empty() {
            return Err(Error::invalid_input(format!(
                "index '{}' declares covering fields {:?} but {:?} are not \
                 among its fields {:?}",
                self.name, self.covering_fields, missing, self.fields,
            )));
        }

        // A column carried twice would be projected twice. The suffix check
        // below cannot stand in for this, because `fields` may repeat the id in
        // the same positions -- `fields = [7, 11, 11]` has `[11, 11]` as a
        // genuine tail.
        self.validate_no_repeated_covering_field()?;

        if self.covering_fields.len() >= self.fields.len() {
            return Err(Error::invalid_input(format!(
                "index '{}' declares covering fields {:?} but its fields are {:?}; \
                 at least one field must remain indexed",
                self.name, self.covering_fields, self.fields,
            )));
        }

        let suffix_start = self.fields.len() - self.covering_fields.len();
        if self.fields[suffix_start..] != self.covering_fields[..] {
            return Err(Error::invalid_input(format!(
                "index '{}' declares covering fields {:?} which are not the trailing \
                 entries of {:?}; covering fields must come last",
                self.name, self.covering_fields, self.fields,
            )));
        }

        Ok(())
    }

    /// Decode one entry of a manifest's index section under the manifest's
    /// [`CoveringContract`].
    ///
    /// Under [`CoveringContract::Suffix`] the carried fields must be the
    /// trailing entries of `fields`. Under [`CoveringContract::Independent`]
    /// an entry whose carried fields happen to end its key list gets them
    /// appended, so its in-memory shape keeps the same keys.
    pub fn from_manifest_proto(
        proto: pb::IndexMetadata,
        contract: CoveringContract,
    ) -> Result<Self> {
        let mut metadata = Self::decode(proto)?;
        match contract {
            // A manifest that fails this was written by something that did not
            // follow the format contract; refuse it rather than read it as an
            // independent declaration with different keys.
            CoveringContract::Suffix => metadata.validate_suffix_contract()?,
            CoveringContract::Independent => {
                metadata.validate_covering_fields()?;
                metadata.restore_suffix_layout();
            }
        }
        if metadata.stores_fts_fragment_membership() {
            let recorded = metadata.metadata.remove(FTS_V4_INDEXED_FRAGMENTS);
            if let Some(claimed) = &mut metadata.fragment_bitmap {
                // Keep withdrawals made by any writer. Fragments added by a
                // writer unaware of v4 must go through the residual scan.
                let indexed = recorded
                    .and_then(|value| hex::decode(value).ok())
                    .and_then(|bytes| RoaringBitmap::deserialize_from(bytes.as_slice()).ok());
                if let Some(indexed) = indexed {
                    *claimed &= indexed;
                } else {
                    claimed.clear();
                }
            }
        }
        Ok(metadata)
    }

    /// The shape this entry has once a manifest written under `contract`
    /// stores it and a reader decodes it again.
    ///
    /// A commit caches its index list in this shape, so the session that wrote
    /// a manifest reads the same entries a fresh reader would. The caller must
    /// exclude timestamps outside the manifest decoder's unsigned millisecond
    /// domain before caching the listing; the cache keeps the writer's
    /// sub-millisecond precision, which callers that report persisted metadata
    /// must narrow themselves.
    pub fn into_stored_shape(mut self, contract: CoveringContract) -> Self {
        if self.stores_fts_fragment_membership() {
            self.metadata.remove(FTS_V4_INDEXED_FRAGMENTS);
        }
        self.files = self.files.filter(|files| !files.is_empty());
        if contract == CoveringContract::Independent {
            if let Some(key_count) = suffix_layout_key_count(&self.fields, &self.covering_fields) {
                self.fields.truncate(key_count);
            }
            self.restore_suffix_layout();
        }
        self
    }

    /// Under the independent contract, an entry whose carried fields happen to
    /// end its key list would read as the suffix layout with fewer keys, so its
    /// carried fields are appended to keep its keys.
    fn restore_suffix_layout(&mut self) {
        if suffix_layout_key_count(&self.fields, &self.covering_fields).is_some() {
            self.fields.extend_from_slice(&self.covering_fields);
        }
    }

    /// Encode this entry for a manifest's index section under `contract`.
    ///
    /// Under [`CoveringContract::Independent`] an entry in the suffix layout
    /// drops its carried suffix from `fields`, the normalization the format
    /// requires of every entry once the flag is set. Under
    /// [`CoveringContract::Suffix`] an entry only the independent layout can
    /// store is refused.
    pub fn to_manifest_proto(&self, contract: CoveringContract) -> Result<pb::IndexMetadata> {
        let suffix_key_count = match contract {
            CoveringContract::Suffix => {
                self.validate_suffix_contract()?;
                None
            }
            CoveringContract::Independent => {
                self.validate_covering_fields()?;
                suffix_layout_key_count(&self.fields, &self.covering_fields)
            }
        };
        let mut proto = pb::IndexMetadata::from(self);
        if self.stores_fts_fragment_membership() {
            proto.metadata.insert(
                FTS_V4_INDEXED_FRAGMENTS.into(),
                hex::encode(&proto.fragment_bitmap),
            );
        }
        if let Some(key_count) = suffix_key_count {
            proto.fields.truncate(key_count);
        }
        Ok(proto)
    }

    /// Encode this entry for a transaction file, in the suffix layout: `fields`
    /// lists the keys, then the carried fields.
    ///
    /// A transaction file records no covering contract, so it uses the layout
    /// every released reader decodes. [`Self::from_transaction_proto`] reads the
    /// entry back with the same keys and carried fields.
    pub(crate) fn to_transaction_proto(&self) -> Result<pb::IndexMetadata> {
        self.validate_covering_fields()?;
        let mut proto = pb::IndexMetadata::from(self);
        proto.fields = [self.keyed_fields(), &self.covering_fields].concat();
        Ok(proto)
    }

    /// Decode one entry of a transaction file, which holds only the suffix
    /// layout. An entry in any other shape is refused rather than read as
    /// keys-only.
    pub(crate) fn from_transaction_proto(proto: pb::IndexMetadata) -> Result<Self> {
        let metadata = Self::decode(proto)?;
        metadata.validate_suffix_contract()?;
        Ok(metadata)
    }
}

/// How many leading entries of `fields` are keys under the suffix layout, or
/// `None` when `covering_fields` is not a shorter trailing slice of `fields`
/// and so can only be read as independent.
fn suffix_layout_key_count(fields: &[i32], covering_fields: &[i32]) -> Option<usize> {
    let key_count = fields.len().checked_sub(covering_fields.len())?;
    (key_count > 0 && fields.ends_with(covering_fields)).then_some(key_count)
}

impl DeepSizeOf for IndexMetadata {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.uuid.as_bytes().deep_size_of_children(context)
            + self.fields.deep_size_of_children(context)
            + self.covering_fields.deep_size_of_children(context)
            + self.name.deep_size_of_children(context)
            + self.dataset_version.deep_size_of_children(context)
            + self
                .fragment_bitmap
                .as_ref()
                .map(|fragment_bitmap| fragment_bitmap.serialized_size())
                .unwrap_or(0)
            + self.files.deep_size_of_children(context)
            + self
                .index_details
                .as_ref()
                .map(|details| {
                    if context.mark_seen(Arc::as_ptr(details) as usize) {
                        std::mem::size_of::<prost_types::Any>()
                            + details.type_url.capacity()
                            + details.value.capacity()
                    } else {
                        0
                    }
                })
                .unwrap_or(0)
            + self.metadata.deep_size_of_children(context)
            + self.local_fragment_aliases.deep_size_of_children(context)
    }
}

/// Decodes an entry outside a manifest or a transaction file, such as a cache
/// entry, and reads its shape as [`IndexMetadata::covering_fields`] describes.
/// Manifest entries go through [`IndexMetadata::from_manifest_proto`], and
/// transaction entries through `IndexMetadata::from_transaction_proto`.
impl TryFrom<pb::IndexMetadata> for IndexMetadata {
    type Error = Error;

    fn try_from(proto: pb::IndexMetadata) -> Result<Self> {
        let metadata = Self::decode(proto)?;
        metadata.validate_covering_fields()?;
        Ok(metadata)
    }
}

impl IndexMetadata {
    fn decode(proto: pb::IndexMetadata) -> Result<Self> {
        let fragment_bitmap = if proto.fragment_bitmap.is_empty() {
            None
        } else {
            Some(RoaringBitmap::deserialize_from(
                &mut proto.fragment_bitmap.as_slice(),
            )?)
        };

        let files = if proto.files.is_empty() {
            None
        } else {
            Some(
                proto
                    .files
                    .into_iter()
                    .map(|f| IndexFile {
                        path: f.path,
                        size_bytes: f.size_bytes,
                        file_metadata_size_bytes: NonZero::new(f.file_metadata_size_bytes),
                    })
                    .collect(),
            )
        };

        let out_of_range = |ts: u64| {
            Error::corrupt_file_named(
                "index metadata",
                format!(
                    "index {} created_at timestamp out of range: {ts}",
                    proto.name
                ),
            )
        };
        let created_at = proto
            .created_at
            .map(|ts| {
                DateTime::from_timestamp_millis(i64::try_from(ts).map_err(|_| out_of_range(ts))?)
                    .ok_or_else(|| out_of_range(ts))
            })
            .transpose()?;
        let local_fragment_aliases =
            decode_local_fragment_aliases(&proto.name, proto.local_fragment_aliases)?;

        // Zero means the segment needs nothing beyond its details type and
        // index version. Refusing a nonzero word here rather than dropping it
        // keeps this build from rewriting the segment without its declared
        // requirements, should one reach it past the manifest-level fence.
        if proto.index_feature_flags != 0 {
            return Err(Error::not_supported(format!(
                "index segment declares index feature flags {:#x}, which this build does not \
                 check yet",
                proto.index_feature_flags
            )));
        }

        Ok(Self {
            uuid: proto.uuid.as_ref().map(Uuid::try_from).ok_or_else(|| {
                Error::invalid_input("uuid field does not exist in Index metadata".to_string())
            })??,
            name: proto.name,
            fields: proto.fields,
            covering_fields: proto.covering_fields,
            dataset_version: proto.dataset_version,
            fragment_bitmap,
            index_details: proto.index_details.map(Arc::new),
            index_version: proto.index_version.unwrap_or_default(),
            created_at,
            base_id: proto.base_id,
            files,
            clustering_id: proto.clustering_id,
            metadata: proto.metadata,
            local_fragment_aliases,
            minor_version: proto.minor_version.unwrap_or_default(),
        })
    }
}

impl IndexMetadata {
    /// Validate stage-independent invariants of `local_fragment_aliases`.
    ///
    /// Does not cross-check against `fragment_bitmap` because V0 fragment reuse
    /// updates `fragment_bitmap` to post-compaction fragment ids while
    /// preserving `local_fragment_aliases`. Ensuring no unmapped stored
    /// fragment id collides with a mapped destination is a writer invariant.
    pub fn validate_local_fragment_aliases(&self) -> Result<()> {
        validate_local_fragment_aliases_entries(
            &self.name,
            self.local_fragment_aliases.iter().map(|(&s, &c)| (s, c)),
        )
    }

    pub fn validate_local_fragment_aliases_for_manifest(
        &self,
        uses_stable_row_ids: bool,
    ) -> Result<()> {
        self.validate_local_fragment_aliases()?;
        if uses_stable_row_ids
            && !self.local_fragment_aliases.is_empty()
            && !self.results_are_row_addrs()
        {
            return Err(Error::invalid_input(format!(
                "Index '{}' stores stable row ids and cannot carry local fragment aliases",
                self.name
            )));
        }
        Ok(())
    }
}

fn validate_local_fragment_aliases_entries(
    name: &str,
    entries: impl IntoIterator<Item = (u32, u32)>,
) -> Result<()> {
    let mut committed_ids = BTreeSet::new();
    for (stored, committed) in entries {
        if stored == RowAddress::TOMBSTONE_FRAG || committed == RowAddress::TOMBSTONE_FRAG {
            return Err(Error::corrupt_file_named(
                "index metadata",
                format!(
                    "index {name} maps fragment {stored} to {committed}, and {} is reserved",
                    RowAddress::TOMBSTONE_FRAG
                ),
            ));
        }
        if !committed_ids.insert(committed) {
            return Err(Error::corrupt_file_named(
                "index metadata",
                format!(
                    "index {name} maps more than one stored fragment id to committed fragment {committed}"
                ),
            ));
        }
    }
    Ok(())
}

/// Decode and validate stage-independent alias invariants.
fn decode_local_fragment_aliases(
    name: &str,
    aliases: HashMap<u32, u32>,
) -> Result<BTreeMap<u32, u32>> {
    if aliases.is_empty() {
        return Ok(BTreeMap::new());
    }
    validate_local_fragment_aliases_entries(name, aliases.iter().map(|(&s, &c)| (s, c)))?;
    Ok(aliases.into_iter().collect())
}

impl From<&IndexMetadata> for pb::IndexMetadata {
    fn from(idx: &IndexMetadata) -> Self {
        let mut fragment_bitmap = Vec::new();
        if let Some(bitmap) = &idx.fragment_bitmap {
            // Fragment ids are allocated monotonically, so index coverage is
            // highly contiguous. Run containers are part of the standard
            // roaring serialization format, so converting eligible containers
            // to runs before writing shrinks the bitmap from O(fragments) to
            // O(runs) bytes.
            let mut bitmap = bitmap.clone();
            bitmap.optimize();
            if let Err(e) = bitmap.serialize_into(&mut fragment_bitmap) {
                // In theory, this should never error. But if we do, just
                // recover gracefully.
                log::error!("Failed to serialize fragment bitmap: {}", e);
                fragment_bitmap.clear();
            }
        }

        let files = idx
            .files
            .as_ref()
            .map(|files| {
                files
                    .iter()
                    .map(|f| pb::IndexFile {
                        path: f.path.clone(),
                        size_bytes: f.size_bytes,
                        file_metadata_size_bytes: f
                            .file_metadata_size_bytes
                            .map_or(0, NonZero::get),
                    })
                    .collect()
            })
            .unwrap_or_default();

        Self {
            uuid: Some((&idx.uuid).into()),
            name: idx.name.clone(),
            fields: idx.fields.clone(),
            covering_fields: idx.covering_fields.clone(),
            dataset_version: idx.dataset_version,
            fragment_bitmap,
            index_details: idx
                .index_details
                .as_ref()
                .map(|details| details.as_ref().clone()),
            index_version: Some(idx.index_version),
            clustering_id: idx.clustering_id,
            metadata: idx.metadata.clone(),
            created_at: idx.created_at.map(|dt| dt.timestamp_millis() as u64),
            base_id: idx.base_id,
            files,
            local_fragment_aliases: idx.local_fragment_aliases.clone().into_iter().collect(),
            // No segment this build produces declares requirements, and
            // `from_manifest_proto` refuses one that does.
            index_feature_flags: 0,
            minor_version: (idx.minor_version != 0).then_some(idx.minor_version),
        }
    }
}

/// Returns a [`CacheCodec`](lance_core::cache::CacheCodec) for `Vec<IndexMetadata>`.
///
/// Uses `pb::IndexSection` (which wraps `repeated IndexMetadata`) as the wire
/// format, reusing the existing `TryFrom`/`From` conversions.
///
/// Uses [`CacheCodec::new`](lance_core::cache::CacheCodec::new) because the
/// orphan rule prevents `impl CacheCodecImpl for Vec<IndexMetadata>`.
type ArcAny = Arc<dyn std::any::Any + Send + Sync>;

/// Stable type identifier for the `Vec<IndexMetadata>` cache entry.
const INDEX_METADATA_TYPE_ID: &str = "lance.table.IndexMetadataList";
/// Body schema version written by this build.
const INDEX_METADATA_VERSION: u32 = 1;

fn serialize_index_metadata(
    any: &ArcAny,
    writer: &mut CacheEntryWriter<'_>,
) -> lance_core::Result<()> {
    let vec = any
        .downcast_ref::<Vec<IndexMetadata>>()
        .expect("index_metadata_codec: wrong type (this is a bug in the cache layer)");
    let section = pb::IndexSection {
        indices: vec.iter().map(pb::IndexMetadata::from).collect(),
    };
    writer.write_header(&section)
}

fn deserialize_index_metadata(reader: &mut CacheEntryReader<'_>) -> lance_core::Result<ArcAny> {
    let section: pb::IndexSection = reader.read_header()?;
    let indices: Vec<IndexMetadata> = section
        .indices
        .into_iter()
        .map(IndexMetadata::try_from)
        .collect::<lance_core::Result<_>>()?;
    Ok(Arc::new(indices))
}

pub fn index_metadata_codec() -> lance_core::cache::CacheCodec {
    lance_core::cache::CacheCodec::new(
        INDEX_METADATA_TYPE_ID,
        INDEX_METADATA_VERSION,
        serialize_index_metadata,
        deserialize_index_metadata,
    )
}

/// List all files in an index directory with their sizes.
///
/// Returns a list of `IndexFile` structs containing relative paths and sizes.
/// This is used to capture file metadata after index creation/modification.
pub async fn list_index_files_with_sizes(
    storage: &Storage,
    index_dir: &Path,
) -> Result<Vec<IndexFile>> {
    let mut files = Vec::new();
    let mut stream = storage.list(Some(index_dir));
    while let Some(meta) = stream.next().await {
        let meta = meta?;
        // Get relative path by stripping the index_dir prefix
        let relative_path = meta
            .location
            .as_ref()
            .strip_prefix(index_dir.as_ref())
            .map(|s| s.trim_start_matches('/').to_string())
            .unwrap_or_else(|| meta.location.filename().unwrap_or("").to_string());
        files.push(IndexFile {
            path: relative_path,
            size_bytes: meta.size,
            file_metadata_size_bytes: None,
        });
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;
    use std::collections::HashMap;

    #[test]
    fn test_local_fragment_aliases_allow_non_transitive_maps_and_reject_collisions() {
        let non_transitive =
            decode_local_fragment_aliases("idx", HashMap::from([(17, 42), (42, 43)])).unwrap();
        assert_eq!(non_transitive, BTreeMap::from([(17, 42), (42, 43)]));

        let error =
            decode_local_fragment_aliases("idx", HashMap::from([(1, 2), (3, 2)])).unwrap_err();
        assert!(error.to_string().contains("more than one"), "{error}");

        let error =
            decode_local_fragment_aliases("idx", HashMap::from([(1, RowAddress::TOMBSTONE_FRAG)]))
                .unwrap_err();
        assert!(error.to_string().contains("reserved"), "{error}");

        let error =
            decode_local_fragment_aliases("idx", HashMap::from([(RowAddress::TOMBSTONE_FRAG, 1)]))
                .unwrap_err();
        assert!(error.to_string().contains("reserved"), "{error}");
    }

    /// Provider metadata is heap-allocated and feeds bounded caches, so it has
    /// to be in the deep size. Compares two entries rather than asserting
    /// allocator byte counts, which would be brittle.
    #[test]
    fn provider_metadata_counts_towards_the_deep_size() {
        use lance_core::deepsize::DeepSizeOf;

        let bare = crate::transaction::test_support::sample_index_metadata("idx");
        let mut carrying = bare.clone();
        carrying.metadata = HashMap::from([(
            "org.example.cluster.bucket".to_string(),
            "a reasonably long provider value".to_string(),
        )]);

        assert!(
            carrying.deep_size_of() > bare.deep_size_of(),
            "metadata must contribute: bare={} carrying={}",
            bare.deep_size_of(),
            carrying.deep_size_of()
        );
    }

    #[test]
    fn v4_covering_fts_intersects_manifest_coverage_before_republishing() {
        let contract = CoveringContract::Independent;
        let mut built = index_metadata_with(vec![0], vec![1]);
        built.index_details = Some(Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/lance.table.InvertedIndexDetails".into(),
            value: vec![],
        }));
        built.index_version = 4;
        built.fragment_bitmap = Some([1, 9].into_iter().collect());
        let written = built.to_manifest_proto(contract).unwrap();
        assert_eq!(
            IndexMetadata::from_manifest_proto(written.clone(), contract).unwrap(),
            built.clone().into_stored_shape(contract)
        );

        // v15 withdrew 1 and claimed 5, a hole below the largest indexed ID.
        let mut rewritten = built.clone();
        rewritten.fragment_bitmap = Some([5, 9].into_iter().collect());
        let mut old_writer = written;
        old_writer.fragment_bitmap = pb::IndexMetadata::from(&rewritten).fragment_bitmap;
        let narrowed = IndexMetadata::from_manifest_proto(old_writer.clone(), contract).unwrap();
        assert_eq!(narrowed.fragment_bitmap, Some([9].into_iter().collect()));
        assert!(narrowed.metadata.is_empty());
        let published = narrowed.to_manifest_proto(contract).unwrap();
        assert_eq!(
            published.metadata[FTS_V4_INDEXED_FRAGMENTS],
            hex::encode(&published.fragment_bitmap)
        );
        assert_eq!(
            IndexMetadata::from_manifest_proto(published, contract).unwrap(),
            narrowed.into_stored_shape(contract)
        );

        for invalid in [None, Some("invalid hex"), Some("00")] {
            old_writer.metadata.clear();
            if let Some(value) = invalid {
                old_writer
                    .metadata
                    .insert(FTS_V4_INDEXED_FRAGMENTS.into(), value.into());
            }
            let read = IndexMetadata::from_manifest_proto(old_writer.clone(), contract).unwrap();
            assert_eq!(read.fragment_bitmap, Some(RoaringBitmap::new()));
        }

        // Future layouts and ordinary FTS keep their own coverage semantics.
        for (version, fields) in [(5, vec![1]), (4, vec![]), (3, vec![1])] {
            built.index_version = version;
            built.covering_fields = fields;
            let written = built.to_manifest_proto(contract).unwrap();
            assert!(written.metadata.is_empty());
            assert_eq!(
                IndexMetadata::from_manifest_proto(written, contract).unwrap(),
                built
            );
        }
    }

    #[test]
    fn test_fragment_bitmap_serialized_run_optimized() {
        let bitmap = RoaringBitmap::from_sorted_iter(0..1_000_000).unwrap();
        let unoptimized_size = bitmap.serialized_size();

        let metadata = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "my_index".to_string(),
            fields: vec![0],
            covering_fields: vec![],
            dataset_version: 1,
            fragment_bitmap: Some(bitmap.clone()),
            index_details: None,
            index_version: 1,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };

        let proto = pb::IndexMetadata::from(&metadata);
        assert_eq!(
            metadata.fragment_bitmap_serialized_size(),
            Some(proto.fragment_bitmap.len())
        );
        assert!(
            proto.fragment_bitmap.len() < unoptimized_size / 100,
            "expected run-optimized bitmap ({} bytes) to be <1% of the \
             unoptimized serialization ({} bytes)",
            proto.fragment_bitmap.len(),
            unoptimized_size
        );

        let recovered = IndexMetadata::try_from(proto).unwrap();
        assert_eq!(recovered.fragment_bitmap, Some(bitmap));
    }

    #[rstest]
    #[case::above_chrono_max(9_000_000_000_000_000)]
    #[case::negative_wrap_u64_max(u64::MAX)]
    #[case::negative_wrap_i64_boundary(i64::MAX as u64 + 1)]
    fn test_index_metadata_rejects_out_of_range_created_at(#[case] created_at: u64) {
        let mut proto = pb::IndexMetadata::from(&index_metadata_with(vec![0], vec![]));
        proto.created_at = Some(created_at);

        let err = IndexMetadata::try_from(proto).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "got: {err:?}");
        assert!(err.to_string().contains("created_at"), "got: {err}");
    }

    #[test]
    fn test_index_metadata_rejects_index_feature_flags() {
        let mut proto = pb::IndexMetadata::from(&index_metadata_with(vec![0], vec![]));
        assert_eq!(proto.index_feature_flags, 0);
        proto.index_feature_flags = 1;
        let decoded = pb::IndexMetadata::decode(proto.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded.index_feature_flags, 1);

        let err = IndexMetadata::try_from(decoded).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "got: {err:?}");
        assert!(
            err.to_string().contains("index feature flags"),
            "got: {err}"
        );
    }

    #[test]
    fn test_index_metadata_created_at_roundtrip() {
        let mut metadata = index_metadata_with(vec![0], vec![]);
        metadata.created_at = Some(DateTime::from_timestamp_millis(1_700_000_000_000).unwrap());

        let recovered = IndexMetadata::try_from(pb::IndexMetadata::from(&metadata)).unwrap();
        assert_eq!(recovered.created_at, metadata.created_at);
    }

    #[test]
    fn test_deep_size_counts_index_details() {
        // Spare capacity on both buffers, so counting `len()` instead of `capacity()` fails.
        fn details() -> Arc<prost_types::Any> {
            let mut type_url = String::with_capacity(128);
            type_url.push_str("/lance.table.FragmentReuseIndexDetails");
            let mut value = Vec::with_capacity(12_000);
            value.resize(10_000, 0u8);
            assert_eq!((type_url.capacity(), value.capacity()), (128, 12_000));
            Arc::new(prost_types::Any { type_url, value })
        }
        // `Any` struct + `type_url` heap + `value` heap.
        let details_size = std::mem::size_of::<prost_types::Any>() + 128 + 12_000;

        let meta = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "__lance_frag_reuse".to_string(),
            fields: vec![],
            covering_fields: vec![],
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
            minor_version: 0,
        };
        let with = |details: Arc<prost_types::Any>| IndexMetadata {
            index_details: Some(details),
            ..meta.clone()
        };

        assert_eq!(
            with(details()).deep_size_of() - meta.deep_size_of(),
            details_size
        );

        let two_without = vec![meta.clone(), meta.clone()].deep_size_of();

        // A shared Arc is charged once per measured value.
        let shared = details();
        let shared = vec![with(shared.clone()), with(shared)];
        assert_eq!(shared.deep_size_of() - two_without, details_size);

        // Independent Arcs are each charged.
        let independent = vec![with(details()), with(details())];
        assert_eq!(independent.deep_size_of() - two_without, 2 * details_size);
    }

    /// Demonstrates the pattern a disk-backed cache backend would use:
    /// serialize entries to bytes, store in a key-value map, then
    /// deserialize on retrieval.
    #[test]
    fn test_index_metadata_codec_roundtrip() {
        let codec = index_metadata_codec();

        let original = vec![
            IndexMetadata {
                uuid: Uuid::new_v4(),
                name: "my_index".to_string(),
                fields: vec![0, 1],
                covering_fields: vec![],
                dataset_version: 42,
                fragment_bitmap: Some(RoaringBitmap::from_iter([1, 2, 3])),
                index_details: None,
                index_version: 1,
                created_at: None,
                base_id: None,
                files: Some(vec![IndexFile {
                    path: "index.idx".to_string(),
                    size_bytes: 1024,
                    file_metadata_size_bytes: NonZero::new(256),
                }]),
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
            },
            IndexMetadata {
                uuid: Uuid::new_v4(),
                name: "second_index".to_string(),
                fields: vec![2],
                covering_fields: vec![],
                dataset_version: 43,
                fragment_bitmap: None,
                index_details: None,
                index_version: 2,
                created_at: None,
                base_id: Some(7),
                files: None,
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
            },
            index_metadata_with(vec![3], vec![3, 4]),
        ];

        // Simulate a disk-backed store: HashMap<String, Vec<u8>>
        let mut store: HashMap<String, Vec<u8>> = HashMap::new();

        // Serialize into the store
        let key = "dataset/v42/Vec<IndexMetadata>".to_string();
        let mut buf = Vec::new();
        let entry: Arc<dyn std::any::Any + Send + Sync> = Arc::new(original.clone());
        codec.serialize(&entry, &mut buf).unwrap();
        store.insert(key.clone(), buf);

        // Deserialize from the store
        let bytes = store.get(&key).unwrap();
        let recovered = codec
            .deserialize(&bytes::Bytes::copy_from_slice(bytes))
            .hit()
            .expect("entry should decode as a hit");
        let recovered = recovered
            .downcast::<Vec<IndexMetadata>>()
            .expect("downcast should succeed");

        assert_eq!(original.len(), recovered.len());
        for (orig, rec) in original.iter().zip(recovered.iter()) {
            assert_eq!(orig.uuid, rec.uuid);
            assert_eq!(orig.name, rec.name);
            assert_eq!(orig.fields, rec.fields);
            assert_eq!(orig.covering_fields, rec.covering_fields);
            assert_eq!(orig.dataset_version, rec.dataset_version);
            assert_eq!(orig.fragment_bitmap, rec.fragment_bitmap);
            assert_eq!(orig.index_version, rec.index_version);
            assert_eq!(orig.base_id, rec.base_id);
            assert_eq!(orig.files, rec.files);
        }
    }

    /// The covering declaration must survive both conversion directions under
    /// either contract. A dropped `covering_fields` would leave index files
    /// holding carried columns the manifest no longer names.
    #[rstest]
    #[case::suffix(CoveringContract::Suffix, vec![7, 11, 13], vec![11, 13], vec![7, 11, 13])]
    #[case::independent(CoveringContract::Independent, vec![7], vec![11, 13], vec![7])]
    fn test_covering_fields_survives_proto_roundtrip(
        #[case] contract: CoveringContract,
        #[case] fields: Vec<i32>,
        #[case] covering_fields: Vec<i32>,
        #[case] stored_fields: Vec<i32>,
        #[values(None, Some(0), Some(1))] file_count: Option<usize>,
    ) {
        let mut original = index_metadata_with(fields, covering_fields);
        original.created_at = Some(DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap());
        original.files = file_count.map(|count| {
            vec![
                IndexFile {
                    path: "lookup.lance".to_owned(),
                    size_bytes: 4096,
                    file_metadata_size_bytes: NonZero::new(1024),
                };
                count
            ]
        });
        if file_count == Some(0) {
            original.fragment_bitmap = Some(RoaringBitmap::new());
        }

        let proto = original.to_manifest_proto(contract).unwrap();
        assert_eq!(proto.fields, stored_fields);
        assert_eq!(proto.covering_fields, vec![11, 13]);

        let recovered = IndexMetadata::from_manifest_proto(proto, contract).unwrap();
        assert_eq!(
            recovered.created_at.unwrap().timestamp_subsec_nanos(),
            123_000_000
        );
        assert_eq!(recovered.fragment_bitmap, original.fragment_bitmap);
        assert_eq!(
            recovered.files,
            original.files.clone().filter(|files| !files.is_empty())
        );
        let mut stored = original.clone();
        stored.created_at = recovered.created_at;
        assert_eq!(stored.into_stored_shape(contract), recovered);
        assert_eq!(
            original.clone().into_stored_shape(contract).created_at,
            original.created_at,
            "the commit cache keeps the writer's timestamp precision"
        );
    }

    /// Under the independent contract both lists are stored as declared: the
    /// carried list keeps its own order and may repeat a key.
    #[rstest]
    #[case::independent(vec![7], vec![13, 11])]
    #[case::overlap(vec![11, 7], vec![7, 13])]
    #[case::carries_its_only_key(vec![7], vec![7])]
    fn independent_field_lists_roundtrip(
        #[case] fields: Vec<i32>,
        #[case] covering_fields: Vec<i32>,
    ) {
        let metadata = index_metadata_with(fields.clone(), covering_fields.clone());

        let proto = metadata
            .to_manifest_proto(CoveringContract::Independent)
            .unwrap();
        assert_eq!(proto.fields, fields);
        assert_eq!(proto.covering_fields, covering_fields);
        assert_eq!(
            IndexMetadata::from_manifest_proto(proto, CoveringContract::Independent).unwrap(),
            metadata
        );
    }

    /// Once the flag is set every suffix-layout entry is stored as its key
    /// prefix, and reading it back gives the same keys. `[7, 11, 11]` carrying
    /// `[11]` is keyed on 7 and 11; stored as `fields = [7, 11]`, it would read
    /// as keyed on 7 alone if decode did not restore the suffix layout.
    #[rstest]
    #[case::single_key(vec![7, 11], vec![11], vec![7], vec![7])]
    #[case::carries_its_key(vec![1, 1], vec![1], vec![1], vec![1])]
    #[case::composite_ending_in_its_carried_field(vec![7, 11, 11], vec![11], vec![7, 11], vec![7, 11])]
    fn independent_contract_stores_suffix_entries_as_their_keys(
        #[case] fields: Vec<i32>,
        #[case] covering_fields: Vec<i32>,
        #[case] stored_fields: Vec<i32>,
        #[case] keyed: Vec<i32>,
    ) {
        let metadata = index_metadata_with(fields, covering_fields.clone());

        let proto = metadata
            .to_manifest_proto(CoveringContract::Independent)
            .unwrap();
        assert_eq!(proto.fields, stored_fields);
        assert_eq!(proto.covering_fields, covering_fields);

        let decoded =
            IndexMetadata::from_manifest_proto(proto, CoveringContract::Independent).unwrap();
        assert_eq!(decoded.keyed_fields(), keyed.as_slice());
        assert_eq!(decoded.covering_fields, covering_fields);
        assert_eq!(
            dependency_set(&decoded),
            dependency_set(&metadata),
            "the dependency set must not change"
        );
        assert_eq!(
            metadata.into_stored_shape(CoveringContract::Independent),
            decoded,
            "the committing session must cache what a reader decodes"
        );
    }

    fn dependency_set(metadata: &IndexMetadata) -> HashSet<i32> {
        metadata.dependency_fields().iter().copied().collect()
    }

    /// The same bytes name different keys under each contract, so decode must
    /// take the contract from the manifest rather than guess from the shape.
    #[rstest]
    #[case::independent(CoveringContract::Independent, vec![7, 11])]
    #[case::suffix(CoveringContract::Suffix, vec![7])]
    fn manifest_contract_decides_the_keys_of_a_tail_shaped_entry(
        #[case] contract: CoveringContract,
        #[case] keyed: Vec<i32>,
    ) {
        let proto = pb::IndexMetadata::from(&index_metadata_with(vec![7, 11], vec![11]));

        let decoded = IndexMetadata::from_manifest_proto(proto, contract).unwrap();

        assert_eq!(decoded.keyed_fields(), keyed.as_slice());
        assert_eq!(decoded.covering_fields, vec![11]);
        assert_eq!(dependency_set(&decoded), HashSet::from([7, 11]));
    }

    /// Without the flag a manifest may only hold suffix-layout entries, so an
    /// entry that names a key as carried is corrupt there: refused on read,
    /// and never written. A cache entry keeps its own shape and decodes.
    #[test]
    fn suffix_contract_rejects_a_non_tail_covering_declaration() {
        let metadata = index_metadata_with(vec![7, 11], vec![7]);
        let proto = pb::IndexMetadata::from(&metadata);

        for err in [
            IndexMetadata::from_manifest_proto(proto.clone(), CoveringContract::Suffix)
                .expect_err("a non-tail declaration must not decode without the flag"),
            metadata
                .to_manifest_proto(CoveringContract::Suffix)
                .expect_err("a non-tail declaration must not be written without the flag"),
        ] {
            assert!(
                matches!(err, Error::InvalidInput { .. }),
                "expected InvalidInput, got {:?}",
                err
            );
            assert!(
                err.to_string().contains("must come last"),
                "unexpected message: {err}"
            );
        }

        assert_eq!(IndexMetadata::try_from(proto).unwrap(), metadata);
    }

    /// Only the keyed prefix decides which column an index answers for, and
    /// nearly every selection path needs exactly one such column. A shorter
    /// trailing slice of `fields` reads as the suffix layout; any other covered
    /// shape reads as independent, which only that contract can store.
    #[rstest]
    #[case::not_covered(vec![7], vec![], vec![7], Some(7), false)]
    #[case::covered(vec![7, 11], vec![11], vec![7], Some(7), false)]
    #[case::covered_multi(vec![7, 11, 13], vec![11, 13], vec![7], Some(7), false)]
    #[case::covered_composite(vec![7, 11, 13], vec![13], vec![7, 11], None, false)]
    #[case::composite(vec![7, 11], vec![], vec![7, 11], None, false)]
    #[case::system_index_no_fields(vec![], vec![], vec![], None, false)]
    #[case::independent(vec![7], vec![11], vec![7], Some(7), true)]
    #[case::independent_longer_than_fields(vec![7], vec![11, 13], vec![7], Some(7), true)]
    #[case::carries_its_only_key(vec![7], vec![7], vec![7], Some(7), true)]
    #[case::independent_composite(vec![7, 11], vec![7], vec![7, 11], None, true)]
    fn test_keyed_fields(
        #[case] fields: Vec<i32>,
        #[case] covering_fields: Vec<i32>,
        #[case] expected_keyed: Vec<i32>,
        #[case] expected_single: Option<i32>,
        #[case] independent: bool,
    ) {
        let metadata = index_metadata_with(fields, covering_fields);

        assert_eq!(metadata.keyed_fields(), expected_keyed.as_slice());
        assert_eq!(metadata.keyed_field(), expected_single);
        assert_eq!(metadata.requires_independent_contract(), independent);
    }

    #[rstest]
    #[case::suffix_and_keys_only((vec![7, 11], vec![11]), (vec![7], vec![11]), true)]
    #[case::tail_shaped_layouts((vec![7, 11, 11], vec![11]), (vec![7, 11], vec![11]), false)]
    #[case::different_carried_fields((vec![7], vec![11]), (vec![7], vec![13]), false)]
    #[case::different_keys((vec![7, 11], vec![11]), (vec![8], vec![11]), false)]
    #[case::same_fields_one_carried((vec![7, 11], vec![11]), (vec![7, 11], vec![]), false)]
    fn test_declares_same_fields(
        #[case] left: (Vec<i32>, Vec<i32>),
        #[case] right: (Vec<i32>, Vec<i32>),
        #[case] same: bool,
    ) {
        let left = index_metadata_with(left.0, left.1);
        let right = index_metadata_with(right.0, right.1);

        assert_eq!(left.declares_same_fields(&right), same);
        assert_eq!(right.declares_same_fields(&left), same);
    }

    #[rstest]
    #[case::same(
        Some("/lance.table.BTreeIndexDetails"),
        Some("/lance.table.BTreeIndexDetails"),
        true
    )]
    #[case::v036_scalar(
        Some("/lance.index.pb.BTreeIndexDetails"),
        Some("/lance.table.BTreeIndexDetails"),
        true
    )]
    #[case::older_vector(
        Some("/lance.table.VectorIndexDetails"),
        Some("/lance.index.pb.VectorIndexDetails"),
        true
    )]
    #[case::authority(
        Some("type.googleapis.com/lance.table.BTreeIndexDetails"),
        Some("/lance.table.BTreeIndexDetails"),
        true
    )]
    #[case::plugin(Some("/acme.MyIndexDetails"), Some("/acme.myindexdetails"), true)]
    #[case::other_type(
        Some("/lance.table.BTreeIndexDetails"),
        Some("/lance.table.BitmapIndexDetails"),
        false
    )]
    #[case::other_plugin_package(
        Some("/acme.BTreeIndexDetails"),
        Some("/lance.table.BTreeIndexDetails"),
        false
    )]
    #[case::one_without_details(Some("/lance.table.BTreeIndexDetails"), None, false)]
    #[case::both_without_details(None, None, true)]
    fn test_declares_same_type(
        #[case] left: Option<&str>,
        #[case] right: Option<&str>,
        #[case] same: bool,
    ) {
        let [left, right] = [left, right].map(|type_url| IndexMetadata {
            index_details: type_url.map(|type_url| {
                Arc::new(prost_types::Any {
                    type_url: type_url.to_string(),
                    value: vec![],
                })
            }),
            ..index_metadata_with(vec![7], vec![])
        });

        assert_eq!(left.declares_same_type(&right), same);
        assert_eq!(right.declares_same_type(&left), same);
    }

    /// The dependency set is the same whether or not `fields` repeats the
    /// carried columns, and borrows `fields` when it does.
    #[rstest]
    #[case::not_covered(vec![7], vec![], vec![7], true)]
    #[case::suffix(vec![7, 11], vec![11], vec![7, 11], true)]
    #[case::keys_only(vec![7], vec![11], vec![7, 11], false)]
    #[case::partial_overlap(vec![7, 11], vec![11, 13], vec![7, 11, 13], false)]
    #[case::duplicate_carried(vec![7], vec![11, 11], vec![7, 11], false)]
    fn test_dependency_fields(
        #[case] fields: Vec<i32>,
        #[case] covering_fields: Vec<i32>,
        #[case] expected: Vec<i32>,
        #[case] borrows: bool,
    ) {
        let metadata = index_metadata_with(fields, covering_fields);
        let dependency_fields = metadata.dependency_fields();

        assert_eq!(dependency_fields.as_ref(), expected.as_slice());
        assert_eq!(matches!(dependency_fields, Cow::Borrowed(_)), borrows);
    }

    fn index_metadata_with(fields: Vec<i32>, covering_fields: Vec<i32>) -> IndexMetadata {
        IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "idx".to_string(),
            fields,
            covering_fields,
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
            minor_version: 0,
        }
    }

    #[rstest]
    #[case::zone_map("type.googleapis.com/lance.table.ZoneMapIndexDetails", true, false)]
    #[case::bloom_filter(
        "type.googleapis.com/lance.index.pb.BloomFilterIndexDetails",
        true,
        false
    )]
    #[case::fm("type.googleapis.com/lance.index.pb.FMIndexDetails", true, false)]
    #[case::fm_case_insensitive("type.googleapis.com/LANCE.INDEX.PB.FMINDEXDETAILS", true, false)]
    #[case::foreign_fm_terminal_name("type.googleapis.com/example.FMIndexDetails", false, false)]
    #[case::list_element(
        "type.googleapis.com/lance.index.pb.ListElementIndexDetails",
        true,
        false
    )]
    #[case::foreign_list_element_terminal_name(
        "type.googleapis.com/example.ListElementIndexDetails",
        false,
        false
    )]
    #[case::custom("type.googleapis.com/example.ExampleIndexDetails", false, false)]
    #[case::foreign_bitmap("type.googleapis.com/example.BitmapIndexDetails", false, false)]
    #[case::btree_legacy("type.googleapis.com/lance.table.BTreeIndexDetails", false, true)]
    #[case::bitmap("type.googleapis.com/lance.table.BitmapIndexDetails", false, true)]
    #[case::bitmap_alias("type.googleapis.com/LANCE.INDEX.PB.BITMAPINDEXDETAILS", false, true)]
    #[case::label_list("type.googleapis.com/lance.table.LabelListIndexDetails", false, true)]
    #[case::ngram("type.googleapis.com/lance.table.NGramIndexDetails", false, true)]
    #[case::vector("type.googleapis.com/lance.index.pb.VectorIndexDetails", false, true)]
    #[case::vector_legacy("type.googleapis.com/lance.index.VectorIndexDetails", false, true)]
    #[case::json_without_target(
        "type.googleapis.com/lance.index.pb.JsonIndexDetails",
        false,
        false
    )]
    #[case::rtree("type.googleapis.com/lance.index.pb.RTreeIndexDetails", false, true)]
    #[case::minhash_lsh(
        "type.googleapis.com/lance.index.pb.MinHashLshIndexDetails",
        false,
        true
    )]
    fn test_results_are_row_addrs(
        #[case] type_url: &str,
        #[case] expected: bool,
        #[case] can_follow_stable_row_ids: bool,
    ) {
        let mut metadata = index_metadata_with(vec![0], vec![]);
        metadata.index_details = Some(Arc::new(prost_types::Any {
            type_url: type_url.to_string(),
            value: Vec::new(),
        }));
        metadata.index_version = 0;

        assert_eq!(metadata.results_are_row_addrs(), expected);
        assert_eq!(
            metadata.can_follow_stable_row_ids(),
            can_follow_stable_row_ids
        );
    }

    #[rstest]
    #[case::btree("type.googleapis.com/lance.table.BTreeIndexDetails", 1, true)]
    #[case::btree_mixed_case("/LANCE.INDEX.PB.btreeindexdetails", 1, true)]
    #[case::json("/lance.index.pb.JsonIndexDetails", 1, false)]
    #[case::json_mixed_case("/LANCE.INDEX.PB.jsonindexdetails", 1, false)]
    #[case::minhash_mixed_case("/LANCE.INDEX.PB.minhashlshindexdetails", 1, true)]
    #[case::ngram("type.googleapis.com/lance.table.NGramIndexDetails", 1, true)]
    #[case::rtree("type.googleapis.com/lance.index.pb.RTreeIndexDetails", 1, true)]
    #[case::minhash_lsh("type.googleapis.com/lance.index.pb.MinHashLshIndexDetails", 1, true)]
    #[case::bitmap("type.googleapis.com/lance.table.BitmapIndexDetails", 1, true)]
    #[case::label_list("type.googleapis.com/lance.table.LabelListIndexDetails", 2, true)]
    #[case::inverted("type.googleapis.com/lance.table.InvertedIndexDetails", 4, true)]
    fn test_results_are_row_addrs_is_version_gated(
        #[case] type_url: &str,
        #[case] addr_domain_version: i32,
        #[case] supports_eager_remap: bool,
    ) {
        let mut metadata = index_metadata_with(vec![0], vec![]);
        metadata.index_details = Some(Arc::new(prost_types::Any {
            type_url: type_url.to_string(),
            value: if IndexDetailsType::from_url(type_url) == Some(IndexDetailsType::Json) {
                JsonTargetFormat {
                    target_details: Some(prost_types::Any {
                        type_url: "/lance.table.BTreeIndexDetails".into(),
                        value: Vec::new(),
                    }),
                    target_index_version: None,
                }
                .encode_to_vec()
            } else {
                Vec::new()
            },
        }));

        metadata.index_version = addr_domain_version - 1;
        assert!(
            !metadata.results_are_row_addrs(),
            "a segment persisted before the address-domain format version stores row ids directly"
        );
        assert!(metadata.can_follow_stable_row_ids());
        assert!(!metadata.supports_eager_remap());

        metadata.index_version = addr_domain_version;
        assert!(
            metadata.results_are_row_addrs(),
            "a segment built with address-domain support stores row addresses"
        );
        assert!(!metadata.can_follow_stable_row_ids());
        assert_eq!(metadata.supports_eager_remap(), supports_eager_remap);
    }

    #[rstest]
    #[case::btree(1, Some("/lance.table.BTreeIndexDetails"), Some(1), true)]
    #[case::bitmap(1, Some("/LANCE.INDEX.PB.bitmapindexdetails"), Some(1), true)]
    #[case::legacy_wrapper(0, Some("/lance.table.BTreeIndexDetails"), Some(1), false)]
    #[case::future_wrapper(2, Some("/lance.table.BTreeIndexDetails"), Some(1), false)]
    #[case::legacy_target(1, Some("/lance.table.BitmapIndexDetails"), Some(0), false)]
    #[case::future_target(1, Some("/lance.table.BTreeIndexDetails"), Some(2), false)]
    #[case::missing_target_version(1, Some("/lance.table.BTreeIndexDetails"), None, false)]
    #[case::missing_target(1, None, Some(1), false)]
    #[case::foreign_target(1, Some("/foreign.BTreeIndexDetails"), Some(1), false)]
    #[case::zonemap(1, Some("/lance.table.ZoneMapIndexDetails"), Some(1), false)]
    fn test_json_eager_remap_is_version_and_target_gated(
        #[case] wrapper_version: i32,
        #[case] target_url: Option<&str>,
        #[case] target_version: Option<u32>,
        #[case] expected: bool,
    ) {
        let mut metadata = index_metadata_with(vec![0], vec![]);
        metadata.index_version = wrapper_version;
        metadata.index_details = Some(Arc::new(prost_types::Any {
            type_url: "/lance.index.pb.JsonIndexDetails".into(),
            value: JsonTargetFormat {
                target_details: target_url.map(|type_url| prost_types::Any {
                    type_url: type_url.into(),
                    value: Vec::new(),
                }),
                target_index_version: target_version,
            }
            .encode_to_vec(),
        }));
        assert_eq!(metadata.supports_eager_remap(), expected);
    }

    #[test]
    fn test_json_eager_remap_rejects_malformed_wrapper() {
        let mut metadata = index_metadata_with(vec![0], vec![]);
        metadata.index_version = 1;
        metadata.index_details = Some(Arc::new(prost_types::Any {
            type_url: "/lance.index.pb.JsonIndexDetails".into(),
            value: vec![0xff],
        }));
        assert!(!metadata.supports_eager_remap());
    }

    /// A list-element index stores row addresses at every version, and remaps
    /// its B-tree during compaction, so it keeps covering rewritten fragments on
    /// a stable-row-ID table.
    #[rstest]
    fn test_list_element_is_remappable_addr_domain(#[values(0, 1)] index_version: i32) {
        let mut metadata = index_metadata_with(vec![0], vec![]);
        metadata.index_details = Some(Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/lance.index.pb.ListElementIndexDetails".to_string(),
            value: Vec::new(),
        }));
        metadata.index_version = index_version;
        assert!(metadata.results_are_row_addrs());
        assert!(!metadata.can_follow_stable_row_ids());
        assert!(metadata.supports_eager_remap());
    }

    #[rstest]
    #[case::zonemap("/lance.table.ZoneMapIndexDetails", None, Some(true))]
    #[case::bloom("/lance.index.pb.BloomFilterIndexDetails", None, Some(true))]
    #[case::fm("/lance.index.pb.FMIndexDetails", None, Some(true))]
    #[case::legacy_btree("/LANCE.INDEX.PB.btreeindexdetails", None, Some(false))]
    #[case::btree_with_addresses("/lance.table.BTreeIndexDetails", Some(1), Some(true))]
    #[case::legacy_bitmap("/lance.table.BitmapIndexDetails", Some(0), Some(false))]
    #[case::bitmap_with_addresses("/lance.table.BitmapIndexDetails", Some(1), Some(true))]
    #[case::legacy_label_list("/lance.table.LabelListIndexDetails", None, Some(false))]
    #[case::foreign("/foreign.ZoneMapIndexDetails", None, None)]
    #[case::malformed_nested("/lance.index.pb.JsonIndexDetails", None, None)]
    fn test_results_are_row_addrs_from_legacy_json_target(
        #[case] target_url: &str,
        #[case] target_version: Option<u32>,
        #[case] address_domain: Option<bool>,
    ) {
        let mut metadata = index_metadata_with(vec![0], vec![]);
        metadata.index_details = Some(Arc::new(prost_types::Any {
            type_url: "/LANCE.INDEX.PB.jsonindexdetails".into(),
            value: JsonTargetFormat {
                target_details: Some(prost_types::Any {
                    type_url: target_url.into(),
                    value: Vec::new(),
                }),
                target_index_version: target_version,
            }
            .encode_to_vec(),
        }));
        assert_eq!(
            metadata
                .index_details
                .as_deref()
                .and_then(|details| row_id_domain(details, metadata.index_version)),
            address_domain.map(|is_address| {
                if is_address {
                    RowIdDomain::Addresses
                } else {
                    RowIdDomain::StableIds
                }
            })
        );
        assert_eq!(
            metadata.can_follow_stable_row_ids(),
            address_domain == Some(false)
        );
        assert_eq!(
            metadata.legacy_json_coverage_requires_verification(),
            address_domain != Some(false)
        );
        assert!(!metadata.supports_eager_remap());
    }

    #[rstest]
    #[case::zonemap_v0_table("/lance.table.ZoneMapIndexDetails", 0, Some(vec![0]), true)]
    #[case::zonemap_v0_pb("/lance.index.pb.ZoneMapIndexDetails", 0, Some(vec![0]), true)]
    #[case::zonemap_v1("/lance.table.ZoneMapIndexDetails", 1, Some(vec![0]), false)]
    #[case::zonemap_v0_empty("/lance.table.ZoneMapIndexDetails", 0, Some(vec![]), false)]
    #[case::zonemap_v0_none("/lance.table.ZoneMapIndexDetails", 0, None, false)]
    #[case::bloom_v0("/lance.index.pb.BloomFilterIndexDetails", 0, Some(vec![0]), true)]
    #[case::bloom_v1("/lance.index.pb.BloomFilterIndexDetails", 1, Some(vec![0]), false)]
    #[case::bloom_v0_empty("/lance.index.pb.BloomFilterIndexDetails", 0, Some(vec![]), false)]
    #[case::btree_v0("/lance.table.BTreeIndexDetails", 0, Some(vec![0]), false)]
    fn test_zone_coverage_requires_verification(
        #[case] type_url: &str,
        #[case] index_version: i32,
        #[case] fragments: Option<Vec<u32>>,
        #[case] expected: bool,
    ) {
        let mut metadata = index_metadata_with(vec![0], vec![]);
        metadata.index_version = index_version;
        metadata.fragment_bitmap = fragments.map(|frags| frags.into_iter().collect());
        metadata.index_details = Some(Arc::new(prost_types::Any {
            type_url: type_url.into(),
            value: Vec::new(),
        }));
        assert_eq!(metadata.zone_coverage_requires_verification(), expected);
    }

    #[rstest]
    #[case::btree("/foreign.BTreeIndexDetails")]
    #[case::json("/foreign.JsonIndexDetails")]
    #[case::minhash("/foreign.MinHashLshIndexDetails")]
    fn test_results_are_row_addrs_foreign_details(#[case] type_url: &str) {
        let mut metadata = index_metadata_with(vec![0], vec![]);
        metadata.index_details = Some(Arc::new(prost_types::Any {
            type_url: type_url.into(),
            value: Vec::new(),
        }));
        metadata.index_version = 1;
        assert!(!metadata.results_are_row_addrs());
        assert!(!metadata.can_follow_stable_row_ids());
        assert!(!metadata.supports_eager_remap());
    }

    /// `validate_covering_fields` holds the rules of both layouts, which is
    /// also what decoding under the independent contract checks. Decoding
    /// under the suffix contract adds the suffix rules.
    #[rstest]
    #[case::empty_is_valid(vec![7], vec![], None, None)]
    // mem_wal and frag_reuse both commit no fields at all; a bare
    // `covering_fields.len() < fields.len()` check would reject them.
    #[case::system_index_no_fields(vec![], vec![], None, None)]
    #[case::valid_single_covered(vec![7, 11], vec![11], None, None)]
    #[case::valid_suffix(vec![7, 11, 13], vec![11, 13], None, None)]
    #[case::not_a_suffix(vec![7, 11, 13], vec![11], None, Some("must come last"))]
    #[case::not_a_subset(vec![7, 11], vec![99], None, Some("are not among its fields"))]
    #[case::wrong_order(vec![7, 11, 13], vec![13, 11], None, Some("must come last"))]
    #[case::all_fields_covered(vec![7], vec![7], None, Some("at least one field must remain indexed"))]
    #[case::covers_the_search_key(vec![7, 11], vec![7, 11], None, Some("at least one field must remain indexed"))]
    // `fields` repeats the id in the same positions, so `[11, 11]` is a genuine
    // tail of it -- only the duplicate check rejects this.
    #[case::duplicate_covered(vec![7, 11, 11], vec![11, 11], Some("more than once"), Some("more than once"))]
    #[case::duplicate_independent(vec![7], vec![11, 11], Some("more than once"), Some("are not among its fields"))]
    #[case::no_key_fields(vec![], vec![11], Some("at least one field must remain indexed"), Some("are not among its fields"))]
    // Both over-long and naming an unknown id: the unknown id is the cause, so
    // it must be reported ahead of "at least one field must remain indexed".
    #[case::unknown_id_reported_before_length(vec![7, 11], vec![99, 11], None, Some("are not among its fields"))]
    fn test_validate_covering_fields(
        #[case] fields: Vec<i32>,
        #[case] covering_fields: Vec<i32>,
        #[case] either_layout_error: Option<&str>,
        #[case] suffix_contract_error: Option<&str>,
    ) {
        let metadata = index_metadata_with(fields, covering_fields);
        let proto = pb::IndexMetadata::from(&metadata);

        assert_validation(metadata.validate_covering_fields(), either_layout_error);
        assert_validation(
            IndexMetadata::from_manifest_proto(proto.clone(), CoveringContract::Independent)
                .map(drop),
            either_layout_error,
        );
        assert_validation(
            IndexMetadata::from_manifest_proto(proto, CoveringContract::Suffix).map(drop),
            suffix_contract_error,
        );
    }

    fn assert_validation(result: Result<()>, expected_error: Option<&str>) {
        match expected_error {
            None => assert!(result.is_ok(), "expected valid, got {:?}", result),
            Some(fragment) => {
                let err = result.expect_err("expected a validation error");
                assert!(
                    matches!(err, Error::InvalidInput { .. }),
                    "expected InvalidInput, got {:?}",
                    err
                );
                let message = err.to_string();
                assert!(
                    message.contains(fragment),
                    "expected message to contain {:?}, got {:?}",
                    fragment,
                    message
                );
            }
        }
    }
}
