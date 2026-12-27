// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Metadata for index

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::num::NonZero;
use std::sync::{Arc, OnceLock};

use chrono::{DateTime, Utc};
use futures::{StreamExt, TryStreamExt};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_io::storage::{Path, Storage};
use prost::Message;
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::pb;
use crate::feature_flags::CoveringContract;
use lance_core::cache::{CacheEntryReader, CacheEntryWriter};
use lance_core::{Error, Result};

// v15 may extend an inverted index's fragment bitmap after moving stable rows,
// even if the postings contain physical addresses. It preserves segment metadata.
const FTS_V4_INDEXED_FRAGMENTS: &str = "lance.fts.v4_indexed_fragments";

/// Length in bytes of the BLAKE3-256 content digest an index segment or one of
/// its files may record.
///
/// A present digest must have exactly this length; `None` marks legacy or
/// imported data whose content identity was not recorded.
pub const CONTENT_DIGEST_LEN: usize = 32;

/// Domain separator for [`content_digest_of`].
///
/// The length is fixed so a reader can verify the encoding without consulting
/// this implementation: the digest covers this byte string, then a little-endian
/// `u32` file count, then one entry per file in path-byte order.
pub const CONTENT_DIGEST_DOMAIN: &[u8] = b"lance.index.content_digest.v1";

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
    /// Digest of this file's raw bytes (BLAKE3-256, 32 bytes), when recorded.
    ///
    /// A column-group layout writer records it for every file it writes;
    /// `None` marks a legacy or imported file whose content is not pinned.
    pub digest: Option<Vec<u8>>,
}

impl DeepSizeOf for IndexFile {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.path.deep_size_of_children(context) + self.digest.deep_size_of_children(context)
    }
}

impl IndexFile {
    /// Check the content digest this file records, if any.
    ///
    /// A present digest must be 32 bytes (BLAKE3-256). `None` is allowed for
    /// legacy and imported files that carry no content identity.
    pub fn validate_digest(&self, index_name: &str) -> Result<()> {
        match &self.digest {
            Some(digest) if digest.len() != CONTENT_DIGEST_LEN => {
                Err(Error::invalid_input(content_digest_length_error(
                    index_name,
                    &format!("file '{}' digest", self.path),
                    digest.len(),
                )))
            }
            _ => Ok(()),
        }
    }
}

fn content_digest_length_error(index_name: &str, subject: &str, len: usize) -> String {
    format!(
        "index '{index_name}' {subject} is {len} bytes; a content digest must be \
         {CONTENT_DIGEST_LEN} bytes (BLAKE3-256)"
    )
}

/// The canonical content digest of an index segment's file list.
///
/// The encoding is frozen so independent implementations agree byte for byte:
///
/// ```text
/// encode = b"lance.index.content_digest.v1"
///        || u32_le(files.len())
///        || for each file sorted by path bytes ascending:
///             u32_le(path.len()) || path_utf8
///             || u64_le(size_bytes)
///             || u64_le(file_metadata_size_bytes)   // absent => 0
///             || digest (32 bytes)
/// content_digest = BLAKE3-256(encode)
/// ```
///
/// `base_id` is deliberately absent: a relocation keeps the digest. Every file
/// must record a 32-byte digest and paths must be unique. An empty list is
/// legal at this layer and hashes the domain plus a zero count; writers that
/// require at least one file reject that before calling here.
pub fn content_digest_of(files: &[IndexFile]) -> Result<Vec<u8>> {
    let mut sorted: Vec<&IndexFile> = files.iter().collect();
    sorted.sort_by(|left, right| left.path.as_bytes().cmp(right.path.as_bytes()));
    for pair in sorted.windows(2) {
        if pair[0].path == pair[1].path {
            return Err(Error::invalid_input(format!(
                "index segment file list repeats path '{}'; a content digest requires unique \
                 file paths",
                pair[0].path
            )));
        }
    }

    let count = u32::try_from(sorted.len()).map_err(|_| {
        Error::invalid_input(format!(
            "index segment has {} files, which does not fit a content-digest file count",
            sorted.len()
        ))
    })?;
    let mut encoded = Vec::with_capacity(
        CONTENT_DIGEST_DOMAIN.len() + 4 + sorted.len() * (4 + 8 + 8 + CONTENT_DIGEST_LEN + 32),
    );
    encoded.extend_from_slice(CONTENT_DIGEST_DOMAIN);
    encoded.extend_from_slice(&count.to_le_bytes());
    for file in sorted {
        let path_len = u32::try_from(file.path.len()).map_err(|_| {
            Error::invalid_input(format!(
                "index segment file path of {} bytes is too long to encode in a content digest",
                file.path.len()
            ))
        })?;
        let digest = file.digest.as_deref().ok_or_else(|| {
            Error::invalid_input(format!(
                "index segment file '{}' has no digest; a content digest requires every file to \
                 record its 32-byte BLAKE3-256 digest",
                file.path
            ))
        })?;
        if digest.len() != CONTENT_DIGEST_LEN {
            return Err(Error::invalid_input(format!(
                "index segment file '{}' digest is {} bytes; a content digest requires a \
                 {CONTENT_DIGEST_LEN}-byte BLAKE3-256 digest",
                file.path,
                digest.len()
            )));
        }
        encoded.extend_from_slice(&path_len.to_le_bytes());
        encoded.extend_from_slice(file.path.as_bytes());
        encoded.extend_from_slice(&file.size_bytes.to_le_bytes());
        encoded.extend_from_slice(
            &file
                .file_metadata_size_bytes
                .map_or(0, NonZero::get)
                .to_le_bytes(),
        );
        encoded.extend_from_slice(digest);
    }
    Ok(blake3::hash(&encoded).as_bytes().to_vec())
}

/// The BLAKE3-256 digest of an index file's raw bytes.
///
/// This is the value an [`IndexFile::digest`] records for a column-group layout
/// write: it pins the exact bytes regardless of the index format, file
/// extension, or storage metadata.
pub fn file_digest(bytes: &[u8]) -> Vec<u8> {
    blake3::hash(bytes).as_bytes().to_vec()
}

/// Stream one index file through BLAKE3 and verify its recorded size.
///
/// Reading through [`Reader::get_stream`](lance_io::traits::Reader::get_stream)
/// keeps memory bounded by the stream chunk size instead of the index file
/// size, which matters for multi-gigabyte IVF and FTS segments. `relative_path`
/// is the segment-relative path shown in diagnostics and is resolved against
/// `path` for the caller.
pub async fn digest_index_file_stream(
    storage: &Storage,
    path: &Path,
    relative_path: &str,
    expected_size: u64,
) -> Result<Vec<u8>> {
    fn read_error(path: &Path, relative_path: &str, error: impl std::fmt::Display) -> Error {
        Error::io(format!(
            "failed to read index file '{relative_path}' at '{path}' while computing its \
             content digest: {error}"
        ))
    }
    let reader = storage
        .open(path)
        .await
        .map_err(|error| read_error(path, relative_path, error))?;
    let mut stream = reader
        .get_stream()
        .await
        .map_err(|error| read_error(path, relative_path, error))?;
    let mut hasher = blake3::Hasher::new();
    let mut read: u64 = 0;
    while let Some(chunk) = stream
        .try_next()
        .await
        .map_err(|error| read_error(path, relative_path, error))?
    {
        read = read.checked_add(chunk.len() as u64).ok_or_else(|| {
            Error::io(format!(
                "index file '{relative_path}' at '{path}' exceeds u64 byte length"
            ))
        })?;
        hasher.update(&chunk);
    }
    if read != expected_size {
        return Err(Error::invalid_input(format!(
            "index file '{relative_path}' at '{path}' is {read} bytes on storage but its metadata \
             records {expected_size} bytes; refusing to record a content digest for a file that \
             changed while it was being written"
        )));
    }
    Ok(hasher.finalize().as_bytes().to_vec())
}

/// Read every file of a newly written index segment and record its BLAKE3-256
/// digest in place.
///
/// `dir` is the segment's index directory (the directory holding `file.path`),
/// and `store` is the object store that directory lives in. The recorded
/// `size_bytes` is checked against the bytes actually read: recording a digest
/// for a file whose size already changed would pin the wrong content. Files are
/// streamed rather than buffered whole.
pub async fn digest_index_files(
    storage: &Storage,
    dir: &Path,
    files: &mut [IndexFile],
) -> Result<()> {
    for file in files.iter_mut() {
        // `file.path` is a slash-separated relative path; `Path::from` splits
        // on `/` so a nested path resolves to the same key the writer used.
        let path = Path::from(format!("{dir}/{}", file.path));
        file.digest =
            Some(digest_index_file_stream(storage, &path, &file.path, file.size_bytes).await?);
    }
    Ok(())
}

/// Whether two file lists record the same `(path, size, metadata size, digest)`
/// entries, regardless of order.
fn same_file_set(left: &[IndexFile], right: &[IndexFile]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    fn key(file: &IndexFile) -> (&str, u64, u64, Option<&[u8]>) {
        (
            file.path.as_str(),
            file.size_bytes,
            file.file_metadata_size_bytes.map_or(0, NonZero::get),
            file.digest.as_deref(),
        )
    }
    left.iter().map(key).collect::<BTreeSet<_>>() == right.iter().map(key).collect::<BTreeSet<_>>()
}

/// Fail closed on duplicate index segment UUIDs in a column-group layout.
///
/// Every committed segment UUID is unique across the dataset: the root index
/// section and all column-group manifests together. The column-group layout
/// treats a duplicate as corruption rather than silently keeping one of the
/// two entries, because whichever entry is dropped would change query results.
/// Legacy (L0) readers keep their upstream behavior.
pub fn ensure_unique_index_uuids(indices: &[IndexMetadata], scope: &str) -> Result<()> {
    let mut seen: HashSet<Uuid> = HashSet::with_capacity(indices.len());
    for index in indices {
        if !seen.insert(index.uuid) {
            return Err(Error::invalid_input(format!(
                "column-group layout index metadata is corrupt: duplicate index segment UUID {} \
                 in {scope} (index '{}'); a committed segment UUID must be unique across the \
                 root index section and every column-group manifest",
                index.uuid, index.name
            )));
        }
    }
    Ok(())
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

    /// The column group that owns this segment, or `None` for a root/global
    /// segment.
    ///
    /// The owner is explicit and independent of [`Self::base_id`], which says
    /// where the index files live. `Some(0)` is a valid group id, so presence
    /// is carried by the `Option` rather than by the number. A group-owned
    /// segment's keyed and covered fields all belong to that group.
    pub column_group_id: Option<u32>,

    /// Digest of this segment's files (BLAKE3-256, 32 bytes), when recorded.
    ///
    /// Covers the canonical, domain-separated encoding of the segment's file
    /// entries sorted by path. `None` marks legacy or imported segments that
    /// carry no content identity; a column-group layout writer records it for
    /// every segment it writes or rebuilds.
    pub content_digest: Option<Vec<u8>>,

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

impl IndexMetadata {
    /// Whether this entry is the same index segment as `previous`, moved to a
    /// different base.
    ///
    /// A relocation may materialize `files` when the previous entry did not
    /// record them. Everything else, including coverage and build version, must
    /// be unchanged; coverage validation must not treat such a move as a new
    /// index build. Ownership and content digests are part of that comparison:
    /// a relocation keeps `column_group_id` and `content_digest`. A digest-less
    /// entry only relocates to another digest-less entry; requiring a digest
    /// for new column-group writes is enforced by the write paths.
    ///
    /// This legacy predicate keeps L0 behavior for digest-less entries. The
    /// column-group layout's UUID-immutability rule uses
    /// [`Self::relocation_mismatch`], which requires a recorded `content_digest` on
    /// both sides and compares the file lists as sets.
    pub fn is_relocated_from(&self, previous: &Self) -> bool {
        if self.uuid != previous.uuid || self.base_id == previous.base_id {
            return false;
        }
        let mut expected = previous.clone();
        expected.base_id = self.base_id;
        if expected.files.is_none() {
            expected.files = self.files.clone();
        }
        expected == *self
    }

    /// Whether a column group owns this segment.
    ///
    /// `None` is a root/global segment; `Some(g)` names the owning group, and
    /// `Some(0)` is a valid group id.
    pub fn is_group_owned(&self) -> bool {
        self.column_group_id.is_some()
    }

    /// The column group that owns this segment, or `None` for a root/global
    /// segment.
    pub fn owner(&self) -> Option<u32> {
        self.column_group_id
    }

    /// Whether `other` may be another segment of the same logical index under
    /// the column-group ownership rule.
    ///
    /// A group-owned logical index keeps all of its segments on one base and
    /// under one owner. Root/global segments (`column_group_id == None`) may
    /// live on different bases, matching imported and global index behavior.
    pub fn same_owner_and_base(&self, other: &Self) -> bool {
        self.column_group_id == other.column_group_id
            && (self.column_group_id.is_none() || self.base_id == other.base_id)
    }

    /// The base that participates in the logical index's identity: a
    /// group-owned logical index keeps all of its segments on one base, while
    /// root/global segments (`column_group_id == None`) may sit on different
    /// bases, so their base is compared per segment instead.
    pub fn identity_base_id(&self) -> Option<u32> {
        self.column_group_id.and(self.base_id)
    }

    /// The owner and identity base of the logical index this segment belongs
    /// to, as [`Self::same_owner_and_base`] compares them.
    pub fn logical_owner_and_base(&self) -> (Option<u32>, Option<u32>) {
        (self.column_group_id, self.identity_base_id())
    }

    /// Check the optional content digests this segment records.
    ///
    /// A present `content_digest` or `files[*].digest` must be 32 bytes
    /// (BLAKE3-256). `None` is allowed for legacy and imported segments.
    pub fn validate_content_digests(&self) -> Result<()> {
        if let Some(digest) = &self.content_digest
            && digest.len() != CONTENT_DIGEST_LEN
        {
            return Err(Error::invalid_input(content_digest_length_error(
                &self.name,
                "content_digest",
                digest.len(),
            )));
        }
        for file in self.files.iter().flatten() {
            file.validate_digest(&self.name)?;
        }
        Ok(())
    }

    /// Validate the content identity a column-group layout write must publish
    /// for a new or rebuilt segment.
    ///
    /// The column-group layout requires every new segment -- root/global and
    /// group-owned alike -- to persist its file list, record a 32-byte
    /// BLAKE3-256 digest for every file, and record a `content_digest` that
    /// matches the canonical encoding of those files. A segment without
    /// digests can only come from legacy/imported data and stays read-only; it
    /// cannot be published as new content.
    ///
    /// An empty file list is accepted only when it hashes to the canonical
    /// empty content digest: some index types (for example an untrained vector
    /// definition) legitimately write no files, and the empty digest still
    /// pins that fact.
    pub fn validate_new_segment_digests(&self) -> Result<()> {
        self.validate_content_digests()?;
        let Some(files) = self.files.as_deref() else {
            return Err(Error::invalid_input(format!(
                "column-group layout requires new index '{}' (segment {}) to persist its file \
                 list with per-file BLAKE3-256 digests, but it records no files; digest-less \
                 segments are only readable as legacy/imported data",
                self.name, self.uuid
            )));
        };
        if let Some(file) = files.iter().find(|file| file.digest.is_none()) {
            return Err(Error::invalid_input(format!(
                "column-group layout requires new index '{}' (segment {}) file '{}' to record \
                 its {CONTENT_DIGEST_LEN}-byte BLAKE3-256 digest; the column-group layout does \
                 not accept digest-less new segments",
                self.name, self.uuid, file.path
            )));
        }
        let Some(recorded) = &self.content_digest else {
            return Err(Error::invalid_input(format!(
                "column-group layout requires new index '{}' (segment {}) to record \
                 content_digest; digest-less segments are only readable as legacy/imported data",
                self.name, self.uuid
            )));
        };
        let computed = content_digest_of(files)?;
        if computed != *recorded {
            return Err(Error::invalid_input(format!(
                "column-group layout index '{}' (segment {}) records a content_digest that does \
                 not match its files",
                self.name, self.uuid
            )));
        }
        Ok(())
    }

    /// Validate a column-group layout commit's treatment of one new segment.
    ///
    /// When `previous` names a segment already committed under the same UUID,
    /// the only reuse the layout permits is a relocation: same content digest,
    /// same owner and metadata, only the base and file materialization change.
    /// Anything else must be built under a new UUID. A UUID that is new to the
    /// manifest must carry the full content identity
    /// ([`Self::validate_new_segment_digests`]).
    pub fn validate_column_group_commit(&self, previous: Option<&Self>) -> Result<()> {
        match previous {
            Some(previous) => {
                if let Some(reason) = self.relocation_mismatch(previous) {
                    return Err(Error::invalid_input(format!(
                        "column-group layout does not allow replacing committed index segment \
                         {}: {reason}. A committed segment UUID may only be reused for a \
                         relocation (same content_digest, same owner, only base_id/files \
                         changed); rebuild the index under a new server-generated UUID instead",
                        self.uuid
                    )));
                }
                Ok(())
            }
            None => self.validate_new_segment_digests(),
        }
    }

    /// Why `candidate` is not a relocation of `previous`, or `None` when it is.
    ///
    /// A relocation reuses a committed segment UUID only for its existing
    /// content at a new location: the logical identity, coverage, build
    /// provenance, owner and `content_digest` are unchanged; only `base_id`
    /// and the materialization of `files` may differ. Both entries must record
    /// a `content_digest` and the previous `files`, when recorded, must match
    /// the candidate's entries as a set. Digest-less legacy/imported segments
    /// cannot relocate: without a digest nothing proves the bytes are the same.
    ///
    /// The candidate's own `files` must also agree with its `content_digest`
    /// when it records them, so a caller cannot claim an unchanged digest while
    /// pointing at other files.
    pub fn relocation_mismatch(&self, previous: &Self) -> Option<String> {
        if self.uuid != previous.uuid {
            return Some(format!(
                "segment {} is not the existing segment {}",
                self.uuid, previous.uuid
            ));
        }
        if self.column_group_id != previous.column_group_id {
            return Some(format!(
                "column-group owner changed from {:?} to {:?}; a segment cannot change owner",
                previous.column_group_id, self.column_group_id
            ));
        }
        let (Some(previous_digest), Some(candidate_digest)) =
            (&previous.content_digest, &self.content_digest)
        else {
            return Some(
                "both the previous segment and the replacement must record a content_digest; \
                 digest-less legacy/imported segments cannot relocate"
                    .to_string(),
            );
        };
        if previous_digest != candidate_digest {
            return Some(
                "content_digest changed; a relocation must keep the same content".to_string(),
            );
        }
        match (&previous.files, &self.files) {
            (Some(previous_files), Some(candidate_files)) => {
                if !same_file_set(previous_files, candidate_files) {
                    return Some(
                        "files differ from the previous segment; a relocation must keep the same \
                         (path, size, metadata size, digest) entries"
                            .to_string(),
                    );
                }
            }
            (Some(_), None) => {
                return Some(
                    "the replacement drops the file list; a relocation must keep the previous \
                     files"
                        .to_string(),
                );
            }
            // The previous entry predates persisted file lists. Materializing
            // them is allowed; the equal content_digest above is what pins the
            // bytes.
            (None, _) => {}
        }
        // Whenever the replacement records files, they must hash to the digest
        // both sides claim is unchanged.
        if let Some(candidate_files) = self.files.as_deref() {
            match content_digest_of(candidate_files) {
                Ok(computed) if computed == *candidate_digest => {}
                Ok(_) => {
                    return Some(
                        "content_digest does not match the replacement's files".to_string(),
                    );
                }
                Err(error) => {
                    return Some(format!(
                        "cannot verify the replacement's files against its content_digest: {error}"
                    ));
                }
            }
        }
        let mut expected = previous.clone();
        expected.base_id = self.base_id;
        expected.files = self.files.clone();
        if expected != *self {
            return Some(
                "fields other than base_id and files changed; a relocation may only move the \
                 segment or materialize its files"
                    .to_string(),
            );
        }
        let base_changed = self.base_id != previous.base_id;
        let materialized = previous.files.is_none() && self.files.is_some();
        if !base_changed && !materialized {
            return Some(
                "neither base_id nor files changed; use a new UUID to rebuild a segment"
                    .to_string(),
            );
        }
        None
    }

    /// Whether this entry is a valid relocation of `previous` under the
    /// column-group UUID-immutability rule; see [`Self::relocation_mismatch`].
    pub fn is_relocation_from(&self, previous: &Self) -> bool {
        self.relocation_mismatch(previous).is_none()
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
    ///     column_group_id: None,
    ///     content_digest: None,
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
    ///     column_group_id: None,
    ///     content_digest: None,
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

    /// Resolve the top-level schema fields an index depends on.
    ///
    /// The complete dependency set is `fields` ∪ `covering_fields`: writers
    /// persist a plugin's additional dependencies in `fields`, so the union is
    /// everything the segment was built from. Column-group membership is
    /// decided on top-level fields, so every dependency is translated through
    /// `owners` (see [`crate::format::top_level_owner_map`]) to the top-level
    /// field that owns it; a nested column belongs to its top-level ancestor.
    ///
    /// Returns `(mapped, unmapped)` in declaration order, deduplicated by
    /// dependency id: `mapped` pairs each dependency with its top-level owner,
    /// while `unmapped` lists dependency ids that are not schema fields (for
    /// example a reserved hidden column such as `_rowid`, or a dependency an
    /// older writer did not persist). An index with an unmapped dependency has
    /// no complete dependency set and cannot be attributed to a column group.
    pub fn dependency_owners(
        owners: &HashMap<i32, i32>,
        fields: &[i32],
        covering_fields: &[i32],
    ) -> (Vec<(i32, i32)>, Vec<i32>) {
        let mut mapped = Vec::with_capacity(fields.len() + covering_fields.len());
        let mut unmapped = Vec::new();
        let mut seen = HashSet::with_capacity(fields.len() + covering_fields.len());
        for field_id in fields.iter().chain(covering_fields.iter()).copied() {
            if !seen.insert(field_id) {
                continue;
            }
            match owners.get(&field_id) {
                Some(top_level) => mapped.push((field_id, *top_level)),
                None => unmapped.push(field_id),
            }
        }
        (mapped, unmapped)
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
        self.validate_content_digests()?;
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
        self.validate_content_digests()?;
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
            + self.content_digest.deep_size_of_children(context)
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
                        digest: f.digest,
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

        let metadata = Self {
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
            column_group_id: proto.column_group_id,
            content_digest: proto.content_digest,
            clustering_id: proto.clustering_id,
            metadata: proto.metadata,
            local_fragment_aliases,
            minor_version: proto.minor_version.unwrap_or_default(),
        };
        // A persisted digest of the wrong length is corrupt data, not a caller
        // mistake, so report it as a corrupt file rather than dropping it.
        if let Some(digest) = &metadata.content_digest
            && digest.len() != CONTENT_DIGEST_LEN
        {
            return Err(Error::corrupt_file_named(
                "index metadata",
                content_digest_length_error(&metadata.name, "content_digest", digest.len()),
            ));
        }
        for file in metadata.files.iter().flatten() {
            if let Some(digest) = &file.digest
                && digest.len() != CONTENT_DIGEST_LEN
            {
                return Err(Error::corrupt_file_named(
                    "index metadata",
                    content_digest_length_error(
                        &metadata.name,
                        &format!("file '{}' digest", file.path),
                        digest.len(),
                    ),
                ));
            }
        }
        Ok(metadata)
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
                        digest: f.digest.clone(),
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
            column_group_id: idx.column_group_id,
            content_digest: idx.content_digest.clone(),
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
            // Listing a directory does not read file contents; a writer that
            // computes file digests fills them where the bytes are written.
            digest: None,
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
            column_group_id: None,
            content_digest: None,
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

    /// Column-group ownership and content digests survive every conversion an
    /// index entry takes: manifest, transaction file, stored shape and cache.
    #[test]
    fn test_column_group_owner_and_content_digests_roundtrip() {
        let mut metadata = index_metadata_with(vec![7, 11], vec![11]);
        metadata.column_group_id = Some(0);
        metadata.content_digest = Some(vec![0xA5; CONTENT_DIGEST_LEN]);
        metadata.files = Some(vec![
            IndexFile {
                path: "index.idx".to_string(),
                size_bytes: 128,
                file_metadata_size_bytes: NonZero::new(64),
                digest: Some(vec![1; CONTENT_DIGEST_LEN]),
            },
            IndexFile {
                path: "auxiliary.idx".to_string(),
                size_bytes: 64,
                file_metadata_size_bytes: None,
                digest: None,
            },
        ]);

        let proto = metadata
            .to_manifest_proto(CoveringContract::Independent)
            .unwrap();
        assert_eq!(proto.column_group_id, Some(0));
        assert_eq!(proto.content_digest, Some(vec![0xA5; CONTENT_DIGEST_LEN]));
        assert_eq!(proto.files[0].digest, Some(vec![1; CONTENT_DIGEST_LEN]));
        assert_eq!(proto.files[1].digest, None);

        let decoded =
            IndexMetadata::from_manifest_proto(proto, CoveringContract::Independent).unwrap();
        assert_eq!(decoded.column_group_id, Some(0));
        assert_eq!(decoded.content_digest, metadata.content_digest);
        assert_eq!(decoded.files, metadata.files);
        // The independent contract stores only the keyed fields in `fields`;
        // the stored shape is what a reader sees back.
        assert_eq!(
            decoded,
            metadata
                .clone()
                .into_stored_shape(CoveringContract::Independent)
        );

        let transaction_proto = metadata.to_transaction_proto().unwrap();
        assert_eq!(transaction_proto.column_group_id, Some(0));
        assert_eq!(transaction_proto.content_digest, metadata.content_digest);
        assert_eq!(
            IndexMetadata::from_transaction_proto(transaction_proto).unwrap(),
            metadata
        );

        assert_eq!(
            metadata
                .clone()
                .into_stored_shape(CoveringContract::Independent),
            decoded
        );
        assert_eq!(
            IndexMetadata::try_from(pb::IndexMetadata::from(&metadata)).unwrap(),
            metadata
        );
    }

    /// Absent ownership and digests must not add wire fields, so entries written
    /// before the column-group layout keep their exact encoding.
    #[test]
    fn test_absent_owner_and_digests_do_not_emit_wire_fields() {
        let legacy = index_metadata_with(vec![0], vec![]);
        let proto = pb::IndexMetadata::from(&legacy);
        assert_eq!(proto.column_group_id, None);
        assert_eq!(proto.content_digest, None);
        assert!(proto.files.is_empty());

        let mut with_file = legacy;
        with_file.files = Some(vec![IndexFile {
            path: "index.idx".to_string(),
            size_bytes: 8,
            file_metadata_size_bytes: None,
            digest: None,
        }]);
        let proto = pb::IndexMetadata::from(&with_file);
        assert_eq!(proto.files.len(), 1);
        assert_eq!(proto.files[0].digest, None);

        // Decoding a legacy encoding and writing it again adds no new fields.
        let encoded = proto.encode_to_vec();
        let decoded = pb::IndexMetadata::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded.column_group_id, None);
        assert_eq!(decoded.content_digest, None);
        assert_eq!(decoded.files[0].digest, None);
        let reencoded = pb::IndexMetadata::from(&IndexMetadata::try_from(decoded).unwrap());
        assert_eq!(reencoded.column_group_id, None);
        assert_eq!(reencoded.content_digest, None);
        assert_eq!(reencoded.files[0].digest, None);
    }

    #[rstest]
    #[case::empty(0)]
    #[case::one_byte(1)]
    #[case::short(31)]
    #[case::long(33)]
    fn test_invalid_content_digest_lengths_are_rejected(#[case] len: usize) {
        // A segment digest of any length but 32 is rejected by writers ...
        let mut metadata = index_metadata_with(vec![0], vec![]);
        metadata.content_digest = Some(vec![0xAB; len]);
        let err = metadata.validate_content_digests().unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        assert!(err.to_string().contains("content_digest"), "got: {err}");
        assert!(
            err.to_string().contains(&format!("{len} bytes")),
            "got: {err}"
        );
        assert!(err.to_string().contains("32"), "got: {err}");
        for err in [
            metadata
                .to_manifest_proto(CoveringContract::Suffix)
                .expect_err("a bad digest must not be written to a manifest"),
            metadata
                .to_transaction_proto()
                .expect_err("a bad digest must not be written to a transaction"),
        ] {
            assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
            assert!(err.to_string().contains("content_digest"), "got: {err}");
        }

        // ... and by readers, as corrupt persisted data.
        for err in [
            IndexMetadata::try_from(pb::IndexMetadata::from(&metadata))
                .expect_err("a bad persisted digest must be rejected"),
            IndexMetadata::from_manifest_proto(
                pb::IndexMetadata::from(&metadata),
                CoveringContract::Suffix,
            )
            .expect_err("a bad persisted digest must be rejected"),
        ] {
            assert!(matches!(err, Error::CorruptFile { .. }), "got: {err:?}");
            assert!(err.to_string().contains("content_digest"), "got: {err}");
            assert!(
                err.to_string().contains(&format!("{len} bytes")),
                "got: {err}"
            );
        }

        // Per-file digests follow the same rule.
        let mut with_file = index_metadata_with(vec![0], vec![]);
        with_file.files = Some(vec![IndexFile {
            path: "index.idx".to_string(),
            size_bytes: 8,
            file_metadata_size_bytes: None,
            digest: Some(vec![0xCD; len]),
        }]);
        let err = with_file.validate_content_digests().unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        assert!(
            err.to_string().contains("file 'index.idx' digest"),
            "got: {err}"
        );
        assert!(
            err.to_string().contains(&format!("{len} bytes")),
            "got: {err}"
        );
        let err = IndexMetadata::try_from(pb::IndexMetadata::from(&with_file)).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "got: {err:?}");
        assert!(
            err.to_string().contains("file 'index.idx' digest"),
            "got: {err}"
        );
        let err = with_file
            .to_manifest_proto(CoveringContract::Suffix)
            .expect_err("a bad file digest must not be written");
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        assert!(
            err.to_string().contains("file 'index.idx' digest"),
            "got: {err}"
        );
    }

    /// Legacy and imported entries carry no digest. `None` must stay valid so
    /// every existing manifest and imported segment still decodes.
    #[test]
    fn test_absent_content_digests_are_valid_legacy_entries() {
        let legacy = index_metadata_with(vec![0], vec![]);
        legacy.validate_content_digests().unwrap();
        IndexMetadata::try_from(pb::IndexMetadata::from(&legacy)).unwrap();

        let mut legacy_files = legacy;
        legacy_files.files = Some(vec![
            IndexFile {
                path: "index.idx".to_string(),
                size_bytes: 8,
                file_metadata_size_bytes: None,
                digest: None,
            },
            IndexFile {
                path: "auxiliary.idx".to_string(),
                size_bytes: 16,
                file_metadata_size_bytes: NonZero::new(4),
                digest: None,
            },
        ]);
        legacy_files.validate_content_digests().unwrap();
        IndexMetadata::try_from(pb::IndexMetadata::from(&legacy_files)).unwrap();
    }

    #[test]
    fn test_group_ownership_helpers() {
        let root = index_metadata_with(vec![0], vec![]);
        assert!(!root.is_group_owned());
        assert_eq!(root.owner(), None);

        let mut group_zero = root.clone();
        group_zero.column_group_id = Some(0);
        assert!(group_zero.is_group_owned());
        assert_eq!(group_zero.owner(), Some(0));
        assert_eq!(group_zero.column_group_id, Some(0));

        let mut group_seven = root.clone();
        group_seven.column_group_id = Some(7);
        group_seven.base_id = Some(2);
        assert!(group_seven.is_group_owned());
        assert_eq!(group_seven.owner(), Some(7));

        // Root/global segments may sit on different bases; group-owned ones
        // must agree on owner and base.
        let mut root_on_base = root.clone();
        root_on_base.base_id = Some(2);
        assert!(root.same_owner_and_base(&root_on_base));
        assert!(root_on_base.same_owner_and_base(&root));
        assert!(group_seven.same_owner_and_base(&group_seven.clone()));
        assert!(!group_seven.same_owner_and_base(&group_zero));
        assert!(!group_zero.same_owner_and_base(&group_seven));

        let mut group_seven_other_base = group_seven.clone();
        group_seven_other_base.base_id = Some(3);
        assert!(!group_seven.same_owner_and_base(&group_seven_other_base));
        assert!(!group_seven_other_base.same_owner_and_base(&group_seven));

        let mut root_at_group_base = group_seven.clone();
        root_at_group_base.column_group_id = None;
        assert!(!root_at_group_base.same_owner_and_base(&group_seven));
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
            column_group_id: None,
            content_digest: None,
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
                    digest: Some(vec![0x24; CONTENT_DIGEST_LEN]),
                }]),
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
                column_group_id: None,
                content_digest: Some(vec![0x42; CONTENT_DIGEST_LEN]),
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
                column_group_id: Some(0),
                content_digest: None,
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
            assert_eq!(orig.column_group_id, rec.column_group_id);
            assert_eq!(orig.content_digest, rec.content_digest);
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
                    digest: None,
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

    /// Dependencies resolve to their top-level owner, deduplicate, and report
    /// ids that are not schema fields (such as a reserved hidden column)
    /// separately so callers can refuse to attribute the index to a group.
    #[test]
    fn test_dependency_owners_resolves_top_level_and_unmapped_fields() {
        let owners = HashMap::from([(1, 1), (21, 2), (31, 3), (32, 3)]);
        let (mapped, unmapped) = IndexMetadata::dependency_owners(&owners, &[1, 31, 21], &[32, 21]);
        assert_eq!(mapped, vec![(1, 1), (31, 3), (21, 2), (32, 3)]);
        assert!(unmapped.is_empty());

        // A reserved hidden column (-3 is `_rowid`) has no top-level owner.
        let (mapped, unmapped) = IndexMetadata::dependency_owners(&owners, &[1, -3], &[]);
        assert_eq!(mapped, vec![(1, 1)]);
        assert_eq!(unmapped, vec![-3]);

        let (mapped, unmapped) = IndexMetadata::dependency_owners(&owners, &[], &[]);
        assert!(mapped.is_empty());
        assert!(unmapped.is_empty());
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
            column_group_id: None,
            content_digest: None,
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

    #[test]
    fn relocation_requires_only_a_base_or_file_list_change() {
        let previous = index_metadata_with(vec![0], vec![]);
        let file = |path: &str| IndexFile {
            path: path.to_string(),
            size_bytes: 8,
            file_metadata_size_bytes: None,
            digest: None,
        };

        let mut moved = previous.clone();
        moved.base_id = Some(2);
        assert!(moved.is_relocated_from(&previous));
        moved.files = Some(vec![file("index.idx")]);
        assert!(
            moved.is_relocated_from(&previous),
            "relocation may materialize the file list"
        );

        let mut changed_version = moved.clone();
        changed_version.dataset_version += 1;
        assert!(!changed_version.is_relocated_from(&previous));

        let mut same_base = moved.clone();
        same_base.base_id = previous.base_id;
        assert!(!same_base.is_relocated_from(&previous));

        let mut changed_coverage = moved;
        changed_coverage.fragment_bitmap = Some(RoaringBitmap::from_iter([0]));
        assert!(!changed_coverage.is_relocated_from(&previous));

        let mut with_files = previous.clone();
        with_files.files = Some(vec![file("index.idx")]);
        let mut moved_with_files = with_files.clone();
        moved_with_files.base_id = Some(2);
        assert!(moved_with_files.is_relocated_from(&with_files));
        moved_with_files.files = Some(vec![file("replacement.idx")]);
        assert!(
            !moved_with_files.is_relocated_from(&with_files),
            "a recorded file list may only be materialized, not replaced"
        );

        // Ownership and content digest are part of the relocated identity.
        let digest = vec![0x11; CONTENT_DIGEST_LEN];
        let mut owned = previous.clone();
        owned.base_id = Some(1);
        owned.column_group_id = Some(3);
        owned.content_digest = Some(digest.clone());
        let mut owned_moved = owned.clone();
        owned_moved.base_id = Some(2);
        assert!(owned_moved.is_relocated_from(&owned));

        let mut changed_digest = owned_moved.clone();
        changed_digest.content_digest = Some(vec![0x22; CONTENT_DIGEST_LEN]);
        assert!(!changed_digest.is_relocated_from(&owned));

        let mut changed_owner = owned_moved;
        changed_owner.column_group_id = Some(4);
        assert!(!changed_owner.is_relocated_from(&owned));

        // A legacy digest-less entry cannot become digest-bearing through a
        // move: adding a digest changes content identity, not location.
        let mut legacy_moved = previous.clone();
        legacy_moved.base_id = Some(2);
        legacy_moved.content_digest = Some(digest);
        assert!(!legacy_moved.is_relocated_from(&previous));

        // Per-file digests are compared as part of the materialization.
        let file_digest = |digest: u8| IndexFile {
            digest: Some(vec![digest; CONTENT_DIGEST_LEN]),
            ..file("index.idx")
        };
        let mut with_file_digest = with_files;
        with_file_digest.files = Some(vec![file_digest(0x33)]);
        let mut moved_file_digest = with_file_digest.clone();
        moved_file_digest.base_id = Some(2);
        assert!(moved_file_digest.is_relocated_from(&with_file_digest));
        let mut replaced_file_digest = moved_file_digest;
        replaced_file_digest.files = Some(vec![file_digest(0x44)]);
        assert!(!replaced_file_digest.is_relocated_from(&with_file_digest));
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// Golden vectors for the frozen content-digest encoding. The expected
    /// digests were computed independently from the specification
    /// (`domain || u32_le(count) || entries`) with a standalone BLAKE3-256
    /// implementation, so a change to the encoding is caught here.
    #[test]
    fn test_content_digest_golden_vectors() {
        // Empty file list: domain || count = 0.
        assert_eq!(
            hex(&content_digest_of(&[]).unwrap()),
            "84ca891fdcd8a10b273c7afe3c957b70cfc12010174c0acc5a28f6fd73145ff3"
        );

        // One file: path "index.idx", size 1024, metadata size 64, digest
        // 0x00..=0x1f. Its encoding is
        //   6c616e63652e696e6465782e636f6e74656e745f6469676573742e7631
        //   01000000 09000000 696e6465782e696478 0004000000000000
        //   4000000000000000 000102...1f
        let single = IndexFile {
            path: "index.idx".into(),
            size_bytes: 1024,
            file_metadata_size_bytes: NonZero::new(64),
            digest: Some((0u8..32).collect()),
        };
        assert_eq!(
            hex(&content_digest_of(std::slice::from_ref(&single)).unwrap()),
            "b8c8b474c39eec5ee2ef87f51d4700a24278b922821d5b3375a5365ed7c5b750"
        );

        // Multiple files hash in path-byte order; input order does not matter.
        // The third path is non-ASCII UTF-8, which sorts after ASCII paths.
        let files = vec![
            IndexFile {
                path: "z.idx".into(),
                size_bytes: 4096,
                file_metadata_size_bytes: None,
                digest: Some(vec![0xAA; CONTENT_DIGEST_LEN]),
            },
            IndexFile {
                path: "a.idx".into(),
                size_bytes: 17,
                file_metadata_size_bytes: NonZero::new(9),
                digest: Some(vec![0xBB; CONTENT_DIGEST_LEN]),
            },
            IndexFile {
                path: "索引.idx".into(),
                size_bytes: 1,
                file_metadata_size_bytes: NonZero::new(2),
                digest: Some(vec![0xCC; CONTENT_DIGEST_LEN]),
            },
        ];
        let expected = "7e4d61cf650546ead4a8b0296f1ef359975aeaf80a2bf4b961bff7bd69f4ea71";
        assert_eq!(hex(&content_digest_of(&files).unwrap()), expected);
        let mut reversed = files.clone();
        reversed.reverse();
        assert_eq!(hex(&content_digest_of(&reversed).unwrap()), expected);

        // Every encoded component participates in the digest.
        let mut changed = files.clone();
        changed[0].size_bytes += 1;
        assert_ne!(hex(&content_digest_of(&changed).unwrap()), expected);
        let mut changed = files.clone();
        changed[0].file_metadata_size_bytes = NonZero::new(1);
        assert_ne!(hex(&content_digest_of(&changed).unwrap()), expected);
        let mut changed = files;
        changed[0].digest = Some(vec![0xAB; CONTENT_DIGEST_LEN]);
        assert_ne!(hex(&content_digest_of(&changed).unwrap()), expected);
    }

    #[test]
    fn test_content_digest_rejects_incomplete_and_duplicate_files() {
        let file = |path: &str, digest: Option<Vec<u8>>| IndexFile {
            path: path.into(),
            size_bytes: 8,
            file_metadata_size_bytes: None,
            digest,
        };

        // A file without a digest cannot be content-addressed.
        let err = content_digest_of(&[file("index.idx", None)]).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains("index.idx"), "{err}");
        assert!(err.to_string().contains("no digest"), "{err}");

        // A digest of any length but 32 bytes is rejected.
        for len in [0usize, 31, 33] {
            let err = content_digest_of(&[file("index.idx", Some(vec![0xAB; len]))]).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
            assert!(err.to_string().contains("index.idx"), "{err}");
            assert!(err.to_string().contains(&format!("{len} bytes")), "{err}");
        }

        // Duplicate paths are ambiguous: one path would name two entries.
        let good = Some(vec![0x11; CONTENT_DIGEST_LEN]);
        let err =
            content_digest_of(&[file("a.idx", good.clone()), file("a.idx", good)]).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains("repeats path 'a.idx'"), "{err}");
    }

    /// Golden vectors for the raw-file BLAKE3-256 digest. These are the
    /// official BLAKE3 test vectors for the empty input and "abc"; the raw
    /// bytes -- not a re-encoded metadata form -- are what `IndexFile.digest`
    /// pins.
    #[test]
    fn test_file_digest_golden_vectors() {
        assert_eq!(
            hex(&file_digest(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            hex(&file_digest(b"abc")),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        // The digest changes with the bytes and is always 32 bytes.
        assert_eq!(file_digest(b"abc").len(), CONTENT_DIGEST_LEN);
        assert_ne!(file_digest(b"abc"), file_digest(b"abd"));
    }

    #[tokio::test]
    async fn test_digest_index_files_reads_bytes_and_pins_content() {
        let store = Storage::memory();
        let dir = Path::from("_indices/01234567");
        store
            .put(&Path::from(format!("{dir}/index.idx")), b"hello")
            .await
            .unwrap();
        store
            .put(&Path::from(format!("{dir}/aux.idx")), b"world!")
            .await
            .unwrap();
        let mut files = vec![
            IndexFile {
                path: "index.idx".into(),
                size_bytes: 5,
                file_metadata_size_bytes: None,
                digest: None,
            },
            IndexFile {
                path: "aux.idx".into(),
                size_bytes: 6,
                file_metadata_size_bytes: None,
                digest: None,
            },
        ];
        digest_index_files(&store, &dir, &mut files).await.unwrap();
        assert_eq!(files[0].digest, Some(file_digest(b"hello")));
        assert_eq!(files[1].digest, Some(file_digest(b"world!")));
        let content = content_digest_of(&files).unwrap();
        assert_eq!(content.len(), CONTENT_DIGEST_LEN);
        assert_ne!(
            content,
            content_digest_of(&files[..1]).unwrap(),
            "both files must participate in the segment digest"
        );

        // A recorded size that disagrees with the bytes actually read fails
        // closed instead of pinning the wrong content.
        let mut stale = files.clone();
        stale[0].size_bytes = 999;
        let err = digest_index_files(&store, &dir, &mut stale)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string()
                .contains("changed while it was being written"),
            "{err}"
        );

        // Missing files fail with an IO error.
        let mut missing = vec![IndexFile {
            path: "absent.idx".into(),
            size_bytes: 1,
            file_metadata_size_bytes: None,
            digest: None,
        }];
        assert!(
            digest_index_files(&store, &dir, &mut missing)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn test_digest_index_files_preserves_nested_relative_paths() {
        // An index file path may contain subdirectories. Joining it as one
        // `Path::join` segment would percent-encode the slash and look for the
        // wrong object; the digest must read the real nested key.
        let store = Storage::memory();
        let dir = Path::from("_indices/01234567");
        let nested = "nested/inner/index.idx";
        store
            .put(&Path::from(format!("{dir}/{nested}")), b"nested bytes")
            .await
            .unwrap();
        let mut files = vec![IndexFile {
            path: nested.into(),
            size_bytes: 12,
            file_metadata_size_bytes: None,
            digest: None,
        }];
        digest_index_files(&store, &dir, &mut files).await.unwrap();
        assert_eq!(files[0].digest, Some(file_digest(b"nested bytes")));
    }

    #[test]
    fn test_validate_new_segment_digests_requires_full_content_identity() {
        let files = vec![IndexFile {
            path: "index.idx".into(),
            size_bytes: 16,
            file_metadata_size_bytes: None,
            digest: Some(vec![0x11; CONTENT_DIGEST_LEN]),
        }];
        let mut good = index_metadata_with(vec![0], vec![]);
        good.files = Some(files.clone());
        good.content_digest = Some(content_digest_of(&files).unwrap());
        good.validate_new_segment_digests().unwrap();

        // A new segment must persist its files.
        let mut no_files = good.clone();
        no_files.files = None;
        let err = no_files.validate_new_segment_digests().unwrap_err();
        assert!(err.to_string().contains("records no files"), "{err}");

        // Every file must carry a 32-byte digest.
        let mut no_digest = good.clone();
        no_digest.files = Some(vec![IndexFile {
            digest: None,
            ..files[0].clone()
        }]);
        no_digest.content_digest = None;
        let err = no_digest.validate_new_segment_digests().unwrap_err();
        assert!(
            err.to_string().contains("digest-less new segments"),
            "{err}"
        );
        assert!(err.to_string().contains("index.idx"), "{err}");

        // The segment digest must be present and match its files.
        let mut no_content_digest = good.clone();
        no_content_digest.content_digest = None;
        let err = no_content_digest
            .validate_new_segment_digests()
            .unwrap_err();
        assert!(err.to_string().contains("content_digest"), "{err}");
        let mut mismatched = good.clone();
        mismatched.content_digest = Some(vec![0x22; CONTENT_DIGEST_LEN]);
        let err = mismatched.validate_new_segment_digests().unwrap_err();
        assert!(
            err.to_string().contains("does not match its files"),
            "{err}"
        );

        // An empty file list is legal only with the canonical empty digest.
        let mut empty = good;
        empty.files = Some(Vec::new());
        empty.content_digest = Some(content_digest_of(&[]).unwrap());
        empty.validate_new_segment_digests().unwrap();

        // Legacy/imported digest-less data stays readable (validated for
        // length only), even though it is not publishable as new content.
        let mut legacy = index_metadata_with(vec![0], vec![]);
        legacy.files = Some(vec![IndexFile {
            path: "index.idx".into(),
            size_bytes: 16,
            file_metadata_size_bytes: None,
            digest: None,
        }]);
        legacy.validate_content_digests().unwrap();
        assert!(legacy.validate_new_segment_digests().is_err());
    }

    #[test]
    fn test_validate_column_group_commit_allows_only_relocation_reuse() {
        let files = vec![IndexFile {
            path: "index.idx".into(),
            size_bytes: 16,
            file_metadata_size_bytes: None,
            digest: Some(vec![0x33; CONTENT_DIGEST_LEN]),
        }];
        let content_digest = content_digest_of(&files).unwrap();
        let mut previous = index_metadata_with(vec![0], vec![]);
        previous.files = Some(files.clone());
        previous.content_digest = Some(content_digest.clone());
        previous.column_group_id = Some(7);

        // A relocated segment (only base changed) is the one allowed reuse.
        let mut relocated = previous.clone();
        relocated.base_id = Some(2);
        relocated
            .validate_column_group_commit(Some(&previous))
            .unwrap();

        // Same UUID with new content must use a new UUID instead.
        let mut rebuilt = relocated;
        rebuilt.files = Some(vec![IndexFile {
            digest: Some(vec![0x44; CONTENT_DIGEST_LEN]),
            size_bytes: 32,
            ..files[0].clone()
        }]);
        rebuilt.content_digest =
            Some(content_digest_of(rebuilt.files.as_deref().unwrap()).unwrap());
        let err = rebuilt
            .validate_column_group_commit(Some(&previous))
            .unwrap_err();
        assert!(
            err.to_string().contains("does not allow replacing"),
            "{err}"
        );
        assert!(err.to_string().contains("content_digest changed"), "{err}");

        // Digest-less legacy/imported segments cannot relocate.
        let mut legacy = previous;
        legacy.content_digest = None;
        legacy.files = Some(vec![IndexFile {
            digest: None,
            ..files[0].clone()
        }]);
        let mut moved_legacy = legacy.clone();
        moved_legacy.base_id = Some(2);
        let err = moved_legacy
            .validate_column_group_commit(Some(&legacy))
            .unwrap_err();
        assert!(err.to_string().contains("cannot relocate"), "{err}");

        // A brand-new UUID must carry the full content identity.
        let mut fresh = index_metadata_with(vec![0], vec![]);
        fresh.files = Some(vec![IndexFile {
            digest: None,
            ..files[0].clone()
        }]);
        assert!(fresh.validate_column_group_commit(None).is_err());
        let mut fresh = index_metadata_with(vec![0], vec![]);
        fresh.files = Some(files);
        fresh.content_digest = Some(content_digest);
        fresh.validate_column_group_commit(None).unwrap();
    }

    #[test]
    fn test_ensure_unique_index_uuids_rejects_duplicates_with_location() {
        let first = index_metadata_with(vec![0], vec![]);
        let mut second = index_metadata_with(vec![1], vec![]);
        second.uuid = first.uuid;
        second.name = "other_idx".into();
        let err = ensure_unique_index_uuids(&[first.clone(), second], "the root index section")
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains(&first.uuid.to_string()), "{err}");
        assert!(
            err.to_string().contains("duplicate index segment UUID"),
            "{err}"
        );
        assert!(err.to_string().contains("other_idx"), "{err}");
        ensure_unique_index_uuids(
            &[first, index_metadata_with(vec![1], vec![])],
            "the root index section",
        )
        .unwrap();
    }

    /// `relocation_mismatch` is the column-group UUID-immutability rule: a
    /// committed UUID may be reused only for the same content at another
    /// location, with a recorded digest on both sides.
    #[test]
    fn test_relocation_mismatch_requires_digest_owner_and_file_set() {
        let files = vec![
            IndexFile {
                path: "index.idx".into(),
                size_bytes: 128,
                file_metadata_size_bytes: NonZero::new(16),
                digest: Some(vec![0x33; CONTENT_DIGEST_LEN]),
            },
            IndexFile {
                path: "auxiliary.idx".into(),
                size_bytes: 64,
                file_metadata_size_bytes: None,
                digest: Some(vec![0x44; CONTENT_DIGEST_LEN]),
            },
        ];
        let content_digest = content_digest_of(&files).unwrap();
        let mut previous = index_metadata_with(vec![0], vec![]);
        previous.base_id = Some(1);
        previous.column_group_id = Some(3);
        previous.files = Some(files.clone());
        previous.content_digest = Some(content_digest);

        // Same content, owner and metadata, moved to another base: valid.
        let mut moved = previous.clone();
        moved.base_id = Some(2);
        assert_eq!(moved.relocation_mismatch(&previous), None);
        assert!(moved.is_relocation_from(&previous));

        // Reordered file list is the same set.
        let mut reordered_files = files.clone();
        reordered_files.reverse();
        let mut reordered = moved.clone();
        reordered.files = Some(reordered_files);
        assert!(reordered.is_relocation_from(&previous));

        // Different content digest cannot relocate.
        let mut changed_content = moved.clone();
        changed_content.content_digest = Some(vec![0x55; CONTENT_DIGEST_LEN]);
        let reason = changed_content.relocation_mismatch(&previous).unwrap();
        assert!(reason.contains("content_digest changed"), "{reason}");

        // Different owner cannot relocate.
        let mut changed_owner = moved.clone();
        changed_owner.column_group_id = Some(4);
        let reason = changed_owner.relocation_mismatch(&previous).unwrap();
        assert!(reason.contains("owner changed"), "{reason}");

        // Different file set cannot relocate even with the old digest.
        let mut changed_files = moved.clone();
        changed_files.files = Some(vec![IndexFile {
            path: "index.idx".into(),
            size_bytes: 129,
            file_metadata_size_bytes: NonZero::new(16),
            digest: Some(vec![0x33; CONTENT_DIGEST_LEN]),
        }]);
        let reason = changed_files.relocation_mismatch(&previous).unwrap();
        assert!(reason.contains("files differ"), "{reason}");

        // A non-placement field cannot change.
        let mut changed_name = moved.clone();
        changed_name.name = "other".into();
        let reason = changed_name.relocation_mismatch(&previous).unwrap();
        assert!(
            reason.contains("fields other than base_id and files changed"),
            "{reason}"
        );

        // Re-adding the same location and files is not a relocation.
        let reason = previous.relocation_mismatch(&previous).unwrap();
        assert!(
            reason.contains("neither base_id nor files changed"),
            "{reason}"
        );

        // Digest-less entries cannot relocate, in either direction.
        let mut digestless = moved;
        digestless.content_digest = None;
        let reason = digestless.relocation_mismatch(&previous).unwrap();
        assert!(reason.contains("content_digest"), "{reason}");
        let mut legacy = previous.clone();
        legacy.files = Some(vec![IndexFile {
            path: "index.idx".into(),
            size_bytes: 128,
            file_metadata_size_bytes: NonZero::new(16),
            digest: None,
        }]);
        legacy.content_digest = None;
        let mut legacy_moved = legacy.clone();
        legacy_moved.base_id = Some(2);
        let reason = legacy_moved.relocation_mismatch(&legacy).unwrap();
        assert!(reason.contains("content_digest"), "{reason}");

        // Materializing a previously unrecorded file list is allowed when the
        // digests agree.
        let mut no_files = previous;
        no_files.files = None;
        let mut materialized = no_files.clone();
        materialized.base_id = Some(2);
        materialized.files = Some(files.clone());
        assert_eq!(materialized.relocation_mismatch(&no_files), None);
        // Even at the same base, materialization is a placement change.
        let mut materialized_same_base = no_files.clone();
        materialized_same_base.files = Some(files);
        assert_eq!(materialized_same_base.relocation_mismatch(&no_files), None);
    }
}
