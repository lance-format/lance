// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Caches for Lance datasets. They are organized in a hierarchical manner to
//! avoid collisions.
//!
//!  GlobalMetadataCache
//!     │
//!     ├─► DSMetadataCache (prefixed by dataset URI)
//!     │    │
//!     └────┴──► FileMetadataCache (prefixed by file path)

use std::{borrow::Cow, collections::HashMap, ops::Deref};

use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{
    cache::{CacheKey, CacheKeySchema, KeyBuilder, LanceCache},
    utils::deletion::DeletionVector,
};
use lance_io::object_store::ObjectStore;
use lance_select::RowAddrMask;
use lance_table::io::commit::ManifestLocation;
use lance_table::system_index::frag_reuse::{CompactFragReuseIndex, FragReuseIndexDetails};
use lance_table::{
    format::{
        BasePath, DataFile, DeletionFile, DeletionFileType, IndexMetadata, Manifest,
        RowDatasetVersionSequence, RowIdMeta,
    },
    io::deletion::relative_deletion_file_path,
    rowids::{RowIdIndex, RowIdSequence},
};
use object_store::path::Path;
use uuid::Uuid;

use lance_table::transaction::Transaction;

/// A type-safe wrapper around a LanceCache that enforces namespaces for dataset metadata.
pub struct GlobalMetadataCache(pub(crate) LanceCache);

impl GlobalMetadataCache {
    /// Access the cache before applying a dataset URI prefix.
    pub fn cache(&self) -> &LanceCache {
        &self.0
    }

    pub fn for_dataset(&self, uri: &str) -> DSMetadataCache {
        // Create a sub-cache for the dataset by adding the URI as a key prefix.
        // This prevents collisions between different datasets.
        DSMetadataCache(self.0.with_key_prefix(uri))
    }
}

impl Clone for GlobalMetadataCache {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl DeepSizeOf for GlobalMetadataCache {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.0.deep_size_of_children(context)
    }
}

/// A type-safe wrapper around a LanceCache that enforces namespaces and keys
/// for dataset metadata.
pub struct DSMetadataCache(pub(crate) LanceCache);

impl Deref for DSMetadataCache {
    type Target = LanceCache;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

// Cache key types for type-safe cache access
#[derive(Debug)]
pub struct ManifestKey<'a> {
    pub version: u64,
    pub e_tag: Option<&'a str>,
}

impl CacheKey for ManifestKey<'_> {
    type ValueType = Manifest;
    fn key(&self) -> Cow<'_, str> {
        if let Some(e_tag) = self.e_tag {
            Cow::Owned(format!("manifest/{}/{}", self.version, e_tag))
        } else {
            Cow::Owned(format!("manifest/{}", self.version))
        }
    }
    fn type_name() -> &'static str {
        "Manifest"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.manifest-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.version);
        if let Some(e_tag) = self.e_tag {
            builder.write_some();
            builder.write_str(e_tag);
        } else {
            builder.write_none();
        }
    }
}

/// A transaction key for an already-scoped cache, such as a tagged snapshot.
#[derive(Debug)]
pub struct TransactionKey {
    pub version: u64,
}

impl CacheKey for TransactionKey {
    type ValueType = Transaction;
    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!("txn/{}", self.version))
    }
    fn type_name() -> &'static str {
        "Transaction"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.transaction-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.version);
    }
}

/// An ordinary transaction cache key for one published manifest generation.
#[doc(hidden)]
#[derive(Debug)]
pub struct ManifestTransactionKey<'a> {
    store: &'a str,
    location: &'a ManifestLocation,
    e_tag: &'a str,
}

impl<'a> ManifestTransactionKey<'a> {
    pub fn new(store: &'a ObjectStore, location: &'a ManifestLocation) -> Option<Self> {
        // A version number can be reused at the same path. Without an ETag,
        // there is no evidence that two callers observed the same publication.
        Some(Self {
            store: &store.store_prefix,
            location,
            e_tag: location.e_tag.as_deref()?,
        })
    }
}

impl CacheKey for ManifestTransactionKey<'_> {
    type ValueType = Transaction;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!(
            "txn/{}/{}/{}/{}",
            self.location.version, self.store, self.location.path, self.e_tag
        ))
    }

    fn type_name() -> &'static str {
        TransactionKey::type_name()
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.manifest-transaction-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.location.version);
        builder.write_str(self.store);
        builder.write_str(self.location.path.as_ref());
        builder.write_str(self.e_tag);
    }
}

#[derive(Debug)]
pub struct DeletionFileKey<'a> {
    fragment_id: u64,
    deletion_file: &'a DeletionFile,
    base_path: Option<&'a str>,
}

impl<'a> DeletionFileKey<'a> {
    pub fn try_new(
        fragment_id: u64,
        deletion_file: &'a DeletionFile,
        base_paths: &'a HashMap<u32, BasePath>,
    ) -> lance_core::Result<Self> {
        let base_path = match deletion_file.base_id {
            Some(base_id) if deletion_file.inline.is_none() => {
                let base = base_paths.get(&base_id).ok_or_else(|| {
                    lance_core::Error::invalid_input(format!(
                        "base_path id {} not found for deletion_file {:?}",
                        base_id, deletion_file
                    ))
                })?;
                if !base.is_dataset_root {
                    return Err(lance_core::Error::internal(format!(
                        "base_path id {} is not a dataset root for deletion_file {:?}",
                        base_id, deletion_file
                    )));
                }
                Some(base.path.as_str())
            }
            _ => None,
        };
        Ok(Self {
            fragment_id,
            deletion_file,
            base_path,
        })
    }
}

impl CacheKey for DeletionFileKey<'_> {
    type ValueType = DeletionVector;
    fn key(&self) -> Cow<'_, str> {
        if let Some(inline) = &self.deletion_file.inline {
            return Cow::Owned(format!("deletion/inline/{}", blake3::hash(inline)));
        }
        let location = relative_deletion_file_path(self.fragment_id, self.deletion_file);
        match (self.deletion_file.base_id, self.base_path) {
            (Some(base_id), Some(base_path)) => {
                Cow::Owned(format!("deletion/{base_id}/{base_path}/{location}"))
            }
            (Some(base_id), None) => Cow::Owned(format!("deletion/{base_id}/{location}")),
            (None, Some(base_path)) => Cow::Owned(format!("deletion/{base_path}/{location}")),
            (None, None) => Cow::Owned(format!("deletion/{location}")),
        }
    }
    fn type_name() -> &'static str {
        "DeletionVector"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.deletion-file-key", 4)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        if let Some(inline) = &self.deletion_file.inline {
            builder.write_variant(0);
            builder.write_bytes(inline);
            return;
        }
        builder.write_variant(if self.deletion_file.path.is_some() {
            1
        } else {
            2
        });
        if let Some(base_id) = self.deletion_file.base_id {
            builder.write_some();
            builder.write_u32(base_id);
        } else {
            builder.write_none();
        }
        if let Some(base_path) = self.base_path {
            builder.write_some();
            builder.write_str(base_path);
        } else {
            builder.write_none();
        }
        if let Some(path) = &self.deletion_file.path {
            builder.write_str(path);
        } else {
            builder.write_u64(self.fragment_id);
            builder.write_u64(self.deletion_file.read_version);
            builder.write_u64(self.deletion_file.id);
            builder.write_variant(match &self.deletion_file.file_type {
                DeletionFileType::Array => 0,
                DeletionFileType::Bitmap => 1,
            });
        }
    }
}

#[derive(Debug)]
pub struct RowAddrMaskKey<'a> {
    pub version: u64,
    /// A dataset dropped and recreated at the same URI restarts its version
    /// history at 1, so the manifest e-tag distinguishes mask entries from
    /// different dataset generations. Without an e-tag, scope the cache to
    /// the manifest's row visibility fingerprint.
    pub e_tag: Option<&'a str>,
    /// `Some(hash)` when the mask is restricted to a fragment subset; `None`
    /// when it covers all fragments in the dataset. Two consumers that ask
    /// for different subsets must not poison each other's cache entry.
    pub restrict_hash: Option<u64>,
}

impl CacheKey for RowAddrMaskKey<'_> {
    type ValueType = RowAddrMask;
    fn key(&self) -> Cow<'_, str> {
        match (self.e_tag, self.restrict_hash) {
            (None, None) => Cow::Owned(format!("row_addr_mask/{}", self.version)),
            (None, Some(hash)) => Cow::Owned(format!("row_addr_mask/{}/{hash:x}", self.version)),
            (Some(e_tag), None) => Cow::Owned(format!("row_addr_mask/{}/{e_tag}", self.version)),
            (Some(e_tag), Some(hash)) => {
                Cow::Owned(format!("row_addr_mask/{}/{e_tag}/{hash:x}", self.version))
            }
        }
    }
    fn type_name() -> &'static str {
        "RowAddrMask"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.row-address-mask-key", 2)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.version);
        if let Some(e_tag) = self.e_tag {
            builder.write_some();
            builder.write_str(e_tag);
        } else {
            builder.write_none();
        }
        if let Some(restrict_hash) = self.restrict_hash {
            builder.write_some();
            builder.write_u64(restrict_hash);
        } else {
            builder.write_none();
        }
    }
}

#[derive(Debug)]
pub struct RowIdSequenceKey<'a> {
    pub fragment_id: u64,
    /// Where the sequence is stored. A fragment id alone is not enough: this
    /// cache is namespaced by dataset URI only (see
    /// [`GlobalMetadataCache::for_dataset`]), and a dataset dropped and
    /// recreated at the same URI restarts fragment ids at 0, so a reused id
    /// would otherwise be served the earlier generation's sequence (#7645).
    /// The `row_id_meta` differentiates generations of dataset fragments.
    ///
    /// Any operation that changes which row ids a fragment holds also writes it
    /// new `row_id_meta`, so generations stay distinct; operations that leave
    /// row ids alone (deletes, added columns) leave it untouched and keep
    /// hitting the cache.
    ///
    /// For inline metadata the identity of the sequence *is* its encoded bytes,
    /// so the key uses
    /// [`InlineRowIds::digest`](lance_table::format::InlineRowIds::digest),
    /// which those bytes memoize on first use — an array-encoded sequence is
    /// 8 bytes per row, too much to rehash on every lookup.
    pub row_id_meta: &'a RowIdMeta,
    /// The data file the sequence is spilled to, when `row_id_meta` says it
    /// is one; identifies the contents the way an inline digest does.
    pub lineage_file: Option<&'a DataFile>,
}

impl CacheKey for RowIdSequenceKey<'_> {
    type ValueType = RowIdSequence;
    // Only the legacy display form. Identity comes from `write_key` below.
    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!("row_id_sequence/{}", self.fragment_id))
    }
    fn type_name() -> &'static str {
        "RowIdSequence"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.row-id-sequence-key", 2)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.fragment_id);
        match self.row_id_meta {
            RowIdMeta::Inline(data) => {
                builder.write_variant(0);
                builder.write_fixed_bytes(data.digest());
            }
            // The sequence lives in one of the fragment's data files, which is
            // named freshly per rewrite; the file identifies the contents the
            // way the inline digest does.
            RowIdMeta::Column => {
                builder.write_variant(1);
                match self.lineage_file {
                    Some(file) => {
                        builder.write_str(&file.path);
                        builder.write_u64(file.base_id.map_or(u64::MAX, u64::from));
                    }
                    None => builder.write_str(""),
                }
            }
        }
    }
}

/// Cache key for one of a fragment's per-row version sequences that is spilled
/// to a data file column.
///
/// Inline sequences are not cached: they decode straight from the manifest
/// bytes the fragment already holds.
#[derive(Debug)]
pub struct RowVersionSequenceKey<'a> {
    pub fragment_id: u64,
    /// Which sequence this is, by the reserved field id of its column.
    pub field_id: i32,
    /// The data file carrying the column, named freshly per rewrite, so its
    /// path identifies the contents the way an inline sequence's digest does.
    pub data_file: &'a DataFile,
}

impl CacheKey for RowVersionSequenceKey<'_> {
    type ValueType = RowDatasetVersionSequence;
    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!(
            "row_version_sequence/{}/{}",
            self.fragment_id, self.field_id
        ))
    }
    fn type_name() -> &'static str {
        "RowDatasetVersionSequence"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.row-version-sequence-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.fragment_id);
        builder.write_u64(self.field_id as u64);
        builder.write_str(&self.data_file.path);
        builder.write_u64(self.data_file.base_id.map_or(u64::MAX, u64::from));
    }
}

impl DSMetadataCache {
    /// Create a file-specific metadata cache with the given prefix.
    /// This is used by file readers and other components that need file-level caching.
    pub fn file_metadata_cache(&self, prefix: &Path) -> LanceCache {
        self.0.with_key_prefix(prefix.as_ref())
    }
}

/// Whole-dataset row-id lookup for one manifest and deletion mode.
#[derive(Debug)]
pub struct RowIdIndexKey<'a> {
    pub version: u64,
    /// Whether the index knows the deleted rows (it then maps them to `None`).
    /// An index built without deletion vectors reads no deletion file.
    pub with_deletions: bool,
    /// A dataset dropped and recreated at the same URI restarts its version
    /// history at 1, so a long-lived session's cache can otherwise return the
    /// previous incarnation's index for a version number the new incarnation
    /// now also holds. The e-tag disambiguates generations the same way
    /// [`ManifestKey::e_tag`] does. Without an e-tag, scope the cache to
    /// the manifest's row visibility fingerprint.
    pub e_tag: Option<&'a str>,
}

impl CacheKey for RowIdIndexKey<'_> {
    type ValueType = RowIdIndex;
    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!(
            "row_id_index/{}/{}/{}",
            self.version,
            self.with_deletions,
            self.e_tag.unwrap_or("")
        ))
    }
    fn type_name() -> &'static str {
        "RowIdIndex"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.row-id-index-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.version);
        builder.write_u64(self.with_deletions as u64);
        match self.e_tag {
            Some(e_tag) => {
                builder.write_some();
                builder.write_str(e_tag);
            }
            None => builder.write_none(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IndexMetadataKey<'a> {
    pub version: u64,
    pub store_identity: &'a str,
    pub e_tag: Option<&'a str>,
}

impl CacheKey for IndexMetadataKey<'_> {
    type ValueType = Vec<IndexMetadata>;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!(
            "{}:{}/{}/{}",
            self.store_identity.len(),
            self.store_identity,
            self.version,
            self.e_tag.unwrap_or("")
        ))
    }

    fn type_name() -> &'static str {
        "Vec<IndexMetadata>"
    }

    fn schema() -> CacheKeySchema {
        // v5 validates covered v4 FTS fragment membership on manifest reads.
        // v4 contains only manifest data. Earlier builds could also cache
        // inferred legacy index details under this key.
        // v3 entries carry each segment's clustering reference and metadata;
        // a v2 entry, written by a build that did not know those fields, holds
        // every segment unlabelled, and a writer trusting it would republish
        // the index section without the labels. v2 in turn holds every index
        // the manifest names where v1 held only the readable ones. On a
        // persistent backend shared with another release nothing but this
        // version stops each build from reading the other's entry as its own
        // meaning.
        CacheKeySchema::new("lance.index.metadata-key", 5)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_str(self.store_identity);
        builder.write_u64(self.version);
        match self.e_tag {
            Some(e_tag) => {
                builder.write_some();
                builder.write_str(e_tag);
            }
            None => builder.write_none(),
        }
    }

    fn codec() -> Option<lance_core::cache::CacheCodec> {
        Some(lance_table::format::index_metadata_codec())
    }
}

/// Decoded fragment reuse history with `index_version = 0`, keyed by
/// [`crate::frag_reuse::v0_cache_identity`].
#[derive(Debug)]
pub struct FragReuseIndexKey<'a> {
    pub uuid: &'a Uuid,
}

impl CacheKey for FragReuseIndexKey<'_> {
    type ValueType = CompactFragReuseIndex;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!("frag_reuse/{}", self.uuid))
    }

    fn type_name() -> &'static str {
        "FragReuseIndex"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.fragment-reuse-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_fixed_bytes(self.uuid.as_bytes());
    }
}

/// Decoded fragment reuse details of an external `details.binpb`, keyed by where the
/// file lives: a shallow clone's entry resolves to the source dataset's file. Each file
/// is written once, under a fresh entry UUID. A hit does not check the file still exists.
#[derive(Debug)]
pub struct FragReuseDetailsKey<'a> {
    pub store_identity: &'a str,
    pub path: &'a object_store::path::Path,
    pub offset: u64,
    pub size: u64,
}

impl CacheKey for FragReuseDetailsKey<'_> {
    type ValueType = FragReuseIndexDetails;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!(
            "frag_reuse_details/{}:{}/{}/{}/{}",
            self.store_identity.len(),
            self.store_identity,
            self.path,
            self.offset,
            self.size
        ))
    }

    fn type_name() -> &'static str {
        "FragReuseIndexDetails"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.fragment-reuse-details-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_str(self.store_identity);
        builder.write_str(self.path.as_ref());
        builder.write_u64(self.offset);
        builder.write_u64(self.size);
    }
}

/// The complete index listing with its fragment bitmaps translated through
/// version-zero fragment reuse history.
///
/// This memory-only projection uses the same snapshot identity as
/// [`IndexMetadataKey`], which stores the raw manifest entries. It contains no
/// inferred index details or query visibility decisions.
#[derive(Clone, Copy, Debug)]
pub struct DerivedIndexListingKey<'a> {
    pub version: u64,
    pub store_identity: &'a str,
    pub e_tag: Option<&'a str>,
}

impl CacheKey for DerivedIndexListingKey<'_> {
    type ValueType = Vec<IndexMetadata>;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!(
            "{}:{}/{}/{}",
            self.store_identity.len(),
            self.store_identity,
            self.version,
            self.e_tag.unwrap_or("")
        ))
    }

    fn type_name() -> &'static str {
        "Vec<IndexMetadata>"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.derived-listing-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_str(self.store_identity);
        builder.write_u64(self.version);
        match self.e_tag {
            Some(e_tag) => {
                builder.write_some();
                builder.write_str(e_tag);
            }
            None => builder.write_none(),
        }
    }

    // No `codec`: memory-only. See the type doc: the derived listing is
    // reader-capability dependent and must not be persisted across builds.
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use lance_table::rowids::write_row_ids;

    use super::*;

    #[tokio::test]
    async fn deletion_file_key_separates_storage_bases() {
        let cache = LanceCache::with_capacity(4096);
        let deletion_file = DeletionFile {
            read_version: 3,
            id: 4,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        };
        cache
            .insert_with_key(
                &DeletionFileKey {
                    fragment_id: 2,
                    deletion_file: &deletion_file,
                    base_path: None,
                },
                Arc::new(DeletionVector::NoDeletions),
            )
            .await;

        let deletion_file_on_other_base = DeletionFile {
            base_id: Some(7),
            ..deletion_file
        };
        assert!(
            cache
                .get_with_key(&DeletionFileKey {
                    fragment_id: 2,
                    deletion_file: &deletion_file_on_other_base,
                    base_path: Some("s3://bucket/base"),
                })
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn deletion_file_key_separates_explicit_paths() {
        let cache = LanceCache::with_capacity(4096);
        let deletion_file = DeletionFile {
            read_version: 3,
            id: 4,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: Some("_deletions/a.bin".to_string()),
            inline: None,
        };
        cache
            .insert_with_key(
                &DeletionFileKey {
                    fragment_id: 2,
                    deletion_file: &deletion_file,
                    base_path: None,
                },
                Arc::new(DeletionVector::NoDeletions),
            )
            .await;

        let other_path = DeletionFile {
            path: Some("_deletions/b.bin".to_string()),
            ..deletion_file.clone()
        };
        assert!(
            cache
                .get_with_key(&DeletionFileKey {
                    fragment_id: 2,
                    deletion_file: &other_path,
                    base_path: None,
                })
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn deletion_file_key_uses_base_and_path_identity() {
        let cache = LanceCache::with_capacity(4096);
        let first = DeletionFile {
            read_version: 3,
            id: 4,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: Some("_deletions/ab/0b2f8a3c-6d4e-4f10-9a7b-1c2d3e4f5a6b.bin".to_string()),
            inline: None,
        };
        let deletion_vector = Arc::new(DeletionVector::from_iter([1_u32]));
        cache
            .insert_with_key(
                &DeletionFileKey {
                    fragment_id: 42,
                    deletion_file: &first,
                    base_path: None,
                },
                deletion_vector.clone(),
            )
            .await;

        let renumbered = DeletionFile {
            read_version: 9,
            id: 99,
            ..first.clone()
        };
        let cached = cache
            .get_with_key(&DeletionFileKey {
                fragment_id: 43,
                deletion_file: &renumbered,
                base_path: None,
            })
            .await
            .expect("explicit path identity should depend only on (base_id, base_path, path)");
        assert!(Arc::ptr_eq(&cached, &deletion_vector));
        assert_eq!(
            DeletionFileKey {
                fragment_id: 42,
                deletion_file: &first,
                base_path: None,
            }
            .key(),
            DeletionFileKey {
                fragment_id: 43,
                deletion_file: &renumbered,
                base_path: None,
            }
            .key()
        );

        let other_base = DeletionFile {
            base_id: Some(7),
            ..first.clone()
        };
        assert!(
            cache
                .get_with_key(&DeletionFileKey {
                    fragment_id: 42,
                    deletion_file: &other_base,
                    base_path: Some("s3://bucket/base-a"),
                })
                .await
                .is_none()
        );

        let derived = DeletionFile {
            path: None,
            ..first
        };
        assert!(
            cache
                .get_with_key(&DeletionFileKey {
                    fragment_id: 42,
                    deletion_file: &derived,
                    base_path: None,
                })
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn deletion_file_key_separates_rebound_base_ids() {
        let cache = LanceCache::with_capacity(4096);
        let deletion_file = DeletionFile {
            read_version: 3,
            id: 4,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: Some(7),
            path: Some("_deletions/shared.bin".to_string()),
            inline: None,
        };
        let first_dv = Arc::new(DeletionVector::from_iter([1_u32]));
        let first_key = DeletionFileKey {
            fragment_id: 42,
            deletion_file: &deletion_file,
            base_path: Some("s3://bucket/a"),
        };
        let rebound_key = DeletionFileKey {
            fragment_id: 42,
            deletion_file: &deletion_file,
            base_path: Some("s3://bucket/b"),
        };

        cache.insert_with_key(&first_key, first_dv).await;

        assert!(cache.get_with_key(&rebound_key).await.is_none());
        assert_ne!(first_key.key(), rebound_key.key());
    }

    #[tokio::test]
    async fn deletion_file_key_uses_inline_bytes() {
        let cache = LanceCache::with_capacity(4096);
        let first = DeletionFile {
            read_version: 1,
            id: 1,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: Some(bytes::Bytes::from_static(b"first")),
        };
        let second = DeletionFile {
            inline: Some(bytes::Bytes::from_static(b"second")),
            ..first.clone()
        };
        let first_dv = Arc::new(DeletionVector::from_iter([1_u32]));
        cache
            .insert_with_key(
                &DeletionFileKey {
                    fragment_id: 0,
                    deletion_file: &first,
                    base_path: None,
                },
                first_dv.clone(),
            )
            .await;

        let same_bytes_different_frag = DeletionFile {
            read_version: 9,
            id: 99,
            ..first.clone()
        };
        let cached = cache
            .get_with_key(&DeletionFileKey {
                fragment_id: 42,
                deletion_file: &same_bytes_different_frag,
                base_path: None,
            })
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&cached, &first_dv));

        assert!(
            cache
                .get_with_key(&DeletionFileKey {
                    fragment_id: 0,
                    deletion_file: &second,
                    base_path: None,
                })
                .await
                .is_none()
        );
        assert_ne!(
            DeletionFileKey {
                fragment_id: 0,
                deletion_file: &first,
                base_path: None,
            }
            .key(),
            DeletionFileKey {
                fragment_id: 0,
                deletion_file: &second,
                base_path: None,
            }
            .key()
        );
    }

    #[tokio::test]
    async fn row_id_sequence_key_separates_fragment_generations() {
        // A dataset dropped and recreated at the same URI restarts fragment ids,
        // so the same id must not resolve to the earlier generation's sequence.
        let cache = LanceCache::with_capacity(4096);
        let first_generation = RowIdMeta::Inline(write_row_ids(&(0..100).into()).into());
        let key = RowIdSequenceKey {
            fragment_id: 0,
            row_id_meta: &first_generation,
            lineage_file: None,
        };
        cache
            .insert_with_key(&key, Arc::new(RowIdSequence::from(0..100)))
            .await;
        assert!(cache.get_with_key(&key).await.is_some());

        let second_generation = RowIdMeta::Inline(write_row_ids(&(100..160).into()).into());
        assert!(
            cache
                .get_with_key(&RowIdSequenceKey {
                    fragment_id: 0,
                    row_id_meta: &second_generation,
                    lineage_file: None,
                })
                .await
                .is_none()
        );
    }

    #[test]
    fn test_deletion_file_key_try_new_validates_base_paths() {
        let external = DeletionFile {
            read_version: 1,
            id: 7,
            num_deleted_rows: Some(1),
            file_type: DeletionFileType::Array,
            base_id: Some(7),
            path: Some("_deletions/custom.arrow".to_string()),
            inline: None,
        };
        let root_a =
            HashMap::from([(7, BasePath::new(7, "s3://bucket/a".to_string(), None, true))]);
        let root_b =
            HashMap::from([(7, BasePath::new(7, "s3://bucket/b".to_string(), None, true))]);

        let key_a = DeletionFileKey::try_new(0, &external, &root_a).unwrap();
        let key_b = DeletionFileKey::try_new(0, &external, &root_b).unwrap();
        assert_ne!(key_a.key(), key_b.key());

        let missing = HashMap::new();
        assert!(DeletionFileKey::try_new(0, &external, &missing).is_err());

        let non_root = HashMap::from([(
            7,
            BasePath::new(7, "s3://bucket/a".to_string(), None, false),
        )]);
        assert!(DeletionFileKey::try_new(0, &external, &non_root).is_err());

        let inline = DeletionFile {
            inline: Some(vec![1, 2, 3].into()),
            ..external
        };
        let inline_a = DeletionFileKey::try_new(0, &inline, &missing).unwrap();
        let inline_b = DeletionFileKey::try_new(0, &inline, &root_a).unwrap();
        assert_eq!(inline_a.key(), inline_b.key());
    }
}
