// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use bytes::Bytes;
use chrono::prelude::*;
use lance_core::deepsize::DeepSizeOf;
use lance_derive::async_trait;
use lance_file::datatypes::{Fields, FieldsWithMeta};
use lance_file::version::{ConcreteFileVersion, stable_file_version};
use lance_file::versions::v1::{
    encoding::populate_schema_dictionaries, reader::FileReader as V1FileReader,
};
use lance_io::storage::Path;
use lance_io::traits::{ProtoStruct, Reader};
use prost::Message;
use prost_types::Timestamp;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;
use uuid::Uuid;

use super::encoded_fragments::{EncodedFragmentCache, carry_encoded_fragments};
use super::{
    ClusteringDefinition, ColumnGroupDefinition, ColumnManifestRef, Fragment, InlineRowIds,
    RowIdMeta,
};
use crate::feature_flags::{
    COVERING_FLAGS, FLAG_COLUMN_GROUP_LAYOUT, FLAG_FRAGMENT_TREE, FLAG_STABLE_ROW_IDS,
    STICKY_READER_FLAGS, STICKY_WRITER_FLAGS, has_deprecated_v2_feature_flag,
};
use crate::format::fragment::DataFileFieldInterner;
use crate::format::pb;
use lance_core::cache::LanceCache;
use lance_core::datatypes::{Projectable, Schema};
use lance_core::{Error, Result};
use lance_io::storage::{Storage, StorageRegistry};
use lance_io::utils::read_struct;

/// Manifest of a dataset
///
///  * Schema
///  * Version
///  * Fragments.
///  * Indices.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct Manifest {
    /// Dataset schema.
    pub schema: Schema,

    /// Optional persistent identity shared by all versions and branches.
    pub table_uuid: Option<Uuid>,

    /// Dataset version
    pub version: u64,

    /// Branch name, None if the dataset is the main branch.
    pub branch: Option<String>,

    /// Version of the writer library that wrote this manifest.
    pub writer_version: Option<WriterVersion>,

    /// Fragments, the pieces to build the dataset.
    ///
    /// This list is stored in order, sorted by fragment id.  However, the fragment id
    /// sequence may have gaps.
    pub fragments: Arc<Vec<Fragment>>,

    /// The file position of the version aux data.
    pub version_aux_data: usize,

    /// The file position of the index metadata.
    pub index_section: Option<usize>,

    /// The creation timestamp with nanosecond resolution as 128-bit integer
    pub timestamp_nanos: u128,

    /// An optional string tag for this version
    pub tag: Option<String>,

    /// The reader flags
    pub reader_feature_flags: u64,

    /// The writer flags
    pub writer_feature_flags: u64,

    /// The max fragment id used so far
    /// None means never set, Some(0) means max ID used so far is 0
    pub max_fragment_id: Option<u32>,

    /// The highest field ID allocated since non-reusable field identity was activated.
    /// `None` means the dataset still uses the legacy live-reference allocator.
    pub max_allocated_field_id: Option<i32>,

    /// The path to the transaction file, relative to the root of the dataset
    pub transaction_file: Option<String>,

    /// The file position of the inline transaction content inside the manifest
    pub transaction_section: Option<usize>,

    /// Precomputed logic offset of each fragment
    /// accelerating the fragment search using offset ranges.
    fragment_offsets: Vec<usize>,

    /// The max row id used so far.
    pub next_row_id: u64,

    /// The storage format of the data files.
    pub data_storage_format: DataStorageFormat,

    /// Table configuration.
    pub config: HashMap<String, String>,

    /// Table metadata.
    ///
    /// This is a key-value map that can be used to store arbitrary metadata
    /// associated with the table. This is different than configuration, which
    /// is used to tell libraries how to read, write, or manage the table.
    pub table_metadata: HashMap<String, String>,

    /* external base paths */
    pub base_paths: HashMap<u32, BasePath>,

    /// Immutable clustering definitions referenced by fragment and index
    /// segment `clustering_id`. Every referenced definition stays in the
    /// manifest: a definition is removed only while nothing references it, and
    /// is never redefined in place.
    pub clustering: Vec<ClusteringDefinition>,

    /// Highest clustering ID ever allocated in this lineage; zero before the
    /// first. Allocation takes `max_clustering_id + 1` and the value never
    /// decreases, including after definition removal or restore.
    pub max_clustering_id: u32,

    /// Authoritative column-group definitions. Each definition carries the
    /// group's stable id, optional name/version, member field ids and data
    /// base; `column_manifests` only points at the group's storage object.
    /// Empty for datasets that do not use column groups (and for an empty B
    /// layout, where the layout flag is still paired and sticky).
    pub column_groups: Vec<ColumnGroupDefinition>,

    /// Highest column-group id ever allocated in this lineage. `None` means no
    /// group id has been allocated yet; `Some(0)` is a valid allocated mark.
    /// The mark never decreases and is retained even when the definitions are
    /// empty (all-spanning fallback, restore onto a pre-group snapshot).
    pub max_column_group_id: Option<u32>,

    /// References to immutable column-group manifests. The root manifest keeps
    /// the row dimension; data files whose fields all belong to one group are
    /// stored in the referenced group manifests instead. Empty for datasets
    /// that do not use column groups.
    pub column_manifests: Vec<ColumnManifestRef>,

    /// Ordered top-level `(name, field id)` pairs when the persisted root
    /// omits `fields` (schema sharding); the field definitions live in the
    /// referenced group manifests. Empty for the legacy layout, where the root
    /// carries the full schema.
    pub schema_directory: Vec<(String, i32)>,

    /// Encoded bytes of `fragments`, reused when this manifest, or one derived
    /// from it, is written. Ignored by equality.
    encoded_fragments: EncodedFragmentCache,
}

impl Projectable for Manifest {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn supports_list_element_pruning(&self) -> bool {
        // Overlays splice list values atomically. An automatically narrowed
        // base list would not match the overlay's full element type.
        self.fragments
            .iter()
            .all(|fragment| fragment.overlays.is_empty())
    }
}

// We use the most significant bit to indicate that a transaction is detached
pub const DETACHED_VERSION_MASK: u64 = 0x8000_0000_0000_0000;

/// Version carried by every uncommitted staged dataset.
pub const STAGED_VERSION: u64 = u64::MAX;

pub fn is_detached_version(version: u64) -> bool {
    version & DETACHED_VERSION_MASK != 0
}

fn compute_fragment_offsets(fragments: &[Fragment]) -> Vec<usize> {
    fragments
        .iter()
        .map(|f| f.num_rows().unwrap_or_default())
        .chain([0]) // Make the last offset to be the full-length of the dataset.
        .scan(0_usize, |offset, len| {
            let start = *offset;
            *offset += len;
            Some(start)
        })
        .collect()
}

#[derive(Default)]
pub struct ManifestSummary {
    pub total_fragments: u64,
    pub total_data_files: u64,
    pub total_files_size: u64,
    pub total_deletion_files: u64,
    pub total_data_file_rows: u64,
    pub total_deletion_file_rows: u64,
    pub total_rows: u64,
}

impl From<ManifestSummary> for BTreeMap<String, String> {
    fn from(summary: ManifestSummary) -> Self {
        let mut stats_map = Self::new();
        stats_map.insert(
            "total_fragments".to_string(),
            summary.total_fragments.to_string(),
        );
        stats_map.insert(
            "total_data_files".to_string(),
            summary.total_data_files.to_string(),
        );
        stats_map.insert(
            "total_files_size".to_string(),
            summary.total_files_size.to_string(),
        );
        stats_map.insert(
            "total_deletion_files".to_string(),
            summary.total_deletion_files.to_string(),
        );
        stats_map.insert(
            "total_data_file_rows".to_string(),
            summary.total_data_file_rows.to_string(),
        );
        stats_map.insert(
            "total_deletion_file_rows".to_string(),
            summary.total_deletion_file_rows.to_string(),
        );
        stats_map.insert("total_rows".to_string(), summary.total_rows.to_string());
        stats_map
    }
}

impl Manifest {
    /// Whether this table requires independently addressed Managed Blob support.
    pub fn has_managed_blobs(&self) -> bool {
        self.reader_feature_flags & crate::feature_flags::FLAG_MANAGED_BLOBS != 0
    }

    /// Whether fragment records for this manifest live in a fragment tree.
    ///
    /// Reader feature flag bit 12 ([`FLAG_FRAGMENT_TREE`]) is the bit the format
    /// assigns to that layout: the fragments list is empty and the records live
    /// in the protobuf `fragment_tree`. This runtime does not keep the tree.
    /// Readers reject the flag, and decoding a manifest drops the field, so the
    /// value here is only that reader bit. The same bit on the writer flags is
    /// the writer requirement and does not by itself relocate the records.
    pub fn uses_fragment_tree(&self) -> bool {
        self.reader_feature_flags & FLAG_FRAGMENT_TREE != 0
    }

    /// Whether this table has activated version 1 zone write seeds.
    pub fn has_zone_write_seeds(&self) -> bool {
        self.reader_feature_flags & crate::feature_flags::FLAG_ZONE_WRITE_SEEDS != 0
            && self.writer_feature_flags & crate::feature_flags::FLAG_ZONE_WRITE_SEEDS != 0
    }

    pub fn new(
        schema: Schema,
        fragments: Arc<Vec<Fragment>>,
        data_storage_format: DataStorageFormat,
        base_paths: HashMap<u32, BasePath>,
    ) -> Self {
        let fragment_offsets = compute_fragment_offsets(&fragments);

        Self {
            schema,
            table_uuid: None,
            version: 1,
            branch: None,
            writer_version: Some(WriterVersion::default()),
            fragments,
            version_aux_data: 0,
            index_section: None,
            timestamp_nanos: 0,
            tag: None,
            reader_feature_flags: 0, // These will be set on commit
            writer_feature_flags: 0, // These will be set on commit
            max_fragment_id: None,
            max_allocated_field_id: None,
            transaction_file: None,
            transaction_section: None,
            fragment_offsets,
            next_row_id: 0,
            data_storage_format,
            config: HashMap::new(),
            table_metadata: HashMap::new(),
            base_paths,
            clustering: Vec::new(),
            max_clustering_id: 0,
            column_groups: Vec::new(),
            max_column_group_id: None,
            column_manifests: Vec::new(),
            schema_directory: Vec::new(),
            encoded_fragments: EncodedFragmentCache::default(),
        }
    }

    pub fn new_from_previous(
        previous: &Self,
        schema: Schema,
        fragments: Arc<Vec<Fragment>>,
    ) -> Self {
        let fragment_offsets = compute_fragment_offsets(&fragments);

        Self {
            schema,
            table_uuid: previous.table_uuid,
            version: previous.version + 1,
            branch: previous.branch.clone(),
            writer_version: Some(WriterVersion::default()),
            fragments,
            version_aux_data: 0,
            index_section: None, // Caller should update index if they want to keep them.
            timestamp_nanos: 0,  // This will be set on commit
            tag: None,
            reader_feature_flags: previous.reader_feature_flags & STICKY_READER_FLAGS,
            writer_feature_flags: previous.writer_feature_flags & STICKY_WRITER_FLAGS,
            // Legacy manifests written before 0.31.0 omit `max_fragment_id`
            // when it is 0. Infer it from `previous` so deleting fragments
            // cannot reset the high-water mark and reuse an already-allocated ID.
            max_fragment_id: previous
                .max_fragment_id()
                .and_then(|id| u32::try_from(id).ok()),
            max_allocated_field_id: previous.max_allocated_field_id,
            transaction_file: None,
            transaction_section: None,
            fragment_offsets,
            next_row_id: previous.next_row_id,
            data_storage_format: previous.data_storage_format.clone(),
            config: previous.config.clone(),
            table_metadata: previous.table_metadata.clone(),
            base_paths: previous.base_paths.clone(),
            clustering: previous.clustering.clone(),
            max_clustering_id: previous.max_clustering_id,
            // Definitions and the group-id high-water mark are inherited like
            // the clustering definitions above: a derived manifest must not
            // lose group identity or hand out an id that was already used.
            column_groups: previous.column_groups.clone(),
            max_column_group_id: previous.max_column_group_id,
            column_manifests: previous.column_manifests.clone(),
            schema_directory: Vec::new(),
            encoded_fragments: EncodedFragmentCache::default(),
        }
    }

    /// Performs a shallow_clone of the manifest entirely in memory without:
    /// - Any persistent storage operations
    /// - Modifications to the original data
    /// - If the shallow clone is for branch, ref_name is the source branch
    pub fn shallow_clone(
        &self,
        ref_name: Option<String>,
        ref_path: String,
        ref_base_id: u32,
        branch_name: Option<String>,
        transaction_file: String,
    ) -> Self {
        let cloned_fragments = self
            .fragments
            .as_ref()
            .iter()
            .map(|fragment| {
                let mut cloned_fragment = fragment.clone();
                for file in cloned_fragment.referenced_lance_files_mut() {
                    if file.base_id.is_none() {
                        file.base_id = Some(ref_base_id);
                    }
                }

                if let Some(deletion) = &mut cloned_fragment.deletion_file
                    && deletion.base_id.is_none()
                {
                    deletion.base_id = Some(ref_base_id);
                }
                cloned_fragment
            })
            .collect::<Vec<_>>();

        Self {
            schema: self.schema.clone(),
            table_uuid: self.table_uuid,
            version: self.version,
            branch: branch_name,
            writer_version: self.writer_version.clone(),
            fragments: Arc::new(cloned_fragments),
            version_aux_data: self.version_aux_data,
            index_section: None, // These will be set on commit
            timestamp_nanos: self.timestamp_nanos,
            tag: None,
            // Not derivable from the manifest, so it would be lost like any other
            // zeroed word: a clone of a table with covering indexes would come
            // back unfenced, and since the clone copies the index metadata
            // wholesale -- `covering_fields` included -- a build that predates
            // covering could then open it and read carried columns as keyed ones.
            // Kept unconditionally rather than derived from the cloned indexes:
            // over-fencing a clone is harmless, under-fencing one is not. The
            // independent-layout bit goes with it, so the cloned entries are
            // written back under the contract they were read with.
            // Sticky capabilities are also retained because the clone keeps the
            // source file identities that require them. So are stable row ids:
            // they are otherwise derived from the fragments, so a clone of a table
            // whose rows were all deleted would lose them and stop assigning ids
            // from `next_row_id`.
            reader_feature_flags: self.reader_feature_flags
                & (COVERING_FLAGS | STICKY_READER_FLAGS | FLAG_STABLE_ROW_IDS),
            writer_feature_flags: self.writer_feature_flags
                & (COVERING_FLAGS | STICKY_WRITER_FLAGS | FLAG_STABLE_ROW_IDS),
            max_fragment_id: self.max_fragment_id,
            max_allocated_field_id: self.max_allocated_field_id,
            transaction_file: (!transaction_file.is_empty()).then_some(transaction_file),
            transaction_section: None,
            fragment_offsets: self.fragment_offsets.clone(),
            next_row_id: self.next_row_id,
            data_storage_format: self.data_storage_format.clone(),
            config: self.config.clone(),
            base_paths: {
                let mut base_paths = self.base_paths.clone();
                let base_path = BasePath::new(ref_base_id, ref_path, ref_name, true);
                base_paths.insert(ref_base_id, base_path);
                base_paths
            },
            table_metadata: self.table_metadata.clone(),
            // The clone keeps the source fragments and segments, so it keeps
            // the definitions they reference and the allocation high-water mark.
            clustering: self.clustering.clone(),
            max_clustering_id: self.max_clustering_id,
            // The clone keeps the source group objects and their identity; the
            // group-id high-water mark goes with them.
            column_groups: self.column_groups.clone(),
            max_column_group_id: self.max_column_group_id,
            // A clone keeps the source group objects; preserving the refs lets
            // the clone's writer reuse unchanged groups. Paths are resolved
            // against the clone's own base, so clone/branch of a grouped
            // dataset is refused by the higher layers until that is modeled.
            column_manifests: self.column_manifests.clone(),
            schema_directory: Vec::new(),
            encoded_fragments: EncodedFragmentCache::default(),
        }
    }

    /// Encoded `pb::DataFragment` bytes of `fragments`, by position, if the
    /// cached encodings describe the current fragment list. A `None` entry is
    /// a fragment that has to be encoded when the manifest is written.
    pub(crate) fn encoded_fragments(&self) -> Option<&[Option<Bytes>]> {
        self.encoded_fragments.get(&self.fragments)
    }

    /// Record `encoded[i]` as the encoded bytes of `fragments[i]`; the entries
    /// are slices of one buffer of `retained_bytes` bytes.
    pub(crate) fn set_encoded_fragments(
        &mut self,
        encoded: Vec<Option<Bytes>>,
        retained_bytes: usize,
    ) {
        self.encoded_fragments =
            EncodedFragmentCache::new(&self.fragments, encoded, retained_bytes);
    }

    /// Detach cached encodings matching the current fragment list so the caller
    /// can mutate `fragments` in place without cloning the `Vec`.
    pub(crate) fn take_encoded_fragments(&mut self) -> Option<(Vec<Option<Bytes>>, usize)> {
        let retained_bytes = self.encoded_fragments.retained_bytes();
        let encoded = self.encoded_fragments.get(&self.fragments)?.to_vec();
        self.encoded_fragments = EncodedFragmentCache::default();
        Some((encoded, retained_bytes))
    }

    /// Reuse `previous`'s encoded bytes for every fragment of this manifest
    /// that was taken unchanged from `previous`.
    ///
    /// `changed_ids` must hold the id of every fragment this manifest added,
    /// replaced or modified relative to `previous`. Callers derive it from the
    /// transaction's own bookkeeping; fragments are never compared by content.
    pub(crate) fn reuse_encoded_fragments(&mut self, previous: &Self, changed_ids: &[u64]) {
        let Some(previous_encoded) = previous.encoded_fragments() else {
            return;
        };
        let encoded = carry_encoded_fragments(
            &previous.fragments,
            previous_encoded,
            &self.fragments,
            changed_ids,
        );
        self.set_encoded_fragments(encoded, previous.encoded_fragments.retained_bytes());
    }

    /// Return the `timestamp_nanos` value as a Utc DateTime
    pub fn timestamp(&self) -> DateTime<Utc> {
        let nanos = self.timestamp_nanos % 1_000_000_000;
        let seconds = ((self.timestamp_nanos - nanos) / 1_000_000_000) as i64;
        Utc.from_utc_datetime(
            &DateTime::from_timestamp(seconds, nanos as u32)
                .unwrap_or_default()
                .naive_utc(),
        )
    }

    /// Set the `timestamp_nanos` value from a Utc DateTime
    pub fn set_timestamp(&mut self, nanos: u128) {
        self.timestamp_nanos = nanos;
    }

    /// Get a mutable reference to the config
    pub fn config_mut(&mut self) -> &mut HashMap<String, String> {
        &mut self.config
    }

    /// Get a mutable reference to the table metadata
    pub fn table_metadata_mut(&mut self) -> &mut HashMap<String, String> {
        &mut self.table_metadata
    }

    /// Get a mutable reference to the schema metadata
    pub fn schema_metadata_mut(&mut self) -> &mut HashMap<String, String> {
        &mut self.schema.metadata
    }

    /// Get a mutable reference to the field metadata for a specific field id
    ///
    /// Returns None if the field does not exist in the schema.
    pub fn field_metadata_mut(&mut self, field_id: i32) -> Option<&mut HashMap<String, String>> {
        self.schema
            .field_by_id_mut(field_id)
            .map(|field| &mut field.metadata)
    }

    /// Set the `config` from an iterator
    #[deprecated(note = "Use config_mut() for direct access to config HashMap")]
    pub fn update_config(&mut self, upsert_values: impl IntoIterator<Item = (String, String)>) {
        self.config.extend(upsert_values);
    }

    /// Delete `config` keys using a slice of keys
    #[deprecated(note = "Use config_mut() for direct access to config HashMap")]
    pub fn delete_config_keys(&mut self, delete_keys: &[&str]) {
        self.config
            .retain(|key, _| !delete_keys.contains(&key.as_str()));
    }

    /// Replaces the schema metadata with the given key-value pairs.
    #[deprecated(note = "Use schema_metadata_mut() for direct access to schema metadata HashMap")]
    pub fn replace_schema_metadata(&mut self, new_metadata: HashMap<String, String>) {
        self.schema.metadata = new_metadata;
    }

    /// Replaces the metadata of the field with the given id with the given key-value pairs.
    ///
    /// If the field does not exist in the schema, this is a no-op.
    #[deprecated(
        note = "Use field_metadata_mut(field_id) for direct access to field metadata HashMap"
    )]
    pub fn replace_field_metadata(
        &mut self,
        field_id: i32,
        new_metadata: HashMap<String, String>,
    ) -> Result<()> {
        if let Some(field) = self.schema.field_by_id_mut(field_id) {
            field.metadata = new_metadata;
            Ok(())
        } else {
            Err(Error::invalid_input(format!(
                "Field with id {} does not exist for replace_field_metadata",
                field_id
            )))
        }
    }

    /// Copy inline row ids out of the manifest buffer they were decoded from
    /// when they are a small share of it.
    ///
    /// Inline row ids decoded from a `Bytes` buffer are slices of that buffer
    /// (see [`InlineRowIds`]), and a slice keeps the whole allocation alive.
    /// That is the right trade when the row ids are most of the manifest, as
    /// they are for a compacted stable-row-id table, but a manifest whose row
    /// ids are a few percent of its bytes would pin the rest for nothing.
    /// `buffer_len` is the size of the decoded buffer.
    pub fn detach_sparse_inline_row_ids(&mut self, buffer_len: usize) {
        let inline_bytes: usize = self
            .fragments
            .iter()
            .filter_map(|fragment| match &fragment.row_id_meta {
                Some(RowIdMeta::Inline(data)) => Some(data.len()),
                _ => None,
            })
            .sum();
        // Keep the slices while the row ids are at least a quarter of the buffer.
        if inline_bytes == 0 || inline_bytes.saturating_mul(4) >= buffer_len {
            return;
        }
        for fragment in Arc::make_mut(&mut self.fragments) {
            if let Some(RowIdMeta::Inline(data)) = &fragment.row_id_meta {
                let copied = InlineRowIds::from(Bytes::copy_from_slice(data));
                fragment.row_id_meta = Some(RowIdMeta::Inline(copied));
            }
        }
    }

    /// Check the current fragment list and update the high water mark
    pub fn update_max_fragment_id(&mut self) {
        // If there are no fragments, don't update max_fragment_id
        if self.fragments.is_empty() {
            return;
        }

        let max_fragment_id = self
            .fragments
            .iter()
            .map(|f| f.id)
            .max()
            .unwrap() // Safe because we checked fragments is not empty
            .try_into()
            .unwrap();

        match self.max_fragment_id {
            None => {
                // First time being set
                self.max_fragment_id = Some(max_fragment_id);
            }
            Some(current_max) => {
                // Only update if the computed max is greater than current
                // This preserves the high water mark even when fragments are deleted
                if max_fragment_id > current_max {
                    self.max_fragment_id = Some(max_fragment_id);
                }
            }
        }
    }

    /// Return the max fragment id.
    /// Note this does not support recycling of fragment ids.
    ///
    /// This will return None if there are no fragments and max_fragment_id was never set.
    pub fn max_fragment_id(&self) -> Option<u64> {
        if let Some(max_id) = self.max_fragment_id {
            // Return the stored high water mark
            Some(max_id.into())
        } else {
            // Not yet set, compute from fragment list
            self.fragments.iter().map(|f| f.id).max()
        }
    }

    /// The fragment with id `id`. Relies on the fragment list being sorted by
    /// id.
    pub fn fragment_by_id(&self, id: u64) -> Option<&Fragment> {
        self.fragments
            .binary_search_by_key(&id, |fragment| fragment.id)
            .ok()
            .map(|index| &self.fragments[index])
    }

    /// Returns the fragment with `id`, falling back to a linear scan for legacy
    /// manifests that are unsorted (Lance <= 0.10) or contain duplicate IDs
    /// (Lance <= 0.16).
    ///
    /// Callers should confirm `id` is present (for example via a fragment
    /// bitmap) before calling this, because absent IDs trigger a linear scan.
    pub fn find_present_fragment(&self, id: u64) -> Option<&Fragment> {
        let fragments = self.fragments.as_slice();
        let index = fragments.partition_point(|fragment| fragment.id < id);
        match fragments.get(index) {
            Some(fragment) if fragment.id == id => Some(fragment),
            _ => fragments.iter().find(|fragment| fragment.id == id),
        }
    }

    /// Get the highest field ID that may not be allocated again.
    ///
    /// This is different than [Schema::max_field_id] because it also considers
    /// the field ids in the data files that have been dropped from the schema,
    /// including overlay files referenced by fragments.
    pub fn max_field_id(&self) -> i32 {
        self.max_allocated_field_id
            .unwrap_or_else(|| self.max_referenced_field_id())
    }

    pub(crate) fn max_referenced_field_id(&self) -> i32 {
        let schema_max_id = self.schema.max_field_id().unwrap_or(-1);
        let fragment_max_id = self
            .fragments
            .iter()
            .flat_map(|fragment| {
                fragment
                    .referenced_lance_files()
                    .flat_map(|file| file.fields.iter())
            })
            .copied()
            .max()
            .unwrap_or(-1);
        schema_max_id.max(fragment_max_id)
    }

    /// Whether the non-reusable-field-ID allocation contract is active.
    pub fn uses_non_reusable_field_ids(&self) -> bool {
        self.max_allocated_field_id.is_some()
    }

    /// Activate non-reusable field IDs at the maximum ID visible in this snapshot.
    pub fn activate_non_reusable_field_ids(&mut self) {
        if self.max_allocated_field_id.is_none() {
            self.max_allocated_field_id = Some(self.max_referenced_field_id());
        }
    }

    /// Advance the persistent field-ID high-water mark to cover this manifest.
    pub fn update_max_field_id(&mut self) {
        let max_referenced_field_id = self.max_referenced_field_id();
        if let Some(max_allocated_field_id) = &mut self.max_allocated_field_id {
            *max_allocated_field_id = (*max_allocated_field_id).max(max_referenced_field_id);
        }
    }

    /// Return the fragments that are newer than the given manifest.
    /// Note this does not support recycling of fragment ids.
    pub fn fragments_since(&self, since: &Self) -> Result<Vec<Fragment>> {
        if since.version >= self.version {
            return Err(Error::invalid_input(format!(
                "fragments_since: given version {} is newer than manifest version {}",
                since.version, self.version
            )));
        }
        let start = since.max_fragment_id();
        Ok(self
            .fragments
            .iter()
            .filter(|&f| start.map(|s| f.id > s).unwrap_or(true))
            .cloned()
            .collect())
    }

    /// Find the fragments that contain the rows, identified by the offset range.
    ///
    /// Note that the offsets are the logical offsets of rows, not row IDs.
    ///
    ///
    /// Parameters
    /// ----------
    /// range: `Range<usize>`
    ///     Offset range
    ///
    /// Returns
    /// -------
    /// Vec<(usize, Fragment)>
    ///    A vector of `(starting_offset_of_fragment, fragment)` pairs.
    ///
    pub fn fragments_by_offset_range(&self, range: Range<usize>) -> Vec<(usize, &Fragment)> {
        let start = range.start;
        let end = range.end;
        let idx = self
            .fragment_offsets
            .binary_search(&start)
            .unwrap_or_else(|idx| idx - 1);

        let mut fragments = vec![];
        for i in idx..self.fragments.len() {
            if self.fragment_offsets[i] >= end
                || self.fragment_offsets[i] + self.fragments[i].num_rows().unwrap_or_default()
                    <= start
            {
                break;
            }
            fragments.push((self.fragment_offsets[i], &self.fragments[i]));
        }

        fragments
    }

    /// Whether the dataset uses stable row ids.
    pub fn uses_stable_row_ids(&self) -> bool {
        self.reader_feature_flags & FLAG_STABLE_ROW_IDS != 0
    }

    /// Whether this manifest carries any column-group state: definitions, the
    /// group-id high-water mark, group references, the (paired, sticky) B
    /// layout flag, or a sharded schema directory.
    pub fn has_column_groups(&self) -> bool {
        !self.column_groups.is_empty()
            || self.max_column_group_id.is_some()
            || !self.column_manifests.is_empty()
            || !self.schema_directory.is_empty()
            || (self.reader_feature_flags | self.writer_feature_flags) & FLAG_COLUMN_GROUP_LAYOUT
                != 0
    }

    /// Return a copy with column-group state removed, for transports that cannot
    /// resolve group objects (column-group design v3.4 §9.6).
    ///
    /// Dropping the group refs from a grouped table would lose the group
    /// definitions, group-owned indices, schema directory and high-water state,
    /// and could turn a grouped root into an unreadable or dangling manifest.
    /// A grouped manifest is therefore refused instead of silently degraded; an
    /// ungrouped (L0) manifest is returned unchanged.
    pub fn without_column_groups(&self) -> Result<Self> {
        if self.has_column_groups() {
            return Err(Error::not_supported(
                "cannot drop column groups from a grouped table: this would lose column-group \
                 state. Serialize the table with a group-aware path or write a new table instead.",
            ));
        }
        Ok(self.clone())
    }

    pub fn serialized(&self) -> Vec<u8> {
        let pb_manifest: pb::Manifest = self.into();
        pb_manifest.encode_to_vec()
    }

    /// Get the summary information of a manifest.
    ///
    /// This function calculates various statistics about the manifest, including:
    /// - total_files_size: Total size of all data files in bytes
    /// - total_fragments: Total number of fragments in the dataset
    /// - total_data_files: Total number of data files across all fragments
    /// - total_deletion_files: Total number of external deletion files
    /// - total_data_file_rows: Total number of rows in data files
    /// - total_deletion_file_rows: Total number of deleted rows in deletion files
    /// - total_rows: Total number of rows in the dataset
    pub fn summary(&self) -> ManifestSummary {
        // Calculate total fragments
        let mut summary =
            self.fragments
                .iter()
                .fold(ManifestSummary::default(), |mut summary, f| {
                    // Count data files in the current fragment
                    summary.total_data_files += f.files.len() as u64;
                    // Sum the number of rows for the current fragment (if available)
                    if let Some(num_rows) = f.num_rows() {
                        summary.total_rows += num_rows as u64;
                    }
                    // Sum file sizes for all data files in the current fragment (if available)
                    for data_file in &f.files {
                        if let Some(size_bytes) = data_file.file_size_bytes.get() {
                            summary.total_files_size += size_bytes.get();
                        }
                    }
                    // Inline vectors are part of the manifest, not deletion files.
                    if f.deletion_file
                        .as_ref()
                        .is_some_and(|file| !file.is_inline())
                    {
                        summary.total_deletion_files += 1;
                    }
                    // Sum the number of deleted rows from the deletion file (if available)
                    if let Some(deletion_file) = &f.deletion_file
                        && let Some(num_deleted) = deletion_file.num_deleted_rows
                    {
                        summary.total_deletion_file_rows += num_deleted as u64;
                    }
                    summary
                });
        summary.total_fragments = self.fragments.len() as u64;
        summary.total_data_file_rows = summary.total_rows + summary.total_deletion_file_rows;

        summary
    }
}

/// Populate dictionary values stored outside a V1 manifest.
///
/// Other exact file versions store their schema dictionaries inline, so this
/// is a no-op for those manifests.
///
/// # Examples
///
/// ```
/// # use lance_core::Result;
/// # use lance_io::traits::Reader;
/// # use lance_table::format::{Manifest, populate_manifest_schema_dictionaries};
/// # async fn hydrate_v1_manifest(
/// #     manifest: &mut Manifest,
/// #     reader: &dyn Reader,
/// # ) -> Result<()> {
/// populate_manifest_schema_dictionaries(manifest, reader).await
/// # }
/// ```
pub async fn populate_manifest_schema_dictionaries(
    manifest: &mut Manifest,
    reader: &dyn Reader,
) -> Result<()> {
    match manifest.data_storage_format.version {
        ConcreteFileVersion::V1 => {
            populate_schema_dictionaries(&mut manifest.schema, reader).await?;
        }
        ConcreteFileVersion::V2_0
        | ConcreteFileVersion::V2_1
        | ConcreteFileVersion::V2_2
        | ConcreteFileVersion::V2_3 => {}
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct BasePath {
    pub id: u32,
    pub name: Option<String>,
    pub is_dataset_root: bool,
    /// The full URI string (e.g., "s3://bucket/path")
    pub path: String,
}

impl BasePath {
    /// Choose an unused exact base ID without reserving zero or overflowing at
    /// `u32::MAX`. The caller must publish the binding with its references and
    /// reject a concurrent attempt to bind the chosen ID to another location.
    pub fn unused_id(bases: impl IntoIterator<Item = u32>) -> Result<u32> {
        let mut ids = bases.into_iter().collect::<Vec<_>>();
        ids.sort_unstable();
        ids.dedup();
        let mut candidate = 0u32;
        for id in ids {
            if id != candidate {
                break;
            }
            candidate = candidate
                .checked_add(1)
                .ok_or_else(|| Error::invalid_input("All u32 base IDs are already registered"))?;
        }
        Ok(candidate)
    }

    /// Create a new BasePath
    ///
    /// # Arguments
    ///
    /// * `id` - Unique identifier for this base path
    /// * `path` - Full URI string (e.g., "s3://bucket/path", "/local/path")
    /// * `name` - Optional human-readable name for this base
    /// * `is_dataset_root` - Whether this is the dataset root or a data-only base
    pub fn new(id: u32, path: String, name: Option<String>, is_dataset_root: bool) -> Self {
        Self {
            id,
            name,
            is_dataset_root,
            path,
        }
    }

    /// Extract the object store path from this BasePath's URI.
    ///
    /// This is a synchronous operation that parses the URI without initializing an object store.
    pub fn extract_path(&self, registry: Arc<StorageRegistry>) -> Result<Path> {
        Storage::extract_path_from_uri(registry, &self.path).map_err(Into::into)
    }
}

impl DeepSizeOf for BasePath {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.name.deep_size_of_children(context)
            + self.path.deep_size_of_children(context) * 2
            + size_of::<bool>()
    }
}

#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct WriterVersion {
    pub library: String,
    pub version: String,
    pub prerelease: Option<String>,
    pub build_metadata: Option<String>,
}

#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct DataStorageFormat {
    pub file_format: String,
    pub version: ConcreteFileVersion,
}

const LANCE_FORMAT_NAME: &str = "lance";

impl DataStorageFormat {
    pub fn new(version: ConcreteFileVersion) -> Self {
        Self {
            file_format: LANCE_FORMAT_NAME.to_string(),
            version,
        }
    }

    /// Return the exact file format version persisted by this manifest.
    pub fn lance_file_format(&self) -> ConcreteFileVersion {
        self.version
    }
}

impl Default for DataStorageFormat {
    fn default() -> Self {
        Self::new(stable_file_version())
    }
}

impl TryFrom<pb::manifest::DataStorageFormat> for DataStorageFormat {
    type Error = Error;

    fn try_from(pb: pb::manifest::DataStorageFormat) -> Result<Self> {
        Ok(Self {
            file_format: pb.file_format,
            version: ConcreteFileVersion::from_manifest_string(&pb.version)?,
        })
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum StableRowIdMode {
    /// Inherit stable row IDs from the previous manifest; disabled for new datasets.
    #[default]
    Inherit,
    /// Enable stable row IDs on new datasets (or keep enabled on existing ones).
    Enable,
    /// Second step of `migrate_to_stable_row_ids`: bypasses the existing-dataset
    /// guard and initializes `manifest.next_row_id` to `next_row_id`.
    Migrate { next_row_id: u64 },
}

/// Options controlling how a new [`Manifest`] is assembled from a transaction.
///
/// The timestamp arrives already resolved to nanoseconds since the Unix epoch
/// via [`Self::with_timestamp_nanos`]. Callers own the clock so that a caller
/// wanting a mockable one keeps it: the `lance` crate mocks `SystemTime` under
/// `cfg(test)`, which only takes effect in that crate.
///
/// ```
/// use lance_table::format::ManifestBuildConfig;
///
/// let config = ManifestBuildConfig::new()
///     .with_timestamp_nanos(1_700_000_000_000_000_000)
///     .with_use_stable_row_ids(true);
/// assert!(config.use_stable_row_ids());
/// assert_eq!(config.timestamp_nanos(), Some(1_700_000_000_000_000_000));
/// ```
#[derive(Debug, Clone)]
pub struct ManifestBuildConfig {
    /// Recompute the manifest's feature flags from the fragments and settings
    /// below. False leaves whatever flags the previous manifest carried.
    auto_set_feature_flags: bool,
    /// Value for the new manifest's timestamp, in nanoseconds since the Unix epoch.
    timestamp_nanos: Option<u128>,
    /// Stable row id request / migration activation state.
    stable_row_ids: StableRowIdMode,
    /// Overwrite only: force this storage format. `None` keeps the format the
    /// dataset already had.
    storage_format: Option<DataStorageFormat>,
    /// Skip writing a detached transaction file for this commit.
    disable_transaction_file: bool,
    /// Whether this commit atomically activates non-reusable field IDs.
    activate_non_reusable_field_ids: bool,
    /// For an `UpdateConfig` commit only: the COMPLETE list of clustering
    /// definitions the writer wants the next manifest to hold, built from the
    /// manifest it read. A current definition the list keeps must be unchanged
    /// (matched by id, content identical, order not significant); one it omits
    /// is removed, which is allowed only while no fragment or index segment in
    /// the landing snapshot references it; new ids continue `max_clustering_id`
    /// in order, and the mark never moves backwards. `None` leaves the
    /// definitions alone. This is a commit-time input, not part of the
    /// transaction: the transaction file stays a plain `UpdateConfig` and the
    /// manifest is the durable record of the definitions. Applied against the
    /// manifest the commit actually lands on, so a list built from a stale
    /// snapshot (a changed current definition, an omitted definition the writer
    /// never read, or a new id that no longer continues the mark) is a
    /// non-retryable commit conflict: the writer reloads and rebuilds the list.
    /// A list identical to the current one is a no-op. Allocating a definition
    /// on a table with reusable field ids activates non-reusable field ids in
    /// the same commit, since definitions key on field ids.
    clustering_definitions: Option<Vec<ClusteringDefinition>>,
    /// Read and landing versions whose complete intervening history was
    /// checked for schema changes before replaying committed clustering keys.
    verified_clustering_schema: Option<(u64, u64)>,
    /// Row lineage sequences of the current manifest's fragments that live
    /// outside the manifest, read ahead of the build. An update that rewrites
    /// rows needs the existing row ids and created-at versions to carry each
    /// row's lineage over, and a partial column rewrite needs the existing
    /// last-updated-at versions; the build cannot read a data file itself. Only
    /// consulted for fragments whose sequences are spilled.
    spilled_row_lineage: Arc<crate::rowids::version::SpilledRowLineage>,
    /// Physical counts from the replacement files, in transaction order.
    pub(crate) replacement_rows: Option<Arc<[u64]>>,
    /// Whether the manifest this build starts from has its column-group
    /// objects loaded into its fragments.
    ///
    /// A commit entry sets this when the landing manifest carries column-group
    /// state. Apply uses it to tell an empty committed group from a root-only
    /// snapshot whose group object was never read (for example a lazy or
    /// projected open): dropping a committed group on a false base is only
    /// safe when its data files were visible to the check. A build-time input,
    /// never serialized and never part of a transaction.
    column_groups_loaded: bool,
}

impl Default for ManifestBuildConfig {
    fn default() -> Self {
        Self {
            auto_set_feature_flags: true,
            timestamp_nanos: None,
            stable_row_ids: StableRowIdMode::Inherit,
            storage_format: None,
            disable_transaction_file: false,
            activate_non_reusable_field_ids: false,
            clustering_definitions: None,
            replacement_rows: None,
            verified_clustering_schema: None,
            spilled_row_lineage: Default::default(),
            column_groups_loaded: false,
        }
    }
}

impl ManifestBuildConfig {
    /// File footer row counts in transaction order, loaded by the commit runtime.
    #[doc(hidden)]
    pub fn with_replacement_rows(mut self, rows: Vec<u64>) -> Self {
        self.replacement_rows = Some(rows.into());
        self
    }

    /// Create a new [`ManifestBuildConfig`] with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that the manifest this build starts from has its column-group
    /// objects loaded into its fragments (a complete, reassembled manifest).
    ///
    /// Default is `false`: a build that does not say so is treated as a
    /// root-only snapshot, which keeps the conservative group-placement checks.
    #[doc(hidden)]
    pub fn with_column_groups_loaded(mut self, loaded: bool) -> Self {
        self.column_groups_loaded = loaded;
        self
    }

    /// Whether the manifest this build starts from has its column-group
    /// objects loaded into its fragments.
    #[doc(hidden)]
    pub fn column_groups_loaded(&self) -> bool {
        self.column_groups_loaded
    }

    /// Recompute the manifest's feature flags from the fragments and settings.
    /// Passing `false` leaves whatever flags the previous manifest carried; the
    /// commit still sets the Decimal32/Decimal64 bits its schema requires.
    ///
    /// Default is `true`.
    pub fn with_auto_set_feature_flags(mut self, enabled: bool) -> Self {
        self.auto_set_feature_flags = enabled;
        self
    }

    /// Whether feature flags should be recomputed when building/writing the manifest.
    pub fn auto_set_feature_flags(&self) -> bool {
        self.auto_set_feature_flags
    }

    /// Set the timestamp for the new manifest, in nanoseconds since the Unix epoch.
    pub fn with_timestamp_nanos(mut self, timestamp_nanos: u128) -> Self {
        self.timestamp_nanos = Some(timestamp_nanos);
        self
    }

    /// The resolved manifest timestamp in nanoseconds since the Unix epoch, if set.
    pub fn timestamp_nanos(&self) -> Option<u128> {
        self.timestamp_nanos
    }

    /// Request the stable row id feature. The flag is also inherited from the
    /// previous manifest, so `false` does not turn it off for a dataset that
    /// already has it.
    pub fn with_use_stable_row_ids(mut self, enabled: bool) -> Self {
        if enabled {
            if matches!(self.stable_row_ids, StableRowIdMode::Inherit) {
                self.stable_row_ids = StableRowIdMode::Enable;
            }
        } else {
            self.stable_row_ids = StableRowIdMode::Inherit;
        }
        self
    }

    /// Whether stable row IDs are requested (including via migration activation).
    pub fn use_stable_row_ids(&self) -> bool {
        !matches!(self.stable_row_ids, StableRowIdMode::Inherit)
    }

    /// Configure this commit as the second step of `migrate_to_stable_row_ids`.
    ///
    /// Implies [`Self::use_stable_row_ids`] = `true`, bypasses the "cannot
    /// enable stable row ids on existing dataset" guard, and initializes
    /// `manifest.next_row_id` to `next_row_id` before activating the flag.
    pub fn with_migration_next_row_id(mut self, next_row_id: u64) -> Self {
        self.stable_row_ids = StableRowIdMode::Migrate { next_row_id };
        self
    }

    /// The `next_row_id` seed for a stable row ID migration activation commit, if any.
    pub fn migration_next_row_id(&self) -> Option<u64> {
        match self.stable_row_ids {
            StableRowIdMode::Migrate { next_row_id } => Some(next_row_id),
            StableRowIdMode::Inherit | StableRowIdMode::Enable => None,
        }
    }

    /// Overwrite only: force this storage format. `None` keeps the format the
    /// dataset already had.
    pub fn with_storage_format(
        mut self,
        storage_format: impl Into<Option<DataStorageFormat>>,
    ) -> Self {
        self.storage_format = storage_format.into();
        self
    }

    /// The explicitly requested storage format for overwrite/create commits, if any.
    pub fn storage_format(&self) -> Option<&DataStorageFormat> {
        self.storage_format.as_ref()
    }

    /// Skip writing a detached transaction file for this commit.
    pub fn with_disable_transaction_file(mut self, disabled: bool) -> Self {
        self.disable_transaction_file = disabled;
        self
    }

    /// Whether detached transaction file writing is disabled for this commit.
    pub fn disable_transaction_file(&self) -> bool {
        self.disable_transaction_file
    }

    /// Atomically activate non-reusable field IDs in this commit.
    pub fn with_activate_non_reusable_field_ids(mut self, activate: bool) -> Self {
        self.activate_non_reusable_field_ids = activate;
        self
    }

    /// Whether this commit atomically activates non-reusable field IDs.
    pub fn activate_non_reusable_field_ids(&self) -> bool {
        self.activate_non_reusable_field_ids
    }

    /// Set the complete desired clustering definitions list for an `UpdateConfig` commit.
    pub fn with_clustering_definitions(mut self, definitions: Vec<ClusteringDefinition>) -> Self {
        self.clustering_definitions = Some(definitions);
        self
    }

    /// The desired clustering definitions list for an `UpdateConfig` commit, if provided.
    pub fn clustering_definitions(&self) -> Option<&[ClusteringDefinition]> {
        self.clustering_definitions.as_deref()
    }

    /// Certify that every commit after `read_version` through `landing_version`
    /// was checked and none changed the schema. Required when replaying an
    /// `AddClustering` with committed keys from a reusable-field-ID snapshot.
    /// Missing history must be rejected before calling this method. The proof
    /// applies only to this pair of versions and is never persisted.
    ///
    /// ```
    /// use lance_table::format::ManifestBuildConfig;
    /// // After checking every transaction in versions 8 through 10:
    /// let config = ManifestBuildConfig::new().with_verified_clustering_schema(7, 10);
    /// ```
    pub fn with_verified_clustering_schema(
        mut self,
        read_version: u64,
        landing_version: u64,
    ) -> Self {
        self.verified_clustering_schema = Some((read_version, landing_version));
        self
    }

    pub(crate) fn has_verified_clustering_schema(
        &self,
        read_version: u64,
        landing_version: u64,
    ) -> bool {
        self.verified_clustering_schema == Some((read_version, landing_version))
    }

    /// Whether the definitions list names an id the `read` manifest does not
    /// hold, i.e. the commit allocates new definitions. One pass over each
    /// list; the allocation itself is validated during manifest build.
    pub fn allocates_clustering_definitions(&self, read: &Manifest) -> bool {
        self.clustering_definitions.as_ref().is_some_and(|desired| {
            let current: HashSet<u32> = read.clustering.iter().map(|c| c.id).collect();
            desired
                .iter()
                .any(|definition| !current.contains(&definition.id))
        })
    }

    /// Attach preloaded external row lineage sequences for fragments whose
    /// lineage lives outside the manifest.
    pub fn with_spilled_row_lineage(
        mut self,
        lineage: Arc<crate::rowids::version::SpilledRowLineage>,
    ) -> Self {
        self.spilled_row_lineage = lineage;
        self
    }

    /// Preloaded external row lineage sequences for this build attempt.
    pub fn spilled_row_lineage(&self) -> &Arc<crate::rowids::version::SpilledRowLineage> {
        &self.spilled_row_lineage
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionPart {
    Major,
    Minor,
    Patch,
}

fn bump_version(version: &mut semver::Version, part: VersionPart) {
    match part {
        VersionPart::Major => {
            version.major += 1;
            version.minor = 0;
            version.patch = 0;
        }
        VersionPart::Minor => {
            version.minor += 1;
            version.patch = 0;
        }
        VersionPart::Patch => {
            version.patch += 1;
        }
    }
}

impl WriterVersion {
    /// Split a version string into clean version (major.minor.patch), prerelease, and build metadata.
    ///
    /// Returns None if the input is not a valid semver string.
    ///
    /// For example:
    /// - "2.0.0-rc.1" -> Some(("2.0.0", Some("rc.1"), None))
    /// - "2.0.0-rc.1+build.123" -> Some(("2.0.0", Some("rc.1"), Some("build.123")))
    /// - "2.0.0+build.123" -> Some(("2.0.0", None, Some("build.123")))
    /// - "not-a-version" -> None
    fn split_version(full_version: &str) -> Option<(String, Option<String>, Option<String>)> {
        let mut parsed = semver::Version::parse(full_version).ok()?;

        let prerelease = if parsed.pre.is_empty() {
            None
        } else {
            Some(parsed.pre.to_string())
        };

        let build_metadata = if parsed.build.is_empty() {
            None
        } else {
            Some(parsed.build.to_string())
        };

        // Remove prerelease and build metadata to get clean version
        parsed.pre = semver::Prerelease::EMPTY;
        parsed.build = semver::BuildMetadata::EMPTY;
        Some((parsed.to_string(), prerelease, build_metadata))
    }

    /// Try to parse the version string as a semver string. Returns None if
    /// not successful.
    #[deprecated(note = "Use `lance_lib_version()` instead")]
    pub fn semver(&self) -> Option<(u32, u32, u32, Option<&str>)> {
        // First split by '-' to separate the version from the pre-release tag
        let (version_part, tag) = if let Some(dash_idx) = self.version.find('-') {
            (
                &self.version[..dash_idx],
                Some(&self.version[dash_idx + 1..]),
            )
        } else {
            (self.version.as_str(), None)
        };

        let mut parts = version_part.split('.');
        let major = parts.next().unwrap_or("0").parse().ok()?;
        let minor = parts.next().unwrap_or("0").parse().ok()?;
        let patch = parts.next().unwrap_or("0").parse().ok()?;

        Some((major, minor, patch, tag))
    }

    /// If the library is "lance", parse the version as semver and return it.
    /// Returns None if the library is not "lance" or the version cannot be parsed as semver.
    ///
    /// This method reconstructs the full semantic version by combining the version field
    /// with the prerelease and build_metadata fields (if present). For example:
    /// - version="2.0.0" + prerelease=Some("rc.1") -> "2.0.0-rc.1"
    /// - version="2.0.0" + prerelease=Some("rc.1") + build_metadata=Some("build.123") -> "2.0.0-rc.1+build.123"
    pub fn lance_lib_version(&self) -> Option<semver::Version> {
        if self.library != "lance" {
            return None;
        }

        let mut version = semver::Version::parse(&self.version).ok()?;

        if let Some(ref prerelease) = self.prerelease {
            version.pre = semver::Prerelease::new(prerelease).ok()?;
        }

        if let Some(ref build_metadata) = self.build_metadata {
            version.build = semver::BuildMetadata::new(build_metadata).ok()?;
        }

        Some(version)
    }

    #[deprecated(
        note = "Use `lance_lib_version()` instead, which safely checks the library field and returns Option"
    )]
    #[allow(deprecated)]
    pub fn semver_or_panic(&self) -> (u32, u32, u32, Option<&str>) {
        self.semver()
            .unwrap_or_else(|| panic!("Invalid writer version: {}", self.version))
    }

    /// Check if this is a Lance library version older than the given major/minor/patch.
    ///
    /// # Panics
    ///
    /// Panics if the library is not "lance" or the version cannot be parsed as semver.
    #[deprecated(note = "Use `lance_lib_version()` and its `older_than` method instead.")]
    pub fn older_than(&self, major: u32, minor: u32, patch: u32) -> bool {
        let version = self
            .lance_lib_version()
            .expect("Not lance library or invalid version");
        let other = semver::Version {
            major: major.into(),
            minor: minor.into(),
            patch: patch.into(),
            pre: semver::Prerelease::EMPTY,
            build: semver::BuildMetadata::EMPTY,
        };
        version < other
    }

    #[deprecated(note = "This is meant for testing and will be made private in future version.")]
    pub fn bump(&self, part: VersionPart, keep_tag: bool) -> Self {
        let mut version = self.lance_lib_version().expect("Should be lance version");
        bump_version(&mut version, part);
        if !keep_tag {
            version.pre = semver::Prerelease::EMPTY;
        }
        let (clean_version, prerelease, build_metadata) = Self::split_version(&version.to_string())
            .expect("Bumped version should be valid semver");
        Self {
            library: self.library.clone(),
            version: clean_version,
            prerelease,
            build_metadata,
        }
    }
}

impl Default for WriterVersion {
    #[cfg(not(test))]
    fn default() -> Self {
        let full_version = env!("CARGO_PKG_VERSION");
        let (version, prerelease, build_metadata) =
            Self::split_version(full_version).expect("CARGO_PKG_VERSION should be valid semver");
        Self {
            library: "lance".to_string(),
            version,
            prerelease,
            build_metadata,
        }
    }

    // Unit tests always run as if they are in the next version.
    #[cfg(test)]
    #[allow(deprecated)]
    fn default() -> Self {
        let full_version = env!("CARGO_PKG_VERSION");
        let (version, prerelease, build_metadata) =
            Self::split_version(full_version).expect("CARGO_PKG_VERSION should be valid semver");
        Self {
            library: "lance".to_string(),
            version,
            prerelease,
            build_metadata,
        }
        .bump(VersionPart::Patch, true)
    }
}

impl ProtoStruct for Manifest {
    type Proto = pb::Manifest;
}

impl From<pb::BasePath> for BasePath {
    fn from(p: pb::BasePath) -> Self {
        Self::new(p.id, p.path, p.name, p.is_dataset_root)
    }
}

impl From<BasePath> for pb::BasePath {
    fn from(p: BasePath) -> Self {
        Self {
            id: p.id,
            name: p.name,
            is_dataset_root: p.is_dataset_root,
            path: p.path,
        }
    }
}

impl TryFrom<pb::Manifest> for Manifest {
    type Error = Error;

    fn try_from(p: pb::Manifest) -> Result<Self> {
        let timestamp_nanos = p.timestamp.map(|ts| {
            let sec = ts.seconds as u128 * 1e9 as u128;
            let nanos = ts.nanos as u128;
            sec + nanos
        });
        // We only use the writer version if it is fully set.
        let writer_version = match p.writer_version {
            Some(pb::manifest::WriterVersion {
                library,
                version,
                prerelease,
                build_metadata,
            }) => Some(WriterVersion {
                library,
                version,
                prerelease,
                build_metadata,
            }),
            _ => None,
        };
        let mut interner = DataFileFieldInterner::default();
        let fragments = Arc::new(
            p.fragments
                .into_iter()
                .map(|f| interner.intern_fragment(f))
                .collect::<Result<Vec<_>>>()?,
        );
        let fragment_offsets = compute_fragment_offsets(fragments.as_slice());
        // A sharded root omits `fields` and carries only the ordered top-level
        // directory; the group manifests supply the definitions. The wire
        // directory itself is the signal, so a sharded manifest no longer needs
        // a separate feature bit.
        let shard_schema = p.fields.is_empty() && !p.schema_directory.is_empty();
        let fields_with_meta = FieldsWithMeta {
            fields: Fields(p.fields),
            metadata: p.schema_metadata,
        };

        if FLAG_STABLE_ROW_IDS & p.reader_feature_flags != 0
            && !fragments.iter().all(|frag| frag.row_id_meta.is_some())
        {
            return Err(Error::internal("All fragments must have row ids"));
        }

        let data_storage_format = match p.data_format {
            None => {
                if let Some(inferred_version) = Fragment::try_infer_version(fragments.as_ref())? {
                    // If there are fragments, they are a better indicator
                    DataStorageFormat::new(inferred_version)
                } else {
                    // No fragments to inspect, best we can do is look at writer flags
                    if has_deprecated_v2_feature_flag(p.writer_feature_flags) {
                        DataStorageFormat::new(stable_file_version())
                    } else {
                        DataStorageFormat::new(ConcreteFileVersion::V1)
                    }
                }
            }
            Some(format) => DataStorageFormat::try_from(format)?,
        };

        let schema = Schema::try_from(fields_with_meta)?;
        // The definitions are the authoritative group state; each definition
        // validates itself in its `TryFrom`. Cross-definition rules, the
        // pointer one-to-one match with the refs and the high-water mark are
        // checked here once the full message is available. A sharded root has
        // no schema yet, so its member ids are checked after reassembly.
        let column_groups = p
            .column_groups
            .into_iter()
            .map(ColumnGroupDefinition::try_from)
            .collect::<Result<Vec<_>>>()?;
        let column_manifests = p
            .column_manifests
            .into_iter()
            .map(ColumnManifestRef::try_from)
            .collect::<Result<Vec<_>>>()?;
        super::column_group::validate_definitions_and_refs(&column_groups, &column_manifests)?;
        super::column_group::validate_column_group_high_water(
            p.max_column_group_id,
            &column_groups,
            &column_manifests,
        )?;
        // A sharded root carries no field definitions; the group manifests
        // supply them. Refs and definition members are validated again after
        // assembly.
        if !shard_schema {
            super::column_group::validate_definitions_against_schema(&schema, &column_groups)?;
        }

        Ok(Self {
            schema,
            table_uuid: p
                .table_uuid
                .as_ref()
                .map(Uuid::try_from)
                .transpose()
                .map_err(|err| {
                    Error::corrupt_file_named("manifest", format!("Invalid table_uuid: {err}"))
                })?,
            version: p.version,
            branch: p.branch,
            writer_version,
            version_aux_data: p.version_aux_data as usize,
            index_section: p.index_section.map(|i| i as usize),
            timestamp_nanos: timestamp_nanos.unwrap_or(0),
            tag: if p.tag.is_empty() { None } else { Some(p.tag) },
            reader_feature_flags: p.reader_feature_flags,
            writer_feature_flags: p.writer_feature_flags,
            max_fragment_id: p.max_fragment_id,
            max_allocated_field_id: p.max_allocated_field_id,
            fragments,
            column_groups,
            max_column_group_id: p.max_column_group_id,
            column_manifests,
            schema_directory: p
                .schema_directory
                .into_iter()
                .map(|entry| (entry.name, entry.id))
                .collect(),
            transaction_file: if p.transaction_file.is_empty() {
                None
            } else {
                Some(p.transaction_file)
            },
            transaction_section: p
                .transaction_section
                .or(p.transaction_section_deprecated)
                .map(|i| i as usize),
            encoded_fragments: EncodedFragmentCache::default(),
            fragment_offsets,
            next_row_id: p.next_row_id,
            data_storage_format,
            config: p.config,
            table_metadata: p.table_metadata,
            base_paths: p
                .base_paths
                .iter()
                .map(|item| (item.id, item.clone().into()))
                .collect(),
            clustering: p
                .clustering
                .into_iter()
                .map(ClusteringDefinition::try_from)
                .collect::<Result<Vec<_>>>()?,
            max_clustering_id: p.max_clustering_id,
        })
    }
}

impl From<&Manifest> for pb::Manifest {
    fn from(m: &Manifest) -> Self {
        Self {
            fragments: m.fragments.iter().map(pb::DataFragment::from).collect(),
            ..pb_manifest_without_fragments(m)
        }
    }
}

/// The protobuf form of `m` with `fragments` left empty, for writers that
/// encode the fragments themselves.
pub fn pb_manifest_without_fragments(m: &Manifest) -> pb::Manifest {
    let timestamp_nanos = if m.timestamp_nanos == 0 {
        None
    } else {
        let nanos = m.timestamp_nanos % 1e9 as u128;
        let seconds = ((m.timestamp_nanos - nanos) / 1e9 as u128) as i64;
        Some(Timestamp {
            seconds,
            nanos: nanos as i32,
        })
    };
    // The root omits field definitions when the B layout is active and either
    // the table is configured to shard its schema, or this manifest was read
    // from a sharded root (empty fields plus a directory) and is being written
    // back without reassembly.
    let shard_schema = m.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT != 0
        && (m.column_groups_shard_schema() && !m.column_manifests.is_empty()
            || m.schema.fields.is_empty() && !m.schema_directory.is_empty());
    let fields_with_meta: FieldsWithMeta = (&m.schema).into();
    // A sharded root stores an ordered top-level directory instead of the field
    // definitions; each group manifest carries the definitions it owns.
    let (fields, schema_directory) = if shard_schema {
        let directory = if !m.schema.fields.is_empty() {
            m.schema
                .fields
                .iter()
                .map(|field| pb::SchemaFieldDirectory {
                    name: field.name.clone(),
                    id: field.id,
                })
                .collect()
        } else {
            m.schema_directory
                .iter()
                .map(|(name, id)| pb::SchemaFieldDirectory {
                    name: name.clone(),
                    id: *id,
                })
                .collect()
        };
        (Vec::new(), directory)
    } else {
        (fields_with_meta.fields.0, Vec::new())
    };
    pb::Manifest {
        fields,
        schema_metadata: m
            .schema
            .metadata
            .iter()
            .map(|(k, v)| (k.clone(), v.as_bytes().to_vec()))
            .collect(),
        version: m.version,
        branch: m.branch.clone(),
        clustering: m.clustering.iter().map(pb::Clustering::from).collect(),
        max_clustering_id: m.max_clustering_id,
        table_uuid: m.table_uuid.as_ref().map(Into::into),
        writer_version: m
            .writer_version
            .as_ref()
            .map(|wv| pb::manifest::WriterVersion {
                library: wv.library.clone(),
                version: wv.version.clone(),
                prerelease: wv.prerelease.clone(),
                build_metadata: wv.build_metadata.clone(),
            }),
        fragments: vec![],
        fragment_tree: None,
        // Empty definitions and an absent high-water mark emit no protobuf
        // fields, so L0 manifests are byte-for-byte unchanged.
        column_groups: m.column_groups.iter().map(Into::into).collect(),
        max_column_group_id: m.max_column_group_id,
        column_manifests: m.column_manifests.iter().map(Into::into).collect(),
        schema_directory,
        table_metadata: m.table_metadata.clone(),
        version_aux_data: m.version_aux_data as u64,
        index_section: m.index_section.map(|i| i as u64),
        timestamp: timestamp_nanos,
        tag: m.tag.clone().unwrap_or_default(),
        reader_feature_flags: m.reader_feature_flags,
        writer_feature_flags: m.writer_feature_flags,
        max_fragment_id: m.max_fragment_id,
        max_allocated_field_id: m.max_allocated_field_id,
        transaction_file: m.transaction_file.clone().unwrap_or_default(),
        next_row_id: m.next_row_id,
        data_format: Some(pb::manifest::DataStorageFormat {
            file_format: m.data_storage_format.file_format.clone(),
            version: m
                .data_storage_format
                .version
                .to_manifest_string()
                .to_string(),
        }),
        config: m.config.clone(),
        base_paths: m
            .base_paths
            .values()
            .map(|base_path| pb::BasePath {
                id: base_path.id,
                name: base_path.name.clone(),
                is_dataset_root: base_path.is_dataset_root,
                path: base_path.path.clone(),
            })
            .collect(),
        transaction_section: m.transaction_section.map(|i| i as u64),
        transaction_section_deprecated: None,
    }
}

#[async_trait]
pub trait SelfDescribingFileReader {
    /// Open a file reader without any cached schema
    ///
    /// In this case the schema will first need to be loaded
    /// from the file itself.
    ///
    /// When loading files from a dataset it is preferable to use
    /// the fragment reader to avoid this overhead.
    async fn try_new_self_described(
        storage: &Storage,
        path: &Path,
        cache: Option<&LanceCache>,
    ) -> Result<Self>
    where
        Self: Sized,
    {
        let reader = storage.open(path).await?;
        Self::try_new_self_described_from_reader(reader.into(), cache).await
    }

    async fn try_new_self_described_from_reader(
        reader: Arc<dyn Reader>,
        cache: Option<&LanceCache>,
    ) -> Result<Self>
    where
        Self: Sized;
}

#[async_trait]
impl SelfDescribingFileReader for V1FileReader {
    async fn try_new_self_described_from_reader(
        reader: Arc<dyn Reader>,
        cache: Option<&LanceCache>,
    ) -> Result<Self> {
        let metadata = Self::read_metadata(reader.as_ref(), cache).await?;
        let manifest_position = metadata.manifest_position.ok_or(Error::internal(format!(
            "Attempt to open file at {} as self-describing but it did not contain a manifest",
            reader.path(),
        )))?;
        let mut manifest: Manifest = read_struct(reader.as_ref(), manifest_position).await?;
        populate_manifest_schema_dictionaries(&mut manifest, reader.as_ref()).await?;
        let schema = manifest.schema;
        let max_field_id = schema.max_field_id().unwrap_or_default();
        Self::try_new_from_reader(
            reader.path(),
            reader.clone(),
            Some(metadata),
            schema,
            0,
            0,
            max_field_id,
            cache,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use crate::feature_flags::{
        CoveringContract, FLAG_COVERED_INDEX_METADATA, FLAG_FRAGMENT_TREE,
        FLAG_NON_REUSABLE_FIELD_IDS, FLAG_USE_V2_FORMAT_DEPRECATED,
    };
    use crate::format::overlay::{DataOverlayFile, OverlayCoverage, TOMBSTONE_FIELD_ID};
    use crate::format::{DataFile, DeletionFile, DeletionFileType, IndexMetadata};
    use std::num::NonZero;
    use uuid::Uuid;

    use super::*;

    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_core::datatypes::Field;
    use roaring::RoaringBitmap;

    #[test]
    fn clustering_proto_retains_definitions_references_and_generic_metadata() {
        let metadata = HashMap::from([
            ("org.example.cluster.bucket".into(), "[0, 100)".into()),
            (
                "org.example.unknown".into(),
                "  opaque value: 東京  ".into(),
            ),
            ("org.example.empty".into(), String::new()),
        ]);
        // The persisted messages and the runtime structs both carry the fields;
        // the writer flag stays unsupported until maintenance rules are complete.
        let manifest = pb::Manifest {
            writer_feature_flags: crate::feature_flags::FLAG_OBJECT_METADATA,
            max_clustering_id: 7,
            clustering: vec![
                pb::Clustering {
                    id: 1,
                    columns: vec![0, 1],
                    provider: "org.example.cluster".into(),
                    version: 8,
                },
                pb::Clustering {
                    id: 5,
                    columns: vec![1],
                    provider: "org.example.other".into(),
                    version: 9,
                },
            ],
            table_metadata: HashMap::from([
                (
                    "org.example.cluster.1.boundaries".into(),
                    "[0, 100, 200]".into(),
                ),
                (
                    "org.example.cluster.1.unknown_option".into(),
                    "  opaque value: 東京  ".into(),
                ),
            ]),
            fragments: vec![
                pb::DataFragment {
                    id: 1,
                    clustering_id: Some(1),
                    metadata: metadata.clone(),
                    ..Default::default()
                },
                pb::DataFragment {
                    id: 2,
                    clustering_id: Some(5),
                    ..Default::default()
                },
                pb::DataFragment {
                    id: 3,
                    clustering_id: None,
                    metadata: metadata.clone(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        assert_eq!(
            pb::Manifest::decode(manifest.encode_to_vec().as_slice()).unwrap(),
            manifest
        );
        assert_eq!(manifest.reader_feature_flags, 0);
        let segments = pb::IndexSection {
            indices: vec![pb::IndexMetadata {
                uuid: Some((&Uuid::new_v4()).into()),
                name: "vectors".into(),
                fields: vec![1],
                clustering_id: Some(5),
                metadata: metadata.clone(),
                ..Default::default()
            }],
        };
        assert_eq!(
            pb::IndexSection::decode(segments.encode_to_vec().as_slice()).unwrap(),
            segments
        );
        assert_eq!(manifest.clustering.len(), 2);
        assert_eq!(manifest.max_clustering_id, 7);
        assert_eq!(manifest.fragments[2].clustering_id, None);

        // Runtime round trip: decode into the structs and encode back.
        let runtime = Manifest::try_from(manifest.clone()).unwrap();
        assert_eq!(runtime.max_clustering_id, 7);
        assert_eq!(
            runtime.clustering,
            vec![
                ClusteringDefinition {
                    id: 1,
                    columns: vec![0, 1],
                    provider: "org.example.cluster".into(),
                    version: 8,
                },
                ClusteringDefinition {
                    id: 5,
                    columns: vec![1],
                    provider: "org.example.other".into(),
                    version: 9,
                },
            ]
        );
        assert_eq!(runtime.fragments[0].clustering_id, Some(1));
        assert_eq!(runtime.fragments[0].metadata, metadata);
        assert_eq!(runtime.fragments[1].clustering_id, Some(5));
        assert!(runtime.fragments[1].metadata.is_empty());
        assert_eq!(runtime.fragments[2].clustering_id, None);
        assert_eq!(runtime.fragments[2].metadata, metadata);
        let encoded = pb::Manifest::from(&runtime);
        assert_eq!(encoded.clustering, manifest.clustering);
        assert_eq!(encoded.max_clustering_id, manifest.max_clustering_id);
        for (encoded, original) in encoded.fragments.iter().zip(manifest.fragments.iter()) {
            assert_eq!(encoded.clustering_id, original.clustering_id);
            assert_eq!(encoded.metadata, original.metadata);
        }
        let segment = IndexMetadata::try_from(segments.indices[0].clone()).unwrap();
        assert_eq!(segment.clustering_id, Some(5));
        assert_eq!(segment.metadata, metadata);
        let encoded = pb::IndexMetadata::from(&segment);
        assert_eq!(encoded.clustering_id, Some(5));
        assert_eq!(encoded.metadata, metadata);
        let allocation_only = pb::Manifest {
            writer_feature_flags: crate::feature_flags::FLAG_OBJECT_METADATA,
            max_clustering_id: manifest.max_clustering_id,
            ..Default::default()
        };
        assert_eq!(
            pb::Manifest::decode(allocation_only.encode_to_vec().as_slice()).unwrap(),
            allocation_only
        );
        // Proto presence distinguishes an absent reference from an invalid zero.
        let zero = pb::DataFragment {
            clustering_id: Some(0),
            ..Default::default()
        };
        assert_eq!(
            pb::DataFragment::decode(zero.encode_to_vec().as_slice())
                .unwrap()
                .clustering_id,
            Some(0)
        );
    }

    #[test]
    fn new_from_previous_keeps_clustering_definitions_and_high_water_mark() {
        let schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        let mut previous = Manifest::new(
            Schema::try_from(&schema).unwrap(),
            Arc::new(vec![]),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        previous.clustering = vec![ClusteringDefinition {
            id: 2,
            columns: vec![0],
            provider: "org.example.cluster".into(),
            version: 1,
        }];
        previous.max_clustering_id = 4;

        let next =
            Manifest::new_from_previous(&previous, previous.schema.clone(), Arc::new(vec![]));
        assert_eq!(next.clustering, previous.clustering);
        assert_eq!(next.max_clustering_id, 4);
    }

    /// A shallow clone points every local file at the parent through `base_id`.
    /// An overlay's data file lives in the parent too, so it needs the same
    /// stamp; without it the clone looks for the overlay under its own root.
    #[test]
    fn shallow_clone_stamps_base_id_on_overlay_files() {
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "a",
            arrow_schema::DataType::Int64,
            false,
        )]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        let mut fragment = Fragment::with_file_legacy(0, "base.lance", &schema, Some(10));
        fragment.overlays = vec![DataOverlayFile {
            data_file: DataFile::new_legacy_from_fields("overlay.lance", vec![0], None),
            coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0_u32]))),
            committed_version: 1,
        }];
        let manifest = Manifest::new(
            schema,
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        let cloned = manifest.shallow_clone(
            Some("parent".to_string()),
            "memory://parent".to_string(),
            7,
            None,
            String::new(),
        );

        let fragment = &cloned.fragments[0];
        assert_eq!(fragment.files[0].base_id, Some(7));
        assert_eq!(
            fragment.overlays[0].data_file.base_id,
            Some(7),
            "the overlay's data file resolves against the parent as well"
        );
        // An empty name means that there is no transaction file.
        assert_eq!(cloned.transaction_file, None);
    }

    #[test]
    fn old_empty_manifest_recovers_v1_or_current_stable() {
        let old_manifest = pb::Manifest {
            data_format: None,
            ..Default::default()
        };
        let recovered_v1 = Manifest::try_from(old_manifest.clone()).unwrap();
        assert_eq!(
            recovered_v1.data_storage_format.lance_file_format(),
            ConcreteFileVersion::V1
        );

        let recovered_stable = Manifest::try_from(pb::Manifest {
            writer_feature_flags: FLAG_USE_V2_FORMAT_DEPRECATED,
            ..old_manifest
        })
        .unwrap();
        assert_eq!(
            recovered_stable.data_storage_format.lance_file_format(),
            stable_file_version()
        );
    }

    #[test]
    fn manifest_persistence_rejects_selectors_and_public_aliases() {
        for version in ["stable", "next", "legacy", "0.3"] {
            let manifest = pb::Manifest {
                data_format: Some(pb::manifest::DataStorageFormat {
                    file_format: LANCE_FORMAT_NAME.to_string(),
                    version: version.to_string(),
                }),
                ..Default::default()
            };
            assert!(Manifest::try_from(manifest).is_err(), "accepted {version}");
        }
    }

    #[test]
    fn manifest_codec_writes_canonical_exact_string() {
        let manifest = Manifest::new(
            Schema::default(),
            Arc::new(Vec::new()),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        let encoded = pb::Manifest::from(&manifest);
        assert_eq!(encoded.data_format.unwrap().version, "2.0");
    }

    #[test]
    fn missing_format_infers_exact_version_and_rejects_mixed_files() {
        let v2_0 = Fragment::new(0).with_file(
            "v2_0.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
        );
        let manifest = Manifest::new(
            Schema::default(),
            Arc::new(vec![v2_0.clone()]),
            DataStorageFormat::new(ConcreteFileVersion::V1),
            HashMap::new(),
        );
        let mut encoded = pb::Manifest::from(&manifest);
        encoded.data_format = None;
        let recovered = Manifest::try_from(encoded).unwrap();
        assert_eq!(
            recovered.data_storage_format.lance_file_format(),
            ConcreteFileVersion::V2_0
        );

        let v2_1 = Fragment::new(1).with_file(
            "v2_1.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_1,
            None,
        );
        let mixed_manifest = Manifest::new(
            Schema::default(),
            Arc::new(vec![v2_0, v2_1]),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        let mut encoded = pb::Manifest::from(&mixed_manifest);
        encoded.data_format = None;
        let error = Manifest::try_from(encoded).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("All data files must have the same version")
        );
    }

    #[test]
    fn test_detach_sparse_inline_row_ids_copies_only_small_shares() {
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("a", DataType::Int32, false)]);
        // Two 10 byte row id sequences sliced out of one buffer.
        let buffer = Bytes::from(vec![7u8; 64]);
        let fragments = [0..10, 20..30].into_iter().enumerate().map(|(id, range)| {
            let mut fragment = Fragment::new(id as u64);
            fragment.row_id_meta = Some(RowIdMeta::Inline(InlineRowIds::from(buffer.slice(range))));
            fragment
        });
        let mut manifest = Manifest::new(
            Schema::try_from(&arrow_schema).unwrap(),
            Arc::new(fragments.collect()),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        let ptr = |manifest: &Manifest, i: usize| match &manifest.fragments[i].row_id_meta {
            Some(RowIdMeta::Inline(data)) => data.bytes().as_ptr(),
            _ => unreachable!(),
        };
        let in_buffer = |p: *const u8| buffer.as_ptr_range().contains(&p);

        // 20 of 80 bytes is a quarter: the slices stay.
        manifest.detach_sparse_inline_row_ids(80);
        assert!(in_buffer(ptr(&manifest, 0)) && in_buffer(ptr(&manifest, 1)));

        // 20 of 81 bytes is below a quarter: copied out, contents intact.
        manifest.detach_sparse_inline_row_ids(81);
        assert!(!in_buffer(ptr(&manifest, 0)) && !in_buffer(ptr(&manifest, 1)));
        let Some(RowIdMeta::Inline(copied)) = &manifest.fragments[1].row_id_meta else {
            unreachable!()
        };
        assert_eq!(&**copied, &buffer[20..30]);
    }

    #[test]
    fn test_writer_version() {
        let wv = WriterVersion::default();
        assert_eq!(wv.library, "lance");

        // Parse the actual cargo version to check if it has a pre-release tag
        let cargo_version = env!("CARGO_PKG_VERSION");
        let expected_tag = if cargo_version.contains('-') {
            Some(cargo_version.split('-').nth(1).unwrap())
        } else {
            None
        };

        // Verify the version field contains only major.minor.patch
        let version_parts: Vec<&str> = wv.version.split('.').collect();
        assert_eq!(
            version_parts.len(),
            3,
            "Version should be major.minor.patch"
        );
        assert!(
            !wv.version.contains('-'),
            "Version field should not contain prerelease"
        );

        // Verify the prerelease field matches the expected tag
        assert_eq!(wv.prerelease.as_deref(), expected_tag);
        // Build metadata should be None for default version
        assert_eq!(wv.build_metadata, None);

        // Verify lance_lib_version() reconstructs the full semver correctly
        let version = wv.lance_lib_version().unwrap();
        assert_eq!(
            version.major,
            env!("CARGO_PKG_VERSION_MAJOR").parse::<u64>().unwrap()
        );
        assert_eq!(
            version.minor,
            env!("CARGO_PKG_VERSION_MINOR").parse::<u64>().unwrap()
        );
        assert_eq!(
            version.patch,
            // Unit tests run against (major,minor,patch + 1)
            env!("CARGO_PKG_VERSION_PATCH").parse::<u64>().unwrap() + 1
        );
        assert_eq!(version.pre.as_str(), expected_tag.unwrap_or(""));

        for part in &[VersionPart::Major, VersionPart::Minor, VersionPart::Patch] {
            let mut bumped_version = version.clone();
            bump_version(&mut bumped_version, *part);
            assert!(version < bumped_version);
        }
    }

    #[test]
    fn test_writer_version_split() {
        // Test splitting version with prerelease
        let (version, prerelease, build_metadata) =
            WriterVersion::split_version("2.0.0-rc.1").unwrap();
        assert_eq!(version, "2.0.0");
        assert_eq!(prerelease, Some("rc.1".to_string()));
        assert_eq!(build_metadata, None);

        // Test splitting version without prerelease
        let (version, prerelease, build_metadata) = WriterVersion::split_version("2.0.0").unwrap();
        assert_eq!(version, "2.0.0");
        assert_eq!(prerelease, None);
        assert_eq!(build_metadata, None);

        // Test splitting version with prerelease and build metadata
        let (version, prerelease, build_metadata) =
            WriterVersion::split_version("2.0.0-rc.1+build.123").unwrap();
        assert_eq!(version, "2.0.0");
        assert_eq!(prerelease, Some("rc.1".to_string()));
        assert_eq!(build_metadata, Some("build.123".to_string()));

        // Test splitting version with only build metadata
        let (version, prerelease, build_metadata) =
            WriterVersion::split_version("2.0.0+build.123").unwrap();
        assert_eq!(version, "2.0.0");
        assert_eq!(prerelease, None);
        assert_eq!(build_metadata, Some("build.123".to_string()));

        // Test with invalid version returns None
        assert!(WriterVersion::split_version("not-a-version").is_none());
    }

    #[test]
    fn test_writer_version_comparison_with_prerelease() {
        let v1 = WriterVersion {
            library: "lance".to_string(),
            version: "2.0.0".to_string(),
            prerelease: Some("rc.1".to_string()),
            build_metadata: None,
        };

        let v2 = WriterVersion {
            library: "lance".to_string(),
            version: "2.0.0".to_string(),
            prerelease: None,
            build_metadata: None,
        };

        let semver1 = v1.lance_lib_version().unwrap();
        let semver2 = v2.lance_lib_version().unwrap();

        // rc.1 should be less than the release version
        assert!(semver1 < semver2);
    }

    #[test]
    fn test_writer_version_with_build_metadata() {
        let v = WriterVersion {
            library: "lance".to_string(),
            version: "2.0.0".to_string(),
            prerelease: Some("rc.1".to_string()),
            build_metadata: Some("build.123".to_string()),
        };

        let semver = v.lance_lib_version().unwrap();
        assert_eq!(semver.to_string(), "2.0.0-rc.1+build.123");
        assert_eq!(semver.major, 2);
        assert_eq!(semver.minor, 0);
        assert_eq!(semver.patch, 0);
        assert_eq!(semver.pre.as_str(), "rc.1");
        assert_eq!(semver.build.as_str(), "build.123");
    }

    #[test]
    fn test_writer_version_non_semver() {
        // Test that Lance library can have non-semver version strings
        let v = WriterVersion {
            library: "lance".to_string(),
            version: "custom-build-v1".to_string(),
            prerelease: None,
            build_metadata: None,
        };

        // lance_lib_version should return None for non-semver
        assert!(v.lance_lib_version().is_none());

        // But the WriterVersion itself should still be valid and usable
        assert_eq!(v.library, "lance");
        assert_eq!(v.version, "custom-build-v1");
    }

    #[test]
    #[allow(deprecated)]
    fn test_older_than_with_prerelease() {
        // Test that older_than correctly handles prerelease
        let v_rc = WriterVersion {
            library: "lance".to_string(),
            version: "2.0.0".to_string(),
            prerelease: Some("rc.1".to_string()),
            build_metadata: None,
        };

        // 2.0.0-rc.1 should be older than 2.0.0
        assert!(v_rc.older_than(2, 0, 0));

        // 2.0.0-rc.1 should be older than 2.0.1
        assert!(v_rc.older_than(2, 0, 1));

        // 2.0.0-rc.1 should not be older than 1.9.9
        assert!(!v_rc.older_than(1, 9, 9));

        let v_release = WriterVersion {
            library: "lance".to_string(),
            version: "2.0.0".to_string(),
            prerelease: None,
            build_metadata: None,
        };

        // 2.0.0 should not be older than 2.0.0
        assert!(!v_release.older_than(2, 0, 0));

        // 2.0.0 should be older than 2.0.1
        assert!(v_release.older_than(2, 0, 1));
    }

    #[test]
    fn test_fragments_by_offset_range() {
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "a",
            arrow_schema::DataType::Int64,
            false,
        )]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let fragments = vec![
            Fragment::with_file_legacy(0, "path1", &schema, Some(10)),
            Fragment::with_file_legacy(1, "path2", &schema, Some(15)),
            Fragment::with_file_legacy(2, "path3", &schema, Some(20)),
        ];
        let manifest = Manifest::new(
            schema,
            Arc::new(fragments),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        let actual = manifest.fragments_by_offset_range(0..10);
        assert_eq!(actual.len(), 1);
        assert_eq!(actual[0].0, 0);
        assert_eq!(actual[0].1.id, 0);

        let actual = manifest.fragments_by_offset_range(5..15);
        assert_eq!(actual.len(), 2);
        assert_eq!(actual[0].0, 0);
        assert_eq!(actual[0].1.id, 0);
        assert_eq!(actual[1].0, 10);
        assert_eq!(actual[1].1.id, 1);

        let actual = manifest.fragments_by_offset_range(15..50);
        assert_eq!(actual.len(), 2);
        assert_eq!(actual[0].0, 10);
        assert_eq!(actual[0].1.id, 1);
        assert_eq!(actual[1].0, 25);
        assert_eq!(actual[1].1.id, 2);

        // Out of range
        let actual = manifest.fragments_by_offset_range(45..100);
        assert!(actual.is_empty());

        assert!(manifest.fragments_by_offset_range(200..400).is_empty());
    }

    #[test]
    fn test_max_field_id() {
        // Validate that max field id handles varying field ids by fragment.
        let mut field0 =
            Field::try_from(ArrowField::new("a", arrow_schema::DataType::Int64, false)).unwrap();
        field0.set_id(-1, &mut 0);
        let mut field2 =
            Field::try_from(ArrowField::new("b", arrow_schema::DataType::Int64, false)).unwrap();
        field2.set_id(-1, &mut 2);

        let schema = Schema {
            fields: vec![field0, field2],
            metadata: Default::default(),
        };
        let fragments = vec![
            Fragment {
                id: 0,
                files: vec![DataFile::new_legacy_from_fields(
                    "path1",
                    vec![0, 1, 2],
                    None,
                )],
                overlays: vec![],
                deletion_file: None,
                row_id_meta: None,
                physical_rows: None,
                created_at_version_meta: None,
                last_updated_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
            Fragment {
                id: 1,
                files: vec![
                    DataFile::new_legacy_from_fields("path2", vec![0, 1, 43], None),
                    DataFile::new_legacy_from_fields("path3", vec![2], None),
                ],
                overlays: vec![],
                deletion_file: None,
                row_id_meta: None,
                physical_rows: None,
                created_at_version_meta: None,
                last_updated_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
        ];

        let manifest = Manifest::new(
            schema,
            Arc::new(fragments),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        assert_eq!(manifest.max_field_id(), 43);
    }

    #[test]
    fn test_max_field_id_includes_overlay_files() {
        let mut field0 =
            Field::try_from(ArrowField::new("a", arrow_schema::DataType::Int64, false)).unwrap();
        field0.set_id(-1, &mut 0);
        let schema = Schema {
            fields: vec![field0],
            metadata: Default::default(),
        };

        let mut fragment = Fragment {
            id: 0,
            files: vec![DataFile::new_legacy_from_fields("path1", vec![0], None)],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            physical_rows: None,
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };
        fragment.overlays = vec![DataOverlayFile {
            data_file: DataFile::new_legacy_from_fields("overlay.lance", vec![43], None),
            coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0_u32]))),
            committed_version: 1,
        }];

        let manifest = Manifest::new(
            schema,
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        assert_eq!(manifest.max_field_id(), 43);
    }

    #[test]
    fn non_reusable_field_id_high_water_mark_survives_dropped_references_and_round_trip() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", arrow_schema::DataType::Int64, false),
            ArrowField::new("b", arrow_schema::DataType::Int64, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let mut fragment = Fragment::new(0);
        fragment.files.push(DataFile::new(
            "ab.lance",
            vec![0, 1],
            vec![0, 1],
            ConcreteFileVersion::V2_0,
            None,
            None,
        ));
        let mut manifest = Manifest::new(
            schema,
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.activate_non_reusable_field_ids();
        manifest.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
        assert_eq!(manifest.max_allocated_field_id, Some(1));

        manifest.schema.fields.pop();
        let file = &mut Arc::make_mut(&mut manifest.fragments)[0].files[0];
        Arc::make_mut(&mut file.fields)[1] = TOMBSTONE_FIELD_ID;
        manifest.update_max_field_id();

        assert_eq!(manifest.max_referenced_field_id(), 0);
        assert_eq!(manifest.max_field_id(), 1);

        let encoded = manifest.serialized();
        let mut recovered =
            Manifest::try_from(pb::Manifest::decode(encoded.as_slice()).unwrap()).unwrap();
        assert_eq!(recovered.max_allocated_field_id, Some(1));
        assert_eq!(recovered.max_field_id(), 1);
        assert_eq!(
            recovered.fragments[0].files[0].fields.as_ref(),
            &[0, TOMBSTONE_FIELD_ID]
        );
        assert_eq!(
            recovered.fragments[0].files[0].column_indices.as_ref(),
            &[0, 1]
        );
        assert_eq!(
            recovered.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
            0
        );
        assert_ne!(
            recovered.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
            0
        );

        recovered.schema.fields.push(
            Field::try_from(ArrowField::new("c", arrow_schema::DataType::Int64, false)).unwrap(),
        );
        let max_field_id = recovered.max_field_id();
        recovered
            .schema
            .try_set_field_id(Some(max_field_id))
            .unwrap();
        assert_eq!(recovered.schema.field("c").unwrap().id, 2);
        recovered.update_max_field_id();
        assert_eq!(recovered.max_allocated_field_id, Some(2));
    }

    #[test]
    fn shallow_clone_preserves_non_reusable_field_id_allocation_state() {
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "a",
            arrow_schema::DataType::Int64,
            false,
        )]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let mut manifest = Manifest::new(
            schema,
            Arc::new(vec![]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.max_allocated_field_id = Some(41);
        manifest.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;

        let cloned = manifest.shallow_clone(
            Some("parent".to_string()),
            "memory://parent".to_string(),
            7,
            None,
            String::new(),
        );

        assert_eq!(cloned.max_allocated_field_id, Some(41));
        assert_eq!(cloned.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS, 0);
        assert_ne!(cloned.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS, 0);
    }

    /// The clone copies the index section as read, so it must keep the
    /// contract that section was read with.
    #[rstest::rstest]
    #[case::suffix(FLAG_COVERED_INDEX_METADATA)]
    #[case::independent(COVERING_FLAGS)]
    fn shallow_clone_keeps_the_covering_contract(#[case] flags: u64) {
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "a",
            arrow_schema::DataType::Int64,
            false,
        )]);
        let mut manifest = Manifest::new(
            Schema::try_from(&arrow_schema).unwrap(),
            Arc::new(vec![]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.reader_feature_flags = flags;
        manifest.writer_feature_flags = flags;

        let cloned = manifest.shallow_clone(
            Some("parent".to_string()),
            "memory://parent".to_string(),
            7,
            None,
            String::new(),
        );

        assert_eq!(cloned.reader_feature_flags & COVERING_FLAGS, flags);
        assert_eq!(cloned.writer_feature_flags & COVERING_FLAGS, flags);
        assert_eq!(
            CoveringContract::of(&cloned),
            CoveringContract::of(&manifest)
        );
    }

    #[test]
    fn test_config() {
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "a",
            arrow_schema::DataType::Int64,
            false,
        )]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let fragments = vec![
            Fragment::with_file_legacy(0, "path1", &schema, Some(10)),
            Fragment::with_file_legacy(1, "path2", &schema, Some(15)),
            Fragment::with_file_legacy(2, "path3", &schema, Some(20)),
        ];
        let mut manifest = Manifest::new(
            schema,
            Arc::new(fragments),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        let mut config = manifest.config.clone();
        config.insert("lance.test".to_string(), "value".to_string());
        config.insert("other-key".to_string(), "other-value".to_string());

        manifest.config_mut().extend(config.clone());
        assert_eq!(manifest.config, config.clone());

        config.remove("other-key");
        manifest.config_mut().remove("other-key");
        assert_eq!(manifest.config, config);
    }

    #[rstest::rstest]
    #[case::only_current(Some(22), None, Some(22))]
    #[case::only_deprecated(None, Some(21), Some(21))]
    #[case::current_wins_over_deprecated(Some(22), Some(21), Some(22))]
    #[case::neither(None, None, None)]
    fn test_transaction_section_field_precedence(
        #[case] current: Option<u64>,
        #[case] deprecated: Option<u64>,
        #[case] expected: Option<usize>,
    ) {
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("a", DataType::Int64, false)]);
        let manifest = Manifest::new(
            Schema::try_from(&arrow_schema).unwrap(),
            Arc::new(vec![]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        let mut pb_manifest = pb::Manifest::from(&manifest);
        pb_manifest.transaction_section = current;
        pb_manifest.transaction_section_deprecated = deprecated;

        let manifest = Manifest::try_from(pb_manifest).unwrap();
        assert_eq!(manifest.transaction_section, expected);

        // Whatever was read, only the current field is ever written back.
        let pb_manifest = pb::Manifest::from(&manifest);
        assert_eq!(pb_manifest.transaction_section, expected.map(|p| p as u64));
        assert_eq!(pb_manifest.transaction_section_deprecated, None);
    }

    #[test]
    fn test_manifest_summary() {
        // Step 1: test empty manifest summary
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("id", arrow_schema::DataType::Int64, false),
            ArrowField::new("name", arrow_schema::DataType::Utf8, true),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        let empty_manifest = Manifest::new(
            schema.clone(),
            Arc::new(vec![]),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        let empty_summary = empty_manifest.summary();
        assert_eq!(empty_summary.total_rows, 0);
        assert_eq!(empty_summary.total_files_size, 0);
        assert_eq!(empty_summary.total_fragments, 0);
        assert_eq!(empty_summary.total_data_files, 0);
        assert_eq!(empty_summary.total_deletion_file_rows, 0);
        assert_eq!(empty_summary.total_data_file_rows, 0);
        assert_eq!(empty_summary.total_deletion_files, 0);

        // Step 2: write empty files and verify summary
        let empty_fragments = vec![
            Fragment::with_file_legacy(0, "empty_file1.lance", &schema, Some(0)),
            Fragment::with_file_legacy(1, "empty_file2.lance", &schema, Some(0)),
        ];

        let empty_files_manifest = Manifest::new(
            schema.clone(),
            Arc::new(empty_fragments),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        let empty_files_summary = empty_files_manifest.summary();
        assert_eq!(empty_files_summary.total_rows, 0);
        assert_eq!(empty_files_summary.total_files_size, 0);
        assert_eq!(empty_files_summary.total_fragments, 2);
        assert_eq!(empty_files_summary.total_data_files, 2);
        assert_eq!(empty_files_summary.total_deletion_file_rows, 0);
        assert_eq!(empty_files_summary.total_data_file_rows, 0);
        assert_eq!(empty_files_summary.total_deletion_files, 0);

        // Step 3: write real data and verify summary
        let real_fragments = vec![
            Fragment::with_file_legacy(0, "data_file1.lance", &schema, Some(100)),
            Fragment::with_file_legacy(1, "data_file2.lance", &schema, Some(250)),
            Fragment::with_file_legacy(2, "data_file3.lance", &schema, Some(75)),
        ];

        let real_data_manifest = Manifest::new(
            schema.clone(),
            Arc::new(real_fragments),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        let real_data_summary = real_data_manifest.summary();
        assert_eq!(real_data_summary.total_rows, 425); // 100 + 250 + 75
        assert_eq!(real_data_summary.total_files_size, 0); // Zero for unknown
        assert_eq!(real_data_summary.total_fragments, 3);
        assert_eq!(real_data_summary.total_data_files, 3);
        assert_eq!(real_data_summary.total_deletion_file_rows, 0);
        assert_eq!(real_data_summary.total_data_file_rows, 425);
        assert_eq!(real_data_summary.total_deletion_files, 0);

        // Step 4: write deletion files and verify summary
        let mut fragment_with_deletion = Fragment::new(0)
            .with_file(
                "data_with_deletion.lance",
                vec![0, 1],
                vec![0, 1],
                stable_file_version(),
                NonZero::new(1000),
            )
            .with_physical_rows(50);
        fragment_with_deletion.deletion_file = Some(DeletionFile {
            read_version: 123,
            id: 456,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(10),
            base_id: None,
            path: None,
            inline: None,
        });

        let manifest_with_deletion = Manifest::new(
            schema.clone(),
            Arc::new(vec![fragment_with_deletion.clone()]),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        let deletion_summary = manifest_with_deletion.summary();
        assert_eq!(deletion_summary.total_rows, 40); // 50 - 10
        assert_eq!(deletion_summary.total_files_size, 1000);
        assert_eq!(deletion_summary.total_fragments, 1);
        assert_eq!(deletion_summary.total_data_files, 1);
        assert_eq!(deletion_summary.total_deletion_file_rows, 10);
        assert_eq!(deletion_summary.total_data_file_rows, 50);
        assert_eq!(deletion_summary.total_deletion_files, 1);

        fragment_with_deletion
            .deletion_file
            .as_mut()
            .unwrap()
            .inline = Some(vec![0].into());
        let manifest_with_inline_deletion = Manifest::new(
            schema,
            Arc::new(vec![fragment_with_deletion]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        let inline_summary = manifest_with_inline_deletion.summary();
        assert_eq!(inline_summary.total_rows, 40);
        assert_eq!(inline_summary.total_deletion_file_rows, 10);
        assert_eq!(inline_summary.total_data_file_rows, 50);
        assert_eq!(inline_summary.total_deletion_files, 0);

        //Just verify the transformation is OK
        let stats_map: BTreeMap<String, String> = deletion_summary.into();
        assert_eq!(stats_map.len(), 7)
    }

    #[test]
    fn test_manifest_build_config_stable_row_id_invariants() {
        let default = ManifestBuildConfig::default();
        assert!(default.auto_set_feature_flags());
        assert_eq!(default.timestamp_nanos(), None);
        assert!(!default.use_stable_row_ids());
        assert_eq!(default.migration_next_row_id(), None);
        assert!(default.storage_format().is_none());
        assert!(!default.disable_transaction_file());
        assert!(!default.activate_non_reusable_field_ids());
        assert!(default.clustering_definitions().is_none());

        // Migration activation always implies stable row IDs.
        let migrating = ManifestBuildConfig::new().with_migration_next_row_id(42);
        assert!(migrating.use_stable_row_ids());
        assert_eq!(migrating.migration_next_row_id(), Some(42));

        // Redundantly enabling stable row IDs keeps the migration seed intact.
        let still_migrating = migrating.with_use_stable_row_ids(true);
        assert!(still_migrating.use_stable_row_ids());
        assert_eq!(still_migrating.migration_next_row_id(), Some(42));

        // Explicitly disabling clears migration activation too so the pair stays coherent.
        let disabled = still_migrating.with_use_stable_row_ids(false);
        assert!(!disabled.use_stable_row_ids());
        assert_eq!(disabled.migration_next_row_id(), None);
    }

    fn manifest_with_fragments(fragments: Vec<Fragment>) -> Manifest {
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        Manifest::new(
            schema,
            Arc::new(fragments),
            DataStorageFormat::default(),
            HashMap::new(),
        )
    }

    #[test]
    fn test_find_present_fragment_sorted() {
        let manifest =
            manifest_with_fragments(vec![Fragment::new(1), Fragment::new(5), Fragment::new(9)]);
        assert_eq!(manifest.find_present_fragment(1).map(|f| f.id), Some(1));
        assert_eq!(manifest.find_present_fragment(5).map(|f| f.id), Some(5));
        assert_eq!(manifest.find_present_fragment(9).map(|f| f.id), Some(9));
        assert!(manifest.find_present_fragment(0).is_none());
        assert!(manifest.find_present_fragment(6).is_none());
    }

    #[test]
    fn test_find_present_fragment_unsorted() {
        let manifest =
            manifest_with_fragments(vec![Fragment::new(10), Fragment::new(2), Fragment::new(7)]);
        assert_eq!(manifest.find_present_fragment(10).map(|f| f.id), Some(10));
        assert_eq!(manifest.find_present_fragment(2).map(|f| f.id), Some(2));
        assert_eq!(manifest.find_present_fragment(7).map(|f| f.id), Some(7));
        assert!(manifest.find_present_fragment(5).is_none());
    }

    #[test]
    fn test_find_present_fragment_duplicate() {
        let mut first_dup = Fragment::new(4);
        first_dup.physical_rows = Some(100);
        let mut second_dup = Fragment::new(4);
        second_dup.physical_rows = Some(200);
        let manifest = manifest_with_fragments(vec![
            Fragment::new(1),
            first_dup,
            second_dup,
            Fragment::new(8),
        ]);
        assert_eq!(
            manifest
                .find_present_fragment(4)
                .and_then(|f| f.physical_rows),
            Some(100)
        );
        assert_eq!(manifest.find_present_fragment(8).map(|f| f.id), Some(8));
    }

    #[test]
    fn uses_fragment_tree_reads_the_reader_flag_bit() {
        let mut manifest = manifest_with_fragments(vec![]);
        assert!(!manifest.uses_fragment_tree());

        // The writer bit is the writer requirement. It does not relocate records.
        manifest.writer_feature_flags = FLAG_FRAGMENT_TREE;
        assert!(!manifest.uses_fragment_tree());

        manifest.reader_feature_flags = FLAG_FRAGMENT_TREE;
        assert!(manifest.uses_fragment_tree());
    }

    #[test]
    fn new_from_previous_preserves_inferred_and_stored_max_fragment_id() {
        for (prev_ids, stored_max, next_ids, expected) in [
            (&[0u64][..], None, &[][..], Some(0)),
            (&[0, 1, 2], None, &[0, 1], Some(2)),
            (&[], None, &[], None),
            (&[0, 1], Some(5), &[0], Some(5)),
            (&[0, 1], Some(5), &[], Some(5)),
        ] {
            let mut prev =
                manifest_with_fragments(prev_ids.iter().copied().map(Fragment::new).collect());
            prev.max_fragment_id = stored_max;
            let next = Manifest::new_from_previous(
                &prev,
                prev.schema.clone(),
                Arc::new(next_ids.iter().copied().map(Fragment::new).collect()),
            );
            assert_eq!(next.max_fragment_id, expected);
            assert_eq!(next.max_fragment_id(), expected.map(u64::from));
        }
    }

    #[test]
    fn without_column_groups_rejects_grouped_manifest() {
        let mut manifest = Manifest::new(
            Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
                "col_0",
                DataType::Int32,
                true,
            )]))
            .unwrap(),
            Arc::new(Vec::new()),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.column_groups = vec![crate::format::ColumnGroupDefinition::anonymous(0, vec![0])];
        manifest.column_manifests = vec![crate::format::ColumnManifestRef {
            group_id: 0,
            manifest_path: "_column_manifests/00/a.manifest".to_string(),
            manifest_size: None,
            has_indices: None,
        }];
        manifest.max_column_group_id = Some(0);
        manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;

        let error = manifest.without_column_groups().unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");

        // The layout flag is sticky and paired: even an empty B layout (no
        // refs, no directory) must not be downgraded to L0.
        let mut empty_layout = manifest.clone();
        empty_layout.column_manifests.clear();
        empty_layout.column_groups.clear();
        empty_layout.max_column_group_id = None;
        assert!(empty_layout.without_column_groups().is_err());

        // A half-set layout word is still group state and is refused too.
        let mut reader_only_layout = manifest.clone();
        reader_only_layout.column_manifests.clear();
        reader_only_layout.column_groups.clear();
        reader_only_layout.max_column_group_id = None;
        reader_only_layout.writer_feature_flags = 0;
        assert!(reader_only_layout.without_column_groups().is_err());

        let mut only_directory = manifest;
        only_directory.column_manifests.clear();
        only_directory.column_groups.clear();
        only_directory.max_column_group_id = None;
        only_directory.reader_feature_flags = 0;
        only_directory.writer_feature_flags = 0;
        only_directory.schema_directory = vec![("col_0".to_string(), 0)];
        assert!(only_directory.without_column_groups().is_err());
    }

    #[test]
    fn without_column_groups_preserves_ungrouped_manifest() {
        let manifest = Manifest::new(
            Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
                "col_0",
                DataType::Int32,
                true,
            )]))
            .unwrap(),
            Arc::new(Vec::new()),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        let kept = manifest.without_column_groups().unwrap();
        assert_eq!(kept, manifest);
    }

    #[test]
    fn sharded_schema_roundtrips_from_config_without_a_schema_flag() {
        let mut manifest = manifest_with_fragments(vec![]);
        manifest.config.insert(
            crate::format::column_manifest::COLUMN_GROUPS_SHARD_SCHEMA_KEY.to_string(),
            "true".to_string(),
        );
        manifest.column_groups = vec![crate::format::ColumnGroupDefinition::anonymous(0, vec![0])];
        manifest.column_manifests = vec![crate::format::ColumnManifestRef {
            group_id: 0,
            manifest_path: "_column_manifests/00/a.manifest".to_string(),
            manifest_size: Some(1),
            has_indices: Some(false),
        }];
        manifest.max_column_group_id = Some(0);
        manifest.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;

        let encoded = pb::Manifest::from(&manifest);
        assert!(
            encoded.fields.is_empty(),
            "a sharded root omits field definitions"
        );
        assert_eq!(encoded.schema_directory.len(), 1);
        assert_eq!(encoded.schema_directory[0].name, "id");
        // Only the layout bit is emitted; the retired per-aspect schema flag
        // (bit 28, now a reserved gap) is absent.
        assert_eq!(
            encoded.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
            FLAG_COLUMN_GROUP_LAYOUT
        );
        assert_eq!(encoded.writer_feature_flags & (1 << 27 | 1 << 28), 0);

        let decoded = Manifest::try_from(encoded).unwrap();
        assert!(decoded.schema.fields.is_empty());
        assert_eq!(decoded.schema_directory, vec![("id".to_string(), 0)]);
        assert_eq!(decoded.column_manifests.len(), 1);
        crate::feature_flags::ensure_can_read_manifest(&decoded).unwrap();
    }
}
