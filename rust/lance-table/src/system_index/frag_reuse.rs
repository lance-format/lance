// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The fragment reuse index (FRI): the record of how deferred compactions
//! moved row addresses, so indices built before a compaction keep answering
//! with current addresses until they are remapped or rebuilt.
//!
//! Where to start:
//!
//! - [`history`]: [`FragReuseHistory`](history::FragReuseHistory), an FRI
//!   entry's records together with the rules of their format. Decide which
//!   records an index still needs, and trim the rest, through it.
//! - [`ledger`]: the lineage view used to translate addresses, validated so
//!   every fragment has at most one producer and one consumer.
//! - [`retention`]: the lineage predicates the formats' retention rules
//!   share.
//! - [`gate`] and [`metadata`]: which commits a table carrying a tagged
//!   history admits, and its feature-flag guards.
//! - [`lineage`], [`row_map`] and [`stable_partition`]: lineage walks for
//!   in-place rewrites, and the row-map files a stable partition stores.

#[cfg(test)]
mod contract_tests;
pub mod gate;
pub mod history;
mod impls;
pub mod ledger;
pub mod lineage;
pub mod metadata;
pub mod retention;
pub mod row_map;
pub mod stable_partition;

use std::{collections::HashMap, io::Cursor, sync::Arc};

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{Array, ArrayRef, PrimitiveArray, RecordBatch, UInt64Array};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::row_addr_remap::{GroupInputWithLayout, RowAddrRemap};
use lance_core::{Error, Result};
use lance_select::RowAddrTreeMap;
use prost::Name;
use roaring::{RoaringBitmap, RoaringTreemap};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::format::pb::fragment_reuse_index_details::InlineContent;
use crate::format::{ExternalFile, Fragment, IndexMetadata, pb};

pub const FRAG_REUSE_INDEX_NAME: &str = "__lance_frag_reuse";
pub const FRAG_REUSE_DETAILS_FILE_NAME: &str = "details.binpb";

/// The current fragment reuse history, read ahead of a manifest build that
/// cannot read the external details file it lives in.
#[derive(Debug, Clone)]
pub struct PreloadedFragReuseHistory {
    /// The entry the history was read from. A build refuses a history read
    /// from any other entry, so a stale read is never merged onto.
    pub entry: Uuid,
    /// The serialized `InlineContent`, exactly as stored.
    pub content: bytes::Bytes,
}

/// What an action-based transaction's commit attempt supplies for the
/// fragment reuse history, which applying the actions cannot work out alone.
#[derive(Debug, Clone)]
pub struct FragReuseActionInputs {
    /// The current history when it lives in an external details file; an
    /// inline history is read from the entry itself.
    pub history: Option<PreloadedFragReuseHistory>,
    /// Whether this build can serve a segment. Trimming the history counts
    /// only such segments' coverage as having caught up, since a segment no
    /// query can use answers for nothing.
    pub index_is_usable: fn(&IndexMetadata) -> bool,
}

impl Default for FragReuseActionInputs {
    /// No history read ahead, and every segment counted as usable.
    fn default() -> Self {
        Self {
            history: None,
            index_is_usable: |_| true,
        }
    }
}

/// Whether `index` is the fragment reuse index itself, not a user index that
/// borrows its name.
pub fn is_frag_reuse_index_entry(index: &IndexMetadata) -> bool {
    index.name == FRAG_REUSE_INDEX_NAME
        && index.index_details.as_ref().is_some_and(|details| {
            details
                .type_url
                .rsplit_once('/')
                .is_some_and(|(_, type_name)| {
                    type_name.eq_ignore_ascii_case(&pb::FragmentReuseIndexDetails::full_name())
                })
        })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub struct FragDigest {
    pub id: u64,
    pub physical_rows: usize,
    pub num_deleted_rows: usize,
}

impl From<&FragDigest> for pb::fragment_reuse_index_details::FragmentDigest {
    fn from(digest: &FragDigest) -> Self {
        Self {
            id: digest.id,
            physical_rows: digest.physical_rows as u64,
            num_deleted_rows: digest.num_deleted_rows as u64,
        }
    }
}

impl From<&Fragment> for FragDigest {
    fn from(fragment: &Fragment) -> Self {
        Self {
            id: fragment.id,
            physical_rows: fragment
                .physical_rows
                .expect("Fragment doesn't have physical rows recorded"),
            num_deleted_rows: fragment
                .deletion_file
                .as_ref()
                .and_then(|d| d.num_deleted_rows)
                .unwrap_or(0),
        }
    }
}

impl TryFrom<pb::fragment_reuse_index_details::FragmentDigest> for FragDigest {
    type Error = Error;

    fn try_from(digest: pb::fragment_reuse_index_details::FragmentDigest) -> Result<Self> {
        Ok(Self {
            id: digest.id,
            physical_rows: digest.physical_rows as usize,
            num_deleted_rows: digest.num_deleted_rows as usize,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub struct FragReuseGroup {
    pub changed_row_addrs: Vec<u8>,
    pub old_frags: Vec<FragDigest>,
    pub new_frags: Vec<FragDigest>,
}

impl From<&FragReuseGroup> for pb::fragment_reuse_index_details::Group {
    fn from(group: &FragReuseGroup) -> Self {
        Self {
            changed_row_addrs: group.changed_row_addrs.clone(),
            old_fragments: group.old_frags.iter().map(|f| f.into()).collect(),
            new_fragments: group.new_frags.iter().map(|f| f.into()).collect(),
        }
    }
}

impl TryFrom<pb::fragment_reuse_index_details::Group> for FragReuseGroup {
    type Error = Error;

    fn try_from(group: pb::fragment_reuse_index_details::Group) -> Result<Self> {
        Ok(Self {
            changed_row_addrs: group.changed_row_addrs,
            old_frags: group
                .old_fragments
                .into_iter()
                .map(FragDigest::try_from)
                .collect::<Result<_>>()?,
            new_frags: group
                .new_fragments
                .into_iter()
                .map(FragDigest::try_from)
                .collect::<Result<_>>()?,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub struct FragReuseVersion {
    pub dataset_version: u64,
    pub groups: Vec<FragReuseGroup>,
}

impl From<&FragReuseVersion> for pb::fragment_reuse_index_details::Version {
    fn from(version: &FragReuseVersion) -> Self {
        Self {
            dataset_version: version.dataset_version,
            groups: version.groups.iter().map(|g| g.into()).collect(),
        }
    }
}

impl TryFrom<pb::fragment_reuse_index_details::Version> for FragReuseVersion {
    type Error = Error;

    fn try_from(version: pb::fragment_reuse_index_details::Version) -> Result<Self> {
        Ok(Self {
            dataset_version: version.dataset_version,
            groups: version
                .groups
                .into_iter()
                .map(FragReuseGroup::try_from)
                .collect::<Result<_>>()?,
        })
    }
}

impl FragReuseVersion {
    pub fn old_frag_ids(&self) -> Vec<u64> {
        self.groups
            .iter()
            .flat_map(|g| g.old_frags.iter().map(|f| f.id))
            .collect::<Vec<_>>()
    }

    pub fn new_frag_ids(&self) -> Vec<u64> {
        self.groups
            .iter()
            .flat_map(|g| g.new_frags.iter().map(|f| f.id))
            .collect::<Vec<_>>()
    }

    pub fn new_frag_bitmap(&self) -> RoaringBitmap {
        RoaringBitmap::from_iter(self.new_frag_ids().iter().map(|&id| id as u32))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub enum FragReuseIndexDetailsContentType {
    Inline(FragReuseIndexDetails),
    External(ExternalFile),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub struct FragReuseIndexDetails {
    pub versions: Vec<FragReuseVersion>,
}

impl From<&FragReuseIndexDetails> for InlineContent {
    fn from(details: &FragReuseIndexDetails) -> Self {
        let mut versions: Vec<pb::fragment_reuse_index_details::Version> =
            details.versions.iter().map(|m| m.into()).collect();
        // sort from oldest to latest version
        versions.sort_by_key(|v| v.dataset_version);
        Self {
            legacy_versions: versions,
            transitions: Vec::new(),
        }
    }
}

impl TryFrom<InlineContent> for FragReuseIndexDetails {
    type Error = Error;

    fn try_from(content: InlineContent) -> Result<Self> {
        Ok(Self {
            versions: content
                .legacy_versions
                .into_iter()
                .map(|m| m.try_into())
                .collect::<Result<Vec<_>>>()?,
        })
    }
}

impl FragReuseIndexDetails {
    pub fn new_frag_bitmap(&self) -> RoaringBitmap {
        RoaringBitmap::from_iter(
            self.versions
                .iter()
                .flat_map(|v| v.new_frag_ids().into_iter().map(|id| id as u32)),
        )
    }
}

/// An index that stores materialized row ID maps.
///
/// This type is retained for API and serde compatibility. Dataset loading uses
/// [`CompactFragReuseIndex`] so persisted FRI details are not expanded into a
/// hash-map entry for every affected row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FragReuseIndex {
    pub uuid: Uuid,
    pub row_id_maps: Vec<HashMap<u64, Option<u64>>>,
    pub details: FragReuseIndexDetails,
}

impl DeepSizeOf for FragReuseIndex {
    fn deep_size_of_children(&self, cx: &mut Context) -> usize {
        self.row_id_maps.deep_size_of_children(cx) + self.details.deep_size_of_children(cx)
    }
}

impl FragReuseIndex {
    pub fn new(
        uuid: Uuid,
        row_id_maps: Vec<HashMap<u64, Option<u64>>>,
        details: FragReuseIndexDetails,
    ) -> Self {
        Self {
            uuid,
            row_id_maps,
            details,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.row_id_maps.iter().all(HashMap::is_empty)
    }

    pub fn remap_row_id(&self, row_id: u64) -> Option<u64> {
        let mut mapped = Some(row_id);
        for row_id_map in &self.row_id_maps {
            if let Some(current) = mapped {
                mapped = row_id_map.get(&current).copied().unwrap_or(mapped);
            }
        }
        mapped
    }

    pub fn remap_row_ids_in_place(&self, row_ids: &mut [Option<u64>]) {
        for row_id_map in &self.row_id_maps {
            for row_id in row_ids.iter_mut() {
                if let Some(current) = *row_id
                    && let Some(mapped) = row_id_map.get(&current)
                {
                    *row_id = *mapped;
                }
            }
        }
    }

    pub fn remap_row_addrs_tree_map(&self, row_addrs: &RowAddrTreeMap) -> RowAddrTreeMap {
        RowAddrTreeMap::from_iter(
            row_addrs
                .row_addrs()
                .unwrap()
                .filter_map(|addr| self.remap_row_id(u64::from(addr))),
        )
    }

    pub fn remap_row_ids_roaring_tree_map(&self, row_ids: &RoaringTreemap) -> RoaringTreemap {
        RoaringTreemap::from_iter(row_ids.iter().filter_map(|addr| self.remap_row_id(addr)))
    }

    pub fn remap_row_ids_record_batch(
        &self,
        batch: RecordBatch,
        row_id_idx: usize,
    ) -> Result<RecordBatch> {
        remap_row_ids_record_batch(batch, row_id_idx, |row_ids| {
            self.remap_row_ids_in_place(row_ids)
        })
    }

    pub fn remap_row_ids_array(&self, array: ArrayRef) -> PrimitiveArray<UInt64Type> {
        remap_row_ids_array(array, |row_ids| self.remap_row_ids_in_place(row_ids))
    }

    /// Remap a `UInt64` array of row addresses, returning `InvalidInput` for other data types.
    pub fn try_remap_row_ids_array(&self, array: ArrayRef) -> Result<PrimitiveArray<UInt64Type>> {
        try_remap_row_ids_array(array, |row_ids| self.remap_row_ids_in_place(row_ids))
    }

    pub fn remap_fragment_bitmap(&self, fragment_bitmap: &mut RoaringBitmap) -> Result<()> {
        remap_fragment_bitmap(&self.details, fragment_bitmap, None)
    }
}

/// A compact row-address remap chain for deferred compactions.
///
/// Each FRI version retains rewritten-row bitmaps and fragment layouts. Queries
/// use bitmap rank plus the ordered new-fragment ranges instead of storing one
/// hash-map entry per affected row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactFragReuseIndex {
    pub uuid: Uuid,
    row_addr_remap: RowAddrRemap,
    pub details: FragReuseIndexDetails,
    /// Union of every `old_frag.id` across `details.versions`, enabling an O(1)
    /// disjointness check when remapping unaffected index fragment bitmaps.
    all_old_frags: RoaringBitmap,
    /// Per-version `old_frag.id` bitmaps aligned with `details.versions`.
    version_old_frags: Vec<RoaringBitmap>,
}

impl DeepSizeOf for CompactFragReuseIndex {
    fn deep_size_of_children(&self, cx: &mut Context) -> usize {
        self.row_addr_remap.deep_size_of_children(cx)
            + self.details.deep_size_of_children(cx)
            + self.all_old_frags.serialized_size()
            + self
                .version_old_frags
                .iter()
                .map(RoaringBitmap::serialized_size)
                .sum::<usize>()
    }
}

fn build_old_frag_bitmaps(details: &FragReuseIndexDetails) -> (RoaringBitmap, Vec<RoaringBitmap>) {
    let mut all_old_frags = RoaringBitmap::new();
    let mut version_old_frags = Vec::with_capacity(details.versions.len());
    for version in &details.versions {
        let mut version_bitmap = RoaringBitmap::new();
        for group in &version.groups {
            for old_frag in &group.old_frags {
                if let Ok(id) = u32::try_from(old_frag.id) {
                    version_bitmap.insert(id);
                }
            }
        }
        all_old_frags |= &version_bitmap;
        version_old_frags.push(version_bitmap);
    }
    (all_old_frags, version_old_frags)
}

impl CompactFragReuseIndex {
    #[doc(hidden)]
    pub fn from_row_id_maps(
        uuid: Uuid,
        row_id_maps: Vec<HashMap<u64, Option<u64>>>,
        details: FragReuseIndexDetails,
    ) -> Self {
        let (all_old_frags, version_old_frags) = build_old_frag_bitmaps(&details);
        Self {
            uuid,
            row_addr_remap: RowAddrRemap::chained(
                row_id_maps.into_iter().map(RowAddrRemap::direct),
            ),
            details,
            all_old_frags,
            version_old_frags,
        }
    }

    /// Build a queryable index directly from serialized FRI details without
    /// expanding each affected row into a hash map.
    pub fn try_new(uuid: Uuid, details: FragReuseIndexDetails) -> Result<Self> {
        let mut version_remaps = Vec::with_capacity(details.versions.len());
        for (version_idx, version) in details.versions.iter().enumerate() {
            let mut groups = Vec::with_capacity(version.groups.len());
            for (group_idx, group) in version.groups.iter().enumerate() {
                let changed_row_addrs = RoaringTreemap::deserialize_from(Cursor::new(
                    &group.changed_row_addrs,
                ))
                .map_err(|error| {
                    Error::index(format!(
                        "failed to deserialize changed row addresses for FRI version {version_idx}, group {group_idx}: {error}"
                    ))
                })?;
                let old_frags = group
                    .old_frags
                    .iter()
                    .map(|frag| fragment_layout(frag, "old", version_idx, group_idx))
                    .collect::<Result<Vec<_>>>()?;
                let new_frags = group
                    .new_frags
                    .iter()
                    .map(|frag| fragment_layout(frag, "new", version_idx, group_idx))
                    .collect::<Result<Vec<_>>>()?;
                groups.push(GroupInputWithLayout {
                    rewritten_old_row_addrs: changed_row_addrs,
                    old_frags,
                    new_frags,
                });
            }
            let remap = RowAddrRemap::compact_with_layout(groups).map_err(|error| {
                Error::index(format!(
                    "failed to build compact remap for FRI version {version_idx}: {error}"
                ))
            })?;
            version_remaps.push(remap);
        }

        let (all_old_frags, version_old_frags) = build_old_frag_bitmaps(&details);
        Ok(Self {
            uuid,
            row_addr_remap: RowAddrRemap::chained(version_remaps),
            details,
            all_old_frags,
            version_old_frags,
        })
    }

    /// The ordered remap chain used by index and transaction remapping paths.
    pub fn row_addr_remap(&self) -> &RowAddrRemap {
        &self.row_addr_remap
    }

    /// Returns whether the index contains no row-address remapping.
    pub fn is_empty(&self) -> bool {
        self.row_addr_remap.is_empty()
    }

    pub fn remap_row_id(&self, row_id: u64) -> Option<u64> {
        self.row_addr_remap.get(row_id).unwrap_or(Some(row_id))
    }

    /// Apply all FRI versions to row addresses in place. `None` values remain
    /// deleted and missing mappings pass through unchanged.
    pub fn remap_row_ids_in_place(&self, row_ids: &mut [Option<u64>]) {
        self.row_addr_remap.remap_in_place(row_ids);
    }

    pub fn remap_row_addrs_tree_map(&self, row_addrs: &RowAddrTreeMap) -> RowAddrTreeMap {
        RowAddrTreeMap::from_iter(row_addrs.row_addrs().unwrap().filter_map(|addr| {
            let addr_as_u64 = u64::from(addr);
            self.remap_row_id(addr_as_u64)
        }))
    }

    pub fn remap_row_ids_roaring_tree_map(&self, row_ids: &RoaringTreemap) -> RoaringTreemap {
        RoaringTreemap::from_iter(row_ids.iter().filter_map(|addr| self.remap_row_id(addr)))
    }

    /// Remap a record batch that contains a row_id column at index `row_id_idx`
    /// Rows whose row id was deleted are dropped from every column, and the
    /// schema and column order are kept.
    /// For example, for btree, the schema is (value, row_id) plus any carried columns.
    /// For vector index storage, the schema is (row_id, vector).
    pub fn remap_row_ids_record_batch(
        &self,
        batch: RecordBatch,
        row_id_idx: usize,
    ) -> Result<RecordBatch> {
        remap_row_ids_record_batch(batch, row_id_idx, |row_ids| {
            self.remap_row_ids_in_place(row_ids)
        })
    }

    pub fn remap_row_ids_array(&self, array: ArrayRef) -> PrimitiveArray<UInt64Type> {
        remap_row_ids_array(array, |row_ids| self.remap_row_ids_in_place(row_ids))
    }

    /// Remap a `UInt64` array of row addresses, returning `InvalidInput` for other data types.
    pub fn try_remap_row_ids_array(&self, array: ArrayRef) -> Result<PrimitiveArray<UInt64Type>> {
        try_remap_row_ids_array(array, |row_ids| self.remap_row_ids_in_place(row_ids))
    }

    pub fn remap_fragment_bitmap(&self, fragment_bitmap: &mut RoaringBitmap) -> Result<()> {
        remap_fragment_bitmap_indexed(
            &self.details,
            &self.all_old_frags,
            &self.version_old_frags,
            fragment_bitmap,
            None,
        )
    }

    /// Project user-index coverage through the rewrite history, identifying the
    /// affected index in any warning about a partially indexed rewrite group.
    ///
    /// ```
    /// # use lance_table::system_index::frag_reuse::CompactFragReuseIndex;
    /// # use lance_core::Result;
    /// # use roaring::RoaringBitmap;
    /// # fn project(history: &CompactFragReuseIndex) -> Result<()> {
    /// let mut coverage = RoaringBitmap::from_iter([0, 1]);
    /// history.remap_fragment_bitmap_for_index(&mut coverage, "my_index")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn remap_fragment_bitmap_for_index(
        &self,
        fragment_bitmap: &mut RoaringBitmap,
        index_name: &str,
    ) -> Result<()> {
        remap_fragment_bitmap_indexed(
            &self.details,
            &self.all_old_frags,
            &self.version_old_frags,
            fragment_bitmap,
            Some(index_name),
        )
    }
}

fn remap_row_ids_record_batch(
    batch: RecordBatch,
    row_id_idx: usize,
    remap: impl FnOnce(&mut [Option<u64>]),
) -> Result<RecordBatch> {
    let num_columns = batch.num_columns();
    let row_id_column = batch.columns().get(row_id_idx).ok_or_else(|| {
        Error::invalid_input(format!(
            "cannot remap row ids: row id column index {row_id_idx} is out of range for a batch with {num_columns} columns"
        ))
    })?;
    let row_ids = row_id_column
        .as_primitive_opt::<UInt64Type>()
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "cannot remap row ids: row id column {row_id_idx} of {num_columns} has type {}, expected UInt64",
                row_id_column.data_type()
            ))
        })?;
    let has_nulls = row_ids.null_count() > 0;
    let orig_values = row_ids.values();
    let mut remapped_row_ids = (0..row_ids.len())
        .map(|idx| {
            if has_nulls && row_ids.is_null(idx) {
                None
            } else {
                Some(orig_values[idx])
            }
        })
        .collect::<Vec<_>>();
    remap(&mut remapped_row_ids);

    if !has_nulls {
        let mut any_deleted = false;
        let mut any_changed = false;
        for (&orig, &mapped) in orig_values.iter().zip(&remapped_row_ids) {
            match mapped {
                None => {
                    any_deleted = true;
                    break;
                }
                Some(new_id) if new_id != orig => {
                    any_changed = true;
                }
                Some(_) => {}
            }
        }
        if !any_deleted {
            if !any_changed {
                return Ok(batch);
            }
            let new_row_ids: ArrayRef = Arc::new(UInt64Array::from_iter_values(
                remapped_row_ids
                    .into_iter()
                    .map(|id| id.expect("checked no deletions")),
            ));
            let mut columns = batch.columns().to_vec();
            columns[row_id_idx] = new_row_ids;
            return Ok(RecordBatch::try_new(batch.schema(), columns)?);
        }
    }

    let (val_indices, new_row_ids): (Vec<u64>, Vec<u64>) = remapped_row_ids
        .iter()
        .enumerate()
        .filter_map(|(idx, new_id)| new_id.map(|new_id| (idx as u64, new_id)))
        .unzip();
    let new_val_indices = UInt64Array::from_iter_values(val_indices);
    let new_row_ids: ArrayRef = Arc::new(UInt64Array::from_iter_values(new_row_ids));
    let columns = batch
        .columns()
        .iter()
        .enumerate()
        .map(|(idx, column)| {
            if idx == row_id_idx {
                Ok(new_row_ids.clone())
            } else {
                arrow::compute::take(column, &new_val_indices, None)
            }
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(RecordBatch::try_new(batch.schema(), columns)?)
}

fn try_remap_row_ids_array(
    array: ArrayRef,
    remap: impl FnOnce(&mut [Option<u64>]),
) -> Result<PrimitiveArray<UInt64Type>> {
    let primitive_array = array.as_primitive_opt::<UInt64Type>().ok_or_else(|| {
        Error::invalid_input(format!(
            "cannot remap row ids: array has type {}, expected UInt64",
            array.data_type()
        ))
    })?;
    let mut remapped = if primitive_array.null_count() == 0 {
        primitive_array
            .values()
            .iter()
            .copied()
            .map(Some)
            .collect::<Vec<_>>()
    } else {
        primitive_array.iter().collect::<Vec<_>>()
    };
    remap(&mut remapped);
    Ok(PrimitiveArray::from(remapped))
}

fn remap_row_ids_array(
    array: ArrayRef,
    remap: impl FnOnce(&mut [Option<u64>]),
) -> PrimitiveArray<UInt64Type> {
    try_remap_row_ids_array(array, remap).expect("expected row IDs to be uint64 array")
}

fn remap_fragment_bitmap_version(
    version: &FragReuseVersion,
    fragment_bitmap: &mut RoaringBitmap,
    index_name: Option<&str>,
) {
    for group in version.groups.iter() {
        let mut removed = 0;
        for old_frag in group.old_frags.iter() {
            if fragment_bitmap.remove(old_frag.id as u32) {
                removed += 1;
            }
        }

        if removed > 0 {
            if removed != group.old_frags.len() {
                // Straddle: the index covered only part of this rewrite
                // group. Caused by the bug fixed in
                // <https://github.com/lance-format/lance/pull/6610>.
                // We've already removed the indexed old_frags from the
                // bitmap above; deliberately do NOT insert new_frags,
                // since the merged fragment also contains rows that
                // were never indexed. Affected rows fall through to
                // flat scan until the next optimize_indices. The fix
                // is persisted on the next write via build_manifest.
                tracing::warn!(
                    index_name,
                    "Healing straddling fragment-reuse rewrite group in index bitmap: \
                         group {:?} was only partially indexed ({} of {} old fragments). \
                         Affected rows will use flat scan until the next optimize_indices.",
                    group.old_frags,
                    removed,
                    group.old_frags.len(),
                );
                continue;
            }

            for new_frag in group.new_frags.iter() {
                fragment_bitmap.insert(new_frag.id as u32);
            }
        }
    }
}

fn remap_fragment_bitmap_indexed(
    details: &FragReuseIndexDetails,
    all_old_frags: &RoaringBitmap,
    version_old_frags: &[RoaringBitmap],
    fragment_bitmap: &mut RoaringBitmap,
    index_name: Option<&str>,
) -> Result<()> {
    if fragment_bitmap.is_empty() || fragment_bitmap.is_disjoint(all_old_frags) {
        return Ok(());
    }
    for (version, old_frags) in details.versions.iter().zip(version_old_frags) {
        if fragment_bitmap.is_disjoint(old_frags) {
            continue;
        }
        remap_fragment_bitmap_version(version, fragment_bitmap, index_name);
        if fragment_bitmap.is_empty() {
            break;
        }
    }
    Ok(())
}

fn remap_fragment_bitmap(
    details: &FragReuseIndexDetails,
    fragment_bitmap: &mut RoaringBitmap,
    index_name: Option<&str>,
) -> Result<()> {
    if fragment_bitmap.is_empty() {
        return Ok(());
    }
    for version in details.versions.iter() {
        remap_fragment_bitmap_version(version, fragment_bitmap, index_name);
    }
    Ok(())
}

fn fragment_layout(
    frag: &FragDigest,
    role: &str,
    version_idx: usize,
    group_idx: usize,
) -> Result<(u32, u32)> {
    let fragment_id = u32::try_from(frag.id).map_err(|_| {
        Error::index(format!(
            "FRI version {version_idx}, group {group_idx} has {role} fragment id {} outside the row-address range",
            frag.id
        ))
    })?;
    let physical_rows = u32::try_from(frag.physical_rows).map_err(|_| {
        Error::index(format!(
            "FRI version {version_idx}, group {group_idx} has {role} fragment {fragment_id} with physical_rows={} outside the row-address range",
            frag.physical_rows
        ))
    })?;
    Ok((fragment_id, physical_rows))
}

#[cfg(test)]
mod tests {

    use super::*;
    use arrow_array::record_batch;
    use rstest::rstest;

    fn addr(fragment_id: u32, offset: u32) -> u64 {
        u64::from(lance_core::utils::address::RowAddress::new_from_parts(
            fragment_id,
            offset,
        ))
    }

    fn serialize_changed(addrs: impl IntoIterator<Item = u64>) -> Vec<u8> {
        let changed = RoaringTreemap::from_iter(addrs);
        let mut bytes = Vec::with_capacity(changed.serialized_size());
        changed.serialize_into(&mut bytes).unwrap();
        bytes
    }

    fn digest(id: u64, physical_rows: usize) -> FragDigest {
        FragDigest {
            id,
            physical_rows,
            num_deleted_rows: 0,
        }
    }

    #[test]
    fn test_compact_fri_tristate_one_to_many_and_chain() {
        let details = FragReuseIndexDetails {
            versions: vec![
                FragReuseVersion {
                    dataset_version: 1,
                    groups: vec![
                        // One old fragment is split into two new fragments.
                        FragReuseGroup {
                            changed_row_addrs: serialize_changed([
                                addr(1, 0),
                                addr(1, 2),
                                addr(1, 3),
                            ]),
                            old_frags: vec![digest(1, 4)],
                            new_frags: vec![digest(10, 1), digest(11, 2)],
                        },
                        // A separate rewrite group deletes an entire fragment.
                        FragReuseGroup {
                            changed_row_addrs: serialize_changed([]),
                            old_frags: vec![digest(3, 2)],
                            new_frags: vec![],
                        },
                    ],
                },
                FragReuseVersion {
                    dataset_version: 2,
                    groups: vec![FragReuseGroup {
                        changed_row_addrs: serialize_changed([addr(10, 0), addr(11, 1)]),
                        old_frags: vec![digest(10, 1), digest(11, 2)],
                        new_frags: vec![digest(20, 2)],
                    }],
                },
            ],
        };
        let details = FragReuseIndexDetails::try_from(InlineContent::from(&details)).unwrap();
        let fri = CompactFragReuseIndex::try_new(Uuid::new_v4(), details).unwrap();

        // Surviving rows follow both versions in oldest-to-newest order.
        assert_eq!(fri.remap_row_id(addr(1, 0)), Some(addr(20, 0)));
        assert_eq!(fri.remap_row_id(addr(1, 3)), Some(addr(20, 1)));
        // Deletes can happen in either the first or a later version.
        assert_eq!(fri.remap_row_id(addr(1, 1)), None);
        assert_eq!(fri.remap_row_id(addr(1, 2)), None);
        assert_eq!(fri.remap_row_id(addr(3, 0)), None);
        // Uncovered fragments and out-of-range offsets retain the existing
        // missing-map pass-through semantics.
        assert_eq!(fri.remap_row_id(addr(2, 0)), Some(addr(2, 0)));
        assert_eq!(fri.remap_row_id(addr(1, 4)), Some(addr(1, 4)));

        let mut batch = vec![
            Some(addr(1, 0)),
            Some(addr(1, 1)),
            Some(addr(1, 2)),
            Some(addr(1, 3)),
            Some(addr(2, 0)),
            None,
        ];
        fri.remap_row_ids_in_place(&mut batch);
        assert_eq!(
            batch,
            vec![
                Some(addr(20, 0)),
                None,
                None,
                Some(addr(20, 1)),
                Some(addr(2, 0)),
                None,
            ]
        );
    }

    #[rstest]
    #[case::garbage(vec![1, 2, 3])]
    // A plausible length prefix followed by a truncated body, so the failure happens inside
    // treemap parsing rather than on the first read.
    #[case::truncated_body([4u64.to_le_bytes().as_slice(), &[0xff; 6]].concat())]
    fn test_compact_fri_rejects_invalid_changed_row_bitmap(#[case] changed_row_addrs: Vec<u8>) {
        let details = FragReuseIndexDetails {
            versions: vec![FragReuseVersion {
                dataset_version: 1,
                groups: vec![FragReuseGroup {
                    changed_row_addrs,
                    old_frags: vec![digest(1, 1)],
                    new_frags: vec![digest(2, 1)],
                }],
            }],
        };
        let error = CompactFragReuseIndex::try_new(Uuid::new_v4(), details).unwrap_err();
        assert!(matches!(error, Error::Index { .. }));
        assert!(
            error
                .to_string()
                .contains("failed to deserialize changed row addresses for FRI version 0, group 0"),
            "{error}"
        );
    }

    #[rstest]
    #[case::unknown_fragment(
        vec![addr(2, 0)],
        vec![digest(1, 1)],
        "from fragments [2] not in its old fragments"
    )]
    #[case::offset_out_of_range(
        vec![addr(1, 1)],
        vec![digest(1, 1)],
        "row offset outside old fragment 1 with physical_rows=1"
    )]
    #[case::duplicate_old_fragment(
        vec![addr(1, 0)],
        vec![digest(1, 1), digest(1, 1)],
        "old fragment 1 more than once"
    )]
    fn test_compact_fri_preserves_layout_validation(
        #[case] changed_addrs: Vec<u64>,
        #[case] old_frags: Vec<FragDigest>,
        #[case] expected_message: &str,
    ) {
        let details = FragReuseIndexDetails {
            versions: vec![FragReuseVersion {
                dataset_version: 1,
                groups: vec![FragReuseGroup {
                    changed_row_addrs: serialize_changed(changed_addrs),
                    old_frags,
                    new_frags: vec![digest(10, 1)],
                }],
            }],
        };

        let error = CompactFragReuseIndex::try_new(Uuid::new_v4(), details).unwrap_err();
        assert!(matches!(error, Error::Index { .. }));
        let message = error.to_string();
        assert!(message.contains("FRI version 0"), "{message}");
        assert!(message.contains("rewrite group 0"), "{message}");
        assert!(message.contains(expected_message), "{message}");
    }

    #[tokio::test]
    async fn test_serialize_deserialize_index_details() {
        // Create sample FragReuseVersions with different dataset versions
        let version1 = FragReuseVersion {
            dataset_version: 2,
            groups: vec![FragReuseGroup {
                changed_row_addrs: vec![1, 2, 3],
                old_frags: vec![FragDigest {
                    id: 1,
                    physical_rows: 1,
                    num_deleted_rows: 0,
                }],
                new_frags: vec![
                    FragDigest {
                        id: 2,
                        physical_rows: 1,
                        num_deleted_rows: 0,
                    },
                    FragDigest {
                        id: 3,
                        physical_rows: 1,
                        num_deleted_rows: 0,
                    },
                ],
            }],
        };

        let version2 = FragReuseVersion {
            dataset_version: 1,
            groups: vec![FragReuseGroup {
                changed_row_addrs: vec![4, 5, 6],
                old_frags: vec![FragDigest {
                    id: 2,
                    physical_rows: 1,
                    num_deleted_rows: 0,
                }],
                new_frags: vec![
                    FragDigest {
                        id: 4,
                        physical_rows: 1,
                        num_deleted_rows: 0,
                    },
                    FragDigest {
                        id: 5,
                        physical_rows: 1,
                        num_deleted_rows: 0,
                    },
                ],
            }],
        };

        // Create FragReuseIndexDetails with versions in reverse order
        let details = FragReuseIndexDetails {
            versions: vec![version1, version2],
        };

        // Convert to protobuf format
        let inline_content: InlineContent = (&details).into();

        // Convert back to FragReuseIndexDetails
        let roundtrip_details = FragReuseIndexDetails::try_from(inline_content).unwrap();

        // Verify the roundtrip
        assert_eq!(roundtrip_details.versions.len(), 2);

        // Verify versions are sorted by dataset_version (oldest to latest)
        assert_eq!(roundtrip_details.versions[0].dataset_version, 1);
        assert_eq!(
            roundtrip_details.versions[0].groups[0].changed_row_addrs,
            vec![4, 5, 6]
        );
        assert_eq!(
            roundtrip_details.versions[0].groups[0].new_frags,
            vec![
                FragDigest {
                    id: 4,
                    physical_rows: 1,
                    num_deleted_rows: 0,
                },
                FragDigest {
                    id: 5,
                    physical_rows: 1,
                    num_deleted_rows: 0,
                }
            ]
        );
        assert_eq!(
            roundtrip_details.versions[0].groups[0].old_frags,
            vec![FragDigest {
                id: 2,
                physical_rows: 1,
                num_deleted_rows: 0,
            }]
        );

        assert_eq!(roundtrip_details.versions[1].dataset_version, 2);
        assert_eq!(
            roundtrip_details.versions[1].groups[0].changed_row_addrs,
            vec![1, 2, 3]
        );
        assert_eq!(
            roundtrip_details.versions[1].groups[0].new_frags,
            vec![
                FragDigest {
                    id: 2,
                    physical_rows: 1,
                    num_deleted_rows: 0,
                },
                FragDigest {
                    id: 3,
                    physical_rows: 1,
                    num_deleted_rows: 0,
                }
            ]
        );
        assert_eq!(
            roundtrip_details.versions[1].groups[0].old_frags,
            vec![FragDigest {
                id: 1,
                physical_rows: 1,
                num_deleted_rows: 0,
            }]
        );
    }

    /// One rewrite group. `rewritten` is `(old_frag, offset)` in any order: the treemap sorts
    /// and run-optimizes it, which is what compaction writes.
    fn group(
        rewritten: impl IntoIterator<Item = (u32, u32)>,
        old_frags: Vec<FragDigest>,
        new_frags: Vec<FragDigest>,
    ) -> FragReuseGroup {
        let mut addrs = RoaringTreemap::from_iter(
            rewritten
                .into_iter()
                .map(|(frag, offset)| addr(frag, offset)),
        );
        addrs.optimize();
        let mut changed_row_addrs = Vec::with_capacity(addrs.serialized_size());
        addrs.serialize_into(&mut changed_row_addrs).unwrap();
        FragReuseGroup {
            changed_row_addrs,
            old_frags,
            new_frags,
        }
    }

    /// One version per inner vec, numbered from 1 in order.
    fn details(versions: Vec<Vec<FragReuseGroup>>) -> FragReuseIndexDetails {
        FragReuseIndexDetails {
            versions: versions
                .into_iter()
                .enumerate()
                .map(|(i, groups)| FragReuseVersion {
                    dataset_version: i as u64 + 1,
                    groups,
                })
                .collect(),
        }
    }

    fn open(details: FragReuseIndexDetails) -> CompactFragReuseIndex {
        CompactFragReuseIndex::try_new(Uuid::new_v4(), details).expect("index should open")
    }

    #[test]
    fn test_compact_fri_maps_moved_deleted_and_untouched() {
        let index = open(details(vec![vec![group(
            [(0, 0), (0, 2)],
            vec![digest(0, 3)],
            vec![digest(10, 2)],
        )]]));

        // Moved, in read order.
        assert_eq!(index.remap_row_id(addr(0, 0)), Some(addr(10, 0)));
        assert_eq!(index.remap_row_id(addr(0, 2)), Some(addr(10, 1)));
        // Offset 1 was deleted before compaction: gone, not unchanged.
        assert_eq!(index.remap_row_id(addr(0, 1)), None);
        // A fragment no group covers is left alone.
        assert_eq!(index.remap_row_id(addr(9, 0)), Some(addr(9, 0)));
        // The output address is not remapped again.
        assert_eq!(index.remap_row_id(addr(10, 0)), Some(addr(10, 0)));
        // Past the fragment's recorded row count there was no row to rewrite or delete, so
        // the address is not the remap's to answer and passes through unchanged.
        assert_eq!(index.remap_row_id(addr(0, 3)), Some(addr(0, 3)));
        assert_eq!(index.remap_row_id(addr(0, 99)), Some(addr(0, 99)));
    }

    #[test]
    fn test_compact_fri_pairs_rows_in_read_order_not_address_order() {
        // `old_frags` records the order compaction read the fragments, and rows are paired
        // positionally in that order rather than by address. The two coincide in practice,
        // since the manifest keeps its fragment list id-sorted, so this input is not
        // reachable from any current writer. It is pinned because it records which pairing
        // is the correct one, and would catch a regression if that invariant stopped holding.
        let index = open(details(vec![vec![group(
            [(4, 0), (4, 1), (3, 0), (3, 1)],
            vec![digest(4, 2), digest(3, 2)],
            vec![digest(10, 4)],
        )]]));

        assert_eq!(index.remap_row_id(addr(4, 0)), Some(addr(10, 0)));
        assert_eq!(index.remap_row_id(addr(4, 1)), Some(addr(10, 1)));
        assert_eq!(index.remap_row_id(addr(3, 0)), Some(addr(10, 2)));
        assert_eq!(index.remap_row_id(addr(3, 1)), Some(addr(10, 3)));
    }

    #[test]
    fn test_compact_fri_handles_large_run_optimized_bitmaps() {
        // Real payloads span fragments of up to `max_rows_per_file` and are run-optimized
        // before serializing, so the offsets land in run and bitmap containers rather than
        // the small array containers every other test here uses. This is what exercises the
        // rank lookup on those container types.
        const ROWS: u32 = 200_000;
        let holes = [7u32, 65_535, 65_536, 131_072];
        let kept: Vec<u32> = (0..ROWS).filter(|o| !holes.contains(o)).collect();
        let index = open(details(vec![vec![group(
            kept.iter().map(|&o| (0u32, o)),
            vec![digest(0, ROWS as usize)],
            vec![digest(10, kept.len())],
        )]]));

        // Every kept offset shifts down by the number of holes below it.
        for probe in [0u32, 6, 8, 65_534, 65_537, 131_073, ROWS - 1] {
            let rank = probe - holes.iter().filter(|&&h| h < probe).count() as u32;
            assert_eq!(
                index.remap_row_id(addr(0, probe)),
                Some(addr(10, rank)),
                "offset {probe}"
            );
        }
        for hole in holes {
            assert_eq!(index.remap_row_id(addr(0, hole)), None, "hole {hole}");
        }
    }

    #[test]
    fn test_compact_fri_resolves_across_many_new_fragments() {
        // A task whose output exceeds `max_rows_per_file` rolls into several fragments. With
        // only one or two ranges the search for the destination fragment never lands
        // strictly inside the list, so a mid-list off-by-one would go unnoticed.
        let new: Vec<FragDigest> = (10..15).map(|id| digest(id, 3)).collect();
        let index = open(details(vec![vec![group(
            (0..15u32).map(|o| (0u32, o)),
            vec![digest(0, 15)],
            new,
        )]]));

        for offset in 0..15u32 {
            let expected = addr(10 + offset / 3, offset % 3);
            assert_eq!(
                index.remap_row_id(addr(0, offset)),
                Some(expected),
                "{offset}"
            );
        }
    }

    #[test]
    fn test_compact_fri_skips_emptied_fragment_without_shifting_later_ones() {
        // The emptied fragment sits between two live ones. If its rows were charged to the
        // running position, frag 1's rows would land two slots late.
        let index = open(details(vec![vec![group(
            [(0, 0), (0, 1), (1, 0), (1, 1)],
            vec![digest(0, 2), digest(7, 2), digest(1, 2)],
            vec![digest(10, 4)],
        )]]));

        assert_eq!(index.remap_row_id(addr(0, 0)), Some(addr(10, 0)));
        assert_eq!(index.remap_row_id(addr(0, 1)), Some(addr(10, 1)));
        assert_eq!(index.remap_row_id(addr(1, 0)), Some(addr(10, 2)));
        assert_eq!(index.remap_row_id(addr(1, 1)), Some(addr(10, 3)));
        // The emptied fragment is covered, so its addresses are deleted rather than kept.
        assert_eq!(index.remap_row_id(addr(7, 0)), None);
        assert_eq!(index.remap_row_id(addr(7, 1)), None);
        // A fragment outside the group is still untouched.
        assert_eq!(index.remap_row_id(addr(8, 0)), Some(addr(8, 0)));
    }

    #[test]
    fn test_compact_fri_composes_a_deep_chain() {
        // Version i rewrites fragment i into fragment i+1, so a row entering at (0,0) must
        // arrive at (32,0) having passed through every link.
        const VERSIONS: u32 = 32;
        let chain = (0..VERSIONS)
            .map(|i| {
                vec![group(
                    [(i, 0)],
                    vec![digest(i as u64, 1)],
                    vec![digest(i as u64 + 1, 1)],
                )]
            })
            .collect();
        let index = open(details(chain));

        assert_eq!(index.remap_row_id(addr(0, 0)), Some(addr(VERSIONS, 0)));
        // Entering midway walks only the remaining links.
        assert_eq!(
            index.remap_row_id(addr(VERSIONS / 2, 0)),
            Some(addr(VERSIONS, 0))
        );
    }

    #[test]
    fn test_compact_fri_deletion_mid_chain_is_terminal() {
        // v1 moves (0,0) -> (10,0); v2 covers frag 10 and keeps nothing, so the row dies.
        // v3 also covers frag 10 and would move it on, so a walk that failed to stop would
        // resurrect the row at (30,0) rather than merely passing a stale address along.
        let index = open(details(vec![
            vec![group([(0, 0)], vec![digest(0, 1)], vec![digest(10, 1)])],
            vec![group([], vec![digest(10, 1)], vec![])],
            vec![group([(10, 0)], vec![digest(10, 1)], vec![digest(30, 1)])],
        ]));

        assert_eq!(index.remap_row_id(addr(0, 0)), None);
        // Entering at the intermediate address still dies in v2, before v3 is consulted.
        assert_eq!(index.remap_row_id(addr(10, 0)), None);
    }

    #[test]
    fn test_compact_fri_keeps_groups_in_one_version_independent() {
        // One compaction commits several rewrite groups. They share a version, so they
        // collapse into a single remap step, and each group's positions restart.
        let index = open(details(vec![vec![
            group([(0, 0), (0, 1)], vec![digest(0, 2)], vec![digest(10, 2)]),
            group([(1, 0), (1, 1)], vec![digest(1, 2)], vec![digest(11, 2)]),
        ]]));

        assert_eq!(index.remap_row_id(addr(0, 1)), Some(addr(10, 1)));
        // Group 2's first row starts at its own new fragment, not offset 2 of frag 10.
        assert_eq!(index.remap_row_id(addr(1, 0)), Some(addr(11, 0)));
        assert_eq!(index.remap_row_id(addr(1, 1)), Some(addr(11, 1)));
    }

    #[rstest]
    #[case::no_versions(vec![])]
    #[case::version_without_groups(vec![vec![]])]
    fn test_compact_fri_with_nothing_to_remap(#[case] versions: Vec<Vec<FragReuseGroup>>) {
        let index = open(details(versions));
        assert!(index.is_empty());
        assert_eq!(index.remap_row_id(addr(0, 0)), Some(addr(0, 0)));
    }

    #[rstest]
    // Rewritten rows and new-fragment rows must match exactly, or positions are unsound.
    #[case::too_few_new_rows(vec![(0, 0), (0, 1)], vec![digest(0, 2)], vec![digest(10, 1)])]
    #[case::too_many_new_rows(vec![(0, 0)], vec![digest(0, 1)], vec![digest(10, 2)])]
    fn test_compact_fri_rejects_row_count_mismatch(
        #[case] rewritten: Vec<(u32, u32)>,
        #[case] old_frags: Vec<FragDigest>,
        #[case] new_frags: Vec<FragDigest>,
    ) {
        let details = details(vec![vec![group(rewritten, old_frags, new_frags)]]);
        let error = CompactFragReuseIndex::try_new(Uuid::new_v4(), details)
            .expect_err("inconsistent details should be rejected");
        assert!(
            error.to_string().contains("old rows"),
            "expected the row-count validation, got: {error}"
        );
    }

    /// Fragment 0 is rewritten into fragment 10 with its offset 1 deleted.
    /// Fragment 9 is not part of the compaction.
    fn page_remap() -> CompactFragReuseIndex {
        open(details(vec![vec![group(
            [(0, 0), (0, 2), (0, 3)],
            vec![digest(0, 4)],
            vec![digest(10, 3)],
        )]]))
    }

    /// A B-tree page with carried columns after `values` and `ids`.
    fn carried_btree_page() -> RecordBatch {
        record_batch!(
            ("values", Int32, [0, 1, 2, 3, 4]),
            (
                "ids",
                UInt64,
                [addr(0, 0), addr(0, 1), addr(0, 2), addr(9, 0), addr(0, 3)]
            ),
            ("x", Int64, [Some(0), Some(10), None, Some(30), Some(40)]),
            (
                "s",
                Utf8,
                [Some("s0"), Some("s1"), Some("s2"), None, Some("s4")]
            )
        )
        .unwrap()
    }

    #[rstest]
    #[case::row_id_first(
        record_batch!(
            ("ids", UInt64, [addr(0, 0), addr(0, 1), addr(0, 2), addr(9, 0), addr(0, 3)]),
            ("vector", Float32, [0.0, 1.0, 2.0, 3.0, 4.0])
        )
        .unwrap(),
        0,
        record_batch!(
            ("ids", UInt64, [addr(10, 0), addr(10, 1), addr(9, 0), addr(10, 2)]),
            ("vector", Float32, [0.0, 2.0, 3.0, 4.0])
        )
        .unwrap()
    )]
    #[case::row_id_second(
        record_batch!(
            ("values", Int32, [0, 1, 2, 3, 4]),
            ("ids", UInt64, [addr(0, 0), addr(0, 1), addr(0, 2), addr(9, 0), addr(0, 3)])
        )
        .unwrap(),
        1,
        record_batch!(
            ("values", Int32, [0, 2, 3, 4]),
            ("ids", UInt64, [addr(10, 0), addr(10, 1), addr(9, 0), addr(10, 2)])
        )
        .unwrap()
    )]
    #[case::carried_btree_page(
        carried_btree_page(),
        1,
        record_batch!(
            ("values", Int32, [0, 2, 3, 4]),
            ("ids", UInt64, [addr(10, 0), addr(10, 1), addr(9, 0), addr(10, 2)]),
            ("x", Int64, [Some(0), None, Some(30), Some(40)]),
            ("s", Utf8, [Some("s0"), Some("s2"), None, Some("s4")])
        )
        .unwrap()
    )]
    #[case::empty_carried_btree_page(
        carried_btree_page().slice(0, 0),
        1,
        carried_btree_page().slice(0, 0)
    )]
    fn test_remap_row_ids_record_batch_keeps_columns_aligned(
        #[case] page: RecordBatch,
        #[case] row_id_idx: usize,
        #[case] expected: RecordBatch,
    ) {
        let remapped = page_remap()
            .remap_row_ids_record_batch(page, row_id_idx)
            .unwrap();
        assert_eq!(remapped, expected);
    }

    #[rstest]
    #[case::row_id_index_out_of_range(
        4,
        "row id column index 4 is out of range for a batch with 4 columns"
    )]
    #[case::row_id_column_not_uint64(0, "row id column 0 of 4 has type Int32, expected UInt64")]
    fn test_remap_row_ids_record_batch_rejects_bad_row_id_column(
        #[case] row_id_idx: usize,
        #[case] expected_message: &str,
    ) {
        let error = page_remap()
            .remap_row_ids_record_batch(carried_btree_page(), row_id_idx)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(expected_message), "{error}");
    }

    #[test]
    fn test_try_remap_row_ids_array_guards_type() {
        let wrong: ArrayRef = Arc::new(arrow_array::Int64Array::from(vec![0]));
        let valid: ArrayRef = Arc::new(UInt64Array::from(vec![
            Some(addr(0, 0)),
            None,
            Some(addr(9, 0)),
        ]));

        let compact = page_remap();
        let compact_err = compact.try_remap_row_ids_array(wrong.clone()).unwrap_err();
        assert!(
            matches!(compact_err, Error::InvalidInput { .. }),
            "{compact_err}"
        );
        assert!(
            compact_err.to_string().contains("expected UInt64"),
            "{compact_err}"
        );
        assert_eq!(
            compact.try_remap_row_ids_array(valid.clone()).unwrap(),
            compact.remap_row_ids_array(valid.clone())
        );

        let fri = FragReuseIndex::new(
            Uuid::new_v4(),
            vec![HashMap::from([(addr(0, 0), Some(addr(10, 0)))])],
            details(vec![]),
        );
        let fri_err = fri.try_remap_row_ids_array(wrong).unwrap_err();
        assert!(matches!(fri_err, Error::InvalidInput { .. }), "{fri_err}");
        assert!(fri_err.to_string().contains("expected UInt64"), "{fri_err}");
        assert_eq!(
            fri.try_remap_row_ids_array(valid.clone()).unwrap(),
            fri.remap_row_ids_array(valid)
        );
    }

    fn reference_remap_row_ids_array(
        array: &UInt64Array,
        remap: impl FnOnce(&mut [Option<u64>]),
    ) -> PrimitiveArray<UInt64Type> {
        let mut remapped = (0..array.len())
            .map(|i| {
                if array.is_null(i) {
                    None
                } else {
                    Some(array.value(i))
                }
            })
            .collect::<Vec<_>>();
        remap(&mut remapped);
        PrimitiveArray::from(remapped)
    }

    #[rstest]
    #[case::empty(UInt64Array::from(Vec::<Option<u64>>::new()))]
    #[case::all_nulls(UInt64Array::from(vec![None, None, None]))]
    #[case::no_nulls_kept(UInt64Array::from(vec![addr(0, 0), addr(9, 0), addr(9, 1)]))]
    #[case::no_nulls_deleted(UInt64Array::from(vec![addr(0, 1), addr(0, 2)]))]
    #[case::no_nulls_mixed(UInt64Array::from(vec![addr(0, 0), addr(0, 1), addr(9, 0)]))]
    #[case::mixed_nulls(UInt64Array::from(vec![Some(addr(0, 0)), None, Some(addr(0, 1)), Some(addr(9, 0)), None]))]
    #[case::sliced_non_null(UInt64Array::from(vec![addr(9, 0), addr(0, 0), addr(0, 1), addr(9, 1)]).slice(1, 2))]
    #[case::sliced_with_nulls(UInt64Array::from(vec![None, Some(addr(0, 0)), None, Some(addr(0, 1)), Some(addr(9, 0))]).slice(1, 3))]
    fn test_try_remap_row_ids_array_matches_reference(#[case] input: UInt64Array) {
        let mapping = HashMap::from([(addr(0, 0), Some(addr(10, 0))), (addr(0, 1), None)]);
        let fri = FragReuseIndex::new(Uuid::new_v4(), vec![mapping.clone()], details(vec![]));
        let array: ArrayRef = Arc::new(input.clone());

        let expected = reference_remap_row_ids_array(&input, |ids| fri.remap_row_ids_in_place(ids));
        let actual = fri.try_remap_row_ids_array(array.clone()).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(fri.remap_row_ids_array(array.clone()), expected);

        let compact =
            CompactFragReuseIndex::from_row_id_maps(Uuid::new_v4(), vec![mapping], details(vec![]));
        let compact_actual = compact.try_remap_row_ids_array(array.clone()).unwrap();
        assert_eq!(compact_actual, expected);
        assert_eq!(compact.remap_row_ids_array(array), expected);
    }

    #[test]
    fn test_compact_fri_remap_fragment_bitmap_matches_full_scan() {
        let fri_details = FragReuseIndexDetails {
            versions: vec![
                FragReuseVersion {
                    dataset_version: 2,
                    groups: vec![FragReuseGroup {
                        changed_row_addrs: serialize_changed([addr(0, 0), addr(1, 0)]),
                        old_frags: vec![digest(0, 1), digest(1, 1)],
                        new_frags: vec![digest(10, 2)],
                    }],
                },
                FragReuseVersion {
                    dataset_version: 3,
                    groups: vec![FragReuseGroup {
                        changed_row_addrs: serialize_changed([addr(10, 0), addr(10, 1)]),
                        old_frags: vec![digest(10, 2)],
                        new_frags: vec![digest(20, 2)],
                    }],
                },
                FragReuseVersion {
                    dataset_version: 4,
                    groups: vec![FragReuseGroup {
                        changed_row_addrs: serialize_changed([addr(30, 0), addr(31, 0)]),
                        old_frags: vec![digest(30, 1), digest(31, 1)],
                        new_frags: vec![digest(40, 2)],
                    }],
                },
            ],
        };
        let compact = CompactFragReuseIndex::try_new(Uuid::new_v4(), fri_details.clone()).unwrap();

        for initial in [
            vec![],
            vec![99, 100],          // completely disjoint
            vec![0, 1],             // multi-hop chain: {0,1} -> {10} -> {20}
            vec![0, 1, 99],         // chain + unaffected
            vec![30, 99],           // straddling group {30, 31}: removes 30 without inserting 40
            vec![0, 1, 30, 31, 99], // multiple versions
        ] {
            let mut expected = RoaringBitmap::from_iter(initial.iter().copied());
            let mut actual = expected.clone();
            remap_fragment_bitmap(&fri_details, &mut expected, Some("test_idx")).unwrap();
            compact
                .remap_fragment_bitmap_for_index(&mut actual, "test_idx")
                .unwrap();
            assert_eq!(actual, expected, "mismatch for initial={initial:?}");
        }
    }

    #[test]
    fn test_remap_row_ids_record_batch_zero_copy_fast_paths() {
        let mapping = HashMap::from([(addr(0, 0), Some(addr(10, 0))), (addr(1, 0), None)]);
        let compact =
            CompactFragReuseIndex::from_row_id_maps(Uuid::new_v4(), vec![mapping], details(vec![]));

        // 1. No row ids changed and no deletions: returns the exact original buffers.
        let unchanged = record_batch!(
            ("val", Utf8, ["a", "b"]),
            ("row_id", UInt64, [addr(5, 0), addr(5, 1)])
        )
        .unwrap();
        let val_ptr = unchanged.column(0).to_data().buffers()[0].as_ptr();
        let id_ptr = unchanged.column(1).to_data().buffers()[0].as_ptr();
        let out = compact
            .remap_row_ids_record_batch(unchanged.clone(), 1)
            .unwrap();
        assert_eq!(out, unchanged);
        assert_eq!(out.column(0).to_data().buffers()[0].as_ptr(), val_ptr);
        assert_eq!(out.column(1).to_data().buffers()[0].as_ptr(), id_ptr);

        // 2. Row ids moved without deletions: value column buffer is reused zero-copy.
        let moved = record_batch!(
            ("val", Utf8, ["a", "b"]),
            ("row_id", UInt64, [addr(0, 0), addr(5, 1)])
        )
        .unwrap();
        let moved_val_ptr = moved.column(0).to_data().buffers()[0].as_ptr();
        let out_moved = compact.remap_row_ids_record_batch(moved, 1).unwrap();
        assert_eq!(
            out_moved.column(0).to_data().buffers()[0].as_ptr(),
            moved_val_ptr
        );
        assert_eq!(
            out_moved.column(1).as_primitive::<UInt64Type>().values(),
            &[addr(10, 0), addr(5, 1)]
        );

        // 3. Deleted row id drops the row across every column.
        let deleted = record_batch!(
            ("val", Utf8, ["drop", "keep"]),
            ("row_id", UInt64, [addr(1, 0), addr(0, 0)])
        )
        .unwrap();
        let out_deleted = compact.remap_row_ids_record_batch(deleted, 1).unwrap();
        assert_eq!(out_deleted.num_rows(), 1);
        assert_eq!(out_deleted.column(0).as_string::<i32>().value(0), "keep");
        assert_eq!(
            out_deleted.column(1).as_primitive::<UInt64Type>().values(),
            &[addr(10, 0)]
        );
    }
}
