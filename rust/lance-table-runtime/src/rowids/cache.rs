// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Source identities and shared preparation for cache-owned fragment lookups.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use lance_core::cache::{
    CacheKey, CacheKeySchema, CacheNamespace, InternalCacheKey, KeyBuilder, UnsizedCacheKey,
};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_table::format::{Fragment, InlineRowIds, ROW_ID_FIELD_ID, RowIdMeta};
use lance_table::rowids::merged_group::MergedSourceGroup;
use lance_table::rowids::prepared::PreparedFragment;
use rayon::prelude::*;

use crate::TableView;
use crate::caches::{DeletionFileKey, RowIdSequenceKey};

/// A distinct fragment mapping, keyed by the deletions actually applied to it.
#[derive(Clone, Copy, Debug)]
pub struct PreparedRowIdFragmentKey {
    pub source: InternalCacheKey,
    pub deletion: Option<InternalCacheKey>,
}

impl CacheKey for PreparedRowIdFragmentKey {
    type ValueType = PreparedFragment;

    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed("row_id_fragment")
    }

    fn type_name() -> &'static str {
        "PreparedRowIdFragment"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.prepared-row-id-fragment", 3)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_fixed_bytes(self.source.as_bytes());
        if let Some(deletion) = self.deletion {
            builder.write_some();
            builder.write_fixed_bytes(deletion.as_bytes());
        } else {
            builder.write_none();
        }
    }
}

/// Snapshot deletion visibility, charged separately from shared row-ID lookups.
#[derive(Clone, Copy, Debug)]
pub struct RowIdFragmentDeletionKey {
    pub deletion: InternalCacheKey,
}

impl UnsizedCacheKey for RowIdFragmentDeletionKey {
    type ValueType = DeletionVector;

    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed("row_id_fragment_deletion")
    }

    fn type_name() -> &'static str {
        "RowIdFragmentDeletion"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.row-id-fragment-deletion", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_fixed_bytes(self.deletion.as_bytes());
    }
}

/// Share source preparation and active lookups within each dataset index cache
/// namespace, including lookups too large for cache admission. A source can
/// yield just a span or a lookup pruned for a particular snapshot. Only callers
/// and caches own those allocations. The registry holds weak references and
/// prunes expired entries.
#[derive(Default)]
pub struct RowIdFragmentRegistry {
    fragments: Mutex<FragmentBuilds>,
    groups: Mutex<GroupBuilds>,
}

type FragmentBuildKey = (CacheNamespace, InternalCacheKey, Option<InternalCacheKey>);
type FragmentBuild = tokio::sync::Mutex<Option<Arc<PreparedFragment>>>;
type GroupBuildKey = (CacheNamespace, InternalCacheKey);
type GroupBuild = tokio::sync::Mutex<Option<Weak<MergedSourceGroup>>>;
#[derive(Default)]
struct FragmentBuilds {
    entries: HashMap<FragmentBuildKey, FragmentBuildEntry>,
    requests_until_prune: usize,
}

#[derive(Default)]
struct GroupBuilds {
    entries: HashMap<GroupBuildKey, GroupBuildEntry>,
    requests_until_prune: usize,
}

#[derive(Default)]
struct GroupBuildEntry {
    build: Weak<GroupBuild>,
    active: Weak<MergedSourceGroup>,
}

#[derive(Default)]
struct FragmentBuildEntry {
    build: Weak<FragmentBuild>,
    active: Weak<PreparedFragment>,
}

impl RowIdFragmentRegistry {
    pub fn for_fragment(
        &self,
        namespace: CacheNamespace,
        key: &PreparedRowIdFragmentKey,
    ) -> Result<Arc<FragmentBuild>> {
        let mut fragments = self.fragments.lock().map_err(|error| {
            Error::internal(format!("row id fragment build registry poisoned: {error}"))
        })?;
        if fragments.requests_until_prune == 0 {
            fragments.entries.retain(|_, entry| {
                entry.build.strong_count() > 0 || entry.active.strong_count() > 0
            });
            // Amortize cleanup across requests instead of scanning all resident
            // fragments for every miss. Retain scans capacity, so also release
            // a sparse high-water allocation after readers or datasets expire.
            let interval = fragments.entries.len().max(64);
            if fragments.entries.capacity() > interval.saturating_mul(4) {
                fragments.entries.shrink_to(interval);
            }
            fragments.requests_until_prune = interval;
        }
        fragments.requests_until_prune -= 1;
        let entry = fragments
            .entries
            .entry((namespace, key.source, key.deletion))
            .or_default();
        if let Some(build) = entry.build.upgrade() {
            return Ok(build);
        }
        let build = Arc::new(tokio::sync::Mutex::new(entry.active.upgrade()));
        entry.build = Arc::downgrade(&build);
        Ok(build)
    }

    pub fn prepared(
        &self,
        namespace: CacheNamespace,
        key: &PreparedRowIdFragmentKey,
        active: &Arc<PreparedFragment>,
    ) -> Result<()> {
        let mut fragments = self.fragments.lock().map_err(|error| {
            Error::internal(format!("row id fragment build registry poisoned: {error}"))
        })?;
        if let Some(entry) = fragments
            .entries
            .get_mut(&(namespace, key.source, key.deletion))
        {
            entry.active = Arc::downgrade(active);
        }
        Ok(())
    }

    pub fn for_group(
        &self,
        namespace: CacheNamespace,
        key: InternalCacheKey,
    ) -> Result<Arc<GroupBuild>> {
        let mut groups = self.groups.lock().map_err(|error| {
            Error::internal(format!("row id group build registry poisoned: {error}"))
        })?;
        if groups.requests_until_prune == 0 {
            groups.entries.retain(|_, entry| {
                entry.build.strong_count() > 0 || entry.active.strong_count() > 0
            });
            let interval = groups.entries.len().max(16);
            if groups.entries.capacity() > interval.saturating_mul(4) {
                groups.entries.shrink_to(interval);
            }
            groups.requests_until_prune = interval;
        }
        groups.requests_until_prune -= 1;
        let entry = groups.entries.entry((namespace, key)).or_default();
        if let Some(build) = entry.build.upgrade() {
            return Ok(build);
        }
        let build = Arc::new(tokio::sync::Mutex::new(Some(entry.active.clone())));
        entry.build = Arc::downgrade(&build);
        Ok(build)
    }

    pub fn register_group(
        &self,
        namespace: CacheNamespace,
        key: InternalCacheKey,
        active: &Arc<MergedSourceGroup>,
    ) -> Result<()> {
        let mut groups = self.groups.lock().map_err(|error| {
            Error::internal(format!("row id group build registry poisoned: {error}"))
        })?;
        let entry = groups.entries.entry((namespace, key)).or_default();
        entry.active = Arc::downgrade(active);
        Ok(())
    }

    pub fn live_groups(
        &self,
        namespace: CacheNamespace,
    ) -> Result<Vec<(InternalCacheKey, Arc<MergedSourceGroup>)>> {
        let groups = self.groups.lock().map_err(|error| {
            Error::internal(format!("row id group build registry poisoned: {error}"))
        })?;
        Ok(groups
            .entries
            .iter()
            .filter(|((entry_namespace, _), _)| *entry_namespace == namespace)
            .filter_map(|((_, key), entry)| entry.active.upgrade().map(|g| (*key, g)))
            .collect())
    }
}

impl DeepSizeOf for RowIdFragmentRegistry {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        let frag_bytes = self
            .fragments
            .lock()
            .map(|fragments| {
                fragments.entries.capacity()
                    * std::mem::size_of::<(FragmentBuildKey, FragmentBuildEntry)>()
            })
            .unwrap_or(0);
        let group_bytes = self
            .groups
            .lock()
            .map(|groups| {
                groups.entries.capacity() * std::mem::size_of::<(GroupBuildKey, GroupBuildEntry)>()
            })
            .unwrap_or(0);
        frag_bytes + group_bytes
    }
}

pub fn deletion_identity(
    view: TableView<'_>,
    fragment: &Fragment,
    needs_deletions: bool,
) -> Result<Option<InternalCacheKey>> {
    fragment
        .deletion_file
        .as_ref()
        .filter(|_| needs_deletions)
        .map(|file| {
            let mut builder = KeyBuilder::new(
                CacheNamespace::root(),
                DeletionFileKey::stable_type_id(),
                DeletionFileKey::schema(),
            );
            DeletionFileKey::try_new(fragment.id, file, &view.manifest.base_paths)?
                .write_key(&mut builder);
            if file.inline.is_none() {
                write_base_identity(view, file.base_id, &mut builder)?;
            }
            Ok(builder.finish())
        })
        .transpose()
}

pub async fn load_deletions(
    view: TableView<'_>,
    fragment: &Fragment,
    deletion: InternalCacheKey,
) -> Result<Arc<DeletionVector>> {
    let file = fragment
        .deletion_file
        .as_ref()
        .ok_or_else(|| Error::internal("row id deletion identity has no deletion file"))?;
    // Fragment reads use the metadata cache. Share its allocation while keeping
    // the index-cache entry available when the metadata cache is disabled.
    view.state
        .index_cache
        .get_or_insert_unsized_with_key(RowIdFragmentDeletionKey { deletion }, || async {
            view.read_deletion_file(fragment.id, file).await
        })
        .await
}

fn write_base_identity(
    view: TableView<'_>,
    base_id: Option<u32>,
    builder: &mut KeyBuilder,
) -> Result<()> {
    if let Some(base_id) = base_id {
        let base = view.manifest.base_paths.get(&base_id).ok_or_else(|| {
            Error::invalid_input(format!("row id index references unknown base_id {base_id}"))
        })?;
        builder.write_str(&base.path);
        builder.write_u64(base.is_dataset_root as u64);
    } else {
        builder.write_str(&view.state.uri);
        builder.write_u64(1);
    }
    Ok(())
}

/// Validate that an external deletion file's `base_id`, if present, exists in
/// the manifest's `base_paths` without performing any I/O or hashing.
pub fn validate_deletion_base_id(view: TableView<'_>, fragment: &Fragment) -> Result<()> {
    if let Some(file) = &fragment.deletion_file
        && file.inline.is_none()
        && let Some(base_id) = file.base_id
        && !view.manifest.base_paths.contains_key(&base_id)
    {
        return Err(Error::invalid_input(format!(
            "row id index references unknown base_id {base_id}"
        )));
    }
    Ok(())
}

/// Precompute memoized BLAKE3 digests in parallel for large unhashed inline
/// row-ID sequences so cold cache-key generation scales across CPU cores.
pub async fn precompute_inline_digests<'a>(
    fragments: impl IntoIterator<Item = &'a Fragment>,
    min_bytes: usize,
) -> Result<()> {
    let unhashed: Vec<InlineRowIds> = fragments
        .into_iter()
        .filter_map(|fragment| match &fragment.row_id_meta {
            Some(RowIdMeta::Inline(inline)) if inline.len() > min_bytes && !inline.has_digest() => {
                Some(inline.clone())
            }
            _ => None,
        })
        .collect();
    if unhashed.len() >= 2 {
        spawn_cpu(move || {
            unhashed.into_par_iter().for_each(|inline| {
                let _ = inline.digest();
            });
            Ok::<_, Error>(())
        })
        .await?;
    }
    Ok(())
}

pub fn sequence_identity(view: TableView<'_>, fragment: &Fragment) -> Result<InternalCacheKey> {
    let row_id_meta = fragment.row_id_meta.as_ref().ok_or_else(|| {
        Error::internal(format!("fragment {} has no row id metadata", fragment.id))
    })?;
    let file = fragment.row_lineage_file(ROW_ID_FIELD_ID)?;
    let key = RowIdSequenceKey {
        fragment_id: fragment.id,
        row_id_meta,
        lineage_file: file,
    };
    let mut builder = KeyBuilder::new(
        CacheNamespace::root(),
        "lance.dataset.row-id-fragment",
        RowIdSequenceKey::schema(),
    );
    key.write_key(&mut builder);
    builder.write_u64(fragment.physical_rows.map_or(u64::MAX, |rows| rows as u64));
    if let RowIdMeta::Column = row_id_meta {
        let file = file.ok_or_else(|| {
            Error::corrupt_file_named(
                &view.state.uri,
                format!("fragment {} has no spilled row id file", fragment.id),
            )
        })?;
        write_base_identity(view, file.base_id, &mut builder)?;
    }
    Ok(builder.finish())
}

#[cfg(test)]
mod tests {
    use lance_core::FieldId;
    use lance_table::format::BasePath;

    use super::*;
    use crate::test_util::test_commit_table;

    #[test]
    fn registry_reclaims_expired_metadata_without_losing_live_builds() {
        let registry = RowIdFragmentRegistry::default();
        let namespace = CacheNamespace::root().child("memory://");
        let key = |id: u128| PreparedRowIdFragmentKey {
            source: InternalCacheKey::from_bytes(id.to_le_bytes()),
            deletion: None,
        };
        let live = registry.for_fragment(namespace, &key(0)).unwrap();
        let expired: Vec<_> = (1..=256)
            .map(|id| registry.for_fragment(namespace, &key(id)).unwrap())
            .collect();
        let weak = Arc::downgrade(&expired[0]);
        drop(expired);
        assert!(weak.upgrade().is_none());

        // Churn through unrelated sources after a large set of readers expires.
        // Metadata must stay bounded while the live source keeps its same lock.
        for id in 257..=2304 {
            drop(registry.for_fragment(namespace, &key(id)).unwrap());
            assert!(Arc::ptr_eq(
                &live,
                &registry.for_fragment(namespace, &key(0)).unwrap()
            ));
        }
        let fragments = registry.fragments.lock().unwrap();
        assert!(fragments.entries.len() < 128);
        assert!(fragments.entries.capacity() < 512);
    }

    #[tokio::test]
    async fn fragment_identity_resolves_base_column_and_file_version() {
        let mut table = test_commit_table(2, 1).await;
        let mut fragment = table.manifest.fragments[0].clone();
        fragment.row_id_meta = Some(RowIdMeta::Column);
        fragment.files[0].fields = vec![FieldId::from(0), ROW_ID_FIELD_ID].into();
        let carrier = fragment
            .files
            .iter()
            .position(|file| file.fields.contains(&ROW_ID_FIELD_ID))
            .unwrap();
        fragment.files[carrier].file_minor_version = 1;
        let v2_1 = sequence_identity(table.view(), &fragment).unwrap();
        fragment.files[carrier].file_minor_version = 2;
        let initial = sequence_identity(table.view(), &fragment).unwrap();
        assert_ne!(v2_1, initial);

        fragment.files[carrier].base_id = Some(9);
        Arc::make_mut(&mut table.manifest).base_paths.insert(
            9,
            BasePath::new(9, "s3://first/root".to_owned(), None, true),
        );
        let first = sequence_identity(table.view(), &fragment).unwrap();
        assert_ne!(initial, first);
        Arc::make_mut(&mut table.manifest).base_paths.insert(
            9,
            BasePath::new(9, "s3://second/root".to_owned(), None, true),
        );
        assert_ne!(first, sequence_identity(table.view(), &fragment).unwrap());
        let second = sequence_identity(table.view(), &fragment).unwrap();
        let file = &mut fragment.files[carrier];
        let position = file
            .fields
            .iter()
            .position(|id| *id == ROW_ID_FIELD_ID)
            .unwrap();
        Arc::make_mut(&mut file.column_indices)[position] += 1;
        assert_ne!(second, sequence_identity(table.view(), &fragment).unwrap());
    }
}
