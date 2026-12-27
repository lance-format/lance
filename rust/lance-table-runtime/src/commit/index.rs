// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use arrow_schema::DataType;
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder, LanceCache};
use lance_core::{Error, Result};
use lance_table::feature_flags::CoveringContract;
use lance_table::format::overlay::staleness::field_affects_index;
use lance_table::format::{
    DataFile, IndexMetadata, Manifest, content_digest_of, ensure_unique_index_uuids,
    is_detached_version,
};
use lance_table::io::column_manifest::read_column_manifest_checked;
use lance_table::io::manifest::{merge_group_index_listing, read_manifest_indexes};
use lance_table::system_index::frag_reuse::{
    CompactFragReuseIndex, FRAG_REUSE_INDEX_NAME, metadata::is_tagged,
};
use lance_table::system_index::is_system_index;
use lance_table::transaction::{Operation, action::Action};
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::caches::{
    ColumnManifestKey, DerivedIndexListingKey, FragReuseIndexKey, IndexMetadataKey,
};
use crate::frag_reuse::{load_frag_reuse_index_details, v0_cache_identity};
use crate::io::deletion::{read_table_deletion_file, revives_rows};
use crate::{Table, TableState, TableView};

use super::CommitIndexHook;
use super::migration::migrate_indices;

/// Append index metadata owned by column-group manifests, skipping entries the
/// root listing already carries.
pub(super) async fn append_group_indices(
    state: &TableState,
    manifest: &Manifest,
    indices: &mut Vec<IndexMetadata>,
) -> Result<()> {
    // The column-group layout treats the root index section and every group
    // manifest as one segment namespace: a UUID repeated anywhere in it is
    // corruption, not something to silently deduplicate. Legacy (L0) listings
    // keep their upstream skip behavior below.
    let column_group_layout = manifest.has_column_groups();
    if column_group_layout {
        ensure_unique_index_uuids(indices, "the root index section")?;
    }
    if manifest.column_manifests.is_empty() {
        return Ok(());
    }
    // The per-ref hint is the only signal now that the separate group-index
    // flag is retired: `Some(false)` proves a group owns no index metadata,
    // while `None` (unknown) is treated conservatively and opened.
    if manifest
        .column_manifests
        .iter()
        .all(|reference| reference.has_indices == Some(false))
    {
        return Ok(());
    }
    // Resolve each group's data base from its authoritative definition; the
    // references carry no base.
    let definitions = manifest.effective_column_groups()?;
    let base_by_group: HashMap<u32, Option<u32>> = definitions
        .iter()
        .map(|definition| (definition.group_id, definition.base_id))
        .collect();
    let mut seen: HashSet<Uuid> = indices.iter().map(|index| index.uuid).collect();
    // Entries present before group manifests are appended came from the root
    // index section (or an earlier group manifest already merged into it).
    let root_listing_len = indices.len();
    let storage = state.to_storage();
    for reference in &manifest.column_manifests {
        if reference.manifest_path.is_empty() || reference.has_indices == Some(false) {
            continue;
        }
        let base_id = base_by_group
            .get(&reference.group_id)
            .copied()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "column group {} has no definition to resolve its data base",
                    reference.group_id
                ))
            })?;
        let key = ColumnManifestKey {
            path: &reference.manifest_path,
            base_id,
        };
        let cached = state
            .metadata_cache
            .get_with_key(&key)
            .await
            .filter(|group| group.group_id == reference.group_id);
        let group = if let Some(group) = cached {
            group
        } else {
            let (store, path) = storage.group_manifest_location(manifest, reference).await?;
            let group = Arc::new(
                read_column_manifest_checked(
                    store.as_ref(),
                    &path,
                    &reference.manifest_path,
                    reference.manifest_size,
                )
                .await?,
            );
            state
                .metadata_cache
                .insert_with_key(&key, group.clone())
                .await;
            group
        };
        if column_group_layout {
            // The single namespace rule, mirror collapse and conflict errors
            // live in one helper shared with restore/manifest merges and the
            // cleanup reader.
            merge_group_index_listing(indices, root_listing_len, &group.indices)?;
        } else {
            for index in group.indices.clone() {
                if seen.insert(index.uuid) {
                    indices.push(index);
                }
            }
        }
    }
    Ok(())
}

impl TableState {
    /// Read raw index entries from the physical manifest selected by this handle.
    #[doc(hidden)]
    pub async fn read_index_metadata(
        &self,
        manifest: &Arc<Manifest>,
    ) -> Result<Vec<IndexMetadata>> {
        let mut indices = if let Some(binding) = self.selected_manifest(manifest) {
            Box::pin(binding.read_indices(self, manifest)).await?
        } else if let Some(snapshot) = self.catch_up_snapshot(manifest) {
            snapshot.indices.as_deref().cloned().unwrap_or_default()
        } else {
            read_manifest_indexes(&self.storage, &self.manifest_location, manifest).await?
        };
        append_group_indices(self, manifest, &mut indices).await?;
        Ok(indices)
    }

    pub(crate) async fn read_index_metadata_generation_verified(
        &self,
        manifest: &Arc<Manifest>,
    ) -> Result<(Vec<IndexMetadata>, bool)> {
        let Some(pos) = manifest.index_section else {
            // A grouped manifest can omit the root section entirely while its
            // group objects own indices; the verified read still includes them.
            let mut indices = Vec::new();
            append_group_indices(self, manifest, &mut indices).await?;
            return Ok((indices, true));
        };
        if let Some(section) = crate::manifest::read_index_section_conditional(
            &self.storage,
            &self.manifest_location,
            pos,
        )
        .await?
        {
            let contract = CoveringContract::of(manifest);
            let mut indices = section
                .indices
                .into_iter()
                .map(|proto| IndexMetadata::from_manifest_proto(proto, contract))
                .collect::<Result<Vec<_>>>()?;
            append_group_indices(self, manifest, &mut indices).await?;
            return Ok((indices, true));
        }
        let indices = self.read_index_metadata(manifest).await?;
        Ok((indices, false))
    }

    /// Scope index listings and query plans to the selected manifest.
    /// A tag without a generation token must derive these privately: identical
    /// index bytes may have different feature flags or fragment coverage.
    #[doc(hidden)]
    pub fn index_listing_cache<'a>(
        &self,
        manifest: &Arc<Manifest>,
        parent: &'a LanceCache,
    ) -> Option<Cow<'a, LanceCache>> {
        if let Some(scope) = self.supplied_cache_scope() {
            return self
                .is_same_manifest(manifest)
                .then(|| Cow::Owned(parent.with_key_prefix(scope)));
        }
        match self.selected_manifest(manifest) {
            Some(_) => self.manifest_location.e_tag.as_ref().map(|etag| {
                Cow::Owned(crate::manifest::TaggedManifest::index_cache(
                    parent,
                    &self.storage,
                    &self.manifest_location,
                    etag,
                ))
            }),
            // Ordinary handles can populate shared listings without a
            // generation-checked read. Derive from the pinned raw indices.
            None if self.catch_up_snapshot(manifest).is_some() => None,
            None => Some(Cow::Borrowed(parent)),
        }
    }
}

impl TableView<'_> {
    /// Validate the branch registration before serving this snapshot's index metadata.
    #[doc(hidden)]
    pub async fn ensure_branch_exists_for_index_read(&self) -> Result<()> {
        match self.ensure_branch_exists().await {
            Err(Error::RefNotFound { message })
                if self.state.selected_manifest(self.manifest).is_some() =>
            {
                // A tagged snapshot binds a particular branch generation.
                Err(Error::RefConflict { message })
            }
            result => result,
        }
    }
}

impl Table {
    /// Read every index entry stored in this snapshot's manifest, including
    /// entries for unknown index implementations and opaque system metadata.
    ///
    /// This listing retains the stored coverage. A legacy fragment-reuse
    /// history can translate that coverage to different fragment IDs.
    pub async fn load_index_metadata(&self) -> Result<Arc<Vec<IndexMetadata>>> {
        if let Some(snapshot) = self.state.catch_up_snapshot(&self.manifest) {
            // A catch-up snapshot's stored index list may cover only the root
            // section (older snapshots, or a publication whose build did not
            // attach group-owned indices). Group-owned indices are not in the
            // root section, so make sure the listing is complete before
            // returning it: callers derive conflict checks, feature flags and
            // index coverage from this list.
            let mut indices = snapshot.indices.as_deref().cloned().unwrap_or_default();
            append_group_indices(&self.state, &self.manifest, &mut indices).await?;
            return Ok(Arc::new(indices));
        }
        // 1. TaggedManifest keeps its exact existing path unchanged.
        if self.state.selected_manifest(&self.manifest).is_some() {
            let load = || async {
                let indices = self.state.read_index_metadata(&self.manifest).await?;
                self.view().ensure_branch_exists().await?;
                self.state
                    .session
                    .observe_index_metadata(&self.manifest, &indices);
                Ok(indices)
            };
            return if let Some(cache) = self.index_listing_cache() {
                let (indices, loader_skipped) = cache
                    .get_or_insert_with_key_hit(self.index_metadata_key(), load)
                    .await?;
                if loader_skipped && self.manifest.branch.is_some() {
                    self.view().ensure_branch_exists().await?;
                }
                Ok(indices)
            } else {
                Ok(Arc::new(load().await?))
            };
        }

        // 2. Check snapshot-retained loaded_index_metadata eligibility first.
        // We only probe `index_listing_cache()` via `get_with_key` when a live
        // retained listing is available (so manual cache overwrites still win).
        // When no retained listing is available (including right after `clear()`),
        // fall straight through to `get_or_insert_with_key` so concurrent
        // callers singleflight and record a single cache miss.
        let listing_cache = self.index_listing_cache();
        let key = self.index_metadata_key();
        let stored = self.state.is_stored_manifest(&self.manifest);
        let current_backend_epoch = self.index_cache().backend_clear_epoch();
        let current_wrapper_epoch = self.index_cache().wrapper_clear_epoch();
        let current_store_ptr = Arc::as_ptr(&self.state.storage) as usize;
        let can_retain_snapshot = stored && current_backend_epoch.is_some();
        let retained = if let (true, Some(backend_epoch)) = (stored, current_backend_epoch) {
            let guard = self
                .state
                .loaded_index_metadata
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.as_ref().and_then(|stored| {
                (stored.backend_epoch == backend_epoch
                    && stored.wrapper_epoch == current_wrapper_epoch
                    && stored.store_ptr == current_store_ptr)
                    .then(|| stored.indices.clone())
            })
        } else {
            None
        };

        if let Some(indices) = retained {
            let indices = if let Some(cache) = &listing_cache
                && let Some(cached) = cache.get_with_key(&key).await
            {
                cached
            } else {
                indices
            };
            if self.manifest.has_column_groups() {
                // A prefetched listing can cover only the root index section
                // (it is prefetched when every group declares no indices), and
                // a retained snapshot has already been merged. Either way the
                // column-group layout's UUID namespace applies: validate the
                // retained listing before serving it so a duplicate root entry
                // cannot bypass the read-side fail-closed rule.
                ensure_unique_index_uuids(indices.as_slice(), "the root index section")?;
            }
            if self.manifest.branch.is_some() {
                self.view().ensure_branch_exists().await?;
            }
            return Ok(indices);
        }

        // 3. Read from storage, run post-read branch check, observe, and cache.
        if let Some(cache) = listing_cache {
            if cache.capacity_bytes() == Some(0) && can_retain_snapshot {
                let (indices, verified) = self
                    .state
                    .read_index_metadata_generation_verified(&self.manifest)
                    .await?;
                self.view().ensure_branch_exists().await?;
                self.state
                    .session
                    .observe_index_metadata(&self.manifest, &indices);
                let indices = Arc::new(indices);
                if verified {
                    self.state.store_loaded_index_metadata(
                        indices.clone(),
                        (current_wrapper_epoch, current_backend_epoch),
                    );
                }
                return Ok(indices);
            }
            let load = || async {
                let indices = self.state.read_index_metadata(&self.manifest).await?;
                // The section is read from the manifest path, which a recreated
                // branch reuses at the same version. Check after the read so a
                // listing from another incarnation is never published or cached.
                self.view().ensure_branch_exists().await?;
                self.state
                    .session
                    .observe_index_metadata(&self.manifest, &indices);
                Ok(indices)
            };
            let (indices, loader_skipped) = cache.get_or_insert_with_key_hit(key, load).await?;
            if loader_skipped && self.manifest.branch.is_some() {
                self.view().ensure_branch_exists().await?;
            }
            Ok(indices)
        } else {
            let indices = self.state.read_index_metadata(&self.manifest).await?;
            self.view().ensure_branch_exists().await?;
            self.state
                .session
                .observe_index_metadata(&self.manifest, &indices);
            Ok(Arc::new(indices))
        }
    }

    pub(crate) fn index_metadata_key(&self) -> IndexMetadataKey<'_> {
        IndexMetadataKey {
            version: self.manifest.version,
            store_identity: &self.state.storage.store_prefix,
            e_tag: self.state.manifest_location.e_tag.as_deref(),
        }
    }

    fn index_listing_cache(&self) -> Option<Cow<'_, LanceCache>> {
        self.state.manifest_location.e_tag.as_ref()?;
        self.state
            .index_listing_cache(&self.manifest, self.index_cache())
    }
}

struct InferredIndexListingKey<'a> {
    snapshot: DerivedIndexListingKey<'a>,
    namespace: &'static str,
}

impl CacheKey for InferredIndexListingKey<'_> {
    type ValueType = Vec<IndexMetadata>;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!("{}/{}", self.namespace, self.snapshot.key()))
    }

    fn type_name() -> &'static str {
        "InferredIndexListing"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.inferred-listing", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_str(self.namespace);
        self.snapshot.write_key(builder);
    }
}

/// The complete index listing for commit bookkeeping. Version-zero FRI
/// coverage is translated, and tagged histories retain their stored provenance.
/// Query-time filters and coverage projections must never seed a commit.
pub async fn load_all_indices(
    table: &Table,
    hook: Option<&dyn CommitIndexHook>,
) -> Result<Arc<Vec<IndexMetadata>>> {
    let raw = table.load_index_metadata().await?;
    load_all_indices_from_metadata(table, raw, hook).await
}

/// Derive the commit listing from raw metadata already loaded for this table snapshot.
pub async fn load_all_indices_from_metadata(
    table: &Table,
    raw: Arc<Vec<IndexMetadata>>,
    hook: Option<&dyn CommitIndexHook>,
) -> Result<Arc<Vec<IndexMetadata>>> {
    let metadata_key = table.index_metadata_key();
    let key = DerivedIndexListingKey {
        version: metadata_key.version,
        store_identity: metadata_key.store_identity,
        e_tag: metadata_key.e_tag,
    };
    let mut indices = listing_with_v0_coverage(table, raw, key).await?;
    if let Some(hook) = hook
        && indices
            .iter()
            .any(|index| hook.needs_legacy_details(table, index))
    {
        let cached_listing = hook
            .legacy_details_cache_namespace()
            .zip(table.index_listing_cache())
            .map(|(namespace, cache)| {
                (
                    cache,
                    InferredIndexListingKey {
                        snapshot: key,
                        namespace,
                    },
                )
            });
        if let Some((cache, key)) = &cached_listing
            && let Some(cached) = cache.get_with_key(key).await
        {
            indices = cached;
            if !indices
                .iter()
                .any(|index| hook.needs_legacy_details(table, index))
            {
                return Ok(indices);
            }
        }
        let mut inferred = indices.as_ref().clone();
        hook.infer_legacy_details(table, &mut inferred).await;
        if inferred != *indices {
            indices = Arc::new(inferred);
            // Keep partial results while retrying unreadable entries on the
            // next read. The raw listing retains the manifest's original Any.
            if let Some((cache, key)) = cached_listing {
                cache.insert_with_key(&key, indices.clone()).await;
            }
        }
    }
    Ok(indices)
}

pub async fn open_v0_frag_reuse_index(
    table: &Table,
    entry: &IndexMetadata,
) -> Result<Arc<CompactFragReuseIndex>> {
    let identity = v0_cache_identity(&table.manifest, entry);
    table
        .index_cache()
        .get_or_insert_with_key(FragReuseIndexKey { uuid: &identity }, || async {
            let details = load_frag_reuse_index_details(table, entry).await?;
            CompactFragReuseIndex::try_new(entry.uuid, Arc::unwrap_or_clone(details))
        })
        .await
}

async fn listing_with_v0_coverage(
    table: &Table,
    raw: Arc<Vec<IndexMetadata>>,
    key: DerivedIndexListingKey<'_>,
) -> Result<Arc<Vec<IndexMetadata>>> {
    let mut entries = raw
        .iter()
        .filter(|index| index.name == FRAG_REUSE_INDEX_NAME);
    let Some(fri) = entries.next() else {
        return Ok(raw);
    };
    if is_tagged(fri) || entries.clone().any(is_tagged) {
        if entries.next().is_some() {
            return Err(Error::corrupt_file_named(
                "FRI metadata",
                "tagged history requires a single FRI entry",
            ));
        }
        return Ok(raw);
    }
    let cache = table.index_listing_cache();
    if let Some(cache) = &cache
        && let Some(cached) = cache.get_with_key(&key).await
    {
        return Ok(cached);
    }
    let history = open_v0_frag_reuse_index(table, fri).await?;
    let mut remapped = raw.as_ref().clone();
    // System bitmaps describe internal state, not user-index coverage.
    for index in remapped.iter_mut().filter(|index| !is_system_index(index)) {
        if let Some(bitmap) = &mut index.fragment_bitmap {
            history.remap_fragment_bitmap_for_index(bitmap, &index.name)?;
        }
    }
    let remapped = Arc::new(remapped);
    if let Some(cache) = cache {
        cache.insert_with_key(&key, remapped.clone()).await;
    }
    Ok(remapped)
}

/// Metadata-only operations can publish the original entries when no user
/// index implementation is present. Coverage-sensitive operations still use
/// the version-zero FRI projection.
pub(super) async fn load_attempt_indices(
    table: &Table,
    operation: &Operation,
    hook: Option<&dyn CommitIndexHook>,
) -> Result<Arc<Vec<IndexMetadata>>> {
    if hook.is_none()
        && matches!(
            operation,
            Operation::Append { .. }
                | Operation::ReserveFragments { .. }
                | Operation::UpdateConfig { .. }
                | Operation::UpdateBases { .. }
                | Operation::UpdateMemWalState { .. }
        )
    {
        table.load_index_metadata().await
    } else {
        load_all_indices(table, hook).await
    }
}

/// V0 manifest preparation uses projected coverage to apply the operation in
/// the live fragment space. Carry the surviving coverage of unchanged files
/// back to their source IDs before publishing the result.
pub(super) async fn finalize_index_coverage(
    table: &Table,
    operation: &Operation,
    indices: &mut [IndexMetadata],
    hook: Option<&dyn CommitIndexHook>,
) -> Result<Vec<String>> {
    let raw = table.load_index_metadata().await?;
    let mut restore = HashMap::new();
    let mut groups = Vec::new();
    if let Some(entry) = raw
        .iter()
        .find(|entry| entry.name == FRAG_REUSE_INDEX_NAME && entry.index_version == 0)
        && !matches!(operation, Operation::Restore { .. })
    {
        let projected = load_attempt_indices(table, operation, hook).await?;
        if !Arc::ptr_eq(&raw, &projected) {
            let rewritten: HashSet<Uuid> = match operation {
                Operation::CreateIndex { new_indices, .. } => {
                    new_indices.iter().map(|index| index.uuid).collect()
                }
                Operation::Rewrite {
                    rewritten_indices, ..
                } => rewritten_indices.iter().map(|index| index.new_id).collect(),
                Operation::CompositeOperation(composite) => composite
                    .iter_actions()
                    .filter_map(|action| match action {
                        Action::AddIndexSegment(index) => Some(index.parts().uuid),
                        _ => None,
                    })
                    .collect(),
                _ => HashSet::new(),
            };
            let originals: HashMap<_, _> = raw
                .iter()
                .filter(|index| !is_system_index(index))
                .map(|index| (index.uuid, index))
                .collect();
            let projections: HashMap<_, _> = projected
                .iter()
                .map(|index| (index.uuid, &index.fragment_bitmap))
                .collect();
            for index in indices.iter() {
                if let Some(raw) = originals.get(&index.uuid)
                    && raw.base_id == index.base_id
                    && !rewritten.contains(&index.uuid)
                    && projections
                        .get(&index.uuid)
                        .is_some_and(|projected| **projected != raw.fragment_bitmap)
                    && let (Some(original), Some(allowed)) =
                        (raw.fragment_bitmap.as_ref(), index.fragment_bitmap.as_ref())
                {
                    restore.insert(index.uuid, (original, allowed.clone()));
                }
            }
            if !restore.is_empty() {
                let history = load_frag_reuse_index_details(table, entry).await?;
                groups = history
                    .versions
                    .iter()
                    .flat_map(|version| &version.groups)
                    .map(|group| {
                        let sources = group.old_frags.iter().map(|frag| frag.id as u32).collect();
                        let destinations =
                            group.new_frags.iter().map(|frag| frag.id as u32).collect();
                        (sources, destinations)
                    })
                    .collect();
            }
        }
    }

    let recovered = migrate_indices(table, indices, hook).await?;
    for index in indices.iter_mut() {
        if let Some((original, allowed)) = restore.get(&index.uuid) {
            // Migration may recover coverage from the files, but cannot undo
            // an invalidation the operation applied to this snapshot.
            let coverage = index.fragment_bitmap.get_or_insert_with(RoaringBitmap::new);
            *coverage &= allowed;
            restore_v0_sources(original, coverage, &groups);
        }
    }
    Ok(recovered)
}

fn restore_v0_sources(
    original: &RoaringBitmap,
    coverage: &mut RoaringBitmap,
    groups: &[(RoaringBitmap, RoaringBitmap)],
) {
    let mut projected = original.clone();
    let mut applied = Vec::new();
    for (sources, destinations) in groups {
        if projected.is_disjoint(sources) {
            continue;
        }
        let covers_sources = sources.is_subset(&projected);
        projected -= sources;
        // Leave the partial group withdrawn just as the v0 reader does.
        if covers_sources {
            applied.push((sources, destinations, destinations - &projected));
            projected |= destinations;
        }
    }
    for (sources, destinations, projected_only) in applied.into_iter().rev() {
        if !destinations.is_empty() && destinations.is_subset(coverage) {
            *coverage -= &projected_only;
            *coverage |= sources;
        }
        // A subset of the outputs cannot be expressed using these source IDs.
        // Keep only the surviving projected IDs. V0 retention keeps the
        // mapping they require until this segment is remapped or dropped.
    }
}

pub fn index_usability(hook: Option<&dyn CommitIndexHook>) -> fn(&IndexMetadata) -> bool {
    // Every segment's provenance can pin history. Without an index reader,
    // no user segment can prove direct coverage that releases that history.
    hook.map_or(is_system_index, |hook| hook.usability_predicate())
}

pub(super) async fn validate_new_segments(
    hook: Option<&dyn CommitIndexHook>,
    table: &Table,
    operation: &Operation,
    candidate: &Manifest,
    indices: &[IndexMetadata],
) -> Result<()> {
    let column_group_layout = table.manifest.has_column_groups() || candidate.has_column_groups();
    validate_added_index_segments(operation, indices, column_group_layout)?;
    if column_group_layout {
        validate_column_group_commits(table, operation, indices).await?;
    }
    if let Operation::CreateIndex { new_indices, .. } = operation
        && is_detached_version(candidate.version)
        && !is_detached_version(table.version_id())
    {
        validate_historical_index_coverage(table, new_indices, indices).await?;
    }
    if let Some(hook) = hook {
        return hook
            .validate_new_segments(table, operation, candidate, indices)
            .await;
    }
    if let Operation::CreateIndex { new_indices, .. } = operation {
        validate_unhooked_index_coverage(table, new_indices, indices, column_group_layout).await?;
    }
    let added_names: BTreeSet<_> = match operation {
        Operation::CreateIndex { new_indices, .. } => new_indices
            .iter()
            .filter(|index| !is_system_index(index))
            .map(|index| index.name.as_str())
            .collect(),
        Operation::CompositeOperation(composite) => composite
            .iter_actions()
            .filter_map(|action| match action {
                Action::AddIndexSegment(index) => Some(index.parts().name.as_str()),
                _ => None,
            })
            .collect(),
        _ => return Ok(()),
    };
    for name in added_names {
        let mut segments = indices.iter().filter(|index| index.name == name);
        if segments.clone().count() > 1
            && segments.any(|index| {
                index
                    .fields
                    .first()
                    .and_then(|&id| candidate.schema.field_by_id(id))
                    .is_some_and(|field| match field.data_type() {
                        DataType::FixedSizeList(_, _) => true,
                        DataType::List(inner) => {
                            matches!(inner.data_type(), DataType::FixedSizeList(_, _))
                        }
                        _ => false,
                    })
            })
        {
            return Err(Error::not_supported(format!(
                "Cannot validate the files of multiple segments of index '{name}' without a commit index hook"
            )));
        }
    }
    Ok(())
}

/// Commit-side defense for V2 `AddIndexSegment` actions.
///
/// Apply already enforces owner, base, dependency and digest rules; this
/// repeats the content-identity checks on the final segment list so a path
/// that constructs or mutates the list later cannot publish a group-owned
/// segment without a digest, or a recorded `content_digest` that disagrees
/// with its files.
fn validate_added_index_segments(
    operation: &Operation,
    indices: &[IndexMetadata],
    column_group_layout: bool,
) -> Result<()> {
    let Operation::CompositeOperation(composite) = operation else {
        return Ok(());
    };
    for action in composite.iter_actions() {
        let Action::AddIndexSegment(segment) = action else {
            continue;
        };
        let parts = segment.parts();
        // A later action in the same set (RemoveIndexSegment/DropIndex) may
        // have removed the segment again; only the segments that remain are
        // published and validated here.
        let Some(metadata) = indices.iter().find(|index| index.uuid == parts.uuid) else {
            continue;
        };
        metadata.validate_content_digests()?;
        if column_group_layout {
            // Every new segment on the column-group layout -- root/global and
            // group-owned alike -- must carry per-file digests and a matching
            // content_digest. Apply enforces this too; repeating it here keeps
            // a later mutation of the segment list from publishing digest-less
            // content.
            metadata.validate_new_segment_digests()?;
        } else if metadata.column_group_id.is_some() {
            let files = metadata
                .files
                .as_deref()
                .filter(|files| !files.is_empty())
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "AddIndexSegment for column-group owned index '{}' (segment {}) records \
                         no files; a group-owned segment must carry files with digests",
                        metadata.name, metadata.uuid
                    ))
                })?;
            if let Some(file) = files.iter().find(|file| file.digest.is_none()) {
                return Err(Error::invalid_input(format!(
                    "AddIndexSegment for column-group owned index '{}' (segment {}) leaves file \
                     '{}' without a digest",
                    metadata.name, metadata.uuid, file.path
                )));
            }
            if metadata.content_digest.is_none() {
                return Err(Error::invalid_input(format!(
                    "AddIndexSegment for column-group owned index '{}' (segment {}) records no \
                     content_digest",
                    metadata.name, metadata.uuid
                )));
            }
        }
        if !column_group_layout
            && let (Some(files), Some(recorded)) =
                (metadata.files.as_deref(), &metadata.content_digest)
            && !files.is_empty()
        {
            let computed = content_digest_of(files)?;
            if computed != *recorded {
                return Err(Error::invalid_input(format!(
                    "AddIndexSegment for index '{}' (segment {}) records a content_digest that \
                     does not match its files",
                    metadata.name, metadata.uuid
                )));
            }
        }
    }
    Ok(())
}

/// Commit-side enforcement of the column-group layout's UUID-immutability and
/// digest rules for the segments an operation publishes.
///
/// The legacy `CreateIndex` operation and V2 `AddIndexSegment` both reach the
/// commit path, so this check runs before the commit index hook and covers
/// both hooked and hookless commits. System indices (`__lance_frag_reuse`,
/// `__lance_mem_wal`) are internal lineage state and keep their upstream
/// encoding.
async fn validate_column_group_commits(
    table: &Table,
    operation: &Operation,
    indices: &[IndexMetadata],
) -> Result<()> {
    let added: Vec<&IndexMetadata> = match operation {
        Operation::CreateIndex { new_indices, .. } => indices
            .iter()
            .filter(|index| {
                !is_system_index(index) && new_indices.iter().any(|new| new.uuid == index.uuid)
            })
            .collect(),
        Operation::CompositeOperation(composite) => {
            let mut added = Vec::new();
            for action in composite.iter_actions() {
                let Action::AddIndexSegment(segment) = action else {
                    continue;
                };
                let uuid = segment.parts().uuid;
                if let Some(metadata) = indices.iter().find(|index| index.uuid == uuid)
                    && !is_system_index(metadata)
                    && !added
                        .iter()
                        .any(|existing: &&IndexMetadata| existing.uuid == uuid)
                {
                    added.push(metadata);
                }
            }
            added
        }
        _ => return Ok(()),
    };
    if added.is_empty() {
        return Ok(());
    }
    // The base table is the committed manifest the operation read: a segment
    // whose UUID is already there may only be relocated, and one that is new
    // must carry the full content identity.
    let previous = table.load_index_metadata().await?;
    for index in added {
        let prior = previous.iter().find(|existing| existing.uuid == index.uuid);
        index.validate_column_group_commit(prior)?;
    }
    Ok(())
}

async fn validate_historical_index_coverage(
    table: &Table,
    new_indices: &[IndexMetadata],
    indices: &[IndexMetadata],
) -> Result<()> {
    let added = indices.iter().filter(|index| {
        !is_system_index(index) && new_indices.iter().any(|new| new.uuid == index.uuid)
    });
    if added.clone().next().is_none() {
        return Ok(());
    }
    let latest = table.latest_version_id().await?;
    if latest <= table.version_id() {
        return Ok(());
    }
    let registered = table.load_index_metadata().await?;
    let pending = added
        .map(|index| {
            (
                index,
                unregistered_live_coverage(table, index, &registered),
                index.dependency_fields(),
            )
        })
        .filter(|(_, coverage, _)| !coverage.is_empty())
        .collect::<Vec<_>>();
    if pending.is_empty() {
        return Ok(());
    }

    // A merge records its oldest input version, so detached publication can
    // see later inputs even when the declared build version equals its base.
    // Check each later snapshot against the base: a restore can make the
    // latest snapshot match the base even after an intervening rewrite.
    for version in table.version_id() + 1..=latest {
        let later = coverage_snapshot(table, version).await?.ok_or_else(|| {
            Error::invalid_input(format!(
                "CreateIndex: cannot publish unverified coverage on detached base version {}; \
                 later version {version} is unavailable",
                table.version_id(),
            ))
        })?;
        for (index, coverage, fields) in &pending {
            for id in coverage {
                // A later build can omit rows deleted after the detached base.
                // Compare back towards the publication snapshot to detect that.
                if indexed_fragment_unchanged(&later, table, u64::from(id), fields).await? {
                    continue;
                }
                return Err(Error::invalid_input(format!(
                    "CreateIndex: cannot publish unverified coverage of fragment {id} for \
                     segment {} on detached base version {}; cannot verify against later version {version}",
                    index.uuid,
                    table.version_id(),
                )));
            }
        }
    }
    Ok(())
}

async fn validate_unhooked_index_coverage(
    table: &Table,
    new_indices: &[IndexMetadata],
    indices: &[IndexMetadata],
    column_group_layout: bool,
) -> Result<()> {
    let older = indices
        .iter()
        .filter(|index| {
            !is_system_index(index)
                && index.dataset_version != table.manifest.version
                && new_indices.iter().any(|new| new.uuid == index.uuid)
        })
        .collect::<Vec<_>>();
    if older.is_empty() {
        return Ok(());
    }
    let registered = table.load_index_metadata().await?;
    for index in older {
        if registered.iter().any(|previous| {
            // A column-group layout replacement is held to the strict
            // relocation rule: same digest and owner, only base/files moved.
            // Digest-less legacy entries on the legacy layout keep the L0 move
            // behavior.
            if column_group_layout
                || index.content_digest.is_some()
                || index.column_group_id.is_some()
            {
                index.is_relocation_from(previous)
            } else {
                index.is_relocated_from(previous)
            }
        }) {
            // Relocating an existing segment to another base does not publish
            // new coverage; its files are copies of the already-registered
            // segment and its metadata is otherwise unchanged.
            continue;
        }
        let mut unverified = unregistered_live_coverage(table, index, &registered);
        if !unverified.is_empty() && index.dataset_version < table.version_id() {
            verify_coverage_history(table, index, &mut unverified).await?;
        }
        if !unverified.is_empty() {
            return Err(Error::invalid_input(format!(
                "CreateIndex: cannot publish unverified coverage {:?} for segment {} without a commit index hook",
                unverified, index.uuid
            )));
        }
    }
    Ok(())
}

fn unregistered_live_coverage(
    table: &Table,
    index: &IndexMetadata,
    registered: &[IndexMetadata],
) -> RoaringBitmap {
    let Some(bitmap) = &index.fragment_bitmap else {
        return RoaringBitmap::new();
    };
    let mut unverified = bitmap & table.fragment_bitmap().as_ref();
    if let Some(stored) = registered.iter().find(|stored| {
        stored.uuid == index.uuid
            && stored.base_id == index.base_id
            && stored.dataset_version == index.dataset_version
            && stored.declares_same_fields(index)
            && stored.index_version == index.index_version
            && stored.index_details == index.index_details
            && stored.files == index.files
    }) && let Some(proven) = &stored.fragment_bitmap
    {
        unverified -= proven;
    }
    unverified
}

async fn coverage_snapshot(table: &Table, version: u64) -> Result<Option<Table>> {
    match table.checkout_version(version).await {
        Ok(snapshot) => Ok(Some(snapshot)),
        Err(
            Error::DatasetNotFound { .. } | Error::NotFound { .. } | Error::VersionNotFound { .. },
        ) => Ok(None),
        Err(error) => Err(error),
    }
}

async fn verify_coverage_history(
    table: &Table,
    index: &IndexMetadata,
    unverified: &mut RoaringBitmap,
) -> Result<()> {
    let fields = index.dependency_fields();
    let mut pending = unverified.clone();
    let mut later = table.clone();
    // A merged segment can reflect any snapshot at or after its oldest
    // input version. Check each transition, since a restore can hide an
    // intermediate change even when the endpoint manifests agree.
    for version in (index.dataset_version..table.version_id()).rev() {
        let Some(earlier) = coverage_snapshot(table, version).await? else {
            break;
        };
        let introduced = &pending - earlier.fragment_bitmap().as_ref();
        if !introduced.is_empty() {
            // Only an Append can prove that these newly allocated IDs could
            // never be projected from retired fragments by FRI.
            if later.read_transaction().await?.is_some_and(|transaction| {
                matches!(transaction.operation, Operation::Append { .. })
            }) {
                *unverified -= &introduced;
            }
            pending -= &introduced;
        }
        for id in std::mem::take(&mut pending) {
            if indexed_fragment_unchanged(&earlier, &later, u64::from(id), &fields).await? {
                pending.insert(id);
            }
        }
        if version == index.dataset_version {
            *unverified -= &pending;
            break;
        }
        if pending.is_empty() {
            break;
        }
        later = earlier;
    }
    Ok(())
}

fn data_file_identity(file: &DataFile) -> (&str, &[i32], &[i32], Option<u32>, u32, u32) {
    // Readers can populate the cached size without changing the file.
    (
        &file.path,
        &file.fields,
        &file.column_indices,
        file.base_id,
        file.file_major_version,
        file.file_minor_version,
    )
}

async fn indexed_fragment_unchanged(
    earlier: &Table,
    later: &Table,
    id: u64,
    fields: &[i32],
) -> Result<bool> {
    let (Some(before), Some(after)) = (
        earlier.view().find_fragment(id),
        later.view().find_fragment(id),
    ) else {
        return Ok(false);
    };
    let uses_index_fields = |file: &DataFile| {
        file.fields
            .iter()
            .any(|&field| field_affects_index(field, fields, later.schema()))
    };
    let uses_base = |base: Option<u32>| {
        base.is_none_or(|id| earlier.base_paths().get(&id) == later.base_paths().get(&id))
    };
    if before.physical_rows != after.physical_rows
        || before.row_id_meta != after.row_id_meta
        || !before
            .files
            .iter()
            .filter(|file| uses_index_fields(file))
            .map(data_file_identity)
            .eq(after
                .files
                .iter()
                .filter(|file| uses_index_fields(file))
                .map(data_file_identity))
        || !before
            .overlays
            .iter()
            .filter(|overlay| uses_index_fields(&overlay.data_file))
            .map(|overlay| {
                (
                    data_file_identity(&overlay.data_file),
                    &overlay.coverage,
                    overlay.committed_version,
                )
            })
            .eq(after
                .overlays
                .iter()
                .filter(|overlay| uses_index_fields(&overlay.data_file))
                .map(|overlay| {
                    (
                        data_file_identity(&overlay.data_file),
                        &overlay.coverage,
                        overlay.committed_version,
                    )
                }))
        || !after
            .files
            .iter()
            .chain(after.overlays.iter().map(|overlay| &overlay.data_file))
            .all(|file| uses_base(file.base_id))
        || !after
            .deletion_file
            .iter()
            .all(|file| uses_base(file.base_id))
    {
        return Ok(false);
    }
    Ok(!revives_rows(
        before,
        after,
        |file| read_table_deletion_file(earlier, id, file),
        |file| read_table_deletion_file(later, id, file),
    )
    .await?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TableBuilder;
    use crate::frag_reuse::build_frag_reuse_index_metadata;
    use crate::test_util::test_commit_table;
    use lance_core::utils::address::RowAddress;
    use lance_table::system_index::frag_reuse::{
        FragDigest, FragReuseGroup, FragReuseIndexDetails, FragReuseVersion,
    };
    use lance_table::system_index::mem_wal::MEM_WAL_INDEX_NAME;
    use roaring::RoaringTreemap;
    use tracing::instrument::WithSubscriber;
    use tracing_mock::{expect, subscriber};

    // Serializes the tests here that reach the straddle warning. The second
    // dispatcher in the test that expects it does not cover a thread that is
    // still registering the callsite: its stale interest can be stored after
    // the mock's.
    static STRADDLE_WARNING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[rstest::rstest]
    #[case::fully_indexed(false)]
    #[case::straddling_user_index(true)]
    #[tokio::test]
    async fn v0_coverage_preserves_system_metadata(#[case] is_straddling: bool) {
        let _serial = STRADDLE_WARNING.lock().await;
        let table = test_commit_table(2, 2).await;
        let digest = |id, physical_rows| FragDigest {
            id,
            physical_rows,
            num_deleted_rows: 0,
        };
        let changed = RoaringTreemap::from_iter(
            [10, 11].map(|id| u64::from(RowAddress::new_from_parts(id, 0))),
        );
        let mut changed_row_addrs = Vec::new();
        changed.serialize_into(&mut changed_row_addrs).unwrap();
        // Fragment 10 came from an earlier deferred compaction. The FRI's
        // own bitmap describes that output, not user-index coverage of [10, 11].
        let fri = build_frag_reuse_index_metadata(
            &table,
            None,
            FragReuseIndexDetails {
                versions: vec![FragReuseVersion {
                    dataset_version: 2,
                    groups: vec![FragReuseGroup {
                        changed_row_addrs,
                        old_frags: vec![digest(10, 1), digest(11, 1)],
                        new_frags: vec![digest(12, 2)],
                    }],
                }],
            },
            RoaringBitmap::from_iter([10]),
        )
        .await
        .unwrap();
        let mut mem_wal = fri.clone();
        mem_wal.uuid = Uuid::new_v4();
        mem_wal.name = MEM_WAL_INDEX_NAME.to_string();
        mem_wal.index_details = None;
        let mut user_index = mem_wal.clone();
        user_index.uuid = Uuid::new_v4();
        user_index.name = "user_idx".to_string();
        if !is_straddling {
            user_index.fragment_bitmap.as_mut().unwrap().insert(11);
        }
        let raw = Arc::new(vec![fri.clone(), mem_wal.clone(), user_index]);
        let key = DerivedIndexListingKey {
            version: table.version_id(),
            store_identity: &table.state.storage.store_prefix,
            e_tag: table.state.manifest_location.e_tag.as_deref(),
        };
        let mut mock = subscriber::mock().with_filter(|metadata| {
            metadata.target() == "lance_table::system_index::frag_reuse"
                && *metadata.level() == tracing::Level::WARN
        });
        if is_straddling {
            mock = mock.event(
                expect::event()
                    .at_level(tracing::Level::WARN)
                    .with_fields(expect::field("index_name").with_value(&"user_idx")),
            );
        }
        let (subscriber, handle) = mock.only().run_with_handle();
        // With a single dispatcher registered, tracing caches a callsite's
        // interest from whichever thread fires it first, so a parallel test
        // could disable the warning here. A second one prevents that.
        let _second_dispatcher = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::new());
        let actual = listing_with_v0_coverage(&table, raw, key)
            .with_subscriber(subscriber)
            .await
            .unwrap();
        handle.assert_finished();
        assert_eq!(actual[0], fri);
        assert_eq!(actual[1], mem_wal);
        assert_eq!(
            actual[2].fragment_bitmap,
            Some(if is_straddling {
                RoaringBitmap::new()
            } else {
                RoaringBitmap::from_iter([12])
            })
        );
    }

    #[test]
    fn restore_v0_coverage_across_groups_and_withdraw_invalidated_sources() {
        let bitmap = |ids: &[u32]| ids.iter().copied().collect::<RoaringBitmap>();
        let groups = vec![
            (bitmap(&[0, 1]), bitmap(&[4, 5])),
            (bitmap(&[4, 5]), bitmap(&[6, 7])),
            (bitmap(&[2, 3]), bitmap(&[8])),
        ];
        let stored = bitmap(&[0, 1, 2, 9]);
        let mut projected = bitmap(&[6, 7, 9]);
        restore_v0_sources(&stored, &mut projected, &groups);
        assert_eq!(projected, bitmap(&[0, 1, 9]));

        let mut invalidated = bitmap(&[7, 9]);
        restore_v0_sources(&stored, &mut invalidated, &groups);
        assert_eq!(invalidated, bitmap(&[7, 9]));
    }

    #[rstest::rstest]
    #[case::raw(false)]
    #[case::derived(true)]
    #[tokio::test]
    async fn index_listing_does_not_reuse_cache_without_generation(#[case] is_derived: bool) {
        let _serial = STRADDLE_WARNING.lock().await;
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_data/fri_straddle_pre_6610/fri_straddle_dataset");
        let mut table = TableBuilder::from_uri(path.to_str().unwrap())
            .load()
            .await
            .unwrap();
        table.state.manifest_location.e_tag = None;
        let raw = table.load_index_metadata().await.unwrap();
        assert!(
            raw.iter()
                .any(|index| { index.name == FRAG_REUSE_INDEX_NAME && index.index_version == 0 })
        );
        // An earlier incarnation at this URI/version left an empty listing.
        let actual = if is_derived {
            let key = DerivedIndexListingKey {
                version: table.version_id(),
                store_identity: &table.state.storage.store_prefix,
                e_tag: None,
            };
            table
                .index_cache()
                .insert_with_key(&key, Arc::new(Vec::new()))
                .await;
            listing_with_v0_coverage(&table, raw.clone(), key)
                .await
                .unwrap()
        } else {
            table
                .index_cache()
                .insert_with_key(&table.index_metadata_key(), Arc::new(Vec::new()))
                .await;
            table.load_index_metadata().await.unwrap()
        };
        assert_eq!(actual.len(), raw.len());
        assert!(
            actual
                .iter()
                .any(|index| index.name == FRAG_REUSE_INDEX_NAME)
        );
    }
}
