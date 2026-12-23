// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reclaim session-cache entries whose dataset versions cleanup removes.

use super::{CleanupInspection, CleanupTask};
use crate::session::caches::{ManifestKey, ManifestTransactionKey, RowAddrMaskKey};
use crate::session::index_caches::RowIdIndexKey;

impl<'a> CleanupTask<'a> {
    /// Evict known session-cache entries for versions selected by cleanup.
    ///
    /// Cache keys are opaque one-way digests, so entries cannot be found by
    /// prefix; instead each stale version's exact
    /// [`CacheKey`](lance_core::cache::CacheKey)s are rebuilt the same way the
    /// write and read paths build them and invalidated one by one. This covers
    /// the key families whose identity can be rebuilt from the listed
    /// manifest location and store: [`ManifestKey`],
    /// [`ManifestTransactionKey`], and whole-dataset [`RowAddrMaskKey`] in the
    /// dataset's metadata cache, and both [`RowIdIndexKey`] variants in the
    /// dataset's index cache.
    ///
    /// Evicting [`ManifestTransactionKey`] entries is safe for a live handle
    /// for the same reason. A commit rebase reads intermediate transactions
    /// through the catch-up cache (`CatchUpTransactionKey`), which this does
    /// not touch: it discovers intermediate versions by listing manifests
    /// from storage, so a version cleanup deleted is absent from that
    /// listing and its transaction is never requested, while any version
    /// still listed survived cleanup and had no entries invalidated.
    ///
    /// Index-metadata listings are deliberately not invalidated. An
    /// already-open handle can still commit an index over a version cleanup
    /// has deleted: the commit rebases through the conflict resolver, which
    /// re-reads the intermediate versions' index metadata through this cache,
    /// and the deleted manifest file cannot serve that read again. The cached
    /// listing is the last copy, so evicting it turns the commit into a
    /// `NotFound`.
    ///
    /// Other version-scoped entries remain subject to capacity-based eviction,
    /// including index-metadata entries, manifest entries whose cached e-tag
    /// differs from the listing, derived index listings, segment ownership
    /// masks, row address masks restricted to a query-specific fragment subset,
    /// and per-fragment deletion-vector and row-id-sequence entries.
    pub(super) async fn invalidate_stale_version_caches(&self, inspection: &CleanupInspection) {
        let state = &self.dataset.table_state;
        for location in inspection
            .old_manifests
            .values()
            .filter_map(|expired| expired.cache_location.as_ref())
        {
            let version = location.version;
            let e_tag = location.e_tag.as_deref();
            state
                .metadata_cache
                .invalidate_with_key(&ManifestKey { version, e_tag })
                .await;
            if let Some(key) = ManifestTransactionKey::new(&state.object_store, location) {
                state.metadata_cache.invalidate_with_key(&key).await;
            }
            state
                .metadata_cache
                .invalidate_with_key(&RowAddrMaskKey {
                    version,
                    e_tag,
                    restrict_hash: None,
                })
                .await;
            // The index cache keeps one row id index entry per
            // `with_deletions` variant, and cleanup cannot know which variants
            // this session populated, so both are invalidated.
            self.dataset
                .index_cache
                .invalidate_with_key(&RowIdIndexKey {
                    version,
                    with_deletions: true,
                    e_tag,
                })
                .await;
            self.dataset
                .index_cache
                .invalidate_with_key(&RowIdIndexKey {
                    version,
                    with_deletions: false,
                    e_tag,
                })
                .await;
        }
    }
}
