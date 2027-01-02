// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use chrono::{DateTime, Utc};
use futures::stream::{self, StreamExt, TryStreamExt};
use itertools::Either;
use lance_core::{
    Error, Result,
    cache::LanceCache,
    datatypes::{Projectable, Schema},
};
use lance_file::reader::FileReaderOptions;
use lance_io::storage::BackendWrapper;
use lance_io::storage::Path;
use lance_io::storage::{Storage, StorageOptions, StorageOptionsAccessor, StorageParams};
use lance_table::feature_flags::ensure_can_read_manifest;
use lance_table::format::{
    BasePath, DataFile, DeletionFile, Fragment, IndexMetadata, Manifest, pb,
};
use lance_table::io::commit::{ManifestNamingScheme, list_canonical_manifests};
use lance_table::io::{
    commit::{CommitHandler, ManifestLocation, VersionTagResolver},
    manifest::read_manifest,
};
use lance_table::transaction::Transaction;
use prost::Message;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::base::{BaseStores, log_unregistered_base_scoped_options};
use crate::branch_location::BranchLocation;
use crate::caches::DSMetadataCache;
use crate::manifest::{TaggedManifest, etags_match, normalized_etag};
use crate::refs::{self, BranchIdentifier, BranchReservation, Branches, Refs, Tags};
use crate::{FileFragment, TableBuilder, TableSession};

/// A loaded Lance table snapshot with its manifest and reference handles.
///
/// Open a table with [crate::TableBuilder] to inspect the latest version or
/// resolve a specific version, branch, or tag.
#[derive(Clone)]
pub struct Table {
    pub(crate) state: TableState,
    /// The checked-out manifest.
    pub manifest: Arc<Manifest>,
    /// Branch and tag operations bound to this table.
    pub refs: Refs,
}

impl Projectable for Table {
    fn schema(&self) -> &Schema {
        self.schema()
    }

    fn supports_list_element_pruning(&self) -> bool {
        self.manifest.supports_list_element_pruning()
    }
}

impl std::fmt::Debug for Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Table")
            .field("uri", &self.state.uri)
            .field("base", &self.state.base)
            .field("version", &self.manifest.version)
            .finish()
    }
}

#[derive(Clone)]
pub struct SnapshotIndexMetadata {
    pub(crate) wrapper_epoch: u64,
    pub(crate) backend_epoch: u64,
    pub(crate) store_ptr: usize,
    pub(crate) indices: Arc<Vec<IndexMetadata>>,
}

/// Check that an explicit handler preserves the catalog consulted at deletion.
pub fn validate_commit_handler(
    catalog: &dyn VersionTagResolver,
    handler: &dyn CommitHandler,
) -> Result<()> {
    if handler.version_tag_resolver().is_none_or(|other| {
        other.table_identity() != catalog.table_identity()
            || other.versions_derived_from_storage() != catalog.versions_derived_from_storage()
    }) {
        return Err(Error::invalid_input(
            "commit_handler must preserve the managed table's namespace and table identity and version storage semantics",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ManifestSource {
    Storage,
    // The resolved location need not describe the supplied bytes.
    Supplied,
    View,
}

// Share the backend that issued the generation with the snapshot's cache scope.
// Keep this off the inline TableState carried by dataset futures.
struct SnapshotIdentity {
    backend: lance_io::storage::BackendIdentity,
    cache_scope: OnceLock<String>,
    max_field_id: OnceLock<i32>,
}

impl SnapshotIdentity {
    fn new(storage: &Storage) -> Self {
        Self {
            backend: storage.backend_identity(),
            cache_scope: OnceLock::new(),
            max_field_id: OnceLock::new(),
        }
    }
}

/// Runtime state of a checked-out table snapshot, shared between embedders.
#[doc(hidden)]
#[derive(Clone)]
pub struct TableState {
    pub storage: Arc<Storage>,
    pub commit_handler: Arc<dyn CommitHandler>,
    pub uri: String,
    pub base: Path,
    pub manifest_location: ManifestLocation,
    snapshot_manifest: Option<Weak<Manifest>>,
    snapshot: Arc<SnapshotIdentity>,
    /// A cold cursor snapshot's manifest and table binding share one lease.
    pub(crate) _admitted_snapshot: Option<Arc<dyn Send + Sync>>,
    pub(crate) tagged_manifest: Option<Arc<TaggedManifest>>,
    pub(crate) catch_up_snapshot: Option<Arc<CatchUpSnapshot>>,
    pub(crate) loaded_index_metadata: Arc<Mutex<Option<SnapshotIndexMetadata>>>,
    pub(crate) manifest_source: ManifestSource,
    pub(crate) session: Arc<TableSession>,
    pub(crate) index_cache: LanceCache,
    // Keep the incarnation opened by this handle; the name may later be reused.
    pub branch_identifier: Arc<BranchIdentifier>,
    pub fragment_bitmap: Arc<RoaringBitmap>,
    fragments_sorted: bool,
    pub metadata_cache: Arc<DSMetadataCache>,
    pub file_reader_options: Option<Arc<FileReaderOptions>>,
    pub store_params: Option<Box<StorageParams>>,
    pub base_store_params: Option<Arc<HashMap<String, StorageParams>>>,
    pub allow_external_blob_outside_bases: bool,
    pub(crate) base_stores: BaseStores,
}

pub enum SnapshotTransaction {
    Loaded(Arc<Transaction>),
    Inline {
        reader: Box<dyn lance_io::traits::Reader>,
        position: usize,
    },
    Sidecar(Option<String>),
}

pub struct CatchUpSnapshot {
    pub transaction: SnapshotTransaction,
    /// Raw index metadata from this publication, if it has an index section.
    pub indices: Option<Arc<Vec<IndexMetadata>>>,
}

impl TableState {
    /// Initialize runtime bindings and derived metadata for a loaded snapshot.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        storage: Arc<Storage>,
        base: Path,
        uri: String,
        manifest: &Manifest,
        manifest_location: ManifestLocation,
        session: Arc<TableSession>,
        metadata_cache: Arc<DSMetadataCache>,
        commit_handler: Arc<dyn CommitHandler>,
        branch_identifier: Arc<BranchIdentifier>,
        file_reader_options: Option<FileReaderOptions>,
        store_params: Option<StorageParams>,
        base_store_params: Option<Arc<HashMap<String, StorageParams>>>,
    ) -> Self {
        let index_cache = session.index_cache().with_key_prefix(&uri);
        let (fragment_bitmap, fragments_sorted) = build_fragment_index(&manifest.fragments);
        Self {
            snapshot: Arc::new(SnapshotIdentity::new(&storage)),
            storage,
            base,
            uri,
            manifest_location,
            snapshot_manifest: None,
            _admitted_snapshot: None,
            tagged_manifest: None,
            catch_up_snapshot: None,
            loaded_index_metadata: Default::default(),
            manifest_source: ManifestSource::Storage,
            session,
            index_cache,
            commit_handler,
            branch_identifier,
            fragment_bitmap,
            fragments_sorted,
            metadata_cache,
            file_reader_options: file_reader_options.map(Arc::new),
            store_params: store_params.map(Box::new),
            base_store_params,
            allow_external_blob_outside_bases: false,
            base_stores: Default::default(),
        }
    }

    /// An override must publish through the same catalog that protects tagged versions.
    #[doc(hidden)]
    pub fn resolve_commit_handler(
        &self,
        handler: Option<&Arc<dyn CommitHandler>>,
    ) -> Result<Arc<dyn CommitHandler>> {
        let handler = handler.unwrap_or(&self.commit_handler);
        if !Arc::ptr_eq(handler, &self.commit_handler)
            && let Some(current) = self.commit_handler.version_tag_resolver()
        {
            validate_commit_handler(current, handler.as_ref())?;
        }
        Ok(handler.clone())
    }

    /// Replace the session associated with the runtime bindings.
    pub fn set_session(&mut self, session: Arc<TableSession>) {
        let session = self.session.preserve_storage_scope(session);
        self.index_cache = session.index_cache().with_key_prefix(&self.uri);
        self.metadata_cache = Arc::new(session.metadata_cache().for_dataset(&self.uri));
        self.session = session;
        self.clear_loaded_index_metadata();
    }

    /// Discard any snapshot-retained index metadata listing.
    #[doc(hidden)]
    pub fn clear_loaded_index_metadata(&mut self) {
        self.loaded_index_metadata = Default::default();
    }

    pub(crate) fn store_loaded_index_metadata(
        &self,
        indices: Arc<Vec<IndexMetadata>>,
        captured_epoch: (u64, Option<u64>),
    ) {
        let (wrapper_epoch, Some(backend_epoch)) = captured_epoch else {
            return;
        };
        // Never publish pre-clear results under a post-clear epoch. Even if a
        // concurrent `clear()` runs between this check and the lock write, the
        // stored snapshot keeps `captured_epoch` so subsequent reads reject it.
        if self.index_cache.clear_epoch() != (wrapper_epoch, Some(backend_epoch)) {
            return;
        }
        let snapshot = SnapshotIndexMetadata {
            wrapper_epoch,
            backend_epoch,
            store_ptr: Arc::as_ptr(&self.storage) as usize,
            indices,
        };
        *self
            .loaded_index_metadata
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(snapshot);
    }

    pub(crate) fn is_same_manifest(&self, manifest: &Manifest) -> bool {
        self.snapshot_manifest.as_ref().is_some_and(|snapshot| {
            snapshot.strong_count() > 0 && std::ptr::eq(snapshot.as_ptr(), manifest)
        })
    }

    pub(crate) fn supplied_cache_scope(&self) -> Option<&str> {
        (self.manifest_source == ManifestSource::Supplied).then(|| {
            self.snapshot
                .cache_scope
                .get_or_init(|| format!("supplied:{}", Uuid::new_v4()))
                .as_str()
        })
    }

    pub(crate) fn is_manifest_view(&self) -> bool {
        self.manifest_source == ManifestSource::View
    }

    /// Whether the manifest came from storage together with this snapshot's location.
    pub fn is_stored_manifest(&self, manifest: &Manifest) -> bool {
        self.manifest_source == ManifestSource::Storage
            && self.is_same_manifest(manifest)
            && self
                .snapshot
                .backend
                .ptr_eq(&self.storage.backend_identity())
    }

    /// Replace the manifest and location together and refresh derived metadata.
    pub fn set_manifest(
        &mut self,
        current: &mut Arc<Manifest>,
        manifest: Arc<Manifest>,
        manifest_location: ManifestLocation,
    ) {
        self.update_fragment_and_base_state(current, &manifest);
        *current = manifest;
        self.manifest_location = manifest_location;
        self.manifest_source = ManifestSource::Storage;
    }

    fn update_fragment_and_base_state(&mut self, current: &Manifest, new: &Arc<Manifest>) {
        if new.base_paths != current.base_paths {
            self.clear_base_stores();
        }
        let (fragment_bitmap, fragments_sorted) = build_fragment_index(&new.fragments);
        self.fragment_bitmap = fragment_bitmap;
        self.fragments_sorted = fragments_sorted;
        self.snapshot_manifest = Some(Arc::downgrade(new));
        self.tagged_manifest = None;
        self.catch_up_snapshot = None;
        let snapshot = SnapshotIdentity::new(&self.storage);
        if !self.snapshot.backend.ptr_eq(&snapshot.backend) {
            // Adopt the checkout scope when advancing a rebound handle in place.
            self.set_session(self.session.clone());
        } else {
            self.clear_loaded_index_metadata();
        }
        self.snapshot = Arc::new(snapshot);
    }

    pub(crate) fn selected_manifest(&self, manifest: &Arc<Manifest>) -> Option<&TaggedManifest> {
        self.tagged_manifest
            .as_deref()
            .filter(|_| self.is_same_manifest(manifest))
    }

    pub(crate) fn catch_up_snapshot(&self, manifest: &Arc<Manifest>) -> Option<&CatchUpSnapshot> {
        self.catch_up_snapshot
            .as_deref()
            .filter(|_| self.is_same_manifest(manifest))
    }

    /// Scope caches for row visibility and stable row addresses to this snapshot.
    ///
    /// An e-tag identifies the published manifest. If the store did not return one
    /// (or this is a derived view), use the manifest fields that determine the
    /// row layout, deletion vectors, and stable row IDs.
    pub fn row_visibility_cache<'a>(
        &'a self,
        manifest: &Manifest,
        cache: &'a LanceCache,
    ) -> (Cow<'a, LanceCache>, Option<&'a str>) {
        // Public handles can replace their manifest independently of the shared
        // state. The weak reference also makes Arc::make_mut detach from this
        // identity before editing a manifest with no other strong owners.
        if self.is_same_manifest(manifest)
            && let Some(scope) = self.supplied_cache_scope()
        {
            return (Cow::Owned(cache.with_key_prefix(scope)), None);
        }
        // A managed catch-up can replace the physical manifest with a
        // different registered key. An ETag is only unique within its key.
        if self.is_stored_manifest(manifest)
            && (self.catch_up_snapshot.is_none()
                || self.commit_handler.version_tag_resolver().is_none())
            && let Some(e_tag) = self.manifest_location.e_tag.as_deref()
        {
            return (Cow::Borrowed(cache), Some(e_tag));
        }
        let compute_fingerprint = || {
            let mut hash = blake3::Hasher::new();
            let mut write_bytes = |bytes: &[u8]| {
                hash.update(&(bytes.len() as u64).to_le_bytes());
                hash.update(bytes);
            };
            write_bytes(self.storage.store_prefix.as_bytes());
            write_bytes(self.base.as_ref().as_bytes());
            write_bytes(&manifest.timestamp_nanos.to_le_bytes());
            write_bytes(
                manifest
                    .transaction_file
                    .as_deref()
                    .unwrap_or_default()
                    .as_bytes(),
            );
            write_bytes(&[u8::from(manifest.uses_stable_row_ids())]);
            let mut bases = manifest.base_paths.iter().collect::<Vec<_>>();
            bases.sort_unstable_by_key(|(id, _)| **id);
            write_bytes(&(bases.len() as u64).to_le_bytes());
            for (id, base) in bases {
                write_bytes(&id.to_le_bytes());
                write_bytes(base.path.as_bytes());
                write_bytes(&[u8::from(base.is_dataset_root)]);
            }
            for fragment in manifest.fragments.iter() {
                let mut fragment = pb::DataFragment::from(fragment);
                // Arbitrary metadata is unordered and does not affect these caches.
                fragment.metadata.clear();
                write_bytes(&fragment.encode_to_vec());
            }
            format!("row-visibility:{}", hash.finalize().to_hex())
        };
        let fingerprint = if self.is_same_manifest(manifest) {
            Cow::Borrowed(
                self.snapshot
                    .cache_scope
                    .get_or_init(compute_fingerprint)
                    .as_str(),
            )
        } else {
            Cow::Owned(compute_fingerprint())
        };
        (Cow::Owned(cache.with_key_prefix(&fingerprint)), None)
    }
}

fn build_fragment_index(fragments: &[Fragment]) -> (Arc<RoaringBitmap>, bool) {
    let strictly_sorted = fragments.windows(2).all(|w| w[0].id < w[1].id);
    let ids = fragments.iter().map(|fragment| fragment.id as u32);
    let bitmap = if strictly_sorted {
        RoaringBitmap::from_sorted_iter(ids.clone()).unwrap_or_else(|_| ids.collect())
    } else {
        ids.collect()
    };
    (Arc::new(bitmap), strictly_sorted)
}

/// Seek within the remaining sorted fragments. Retain a match for repeated
/// requests and probe exponentially across gaps in the requested IDs.
fn advance_to_fragment<'a>(remaining: &mut &'a [Fragment], id: u64) -> Option<&'a Fragment> {
    if remaining.first().is_some_and(|fragment| fragment.id < id) {
        let mut end = 1;
        while end < remaining.len() && remaining[end].id < id {
            end *= 2;
        }
        let prefix = &remaining[..end.min(remaining.len())];
        *remaining = &remaining[prefix.partition_point(|fragment| fragment.id < id)..];
    }
    remaining.first().filter(|fragment| fragment.id == id)
}

/// A borrowed snapshot for embedders that expose their own manifest and refs.
#[derive(Clone, Copy)]
#[doc(hidden)]
pub struct TableView<'a> {
    pub(crate) state: &'a TableState,
    pub(crate) manifest: &'a Arc<Manifest>,
    pub(crate) refs: &'a Refs,
}

impl<'a> From<&'a Table> for TableView<'a> {
    fn from(table: &'a Table) -> Self {
        table.view()
    }
}

enum Checkout {
    Read,
    Tag(BranchIdentifier),
    Cleanup(fn()),
}

impl<'a> TableView<'a> {
    /// Borrow the state, manifest and refs of the same checked-out snapshot.
    pub fn new(state: &'a TableState, manifest: &'a Arc<Manifest>, refs: &'a Refs) -> Self {
        Self {
            state,
            manifest,
            refs,
        }
    }

    /// Materialize an owned snapshot with the same storage and cache bindings.
    pub fn to_table(&self) -> Table {
        Table::from_parts(self.state.clone(), self.manifest.clone(), self.refs.clone())
    }

    /// View the files of another manifest of this table through its base paths.
    pub fn with_manifest_view(&self, manifest: Arc<Manifest>) -> Table {
        let mut state = self.state.clone();
        state.update_fragment_and_base_state(self.manifest, &manifest);
        state.manifest_source = ManifestSource::View;
        Table::from_parts(state, manifest, self.refs.clone())
    }

    /// Return the stable comparison key when this stored snapshot matches the object.
    /// Supplied manifests and derived views cannot inherit a location's ETag.
    pub fn manifest_generation(&self, location: &ManifestLocation) -> Option<&'a str> {
        let etag = normalized_etag(
            self.state.storage.scheme(),
            self.state.manifest_location.e_tag.as_deref()?,
        );
        (lance_io::storage::strong_etag(etag)
            && self.already_checked_out(location, self.manifest.branch.as_deref()))
        .then_some(etag)
    }

    fn already_checked_out(&self, location: &ManifestLocation, branch_name: Option<&str>) -> bool {
        // The ETag is an opaque object-generation token, not a content hash.
        // Comparing the token still prevents reusing this Dataset's manifest
        // after the physical object was replaced, for example by a recent
        // drop/recreate at the same URI and version.
        self.state.is_stored_manifest(self.manifest)
            && self.manifest.branch.as_deref() == branch_name
            && self.manifest.version == location.version
            && self.state.manifest_location.path == location.path
            && self.state.manifest_location.naming_scheme == location.naming_scheme
            && location.e_tag.as_ref().is_some_and(|e_tag| {
                self.state
                    .manifest_location
                    .e_tag
                    .as_ref()
                    .is_some_and(|current_e_tag| {
                        etags_match(self.state.storage.scheme(), e_tag, current_e_tag)
                    })
            })
    }

    async fn checkout_by_ref(
        &self,
        version_number: Option<u64>,
        branch: Option<&str>,
        checkout: Checkout,
    ) -> Result<Option<Table>> {
        let standardized_branch = branch.and_then(refs::standardize_branch);
        // Reject malformed names at the boundary (mirroring the branch CRUD
        // paths) so they fail as InvalidRef instead of tripping the wrong-chain
        // check below
        if let Some(branch_name) = standardized_branch.as_deref()
            && !Branches::is_main_branch(Some(branch_name))
        {
            refs::check_valid_branch(branch_name)?;
        }
        let (pinned_branch, cleanup_observer) = match checkout {
            Checkout::Read => (None, None),
            Checkout::Tag(identifier) => (Some(identifier), None),
            Checkout::Cleanup(observer) => (None, Some(observer)),
        };
        let tagged = pinned_branch.is_some();
        let tagged_branch = tagged && standardized_branch.is_some();
        let branch_identifier = match pinned_branch {
            Some(identifier) => identifier,
            None => {
                self.branches()
                    .get_identifier(standardized_branch.as_deref())
                    .await?
            }
        };
        if standardized_branch == self.manifest.branch
            && self.state.branch_identifier.as_ref() != &branch_identifier
        {
            return Err(Error::RefNotFound {
                message: format!(
                    "branch {} was deleted and recreated",
                    refs::normalize_branch(branch)
                ),
            });
        }

        let new_location = self
            .branch_location()
            .find_branch(standardized_branch.as_deref())?;

        let mut manifest_location = if cleanup_observer.is_some() {
            self.state
                .commit_handler
                .resolve_cleanup_location(&new_location.path, version_number, &self.state.storage)
                .await?
        } else if let Some(version_number) = version_number {
            self.state
                .commit_handler
                .resolve_version_location(&new_location.path, version_number, &self.state.storage)
                .await?
        } else {
            self.state
                .commit_handler
                .resolve_latest_location(&new_location.path, &self.state.storage)
                .await?
        };

        if tagged
            && let Some(version) = version_number
            && version != manifest_location.version
        {
            return Err(Error::VersionNotFound {
                message: format!(
                    "expected tagged version {version}, resolved location for {}",
                    manifest_location.version
                ),
            });
        }
        // A tag on a replaceable branch needs a generation-checked manifest.
        let matches_location =
            self.already_checked_out(&manifest_location, standardized_branch.as_deref());
        if !tagged_branch && matches_location {
            self.ensure_branch_exists().await?;
            return Ok(None);
        }

        let (manifest, transaction) = if tagged_branch {
            Table::load_tagged_manifest(
                &self.state.storage,
                &mut manifest_location,
                &new_location.uri,
                &self.state.session,
            )
            .await?
        } else {
            let loaded = Table::get_manifest_with_tail(
                &self.state.storage,
                &mut manifest_location,
                &new_location.uri,
                &self.state.session,
                None,
                cleanup_observer.unwrap_or(|| {}),
            )
            .await;
            // An explicit version that is not on disk is a missing version, not a
            // missing dataset: a caller that treats `DatasetNotFound` as "the table
            // does not exist" would otherwise report an existing table as absent (for
            // example an open-or-create path taking the create branch). Other refs
            // that resolve the same version already return `VersionNotFound`.
            let loaded = match (loaded, version_number) {
                (Err(Error::DatasetNotFound { .. }), Some(version)) => {
                    return Err(Error::VersionNotFound {
                        message: format!(
                            "version {} does not exist",
                            refs::Ref::Version(standardized_branch.clone(), Some(version))
                        ),
                    });
                }
                (loaded, _) => loaded,
            };
            let (manifest, _) = loaded?;
            (manifest, None)
        };

        if tagged
            && let Some(version) = version_number
            && manifest.version != version
        {
            return Err(Error::VersionNotFound {
                message: format!(
                    "expected version {version}, resolved manifest version {}",
                    manifest.version
                ),
            });
        }

        // The resolved manifest must belong to the requested branch. A mismatch
        // means the commit handler resolved against a different chain (for
        // example an external manifest store that ignores branch-qualified
        // paths); error loudly rather than hand back another branch's data.
        if manifest.branch.as_deref() != standardized_branch.as_deref() {
            return Err(Error::internal(format!(
                "checkout of branch '{}' at version {} resolved a manifest belonging to branch '{}'",
                refs::normalize_branch(branch),
                manifest.version,
                refs::normalize_branch(manifest.branch.as_deref()),
            )));
        }

        let mut table = if matches_location && Arc::ptr_eq(self.manifest, &manifest) {
            self.ensure_branch_exists().await?;
            self.to_table()
        } else {
            self.open_manifest_at(manifest, manifest_location).await?
        };
        table.verify_branch_checkout(&branch_identifier)?;
        table.state.tagged_manifest = transaction.map(Arc::new);
        Ok(Some(table))
    }

    /// Read a previously inspected manifest through its branch's storage bindings.
    /// This avoids resolving its numeric version to another manifest location.
    #[doc(hidden)]
    pub async fn open_manifest_at(
        &self,
        manifest: Arc<Manifest>,
        location: ManifestLocation,
    ) -> Result<Table> {
        let branch = self
            .branch_location()
            .find_branch(manifest.branch.as_deref())?;
        Table::checkout_manifest(
            self.state.storage.clone(),
            branch.path,
            branch.uri,
            manifest,
            location,
            self.state.session.clone(),
            self.state.commit_handler.clone(),
            self.state.file_reader_options.as_deref().cloned(),
            self.state.store_params.as_deref().cloned(),
            self.state.base_store_params.clone(),
            self.state.allow_external_blob_outside_bases,
        )
        .await
    }

    /// Check out a branch tip for cleanup without repairing staged commits.
    /// Notify the caller before an uncached manifest read.
    #[doc(hidden)]
    pub async fn checkout_branch_with_manifest_observer(
        &self,
        branch: &str,
        on_manifest_open: fn(),
    ) -> Result<Table> {
        Ok(self
            .checkout_by_ref(None, Some(branch), Checkout::Cleanup(on_manifest_open))
            .await?
            .unwrap_or_else(|| self.to_table()))
    }

    /// Check that a clone stays within the table opened by the caller.
    #[doc(hidden)]
    pub async fn validate_clone_source(&self, source: TableView<'_>) -> Result<()> {
        let held = self.manifest;
        let selected = source.manifest;
        let changed = || Error::RefConflict {
            message: format!(
                "Cannot clone version {} of {}: the source table or snapshot has changed",
                selected.version, source.state.uri
            ),
        };
        if held.table_uuid != selected.table_uuid {
            return Err(changed());
        }

        let identity = &self.state.manifest_location.identity;
        let matches = |manifest: &Manifest, location: &ManifestLocation| {
            (identity.is_none() || *identity == location.identity)
                && (std::ptr::eq(held.as_ref(), manifest)
                    || crate::commit::same_read_snapshot(held, manifest))
        };
        if held.branch == selected.branch && held.version == selected.version {
            if !matches(selected, source.manifest_location()) {
                return Err(changed());
            }
        } else if held.table_uuid.is_none() {
            // A different version cannot be compared directly. Re-read the
            // opened version without trusting the session's cached manifest.
            let (manifest, location) =
                crate::commit::read_rebase_parent_manifest(&self.to_table(), held.version)
                    .await
                    .map_err(|err| if err.is_not_found() { changed() } else { err })?;
            if !matches(&manifest, &location) {
                return Err(changed());
            }
            self.ensure_branch_exists().await?;
        }
        Ok(())
    }

    /// Resolve the requested snapshot. A matching manifest needs no replacement.
    pub async fn checkout_version(&self, version: impl Into<refs::Ref>) -> Result<Option<Table>> {
        let reference: refs::Ref = version.into();
        match reference {
            refs::Ref::Version(branch, version_number) => {
                self.checkout_by_ref(version_number, branch.as_deref(), Checkout::Read)
                    .await
            }
            refs::Ref::VersionNumber(version_number) => {
                self.checkout_by_ref(
                    Some(version_number),
                    self.manifest.branch.as_deref(),
                    Checkout::Read,
                )
                .await
            }
            refs::Ref::Tag(tag_name) => {
                let tag_contents = self.tags().get(tag_name.as_str()).await?;
                self.checkout_tag(&tag_name, tag_contents).await
            }
        }
    }

    pub(crate) async fn checkout_tag(
        &self,
        name: &str,
        target: refs::TagContents,
    ) -> Result<Option<Table>> {
        let identifier = if target.branch == self.manifest.branch {
            // This handle observed its branch generation before reading the tag.
            self.state.branch_identifier.as_ref().clone()
        } else {
            self.branches()
                .get_identifier(target.branch.as_deref())
                .await?
        };
        let selected = self
            .checkout_by_ref(
                Some(target.version),
                target.branch.as_deref(),
                Checkout::Tag(identifier),
            )
            .await?;
        if target.branch.is_some() {
            self.tags().confirm_checkout(name, &target).await?;
        }
        Ok(selected)
    }

    pub async fn latest_manifest(&self) -> Result<(Arc<Manifest>, ManifestLocation)> {
        self.ensure_branch_exists().await?;
        let mut location = self
            .state
            .commit_handler
            .resolve_latest_location(&self.state.base, &self.state.storage)
            .await?;

        if self.already_checked_out(&location, self.manifest.branch.as_deref()) {
            ensure_can_read_manifest(self.manifest)?;
            self.ensure_branch_exists().await?;
            return Ok((self.manifest.clone(), self.state.manifest_location.clone()));
        }
        let (manifest, _) = Table::get_manifest_with_tail(
            &self.state.storage,
            &mut location,
            &self.state.uri,
            &self.state.session,
            None,
            || {},
        )
        .await?;
        self.ensure_branch_exists().await?;
        Ok((manifest, location))
    }

    pub fn branch_location(&self) -> BranchLocation {
        BranchLocation {
            path: self.state.base.clone(),
            uri: self.state.uri.clone(),
            branch: self.manifest.branch.clone(),
        }
    }

    pub async fn branch_identifier(&self) -> Result<BranchIdentifier> {
        self.ensure_branch_exists().await?;
        Ok(self.state.branch_identifier.as_ref().clone())
    }

    pub async fn ensure_branch_exists(&self) -> Result<()> {
        self.check_branch(false).await
    }

    async fn check_branch(&self, allow_missing: bool) -> Result<()> {
        if let Some(branch) = self.manifest.branch.as_deref() {
            let current = match self.branches().get(branch).await {
                // An empty listing of a deleted branch is valid. An empty page
                // after skipping entries in a replacement branch is not.
                Err(Error::RefNotFound { .. }) if allow_missing => return Ok(()),
                result => result?,
            };
            if &current.identifier != self.state.branch_identifier.as_ref() {
                return Err(Error::RefNotFound {
                    message: format!("branch {branch} was deleted and recreated"),
                });
            }
        }
        Ok(())
    }

    /// Read a page as in [`Table::versions_with_options`] on the opened branch.
    ///
    /// ```
    /// # async fn history(table: lance_table_runtime::TableView<'_>) -> lance_core::Result<()> {
    /// let newest = table.versions_with_options(0, Some(1), true).await?;
    /// let count = table.count_versions().await?;
    /// let refs = table.version_refs().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn versions_with_options(
        &self,
        offset: usize,
        limit: Option<usize>,
        descending: bool,
    ) -> Result<Vec<Version>> {
        let page = self
            .state
            .versions_with_options(offset, limit, descending)
            .await?;
        // Check after the last read in case the branch changed during enumeration.
        if limit != Some(0) {
            self.check_branch(page.is_empty()).await?;
        }
        Ok(page)
    }

    /// Count versions as in [`Table::count_versions`] on the opened branch.
    /// See [`Self::versions_with_options`] for an example.
    pub async fn count_versions(&self) -> Result<u64> {
        let count = self.state.count_versions().await?;
        self.check_branch(count == 0).await?;
        Ok(count)
    }

    /// List references as in [`Table::version_refs`] on the opened branch.
    /// See [`Self::versions_with_options`] for an example.
    pub async fn version_refs(&self) -> Result<Vec<VersionRef>> {
        let refs = self.state.version_refs().await?;
        self.check_branch(refs.is_empty()).await?;
        Ok(refs)
    }

    /// Read one descending page on the branch opened by this handle.
    pub async fn versions_before(
        &self,
        before_version: u64,
        limit: Option<usize>,
    ) -> Result<Vec<Version>> {
        if limit == Some(0) {
            return Ok(Vec::new());
        }
        self.ensure_branch_exists().await?;
        if before_version <= 1 {
            return Ok(Vec::new());
        }
        let page = self
            .state
            .versions_before(self.manifest, before_version, limit.unwrap_or(usize::MAX))
            .await?;
        // A branch name can be reused while its page is being read.
        self.ensure_branch_exists().await?;
        Ok(page)
    }

    /// Read a page of retained transaction summaries. See [`Table::transaction_history`].
    pub async fn transaction_history(
        &self,
        limit: usize,
        before_version: Option<u64>,
        property_keys: &[String],
    ) -> Result<TransactionHistoryPage> {
        let version = self.manifest.version;
        if lance_table::format::is_detached_version(version) {
            return Err(Error::invalid_input(format!(
                "transaction_history requires an attached version, got {version}"
            )));
        }
        let upper = before_version.unwrap_or(version + 1);
        if upper > version + 1 {
            return Err(Error::invalid_input(format!(
                "before_version {upper} exceeds the exclusive bound {} for version {version}",
                version + 1
            )));
        }
        if limit == 0 {
            return Ok(TransactionHistoryPage::default());
        }
        self.ensure_branch_exists().await?;
        let selected = self.state.history_entries(upper, limit).await?;
        let entries: Vec<_> = stream::iter(selected)
            .map(|entry| async move {
                let record = entry.transaction(self.state, self.manifest).await?;
                let tx = record.transaction.as_ref();
                let properties = tx.and_then(|t| t.transaction_properties.as_deref());
                let transaction_properties = property_keys
                    .iter()
                    .filter_map(|key| Some((key.clone(), properties?.get(key)?.clone())))
                    .collect();
                Ok::<_, Error>(TransactionSummary {
                    version: record.version,
                    timestamp: record.timestamp,
                    operation: tx.map(|t| t.operation.name().to_owned()),
                    transaction_properties,
                })
            })
            .buffered(self.state.storage.io_parallelism())
            .boxed()
            .try_collect()
            .await?;
        self.ensure_branch_exists().await?;

        let mut gaps = Vec::new();
        let mut end = upper;
        for entry in &entries {
            if entry.version + 1 < end {
                gaps.push(entry.version + 1..=end - 1);
            }
            end = entry.version;
        }
        // Only a short page proves that no older entries remain.
        if entries.len() < limit && end > 1 {
            gaps.push(1..=end - 1);
        }
        Ok(TransactionHistoryPage { entries, gaps })
    }

    /// Get the currently checked-out version details.
    ///
    /// This constructs a full [Version], including summary metadata derived
    /// from the loaded manifest fragments.
    pub fn version(&self) -> Version {
        let mut version = Version::from(self.manifest.as_ref());
        // `Version::from` only sees the manifest itself, not where it was read
        // from. This dataset already knows the on-disk size, so report it here
        // too; otherwise `get_version()` would disagree with `versions()`,
        // which takes the size from the manifest location.
        version.manifest_size = self.manifest_location().size;
        version
    }

    /// Return whether the dataset has a newer committed version.
    pub async fn is_stale(&self) -> Result<bool> {
        let latest_version = self.state.latest_version_id().await?;
        Ok(latest_version != self.manifest.version)
    }

    /// Return whether the immediate attached successor manifest exists.
    ///
    /// This is a fast contiguous-history probe. It does not resolve the latest
    /// version and may return `false` if intermediate manifests have been
    /// removed. Callers that need a general freshness check should use
    /// [`Self::is_stale`].
    #[doc(hidden)]
    pub async fn has_successor_version(&self) -> Result<bool> {
        let Some(next_version) = self.manifest.version.checked_add(1) else {
            return Ok(false);
        };
        if lance_table::format::is_detached_version(next_version) {
            return Ok(false);
        }

        let exists = self
            .state
            .commit_handler
            .version_exists(
                &self.state.base,
                next_version,
                self.state.storage.as_ref(),
                self.state.manifest_location.naming_scheme,
            )
            .await?;
        Ok(exists)
    }

    /// Look up the fragment with `id` in the manifest.
    pub fn find_fragment(&self, id: u64) -> Option<&'a Fragment> {
        let id_u32 = u32::try_from(id).ok()?;
        if !self.state.is_same_manifest(self.manifest) {
            return self.manifest.find_present_fragment(id);
        }
        if self.state.fragments_sorted {
            let fragments = self.manifest.fragments.as_slice();
            fragments
                .binary_search_by_key(&id, |fragment| fragment.id)
                .ok()
                .map(|idx| &fragments[idx])
        } else {
            if !self.state.fragment_bitmap.contains(id_u32) {
                return None;
            }
            self.manifest.find_present_fragment(id)
        }
    }

    /// Look up fragments for the given ids.
    ///
    /// The ids do not need to be sorted or deduplicated.
    pub fn find_fragments<'b>(
        &'b self,
        ids: &'b [u32],
    ) -> impl Iterator<Item = Option<&'a Fragment>> + 'b {
        self.lookup_fragments(ids)
    }

    fn lookup_fragments<'b, Id: Copy + Ord + Into<u64>>(
        &'b self,
        ids: &'b [Id],
    ) -> impl Iterator<Item = Option<&'a Fragment>> + 'b {
        let mut fragments = self.manifest.fragments.as_slice();
        let sorted = if self.state.is_same_manifest(self.manifest) {
            self.state.fragments_sorted
        } else {
            ids.len() > 1 && fragments.windows(2).all(|w| w[0].id < w[1].id)
        };
        if sorted && ids.is_sorted() {
            return Either::Left(ids.iter().map(move |&id| {
                let id = id.into();
                u32::try_from(id).ok()?;
                advance_to_fragment(&mut fragments, id)
            }));
        }

        Either::Right(ids.iter().map(move |&id| self.find_fragment(id.into())))
    }

    /// Load fragment metadata for `id` in this snapshot.
    ///
    /// Returns `Ok(None)` when `id` is absent. Borrows directly from the loaded
    /// manifest without cloning; legacy manifests with out-of-order or duplicate
    /// fragment IDs follow [`Manifest::find_present_fragment`].
    #[doc(hidden)]
    pub async fn load_fragment(&self, id: u64) -> Result<Option<Cow<'a, Fragment>>> {
        Ok(self.find_fragment(id).map(Cow::Borrowed))
    }

    /// Load fragment metadata for each requested ID in order, preserving
    /// duplicates and returning `None` for IDs absent from this snapshot.
    ///
    /// Borrows directly from the loaded manifest without cloning; legacy
    /// manifests with out-of-order or duplicate fragment IDs follow
    /// [`Manifest::find_present_fragment`].
    #[doc(hidden)]
    pub async fn load_fragments(&self, ids: &[u64]) -> Result<Vec<Option<Cow<'a, Fragment>>>> {
        Ok(self
            .lookup_fragments(ids)
            .map(|f| f.map(Cow::Borrowed))
            .collect())
    }

    /// Load all fragments in this snapshot.
    ///
    /// Returns a cloned handle to the snapshot's fragment list without cloning
    /// individual [`Fragment`] entries.
    #[doc(hidden)]
    pub async fn load_all_fragments(&self) -> Result<Arc<Vec<Fragment>>> {
        Ok(self.manifest.fragments.clone())
    }

    /// Load the IDs of all fragments in this snapshot.
    #[doc(hidden)]
    pub async fn load_fragment_bitmap(&self) -> Result<Cow<'a, RoaringBitmap>> {
        Ok(self.current_fragment_bitmap())
    }

    /// Load the highest field ID that may not be allocated again, as
    /// [`Manifest::max_field_id`] defines it.
    ///
    /// Finding it can walk every data file, so the walk runs once per snapshot.
    #[doc(hidden)]
    pub async fn load_max_field_id(&self) -> Result<i32> {
        if !self.state.is_same_manifest(self.manifest) {
            return Ok(self.manifest.max_field_id());
        }
        let max_field_id = &self.state.snapshot.max_field_id;
        Ok(*max_field_id.get_or_init(|| self.manifest.max_field_id()))
    }

    /// Count live rows in this snapshot.
    pub async fn count_rows(&self) -> Result<usize> {
        let trust_metadata = self.manifest.writer_version.is_some();
        let fragments = self.load_all_fragments().await?;
        let mut num_rows = 0;
        let mut need_io = Vec::new();
        for fragment in fragments.iter() {
            if trust_metadata
                && !fragment.files.is_empty()
                && let Some(rows) = fragment.num_rows()
            {
                num_rows += rows;
            } else {
                need_io.push(fragment);
            }
        }
        if need_io.is_empty() {
            return Ok(num_rows);
        }
        let read_ctx = self.read_context();
        stream::iter(need_io.into_iter().cloned())
            .map(move |fragment| {
                let read_ctx = read_ctx.clone();
                async move { read_ctx.live_rows(&fragment).await }
            })
            .buffer_unordered(16)
            .try_fold(num_rows, |total, rows| {
                futures::future::ready(Ok(total + rows))
            })
            .await
    }

    /// Count deleted rows in this snapshot.
    pub async fn count_deleted_rows(&self) -> Result<usize> {
        let fragments = self.load_all_fragments().await?;
        let mut deleted_rows = 0;
        let mut need_io = Vec::new();
        for fragment in fragments.iter() {
            match &fragment.deletion_file {
                None => {}
                Some(DeletionFile {
                    num_deleted_rows: Some(num_deleted),
                    ..
                }) => deleted_rows += *num_deleted,
                Some(_) => need_io.push(fragment),
            }
        }
        if need_io.is_empty() {
            return Ok(deleted_rows);
        }
        let read_ctx = self.read_context();
        stream::iter(need_io.into_iter().cloned())
            .map(move |fragment| {
                let read_ctx = read_ctx.clone();
                async move { read_ctx.count_deletions(&fragment).await }
            })
            .buffer_unordered(self.state.storage.io_parallelism())
            .try_fold(deleted_rows, |total, count| {
                futures::future::ready(Ok(total + count))
            })
            .await
    }

    /// Atomically reserve a branch name against an existing version.
    pub async fn reserve_branch(
        &self,
        branch: &str,
        version: impl Into<refs::Ref>,
    ) -> Result<BranchReservation> {
        self.reserve_branch_with_metadata(branch, version, HashMap::new())
            .await
    }

    /// Atomically reserve a branch name with user metadata in the branch ref.
    pub async fn reserve_branch_with_metadata(
        &self,
        branch: &str,
        version: impl Into<refs::Ref>,
        metadata: HashMap<String, String>,
    ) -> Result<BranchReservation> {
        self.reserve_branch_from_ref(branch, Some(version.into()), metadata)
            .await
    }

    /// Pin the source through completion for an implicit reservation.
    pub async fn reserve_branch_from_ref(
        &self,
        branch: &str,
        version: Option<refs::Ref>,
        metadata: HashMap<String, String>,
    ) -> Result<BranchReservation> {
        refs::check_new_branch(branch)?;
        let source = refs::Selector::new(*self, version);
        let implicit = matches!(source, refs::Selector::Checkout(_));

        let contents = self
            .branches()
            .create_with_metadata(branch, source, refs::BranchCreation::Reserve(metadata))
            .await?;
        Ok(BranchReservation {
            checkout: implicit.then(|| Box::new(self.to_table())),
            branch: branch.to_string(),
            source_branch: contents.parent_branch,
            source_version: contents.parent_version,
            identifier: contents.identifier,
        })
    }

    pub async fn resolve_reference(&self, reference: refs::Ref) -> Result<(Option<String>, u64)> {
        match reference {
            refs::Ref::Version(branch, version_number) => {
                if let Some(version_number) = version_number {
                    Ok((branch, version_number))
                } else {
                    let branch_location = self.branch_location().find_branch(branch.as_deref())?;
                    let version_number = self
                        .state
                        .commit_handler
                        .resolve_latest_location(&branch_location.path, &self.state.storage)
                        .await?
                        .version;
                    Ok((branch, version_number))
                }
            }
            refs::Ref::VersionNumber(version_number) => {
                Ok((self.manifest.branch.clone(), version_number))
            }
            refs::Ref::Tag(tag_name) => {
                let tag_contents = self.tags().get(tag_name.as_str()).await?;
                Ok((tag_contents.branch, tag_contents.version))
            }
        }
    }

    /// Get the currently checked-out version id.
    ///
    /// This is a cheap accessor that reads the id directly from the loaded
    /// manifest without constructing the full [Version] summary.
    pub fn version_id(&self) -> u64 {
        self.manifest.version
    }

    /// Get the schema of the dataset
    pub fn schema(&self) -> &'a Schema {
        &self.manifest.schema
    }

    /// Get the full manifest of the dataset version.
    pub fn manifest(&self) -> &'a Manifest {
        self.manifest
    }

    pub fn manifest_location(&self) -> &'a ManifestLocation {
        &self.state.manifest_location
    }

    pub fn count_fragments(&self) -> usize {
        self.manifest.fragments.len()
    }

    pub fn fragments(&self) -> &'a Arc<Vec<Fragment>> {
        &self.manifest.fragments
    }

    /// Iterate over manifest fragments without allocating data readers.
    pub fn iter_fragments(&self) -> impl Iterator<Item = &'a Fragment> + use<'a> {
        self.manifest.fragments.iter()
    }

    /// Ids of the fragments in this version.
    pub fn fragment_bitmap(&self) -> &'a Arc<RoaringBitmap> {
        &self.state.fragment_bitmap
    }

    /// Ids of the fragments in the active manifest, reusing `state.fragment_bitmap`
    /// when the manifest has not been replaced and computing from `manifest.fragments`
    /// otherwise.
    #[doc(hidden)]
    pub fn current_fragment_bitmap(&self) -> Cow<'a, RoaringBitmap> {
        if self.state.is_same_manifest(self.manifest) {
            Cow::Borrowed(self.state.fragment_bitmap.as_ref())
        } else {
            Cow::Owned(
                self.manifest
                    .fragments
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect(),
            )
        }
    }

    pub fn tags(&self) -> Tags<'a> {
        self.refs.tags()
    }

    pub fn branches(&self) -> Branches<'a> {
        self.refs.branches()
    }
}

impl TableState {
    /// Get all versions, in ascending order.
    ///
    /// Every manifest in the history is read. Use [`Self::versions_with_options`] to
    /// read only a page, or [`Self::count_versions`] to avoid reading manifests at all.
    pub async fn versions(&self) -> Result<Vec<Version>> {
        self.versions_with_options(0, None, false).await
    }

    /// Find the highest retained version whose timestamp satisfies the predicate.
    /// Predicate errors are returned separately from storage errors for embedders.
    #[doc(hidden)]
    pub async fn version_as_of_matching<E>(
        &self,
        mut matches_timestamp: impl FnMut(DateTime<Utc>) -> std::result::Result<bool, E>,
    ) -> Result<std::result::Result<Option<u64>, E>> {
        let registered = self
            .commit_handler
            .version_tag_resolver()
            .and_then(|catalog| {
                catalog
                    .registered_timestamps(
                        &self.base,
                        &self.uri,
                        &self.storage,
                        self.session.store_registry(),
                        self.store_params.as_deref(),
                    )
                    .map(|timestamps| (catalog, timestamps))
            });
        let branch = registered
            .as_ref()
            .map(|(catalog, _)| {
                BranchLocation::branch_of(catalog.table_identity().2.as_ref(), self.base.as_ref())
            })
            .transpose()?;
        let branch = branch.as_ref();
        let managed = registered.is_some();
        let mut physical = None;
        let read = |location: Result<ManifestLocation>| async move {
            let location = location?;
            // Match numbered checkout during a V1 to V2 naming migration. A
            // stale V1 copy must never supply the timestamp of a V2 snapshot.
            if managed
                && location.naming_scheme == ManifestNamingScheme::V1
                && self
                    .storage
                    .exists(&ManifestNamingScheme::V2.manifest_path(&self.base, location.version))
                    .await?
            {
                return Ok(None);
            }
            match read_manifest(&self.storage, &location.path, location.size).await {
                Ok(manifest) if branch.is_some_and(|expected| *expected != manifest.branch) => {
                    Err(Error::corrupt_file(
                        location.path,
                        format!("expected branch {branch:?}, found {:?}", manifest.branch),
                    ))
                }
                Ok(manifest) if manifest.version == location.version => {
                    Ok(Some((location.version, manifest.timestamp())))
                }
                Ok(manifest) => Err(Error::corrupt_file(
                    location.path,
                    format!(
                        "expected manifest version {}, found {}",
                        location.version, manifest.version
                    ),
                )),
                // Cleanup can remove a manifest after listing yields its location.
                Err(error) if error.is_not_found() => Ok(None),
                Err(error) => Err(error),
            }
        };
        // Numbered checkout can register individual older versions, leaving gaps.
        // Keep one descending storage cursor for all gaps and unregistered history.
        // The first registration caps the search. Never read its physical duplicate.
        let mut before = None;
        let mut registered = registered.map(|(_, timestamps)| timestamps);
        loop {
            let next = match &mut registered {
                Some(timestamps) => timestamps.try_next().await?,
                None => None,
            };
            let lower = next.as_ref().map_or(0, |(version, _)| *version);
            if before.map_or(next.is_none(), |upper| lower + 1 < upper) {
                let locations = physical.get_or_insert_with(|| {
                    let mut upper = u64::MAX;
                    if managed {
                        list_canonical_manifests(&self.base, &self.storage, before)
                    } else {
                        self.commit_handler
                            .list_history_locations(&self.base, &self.storage)
                    }
                    // History lists the numbered checkout target first (V2 before
                    // V1). A shadow copy must never supply its timestamp.
                    .try_filter(move |location| {
                        let keep = location.version < upper
                            && !lance_table::format::is_detached_version(location.version);
                        if keep {
                            upper = location.version;
                        }
                        std::future::ready(keep)
                    })
                    .peekable()
                });
                // Leave the first entry at or below the boundary for the next gap.
                let mut locations = stream::poll_fn(|cx| {
                    let cursor = std::pin::Pin::new(&mut *locations);
                    if matches!(std::task::ready!(cursor.poll_peek(cx)), Some(Ok(m)) if m.version <= lower) {
                        return std::task::Poll::Ready(None);
                    }
                    locations.poll_next_unpin(cx)
                })
                .try_filter(|m| std::future::ready(before.is_none_or(|upper| m.version < upper)))
                .fuse();

                const RECENT_VERSIONS: usize = 16;
                let recent: Vec<ManifestLocation> = locations
                    .by_ref()
                    .take(RECENT_VERSIONS)
                    .try_collect()
                    .await?;
                let window = self.storage.io_parallelism();
                // Keep the original listing cursor even if cleanup removes versions from the recent page.
                let mut candidates = stream::iter(recent.into_iter().map(Ok))
                    .map(read)
                    .buffered(window.min(RECENT_VERSIONS))
                    .chain(locations.map(read).buffered(window));

                while let Some(candidate) = candidates.try_next().await? {
                    let Some((version, timestamp)) = candidate else {
                        continue;
                    };
                    match matches_timestamp(timestamp) {
                        Ok(true) => return Ok(Ok(Some(version))),
                        Ok(false) => (),
                        Err(error) => return Ok(Err(error)),
                    }
                }
            }
            let Some((version, timestamp)) = next else {
                return Ok(Ok(None));
            };
            match matches_timestamp(timestamp?) {
                Ok(true) => return Ok(Ok(Some(version))),
                Ok(false) if version == 1 => return Ok(Ok(None)),
                Ok(false) => before = Some(version),
                Err(error) => return Ok(Err(error)),
            }
        }
    }

    /// Get one page of versions in the current version history.
    ///
    /// Versions are ordered ascending by version, or descending when `descending`
    /// is true. `offset` is the number of versions to skip and `limit` is the
    /// maximum number to return, so `versions_with_options(0, None, false)` is the
    /// whole history. `None` means no limit, `Some(0)` returns an empty page without
    /// listing or reading any manifest, and an `offset` past the end of the history
    /// returns an empty page. Detached versions are never part of the history.
    ///
    /// Only the manifests in the returned page are read, concurrently within the
    /// store's effective IO window.
    ///
    /// With `descending` on a store whose listing is lexically ordered and whose
    /// manifests are V2 paths, listing stops after `offset + limit` manifest entries
    /// have been observed, so a page near the newest version does not enumerate the
    /// history. Every other case (ascending pages, V1 manifest paths, or a listing
    /// that is not lexically ordered) enumerates every manifest location before
    /// selecting the page. These are listing-entry bounds: a store may still
    /// materialize more keys, or issue more requests, than the entries it yields.
    pub async fn versions_with_options(
        &self,
        offset: usize,
        limit: Option<usize>,
        descending: bool,
    ) -> Result<Vec<Version>> {
        let limit = limit.unwrap_or(usize::MAX);
        if limit == 0 {
            return Ok(Vec::new());
        }

        let locations: Vec<ManifestLocation> = if descending {
            let mut stream =
                self.commit_handler
                    .list_manifest_locations(&self.base, &self.storage, true);
            let mut skipped = 0;
            let mut page = Vec::new();
            while page.len() < limit {
                let Some(location) = stream.try_next().await? else {
                    break;
                };
                if skipped < offset {
                    skipped += 1;
                } else {
                    page.push(location);
                }
            }
            page
        } else {
            let mut all: Vec<ManifestLocation> = self
                .commit_handler
                .list_manifest_locations(&self.base, &self.storage, false)
                .try_collect()
                .await?;
            all.sort_unstable_by_key(|location| location.version);
            all.into_iter().skip(offset).take(limit).collect()
        };

        stream::iter(locations)
            .map(|location| async move {
                let manifest_size = location.size;
                let manifest = read_manifest(&self.storage, &location.path, manifest_size).await?;
                let mut version = Version::from(&manifest);
                version.manifest_size = manifest_size;
                Ok::<_, Error>(version)
            })
            .buffered(self.storage.io_parallelism())
            .try_collect()
            .await
    }

    async fn history_entries(&self, mut upper: u64, limit: usize) -> Result<Vec<HistoryEntry<'_>>> {
        let mut catalog = self
            .commit_handler
            .version_tag_resolver()
            .and_then(|resolver| {
                resolver
                    .registered_pages(
                        &self.base,
                        &self.uri,
                        &self.storage,
                        self.session.store_registry(),
                        self.store_params.as_deref(),
                    )
                    .map(|pages| pages.try_flatten())
            });
        let managed = catalog.is_some();
        let mut seen_head = false;
        let mut physical = None;
        let mut page = Vec::new();
        while page.len() < limit && upper > 1 {
            let next = match &mut catalog {
                Some(records) => records.try_next().await?,
                None => None,
            };
            let lower = next.as_ref().map_or(0, |(version, _)| *version);
            // The first registration caps the published history. Only fill gaps
            // below it, or use storage alone if there are no registrations.
            if (seen_head || next.is_none()) && lower < upper - 1 {
                let locations = physical.get_or_insert_with(|| {
                    if managed {
                        list_canonical_manifests(&self.base, &self.storage, Some(upper))
                    } else {
                        self.commit_handler
                            .list_history_locations(&self.base, &self.storage)
                    }
                    .peekable()
                });
                while page.len() < limit {
                    if matches!(std::pin::Pin::new(&mut *locations).peek().await, Some(Ok(m)) if m.version <= lower)
                    {
                        break;
                    }
                    let Some(location) = locations.try_next().await? else {
                        break;
                    };
                    if location.version >= upper
                        || lance_table::format::is_detached_version(location.version)
                    {
                        continue;
                    }
                    upper = location.version;
                    page.push(HistoryEntry::Physical(location));
                }
            }
            let Some((version, read)) = next else { break };
            seen_head = true;
            if version < upper && page.len() < limit {
                upper = version;
                page.push(HistoryEntry::Registered(read));
            }
        }
        Ok(page)
    }

    async fn versions_before(
        &self,
        expected: &Manifest,
        upper: u64,
        limit: usize,
    ) -> Result<Vec<Version>> {
        let page = self.history_entries(upper, limit).await?;
        stream::iter(page)
            .map(|entry| async move {
                let (location, manifest) = match entry {
                    HistoryEntry::Physical(location) => {
                        let manifest =
                            read_manifest(&self.storage, &location.path, location.size).await?;
                        (location, manifest)
                    }
                    HistoryEntry::Registered(read) => read.await?,
                };
                validate_history_manifest(expected, &location, &manifest)?;
                let mut version = Version::from(&manifest);
                version.manifest_size = location.size;
                Ok::<_, Error>(version)
            })
            .buffered(self.storage.io_parallelism())
            .boxed()
            .try_collect()
            .await
    }

    /// Get the number of versions in the current version history.
    ///
    /// Unlike [`Self::versions`], this only enumerates manifest locations and does not read or
    /// deserialize every manifest.
    pub async fn count_versions(&self) -> Result<u64> {
        self.commit_handler
            .list_manifest_locations(&self.base, &self.storage, false)
            .try_fold(0_u64, |count, _| async move { Ok(count + 1) })
            .await
    }

    /// List lightweight references to all attached versions in the current branch's history.
    ///
    /// Unlike [`Self::versions`], this only enumerates manifest locations and does not read or
    /// deserialize every manifest. The references are sorted by version in ascending order.
    /// Detached manifests are excluded; see [`Self::list_detached_manifests`].
    ///
    /// Use [`Self::latest_version_id`] instead when only the latest version is needed.
    pub async fn version_refs(&self) -> Result<Vec<VersionRef>> {
        let mut versions: Vec<_> = self
            .commit_handler
            .list_manifest_locations(&self.base, &self.storage, false)
            .map_ok(|location| VersionRef {
                version: location.version,
            })
            .try_collect()
            .await?;
        versions.sort_unstable_by_key(|version| version.version);
        Ok(versions)
    }

    /// List all detached manifest locations.
    ///
    /// Detached manifests are versions that are not part of the main version history.
    /// They are created by `commit_detached` and can be used for staging changes.
    ///
    pub async fn list_detached_manifests(&self) -> Result<Vec<ManifestLocation>> {
        self.commit_handler
            .list_detached_manifest_locations(&self.base, &self.storage)
            .try_collect()
            .await
    }

    /// Get the latest version of the dataset
    /// This is meant to be a fast path for checking if a dataset has changed. This is why
    /// we don't return the full version struct.
    pub async fn latest_version_id(&self) -> Result<u64> {
        Ok(self
            .commit_handler
            .resolve_latest_location(&self.base, &self.storage)
            .await?
            .version)
    }
}

/// Dataset Version
#[derive(Deserialize, Serialize, Debug)]
pub struct Version {
    /// version number
    pub version: u64,

    /// Timestamp of dataset creation in UTC.
    pub timestamp: DateTime<Utc>,

    /// Key-value pairs of metadata.
    pub metadata: BTreeMap<String, String>,

    /// Size of the manifest file for this version, in bytes, if known.
    ///
    /// On wide tables (many columns and/or fragments) the manifest is rewritten
    /// in full on every commit; exposing its size per version makes metadata
    /// growth observable via [`Table::versions`].
    #[serde(default)]
    pub manifest_size: Option<u64>,
}

/// A lightweight reference to an attached dataset version, which could be used to uniquely identify a version.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
pub struct VersionRef {
    /// Version number within the current branch's history.
    pub version: u64,
}

/// Convert Manifest to Data Version.
impl From<&Manifest> for Version {
    fn from(m: &Manifest) -> Self {
        Self {
            version: m.version,
            timestamp: m.timestamp(),
            metadata: m.summary().into(),
            manifest_size: None,
        }
    }
}

enum HistoryEntry<'a> {
    Physical(ManifestLocation),
    Registered(lance_table::io::commit::RegisteredManifest<'a>),
}

pub fn validate_history_manifest(
    expected: &Manifest,
    location: &ManifestLocation,
    manifest: &Manifest,
) -> Result<()> {
    if manifest.version != location.version {
        return Err(Error::corrupt_file(
            location.path.clone(),
            format!(
                "expected version {}, found {}",
                location.version, manifest.version
            ),
        ));
    }
    if manifest.table_uuid != expected.table_uuid {
        return Err(Error::corrupt_file(
            location.path.clone(),
            format!(
                "expected table UUID {:?}, found {:?}",
                expected.table_uuid, manifest.table_uuid
            ),
        ));
    }
    if manifest.branch != expected.branch {
        return Err(Error::corrupt_file(
            location.path.clone(),
            format!(
                "expected branch {:?}, found {:?}",
                expected.branch, manifest.branch
            ),
        ));
    }
    Ok(())
}

impl HistoryEntry<'_> {
    async fn transaction(
        self,
        state: &TableState,
        expected: &Manifest,
    ) -> Result<VersionTransaction> {
        let location = match self {
            Self::Physical(location) => location,
            Self::Registered(read) => {
                let (location, manifest) = read.await?;
                validate_history_manifest(expected, &location, &manifest)?;
                if manifest.transaction_section.is_none() {
                    return Ok(VersionTransaction {
                        version: manifest.version,
                        timestamp: manifest.timestamp(),
                        transaction: state
                            .read_transaction_from_storage(&manifest, &location)
                            .await?,
                    });
                }
                // The catalog validates the location. Read the inline transaction
                // and timestamp together in case the object was republished.
                location
            }
        };
        crate::manifest::read_record_at(state, &location, |manifest, size| {
            validate_history_manifest(expected, &location, manifest)?;
            if location.size.is_some_and(|listed| listed != size) {
                return Err(Error::corrupt_file(
                    location.path.clone(),
                    format!("expected manifest size {:?}, found {size}", location.size),
                ));
            }
            Ok(())
        })
        .await
    }
}

/// One retained version in a [`TransactionHistoryPage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransactionSummary {
    /// Attached version number.
    pub version: u64,
    /// Commit time from the manifest.
    pub timestamp: DateTime<Utc>,
    /// Operation name, or `None` if this manifest records no transaction.
    pub operation: Option<String>,
    /// Only requested keys that exist on the transaction.
    pub transaction_properties: BTreeMap<String, String>,
}

/// A descending page returned by [`Table::transaction_history`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TransactionHistoryPage {
    /// One summary per selected manifest, newest first.
    pub entries: Vec<TransactionSummary>,
    /// Inclusive ranges of unlisted version numbers, newest range first.
    pub gaps: Vec<std::ops::RangeInclusive<u64>>,
}

/// The transaction that produced a version of the dataset, along with the
/// version's commit timestamp.
///
/// Returned by [`Table::read_version_transaction`], which reads this
/// information directly from storage without checking out the version.
#[derive(Debug, Clone)]
pub struct VersionTransaction {
    /// Version number.
    pub version: u64,

    /// Timestamp the version was committed, in UTC.
    pub timestamp: DateTime<Utc>,

    /// The transaction that produced this version, if one was recorded.
    pub transaction: Option<Transaction>,
}

impl Table {
    /// Open the latest snapshot at `uri` with the default reader options.
    ///
    /// Use [`TableBuilder`] to select a version or set storage options.
    ///
    /// ```no_run
    /// # async fn example() -> lance_core::Result<()> {
    /// let table = lance_table_runtime::Table::open("table.lance").await?;
    /// println!("{}", table.version_id());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn open(uri: &str) -> Result<Self> {
        TableBuilder::from_uri(uri).load().await
    }

    /// Assemble a snapshot using the matching parts returned by into_parts.
    #[doc(hidden)]
    pub fn from_parts(mut state: TableState, manifest: Arc<Manifest>, mut refs: Refs) -> Self {
        refs.opened = Some(state.branch_identifier.clone());
        // Bind newly built state. Existing state must retain its identity
        // when an embedder assembles a table with a replacement manifest.
        state
            .snapshot_manifest
            .get_or_insert_with(|| Arc::downgrade(&manifest));
        Self {
            state,
            manifest,
            refs,
        }
    }

    /// Transfer the runtime state, manifest and refs without copying their contents.
    #[doc(hidden)]
    pub fn into_parts(self) -> (TableState, Arc<Manifest>, Refs) {
        (self.state, self.manifest, self.refs)
    }

    /// Update this handle to the newly published snapshot.
    pub(crate) fn set_manifest(&mut self, manifest: Arc<Manifest>, location: ManifestLocation) {
        self.state
            .set_manifest(&mut self.manifest, manifest, location);
    }

    #[doc(hidden)]
    pub fn index_cache(&self) -> &LanceCache {
        &self.state.index_cache
    }

    pub(crate) fn view(&self) -> TableView<'_> {
        TableView::new(&self.state, &self.manifest, &self.refs)
    }

    pub(crate) fn verify_branch_checkout(&self, expected: &BranchIdentifier) -> Result<()> {
        if self.state.branch_identifier.as_ref() != expected {
            return Err(Error::RefNotFound {
                message: format!(
                    "branch {} was deleted and recreated during checkout",
                    refs::normalize_branch(self.manifest.branch.as_deref())
                ),
            });
        }
        Ok(())
    }

    /// Return the session used by this snapshot.
    pub fn session(&self) -> Arc<TableSession> {
        self.state.session.clone()
    }

    /// Open a file-reading view using the registered bases of another manifest.
    ///
    /// For a fully bound snapshot of another version, use checkout_version.
    #[doc(hidden)]
    pub fn with_manifest_view(&self, manifest: Arc<Manifest>) -> Self {
        self.view().with_manifest_view(manifest)
    }

    /// Resolve the parameters for an additional base or the primary store.
    pub fn store_params_for_base(&self, base: Option<&BasePath>) -> StorageParams {
        self.state.store_params_for_base(base)
    }

    /// Get the registered bases in the current snapshot, keyed by manifest id.
    pub fn base_paths(&self) -> &HashMap<u32, BasePath> {
        &self.manifest.base_paths
    }

    /// Open a snapshot around a manifest that has already been loaded.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn checkout_manifest(
        storage: Arc<Storage>,
        base_path: Path,
        uri: String,
        manifest: Arc<Manifest>,
        manifest_location: ManifestLocation,
        session: Arc<TableSession>,
        commit_handler: Arc<dyn CommitHandler>,
        file_reader_options: Option<FileReaderOptions>,
        store_params: Option<StorageParams>,
        base_store_params: Option<Arc<HashMap<String, StorageParams>>>,
        allow_external_blob_outside_bases: bool,
    ) -> Result<Self> {
        let refs = Refs::new(
            storage.clone(),
            commit_handler.clone(),
            BranchLocation {
                path: base_path.clone(),
                uri: uri.clone(),
                branch: manifest.branch.clone(),
            },
        );
        let branch_identifier = Arc::new(
            refs.branches()
                .get_identifier(manifest.branch.as_deref())
                .await?,
        );
        log_unregistered_base_scoped_options(
            store_params.as_ref(),
            &manifest.base_paths,
            log::Level::Debug,
        );
        let metadata_cache = Arc::new(session.metadata_cache().for_dataset(&uri));
        let mut state = TableState::new(
            storage,
            base_path,
            uri,
            &manifest,
            manifest_location,
            session,
            metadata_cache,
            commit_handler,
            branch_identifier,
            file_reader_options,
            store_params,
            base_store_params,
        );
        state.allow_external_blob_outside_bases = allow_external_blob_outside_bases;
        state.validate_base_paths(&manifest)?;
        Ok(Self::from_parts(state, manifest, refs))
    }

    /// Check out the latest version of the dataset
    pub async fn checkout_latest(&mut self) -> Result<()> {
        let (manifest, manifest_location) = self.latest_manifest().await?;
        self.state.validate_base_paths(&manifest)?;
        self.state
            .set_manifest(&mut self.manifest, manifest, manifest_location);
        Ok(())
    }

    /// Check out a dataset version with a ref.
    ///
    /// In reference contexts, `"main"` is an alias for the default branch and
    /// is equivalent to `None`.
    pub async fn checkout_version(&self, version: impl Into<refs::Ref>) -> Result<Self> {
        Ok(self
            .view()
            .checkout_version(version)
            .await?
            .unwrap_or_else(|| self.clone()))
    }

    /// Check out the latest version of the branch.
    ///
    /// Use `"main"` to check out the latest version of the default branch.
    pub async fn checkout_branch(&self, branch: &str) -> Result<Self> {
        self.checkout_version((branch, None)).await
    }

    pub async fn latest_manifest(&self) -> Result<(Arc<Manifest>, ManifestLocation)> {
        self.view().latest_manifest().await
    }

    pub async fn branch_identifier(&self) -> Result<BranchIdentifier> {
        self.view().branch_identifier().await
    }

    /// Return whether the dataset has a newer committed version.
    pub async fn is_stale(&self) -> Result<bool> {
        self.view().is_stale().await
    }

    /// Return whether the immediate attached successor manifest exists.
    ///
    /// This is a fast contiguous-history probe. It does not resolve the latest
    /// version and may return `false` if intermediate manifests have been
    /// removed. Callers that need a general freshness check should use
    /// [`Self::is_stale`].
    #[doc(hidden)]
    pub async fn has_successor_version(&self) -> Result<bool> {
        self.view().has_successor_version().await
    }

    /// Get the currently checked-out version details.
    ///
    /// This constructs a full [Version], including summary metadata derived
    /// from the loaded manifest fragments.
    pub fn version(&self) -> Version {
        self.view().version()
    }

    pub fn branch_location(&self) -> BranchLocation {
        self.view().branch_location()
    }

    pub fn tags(&self) -> Tags<'_> {
        self.view().tags()
    }

    pub fn branches(&self) -> Branches<'_> {
        self.view().branches()
    }

    /// Get the currently checked-out version id.
    ///
    /// This is a cheap accessor that reads the id directly from the loaded
    /// manifest without constructing the full [Version] summary.
    pub fn version_id(&self) -> u64 {
        self.view().version_id()
    }

    /// Get the schema of the dataset
    pub fn schema(&self) -> &Schema {
        self.view().schema()
    }

    /// Get the full manifest of the dataset version.
    pub fn manifest(&self) -> &Manifest {
        self.view().manifest()
    }

    pub fn manifest_location(&self) -> &ManifestLocation {
        self.view().manifest_location()
    }

    pub fn count_fragments(&self) -> usize {
        self.view().count_fragments()
    }

    pub fn fragments(&self) -> &Arc<Vec<Fragment>> {
        self.view().fragments()
    }

    /// Iterate over manifest fragments without allocating data readers.
    pub fn iter_fragments(&self) -> impl Iterator<Item = &Fragment> {
        self.view().iter_fragments()
    }

    /// Get readable fragments in manifest order. They share this snapshot.
    ///
    /// ```
    /// # use lance_table_runtime::{FragReadConfig, Table};
    /// # async fn example(table: &Table) -> lance_core::Result<()> {
    /// for fragment in table.get_fragments() {
    ///     let _reader = fragment.open(table.schema(), FragReadConfig::default()).await?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn get_fragments(&self) -> Vec<FileFragment> {
        let table = Arc::new(self.clone());
        self.iter_fragments()
            .map(|fragment| FileFragment::new(table.clone(), fragment.clone()))
            .collect()
    }

    /// Async counterpart to [`Self::get_fragments`].
    #[doc(hidden)]
    pub async fn load_file_fragments(&self) -> Result<Vec<FileFragment>> {
        let fragments = self.view().load_all_fragments().await?;
        let table = Arc::new(self.clone());
        Ok(fragments
            .iter()
            .map(|fragment| FileFragment::new(table.clone(), fragment.clone()))
            .collect())
    }

    /// Async counterpart to [`Self::get_fragment`].
    #[doc(hidden)]
    pub async fn load_file_fragment(&self, id: usize) -> Result<Option<FileFragment>> {
        let Some(fragment) = self.view().load_fragment(id as u64).await? else {
            return Ok(None);
        };
        Ok(Some(FileFragment::new(
            Arc::new(self.clone()),
            fragment.into_owned(),
        )))
    }

    /// Get a readable fragment by its persisted id.
    ///
    /// Returns `None` when the id is absent from this snapshot.
    pub fn get_fragment(&self, id: usize) -> Option<FileFragment> {
        let fragment = self.view().find_fragment(id as u64)?.clone();
        Some(FileFragment::new(Arc::new(self.clone()), fragment))
    }

    /// Count live rows in this snapshot.
    ///
    /// Persisted counts are used when available and trustworthy. Older
    /// fragments can require I/O to read file metadata and deletions.
    pub async fn count_rows(&self) -> Result<usize> {
        self.view().count_rows().await
    }

    /// Count deleted rows in this snapshot.
    pub async fn count_deleted_rows(&self) -> Result<usize> {
        self.view().count_deleted_rows().await
    }

    /// Ids of the fragments in this version.
    pub fn fragment_bitmap(&self) -> &Arc<RoaringBitmap> {
        self.view().fragment_bitmap()
    }

    /// Atomically reserve a branch name against an existing version.
    pub async fn reserve_branch(
        &self,
        branch: &str,
        version: impl Into<refs::Ref>,
    ) -> Result<BranchReservation> {
        self.view().reserve_branch(branch, version).await
    }

    /// Read the transaction file for this version of the dataset.
    ///
    /// If there was no transaction file written for this version of the dataset
    /// then this will return None.
    pub async fn read_transaction(&self) -> Result<Option<Transaction>> {
        self.view().read_transaction().await
    }

    /// Read the transaction (if any) and commit timestamp of a version of the
    /// dataset. `version` is a version number on this dataset's current branch.
    ///
    /// On the main branch, a stored manifest with a strong ETag can serve
    /// the held version directly. On a named branch, even the held version is
    /// resolved again. A manifest cached with that location's ETag can be reused.
    /// On a cache miss the manifest is read transiently. A lookup constructs no
    /// `Table`, decodes no `IndexSection`, and writes no session cache entries.
    ///
    /// The transaction is read from storage without using the session's
    /// transaction cache.
    ///
    /// Returns an error if the version does not exist (for example, if it has
    /// been cleaned up), its table UUID differs, or the branch was recreated.
    /// Without table UUIDs, earlier versions lack this replacement check.
    ///
    /// # Example
    ///
    /// ```
    /// # use lance_core::Result;
    /// # use lance_table_runtime::Table;
    /// # async fn example(dataset: &Table) -> Result<()> {
    /// let record = dataset.read_version_transaction(5).await?;
    /// let committed_at = record.timestamp;
    /// let operation = record.transaction.as_ref().map(|t| t.operation.name());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn read_version_transaction(&self, version: u64) -> Result<VersionTransaction> {
        self.view().read_version_transaction(version).await
    }

    /// Read the transaction file for this version of the dataset.
    ///
    /// If there was no transaction file written for this version of the dataset
    /// then this will return None.
    ///
    /// Does not populate the session caches; see
    /// [`Self::read_version_transaction`].
    ///
    /// # Example
    ///
    /// ```
    /// # use lance_core::Result;
    /// # use lance_table_runtime::Table;
    /// # async fn example(dataset: &Table) -> Result<()> {
    /// let transaction = dataset.read_transaction_by_version(5).await?;
    /// let operation = transaction.as_ref().map(|t| t.operation.name());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn read_transaction_by_version(&self, version: u64) -> Result<Option<Transaction>> {
        self.view().read_transaction_by_version(version).await
    }

    /// Audit retained transactions on this branch, newest first.
    ///
    /// The first page starts at the checked-out attached version. Pass the last
    /// version as the exclusive `before_version` on the same handle to resume.
    /// The bound cannot exceed the checked-out version plus one. Zero `limit`
    /// performs no I/O. Each page lists history anew, so cleanup can change
    /// later pages or cause a read error.
    ///
    /// Gaps are inclusive ranges of unlisted numbers below the bound through
    /// the last entry, extending to 1 only on a short page (including an empty
    /// page). They do not establish why a number is absent. Use this for audit,
    /// never for replay. Only requested transaction properties are returned.
    /// Missing or unreadable referenced records fail the page.
    ///
    /// ```no_run
    /// # use lance_core::Result;
    /// # use lance_table_runtime::Table;
    /// # async fn example(ds: &Table) -> Result<()> {
    /// let keys = ["job_id".to_owned()];
    /// let page = ds.transaction_history(10, None, &keys).await?;
    /// if let Some(last) = page.entries.last() {
    ///     let next = ds.transaction_history(10, Some(last.version), &keys).await?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn transaction_history(
        &self,
        limit: usize,
        before_version: Option<u64>,
        property_keys: &[String],
    ) -> Result<TransactionHistoryPage> {
        self.view()
            .transaction_history(limit, before_version, property_keys)
            .await
    }

    /// Read the transactions for up to the given number of versions, starting
    /// at the checked-out version and following its branch history backwards.
    pub async fn get_transactions(
        &self,
        recent_transactions: usize,
    ) -> Result<Vec<Option<Transaction>>> {
        self.view().get_transactions(recent_transactions).await
    }

    /// Get all versions, in ascending order.
    ///
    /// Every manifest in the history is read. Use [`Self::versions_with_options`] to
    /// read only a page, or [`Self::count_versions`] to avoid reading manifests at all.
    pub async fn versions(&self) -> Result<Vec<Version>> {
        self.versions_with_options(0, None, false).await
    }

    /// Get one page of versions in the current version history.
    ///
    /// Versions are ordered ascending by version, or descending when `descending`
    /// is true. `offset` is the number of versions to skip and `limit` is the
    /// maximum number to return, so `versions_with_options(0, None, false)` is the
    /// whole history. `None` means no limit, `Some(0)` returns an empty page without
    /// listing or reading any manifest, and an `offset` past the end of the history
    /// returns an empty page. Detached versions are never part of the history.
    ///
    /// Only the manifests in the returned page are read, concurrently within the
    /// store's effective IO window.
    ///
    /// With `descending` on a store whose listing is lexically ordered and whose
    /// manifests are V2 paths, listing stops after `offset + limit` manifest entries
    /// have been observed, so a page near the newest version does not enumerate the
    /// history. Every other case (ascending pages, V1 manifest paths, or a listing
    /// that is not lexically ordered) enumerates every manifest location before
    /// selecting the page. These are listing-entry bounds: a store may still
    /// materialize more keys, or issue more requests, than the entries it yields.
    pub async fn versions_with_options(
        &self,
        offset: usize,
        limit: Option<usize>,
        descending: bool,
    ) -> Result<Vec<Version>> {
        self.view()
            .versions_with_options(offset, limit, descending)
            .await
    }

    /// Read retained versions strictly below `before_version`, newest first.
    ///
    /// Pass the last version of a descending page on the same handle. Newer
    /// commits do not shift the next page. The boundary need not still exist.
    /// This is a numeric bound, not a snapshot or a token for another handle.
    /// Cleanup may remove versions or cause a read error during the call.
    ///
    /// To start at the checked-out snapshot, pass its version plus one.
    /// Registered snapshots take precedence over storage-only history.
    /// Only returned manifests are read. Each call starts a fresh listing and
    /// can revisit newer entries. V1 and unordered stores list the full history.
    /// `None` returns all matches. A zero limit performs no I/O.
    ///
    /// ```
    /// # use lance_table_runtime::Table;
    /// # async fn example(ds: &Table) -> lance_core::Result<()> {
    /// let first = ds.versions_before(ds.version().version + 1, Some(10)).await?;
    /// if let Some(last) = first.last() {
    ///     let next = ds.versions_before(last.version, Some(10)).await?;
    ///     assert!(next.iter().all(|v| v.version < last.version));
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn versions_before(
        &self,
        before_version: u64,
        limit: Option<usize>,
    ) -> Result<Vec<Version>> {
        self.view().versions_before(before_version, limit).await
    }

    /// Get the number of versions in the current version history.
    ///
    /// Unlike [`Self::versions`], this only enumerates manifest locations and does not read or
    /// deserialize every manifest.
    pub async fn count_versions(&self) -> Result<u64> {
        self.view().count_versions().await
    }

    /// List lightweight references to all attached versions in the current branch's history.
    ///
    /// Unlike [`Self::versions`], this only enumerates manifest locations and does not read or
    /// deserialize every manifest. The references are sorted by version in ascending order.
    /// Detached manifests are excluded; see [`Self::list_detached_manifests`].
    ///
    /// Use [`Self::latest_version_id`] instead when only the latest version is needed.
    pub async fn version_refs(&self) -> Result<Vec<VersionRef>> {
        self.view().version_refs().await
    }

    /// List all detached manifest locations.
    ///
    /// Detached manifests are versions that are not part of the main version history.
    /// They are created by `commit_detached` and can be used for staging changes.
    ///
    pub async fn list_detached_manifests(&self) -> Result<Vec<ManifestLocation>> {
        self.state.list_detached_manifests().await
    }

    /// Get the latest version of the dataset
    /// This is meant to be a fast path for checking if a dataset has changed. This is why
    /// we don't return the full version struct.
    pub async fn latest_version_id(&self) -> Result<u64> {
        self.state.latest_version_id().await
    }

    /// Resolve the object store for the primary dataset or an additional base.
    ///
    /// Pass `None` to get the primary dataset object store. Pass `Some(base_id)`
    /// when resolving a file whose metadata references an additional base.
    pub async fn storage(&self, base_id: Option<u32>) -> Result<Arc<Storage>> {
        self.view().storage(base_id).await
    }

    /// Clone this dataset with extra object store wrappers applied to all read stores.
    ///
    /// The returned dataset uses the wrappers for the already-open primary object
    /// store and appends the same wrappers to the dataset-level and base-specific
    /// object store params used when additional base stores are opened later.
    pub fn with_backend_wrappers(
        &self,
        wrappers: impl IntoIterator<Item = Arc<dyn BackendWrapper>>,
    ) -> Self {
        self.view().with_backend_wrappers(wrappers)
    }

    /// Returns the initial storage options without triggering any refresh.
    ///
    /// For the latest refreshed options, use [`Self::latest_storage_options`].
    pub fn initial_storage_options(&self) -> Option<&HashMap<String, String>> {
        self.state.initial_storage_options()
    }

    /// Returns the storage options provider used when opening this dataset, if any.
    pub fn storage_options_provider(
        &self,
    ) -> Option<Arc<dyn lance_io::storage::StorageOptionsProvider>> {
        self.state.storage_options_provider()
    }

    /// Returns the unified storage options accessor for this dataset, if any.
    ///
    /// The accessor handles both static and dynamic storage options with automatic
    /// caching and refresh. Use [`StorageOptionsAccessor::get_storage_options`] to
    /// get the latest options.
    pub fn storage_options_accessor(&self) -> Option<Arc<StorageOptionsAccessor>> {
        self.state.storage_options_accessor()
    }

    /// Returns the latest (possibly refreshed) storage options.
    ///
    /// If a dynamic storage options provider is configured, this will return
    /// the cached options if still valid, or fetch fresh options if expired.
    ///
    /// For the initial static options without refresh, use [`Self::initial_storage_options`].
    ///
    /// # Returns
    ///
    /// - `Ok(Some(options))` - Storage options are available (static or refreshed)
    /// - `Ok(None)` - No storage options were configured for this dataset
    /// - `Err(...)` - Error occurred while fetching/refreshing options from provider
    pub async fn latest_storage_options(&self) -> Result<Option<StorageOptions>> {
        self.state.latest_storage_options().await
    }

    pub fn data_dir(&self) -> Path {
        self.state.data_dir()
    }

    pub(crate) fn data_file_dir(&self, data_file: &DataFile) -> Result<Path> {
        self.view().data_file_dir_for_base(data_file.base_id)
    }

    pub fn indices_dir(&self) -> Path {
        self.state.indices_dir()
    }

    pub fn transactions_dir(&self) -> Path {
        self.state.transactions_dir()
    }

    pub fn deletions_dir(&self) -> Path {
        self.state.deletions_dir()
    }

    pub fn versions_dir(&self) -> Path {
        self.state.versions_dir()
    }

    /// Get the fully qualified URI for this snapshot.
    pub fn uri(&self) -> &str {
        &self.state.uri
    }

    /// The runtime parameters used to open the primary store.
    pub fn store_params(&self) -> Option<&StorageParams> {
        self.state.store_params.as_deref()
    }

    /// File reader defaults carried by this snapshot.
    pub fn file_reader_options(&self) -> Option<&FileReaderOptions> {
        self.state.file_reader_options.as_deref()
    }

    /// The commit handler used to resolve this table's manifests.
    pub fn commit_handler(&self) -> Arc<dyn CommitHandler> {
        self.state.commit_handler.clone()
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::record_batch;

    use super::*;
    use crate::write::InsertBuilder;

    #[tokio::test]
    async fn test_load_max_field_id_walks_files_once_per_snapshot() {
        let batch = record_batch!(("a", Int32, [1]), ("b", Int32, [2])).unwrap();
        let mut table = InsertBuilder::new("memory://")
            .execute(vec![batch])
            .await
            .unwrap();
        // Only tables without a stored maximum have to walk their files.
        assert!(!table.manifest.uses_non_reusable_field_ids());
        let cached = |table: &Table| table.state.snapshot.max_field_id.get().copied();
        assert_eq!(cached(&table), None);

        // Fragments share the answer with the table they came from.
        let fragment = table.get_fragment(0).unwrap();
        let view = fragment.table().view();
        assert_eq!(view.load_max_field_id().await.unwrap(), 1);
        assert_eq!(cached(&table), Some(1));

        // An edited manifest is walked by itself.
        let mut edited = table.manifest.as_ref().clone();
        Arc::make_mut(&mut edited.fragments)[0].files[0].fields = Arc::from([0, 5]);
        let edited = Arc::new(edited);
        let view = TableView::new(&table.state, &edited, &table.refs);
        assert_eq!(view.load_max_field_id().await.unwrap(), 5);
        assert_eq!(cached(&table), Some(1));

        // A new version starts over.
        let location = table.manifest_location().clone();
        table
            .state
            .set_manifest(&mut table.manifest, edited, location);
        assert_eq!(cached(&table), None);
        assert_eq!(table.view().load_max_field_id().await.unwrap(), 5);
    }
}
