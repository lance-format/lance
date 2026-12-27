// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::Arc,
};

use byteorder::{ByteOrder, LittleEndian};
use bytes::{Bytes, BytesMut};
use futures::TryStreamExt;
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder};
use lance_core::datatypes::parse_field_path;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{Error, Result, box_error};
use lance_file::version::ConcreteFileVersion;
use lance_io::storage::{
    Error as StorageError, GetOptions, ObjectMeta, Path, Result as StorageResult,
};
use lance_io::storage::{Storage, strong_etag};
use lance_io::traits::{ByteStream, Reader};
use lance_io::utils::{
    read_message, read_message_from_buf, read_metadata_offset, read_struct, read_struct_from_buf,
};
use lance_table::feature_flags::{CoveringContract, ensure_can_read_manifest};
use lance_table::format::column_manifest::top_level_owner_map;
use lance_table::format::{
    BasePath, ColumnManifest, ColumnManifestRef, IndexMetadata, MAGIC, Manifest, pb,
    populate_manifest_schema_dictionaries, storage_contract::check_manifest_storage_version,
};
use lance_table::io::column_manifest::{
    read_column_manifest_checked, resolve_column_manifest_path,
};
use lance_table::io::commit::{
    ManifestLocation, ManifestNamingScheme, ManifestSuffixRead, PrefetchedManifestTail,
    read_manifest_suffix,
};
use lance_table::io::manifest::read_manifest_root;
use lance_table::transaction::Transaction;
use prost::Message;
use sha2::{Digest, Sha256};

use crate::caches::{
    ColumnManifestKey, IndexMetadataKey, ManifestKey, ManifestTransactionKey, TransactionKey,
};
use crate::table::validate_history_manifest;
use crate::{Table, TableSession, TableState, TableStorage, TableView, VersionTransaction};

mod admitted_index_section;
pub mod loads;
mod tagged_manifest;
mod tagged_reader;
#[doc(hidden)]
pub use admitted_index_section::AdmittedIndexSection;
pub use admitted_index_section::read_admitted_manifest;
pub use tagged_manifest::{TaggedManifest, read_record_at};

// A manifest and its inline transaction proof must be admitted and evicted
// together. Otherwise a warm tag loses evidence available to a cold open.
struct TaggedManifestKey<'a>(ManifestKey<'a>);

struct CachedTaggedManifest {
    manifest: Arc<Manifest>,
    inline_digest: Option<blake3::Hash>,
}

impl DeepSizeOf for CachedTaggedManifest {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.manifest.deep_size_of_children(context)
    }
}

impl CacheKey for TaggedManifestKey<'_> {
    type ValueType = CachedTaggedManifest;

    fn key(&self) -> Cow<'_, str> {
        self.0.key()
    }

    fn type_name() -> &'static str {
        "CachedTaggedManifest"
    }

    fn schema() -> CacheKeySchema {
        ManifestKey::schema()
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        self.0.write_key(builder);
    }
}

pub fn decode_index_metadata(
    section: pb::IndexSection,
    manifest: &Manifest,
) -> Result<Vec<IndexMetadata>> {
    let contract = CoveringContract::of(manifest);
    section
        .indices
        .into_iter()
        .map(|proto| IndexMetadata::from_manifest_proto(proto, contract))
        .collect()
}

enum OrdinaryManifestRead<'a> {
    Storage,
    PrefetchedTail(PrefetchedManifestTail),
    SpillReader(&'a dyn Reader),
}

enum ManifestRead<'a> {
    Ordinary(OrdinaryManifestRead<'a>),
    Tagged(Option<&'a dyn Reader>),
    CatchUp {
        reader: &'a dyn Reader,
        prefetch_indices: bool,
    },
}

pub struct ManifestSections {
    pub manifest: Manifest,
    pub transaction: Option<Arc<Transaction>>,
    pub indices: Option<Arc<Vec<IndexMetadata>>>,
    tagged: Option<TaggedManifest>,
}

/// Resolve a registered base id to its storage and root path.
pub async fn group_base_location(
    base_paths: &HashMap<u32, BasePath>,
    base_id: u32,
) -> Result<(Arc<Storage>, Path)> {
    let base_path = base_paths.get(&base_id).ok_or_else(|| {
        Error::invalid_input(format!("column group references unknown base id {base_id}"))
    })?;
    let (store, path) = Storage::from_uri(&base_path.path).await?;
    Ok((store, path))
}

/// Resolve a column-group manifest reference to its storage and path.
///
/// A group may live on a registered base (its definition's `base_id`): its
/// object path is relative to that base's root, not the primary dataset
/// directory. The definition is authoritative for the base; a group without a
/// definition is refused instead of falling back to the root.
pub async fn group_manifest_location(
    storage: &Storage,
    base: &Path,
    manifest: &Manifest,
    reference: &ColumnManifestRef,
) -> Result<(Arc<Storage>, Path)> {
    match manifest.group_base_id(reference.group_id)? {
        Some(base_id) => {
            let (store, base_dir) = group_base_location(&manifest.base_paths, base_id).await?;
            let manifest_path =
                resolve_column_manifest_path(&base_dir, reference.manifest_path.as_str());
            Ok((store, manifest_path))
        }
        None => Ok((
            Arc::new(storage.clone()),
            resolve_column_manifest_path(base, reference.manifest_path.as_str()),
        )),
    }
}

/// Reassemble a root manifest with its immutable column-group manifests.
///
/// Group objects are content-addressed and immutable, so they are cached by
/// path in the session metadata cache and stay valid across table versions.
/// Each group object is resolved on its registered base through `storage`'s
/// authorized bindings, never through a bare URI store.
pub async fn reassemble_column_groups(
    storage: &TableStorage,
    manifest: Manifest,
) -> Result<Manifest> {
    if manifest.column_manifests.is_empty() {
        return Ok(manifest);
    }
    // Validate the definitions and references once, then resolve each group's
    // base from that map. Calling `group_base_id` per group re-validates every
    // definition on each iteration (O(G²) on a large grouped table).
    let definitions = manifest.effective_column_groups()?;
    let base_by_group: HashMap<u32, Option<u32>> = definitions
        .iter()
        .map(|definition| (definition.group_id, definition.base_id))
        .collect();
    let mut groups = Vec::with_capacity(manifest.column_manifests.len());
    for reference in &manifest.column_manifests {
        let base_id = base_by_group
            .get(&reference.group_id)
            .copied()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "column group {} is referenced without a column-group definition",
                    reference.group_id
                ))
            })?;
        let key = ColumnManifestKey {
            path: &reference.manifest_path,
            base_id,
        };
        let group = if let Some(cached) = storage.metadata_cache.get_with_key(&key).await {
            cached
        } else {
            let (store, path) = storage
                .group_manifest_location_for_base(&manifest, reference, base_id)
                .await?;
            let loaded = Arc::new(
                read_column_manifest_checked(
                    store.as_ref(),
                    &path,
                    &reference.manifest_path,
                    reference.manifest_size,
                )
                .await?,
            );
            storage
                .metadata_cache
                .insert_with_key(&key, loaded.clone())
                .await;
            loaded
        };
        groups.push(Arc::unwrap_or_clone(group));
    }
    let full = manifest.reassemble_column_groups(&groups)?;
    ensure_can_read_manifest(&full)?;
    Ok(full)
}

/// Read a manifest without populating the version-keyed manifest cache, but
/// still reassembling column groups (which are cached by immutable path).
pub async fn load_manifest_for_read(
    storage: &TableStorage,
    location: &ManifestLocation,
) -> Result<Manifest> {
    let manifest = read_manifest_root(&storage.storage, &location.path, location.size).await?;
    reassemble_column_groups(storage, manifest).await
}

/// Load the root manifest plus only the column groups serving `columns`.
///
/// Used by the projection-scoped view. The partial manifest is deliberately
/// never stored in the version-keyed manifest cache, so a later full open
/// cannot observe an incomplete fragment list.
pub async fn get_manifest_projected(
    storage: &TableStorage,
    location: &ManifestLocation,
    session: &TableSession,
    columns: &[String],
) -> Result<Arc<Manifest>> {
    // Read only the root here; `assemble_projected_manifest` loads just the
    // groups that intersect `columns`. Reassembling the full manifest first
    // would read every group and defeat projection-scoped open.
    let manifest = load_root_manifest(&storage.storage, location, &storage.uri, session).await?;
    Ok(Arc::new(
        assemble_projected_manifest(storage, manifest, columns).await?,
    ))
}

/// Read only the root manifest for a lazy dataset handle, deferring all group
/// loads to per-scan projections. This bypasses the version-keyed manifest
/// cache so the root-only snapshot cannot poison later full opens.
pub async fn load_root_manifest(
    storage: &Storage,
    location: &ManifestLocation,
    uri: &str,
    session: &TableSession,
) -> Result<Manifest> {
    let mut location = location.clone();
    Ok(Table::load_manifest_sections(
        storage,
        &mut location,
        uri,
        session,
        ManifestRead::Ordinary(OrdinaryManifestRead::Storage),
    )
    .await?
    .manifest)
}

async fn load_column_groups_for_fields(
    storage: &TableStorage,
    manifest: &Manifest,
    wanted: &HashSet<i32>,
) -> Result<Vec<ColumnManifest>> {
    // Pick the groups to load from the authoritative definitions; the
    // references carry no membership.
    let definitions = manifest.effective_column_groups()?;
    let base_by_group: HashMap<u32, Option<u32>> = definitions
        .iter()
        .map(|definition| (definition.group_id, definition.base_id))
        .collect();
    let selected: HashSet<u32> = definitions
        .into_iter()
        .filter(|definition| {
            definition
                .field_ids
                .iter()
                .any(|field| wanted.contains(field))
        })
        .map(|definition| definition.group_id)
        .collect();
    let mut groups = Vec::new();
    for reference in &manifest.column_manifests {
        if !selected.contains(&reference.group_id) {
            continue;
        }
        let base_id = base_by_group
            .get(&reference.group_id)
            .copied()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "column group {} is referenced without a column-group definition",
                    reference.group_id
                ))
            })?;
        let key = ColumnManifestKey {
            path: &reference.manifest_path,
            base_id,
        };
        let group = if let Some(cached) = storage.metadata_cache.get_with_key(&key).await {
            cached
        } else {
            let (store, path) = storage
                .group_manifest_location_for_base(manifest, reference, base_id)
                .await?;
            let loaded = Arc::new(
                read_column_manifest_checked(
                    store.as_ref(),
                    &path,
                    &reference.manifest_path,
                    reference.manifest_size,
                )
                .await?,
            );
            storage
                .metadata_cache
                .insert_with_key(&key, loaded.clone())
                .await;
            loaded
        };
        groups.push(Arc::unwrap_or_clone(group));
    }
    Ok(groups)
}

async fn assemble_projected_manifest(
    storage: &TableStorage,
    manifest: Manifest,
    columns: &[String],
) -> Result<Manifest> {
    ensure_can_read_manifest(&manifest)?;
    if manifest.column_manifests.is_empty() {
        return Ok(manifest);
    }

    let mut wanted = HashSet::new();
    // Column-group definitions list top-level field ids only, while a nested
    // projection path (for example `s.a`) resolves to a leaf field id. Map the
    // resolved field to its top-level owner before selecting groups or files.
    let mut owners: Option<HashMap<i32, i32>> = None;
    for column in columns {
        // A sharded root carries only the directory; fall back to the
        // assembled schema for the unsharded layout.
        let field_id = if let Some(field_id) = manifest.directory_field_id(column) {
            field_id
        } else {
            let path = parse_field_path(column).map_err(|error| {
                Error::invalid_input(format!(
                    "projection column '{column}' is not a valid field path: {error}"
                ))
            })?;
            let top_name = path.first().ok_or_else(|| {
                Error::invalid_input(format!(
                    "projection column '{column}' is not a top-level field of this dataset"
                ))
            })?;
            if let Some(field_id) = manifest.directory_field_id(top_name) {
                field_id
            } else {
                let field = manifest.schema.field(column).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "projection column '{column}' is not a top-level field of this dataset"
                    ))
                })?;
                let owners =
                    owners.get_or_insert_with(|| top_level_owner_map(&manifest.schema.fields));
                owners.get(&field.id).copied().ok_or_else(|| {
                    Error::invalid_input(format!(
                        "projection column '{column}' has no top-level schema field"
                    ))
                })?
            }
        };
        wanted.insert(field_id);
    }

    let groups = load_column_groups_for_fields(storage, &manifest, &wanted).await?;
    let partial = manifest.assemble_projected(&groups, &wanted)?;
    ensure_can_read_manifest(&partial)?;
    Ok(partial)
}

async fn collect_byte_stream(
    mut stream: impl futures::Stream<Item = StorageResult<Bytes>> + Unpin,
    size_hint: Option<u64>,
) -> StorageResult<Bytes> {
    let Some(first) = stream.try_next().await? else {
        return Ok(Bytes::new());
    };
    let Some(second) = stream.try_next().await? else {
        return Ok(first);
    };
    let mut buf = BytesMut::with_capacity(
        size_hint
            .and_then(|s| usize::try_from(s).ok())
            .unwrap_or(first.len() + second.len()),
    );
    buf.extend_from_slice(&first);
    buf.extend_from_slice(&second);
    while let Some(chunk) = stream.try_next().await? {
        buf.extend_from_slice(&chunk);
    }
    Ok(buf.freeze())
}

fn check_expected_manifest_size(
    path: &lance_io::storage::Path,
    expected_size: Option<u64>,
    actual_size: u64,
) -> Result<()> {
    if let Some(expected) = expected_size
        && actual_size != expected
    {
        return Err(Error::corrupt_file(
            path.clone(),
            format!(
                "manifest {} size {} does not match committed size {}",
                path, actual_size, expected
            ),
        ));
    }
    Ok(())
}

fn is_precondition_error(err: &Error) -> bool {
    match err {
        Error::RefConflict { .. } => true,
        Error::IO { source, .. } => source
            .downcast_ref::<StorageError>()
            .is_some_and(|e| matches!(e, StorageError::Precondition { .. })),
        _ => false,
    }
}

fn is_not_supported_error(err: &Error) -> bool {
    match err {
        Error::NotSupported { .. } => true,
        Error::IO { source, .. } => source
            .downcast_ref::<StorageError>()
            .is_some_and(|e| matches!(e, StorageError::NotSupported { .. })),
        _ => false,
    }
}

async fn read_consistent_manifest_from_offset(
    storage: &Storage,
    path: &lance_io::storage::Path,
    hint_offset: u64,
    expected_size: Option<u64>,
) -> Result<(ObjectMeta, std::ops::Range<u64>, Bytes, usize)> {
    let mut try_full = false;
    let first_attempt = storage
        .read_object_stream(
            path,
            GetOptions {
                range: Some(hint_offset..u64::MAX),
                ..Default::default()
            },
        )
        .await;
    let (meta, range, bytes) = match first_attempt {
        Ok((meta, range, stream)) => {
            let bytes = collect_byte_stream(stream, Some(range.end - range.start))
                .await
                .map_err(|err| match err {
                    StorageError::NotFound { path, source } => {
                        Error::dataset_not_found(path, source)
                    }
                    other => Error::io(format!("failed to read manifest {}: {}", path, other)),
                })?;
            (meta, range, bytes)
        }
        Err(StorageError::NotSupported { .. }) => {
            try_full = true;
            (
                ObjectMeta {
                    location: path.clone(),
                    last_modified: Default::default(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
                0..0,
                Bytes::new(),
            )
        }
        Err(StorageError::Generic { ref source, .. })
            if {
                let msg = source.to_string();
                msg.contains("416") || msg.contains("InvalidRange") || msg.contains("invalid range")
            } =>
        {
            try_full = true;
            (
                ObjectMeta {
                    location: path.clone(),
                    last_modified: Default::default(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
                0..0,
                Bytes::new(),
            )
        }
        Err(StorageError::NotFound { path, source }) => {
            return Err(Error::dataset_not_found(path, source));
        }
        Err(err) => {
            return Err(Error::io(format!(
                "failed to read manifest {}: {}",
                path, err
            )));
        }
    };

    if !try_full {
        check_expected_manifest_size(path, expected_size, meta.size)?;
        let size = usize::try_from(meta.size).map_err(|_| {
            Error::invalid_input(format!("manifest size {} exceeds usize::MAX", meta.size))
        })?;
        if size < 16 {
            return Err(Error::corrupt_file(
                path.clone(),
                format!("Invalid format: manifest is only {size} bytes (minimum 16)"),
            ));
        }
        if !bytes.ends_with(MAGIC) {
            return Err(Error::corrupt_file(
                path.clone(),
                format!("Invalid format: magic number does not match, manifest is {size} bytes"),
            ));
        }
        let offset = read_metadata_offset(&bytes)?;
        if offset > size.saturating_sub(20) {
            return Err(Error::corrupt_file(
                path.clone(),
                format!("invalid manifest offset {offset} for {size} bytes"),
            ));
        }
        if range.end == meta.size && (offset as u64) >= range.start {
            return Ok((meta, range, bytes, offset));
        }
    }

    let (meta, range, stream) = storage
        .read_object_stream(path, GetOptions::default())
        .await
        .map_err(|err| match err {
            StorageError::NotFound { path, source } => Error::dataset_not_found(path, source),
            other => Error::io(format!("failed to read manifest {}: {}", path, other)),
        })?;
    let bytes = collect_byte_stream(stream, Some(range.end - range.start))
        .await
        .map_err(|err| match err {
            StorageError::NotFound { path, source } => Error::dataset_not_found(path, source),
            other => Error::io(format!("failed to read manifest {}: {}", path, other)),
        })?;
    check_expected_manifest_size(path, expected_size, meta.size)?;
    let size = usize::try_from(meta.size).map_err(|_| {
        Error::invalid_input(format!("manifest size {} exceeds usize::MAX", meta.size))
    })?;
    if size < 16 {
        return Err(Error::corrupt_file(
            path.clone(),
            format!("Invalid format: manifest is only {size} bytes (minimum 16)"),
        ));
    }
    if !bytes.ends_with(MAGIC) {
        return Err(Error::corrupt_file(
            path.clone(),
            format!("Invalid format: magic number does not match, manifest is {size} bytes"),
        ));
    }
    let offset = read_metadata_offset(&bytes)?;
    if offset > size.saturating_sub(20) {
        return Err(Error::corrupt_file(
            path.clone(),
            format!("invalid manifest offset {offset} for {size} bytes"),
        ));
    }
    if range.start != 0 || range.end != meta.size || bytes.len() != size {
        return Err(Error::io(format!(
            "manifest full read for {} returned {} bytes for size {}",
            path,
            bytes.len(),
            size
        )));
    }
    Ok((meta, range, bytes, offset))
}

pub async fn read_index_section_conditional(
    storage: &Storage,
    manifest_location: &ManifestLocation,
    pos: usize,
) -> Result<Option<pb::IndexSection>> {
    read_section_conditional(storage, manifest_location, pos).await
}

async fn read_section_conditional<M: Message + Default>(
    storage: &Storage,
    manifest_location: &ManifestLocation,
    pos: usize,
) -> Result<Option<M>> {
    let (Some(size), Some(etag)) = (manifest_location.size, manifest_location.e_tag.as_deref())
    else {
        return Ok(None);
    };
    let size = usize::try_from(size)
        .map_err(|_| Error::invalid_input(format!("manifest size {size} exceeds usize::MAX")))?;
    let reader = tagged_reader::TaggedReader::conditional(storage, manifest_location, size, etag);
    match read_message::<M>(&reader, pos).await {
        Ok(section) => Ok(Some(section)),
        Err(ref err) if is_not_supported_error(err) => Ok(None),
        Err(ref err) if is_precondition_error(err) => Err(Error::RefConflict {
            message: format!(
                "manifest {} changed while reading a section",
                manifest_location.path
            ),
        }),
        Err(err) => Err(err),
    }
}

impl Table {
    /// Read and validate a manifest, prefetching sections available in its tail block.
    ///
    /// Column-group objects are reassembled on their registered bases through
    /// `storage`; callers that hold the table's authorized bindings should use
    /// [`Self::load_manifest_with_storage`], which this entry point delegates to.
    #[doc(hidden)]
    pub async fn load_manifest(
        storage: &TableStorage,
        manifest_location: &ManifestLocation,
        session: &TableSession,
    ) -> Result<Manifest> {
        Self::load_manifest_with_storage(storage, manifest_location, session).await
    }

    /// Read and validate a manifest through `storage`, reassembling its column
    /// groups on their authorized registered bases.
    #[doc(hidden)]
    pub async fn load_manifest_with_storage(
        storage: &TableStorage,
        manifest_location: &ManifestLocation,
        session: &TableSession,
    ) -> Result<Manifest> {
        let mut location = manifest_location.clone();
        let manifest = Self::load_manifest_sections(
            &storage.storage,
            &mut location,
            &storage.uri,
            session,
            ManifestRead::Ordinary(OrdinaryManifestRead::Storage),
        )
        .await?
        .manifest;
        reassemble_column_groups(storage, manifest).await
    }

    pub(crate) async fn load_manifest_from_reader(
        storage: &TableStorage,
        location: &ManifestLocation,
        reader: &dyn Reader,
        prefetch_indices: bool,
        session: &TableSession,
    ) -> Result<ManifestSections> {
        let mut location = location.clone();
        let ManifestSections {
            manifest,
            transaction,
            indices,
            tagged,
        } = Self::load_manifest_sections(
            &storage.storage,
            &mut location,
            &storage.uri,
            session,
            ManifestRead::CatchUp {
                reader,
                prefetch_indices,
            },
        )
        .await?;
        let manifest = reassemble_column_groups(storage, manifest).await?;
        Ok(ManifestSections {
            manifest,
            transaction,
            indices,
            tagged,
        })
    }

    pub(crate) async fn open_catch_up_snapshot(
        storage: &Storage,
        listed: &ManifestLocation,
        session: &TableSession,
    ) -> Result<(ManifestLocation, Box<dyn Reader>)> {
        let (meta, _, body) = storage
            .read_snapshot_stream(&listed.path, Default::default())
            .await?;
        let size = meta.size;
        let (location, expected_lfs_oid) =
            catch_up_snapshot_location(storage.scheme(), listed, meta)?;
        let reader = buffer_catch_up_snapshot(
            &location,
            size,
            storage.block_size(),
            body,
            session,
            expected_lfs_oid,
        )
        .await?;
        Ok((location, reader))
    }

    pub(crate) async fn load_tagged_manifest(
        storage: &TableStorage,
        location: &mut ManifestLocation,
        session: &TableSession,
    ) -> Result<(Arc<Manifest>, Option<TaggedManifest>)> {
        let store = storage.storage.as_ref();
        let uri = storage.uri.as_str();
        // Only entries populated by conditional reads prove that the bytes
        // belong to this physical object. A namespace may republish a version.
        let cache = location.e_tag.as_ref().map(|_| {
            session
                .metadata_cache()
                .for_dataset(uri)
                .with_key_prefix("tagged-manifest")
                .with_key_prefix(&store.store_prefix)
                .with_key_prefix(location.path.as_ref())
        });
        if let (Some(cache), Some(etag)) = (&cache, &location.e_tag) {
            let key = TaggedManifestKey(ManifestKey {
                version: location.version,
                e_tag: Some(etag.as_str()),
            });
            if let Some(cached) = cache.get_with_key(&key).await {
                ensure_can_read_manifest(&cached.manifest)?;
                let mut transaction = TaggedManifest::with_etag(&cached.manifest, etag);
                transaction.inline_digest = cached.inline_digest;
                return Ok((cached.manifest.clone(), Some(transaction)));
            }
        }
        let result =
            Self::load_manifest_sections(store, location, uri, session, ManifestRead::Tagged(None))
                .await;
        if let Err(Error::NotSupported { source, .. }) = &result
            && source.downcast_ref::<StorageError>().is_some()
            && location.e_tag.is_some()
        {
            // Some providers report an ETag but cannot condition their reads on it.
            location.e_tag = None;
            let sections = Self::load_manifest_sections(
                store,
                location,
                uri,
                session,
                ManifestRead::Tagged(None),
            )
            .await?;
            let manifest = reassemble_column_groups(storage, sections.manifest).await?;
            return Ok((Arc::new(manifest), sections.tagged));
        }
        let sections = result?;
        let manifest = Arc::new(reassemble_column_groups(storage, sections.manifest).await?);
        if let Some(cache) = cache {
            let key = TaggedManifestKey(ManifestKey {
                version: location.version,
                e_tag: location.e_tag.as_deref(),
            });
            let cached = CachedTaggedManifest {
                manifest: manifest.clone(),
                inline_digest: sections.tagged.as_ref().and_then(|tag| tag.inline_digest),
            };
            cache.insert_with_key(&key, Arc::new(cached)).await;
            session.record_cached_manifest_version(uri, location.version);
        }
        Ok((manifest, sections.tagged))
    }

    async fn load_manifest_sections(
        storage: &Storage,
        manifest_location: &mut ManifestLocation,
        uri: &str,
        session: &TableSession,
        read: ManifestRead<'_>,
    ) -> Result<ManifestSections> {
        let tagged = matches!(&read, ManifestRead::Tagged(_));
        let catch_up = matches!(&read, ManifestRead::CatchUp { .. });
        let (prefetched_tail, snapshot_reader, prefetch_indices) = match read {
            ManifestRead::Ordinary(OrdinaryManifestRead::Storage) => (None, None, true),
            ManifestRead::Ordinary(OrdinaryManifestRead::PrefetchedTail(tail)) => {
                (Some(tail), None, true)
            }
            ManifestRead::Ordinary(OrdinaryManifestRead::SpillReader(reader)) => {
                (None, Some(reader), true)
            }
            ManifestRead::Tagged(reader) => (None, reader, manifest_location.e_tag.is_some()),
            ManifestRead::CatchUp {
                reader,
                prefetch_indices,
            } => (None, Some(reader), prefetch_indices),
        };
        let mut storage_reader: Option<Box<dyn Reader>> = None;
        let expected_size = prefetched_tail.as_ref().and_then(|t| t.expected_size);
        let (mut manifest_size, mut last_block, from_prefetched_tail) = if let (
            Some(tail),
            Some(size),
            false,
            None,
        ) = (
            prefetched_tail,
            manifest_location.size,
            tagged,
            snapshot_reader,
        ) {
            let manifest_size = usize::try_from(size).map_err(|_| {
                Error::invalid_input(format!("manifest size {size} exceeds usize::MAX"))
            })?;
            if manifest_size < 16 {
                return Err(Error::corrupt_file(
                    manifest_location.path.clone(),
                    format!("Invalid format: manifest is only {manifest_size} bytes (minimum 16)"),
                ));
            }
            if !tail.bytes.ends_with(MAGIC) {
                return Err(Error::corrupt_file(
                    manifest_location.path.clone(),
                    format!(
                        "Invalid format: magic number does not match, manifest is {manifest_size} bytes"
                    ),
                ));
            }
            (manifest_size, tail.bytes, true)
        } else {
            let object_reader = if let Some(reader) = snapshot_reader {
                reader
            } else {
                let reader = if let Some(size) = manifest_location.size {
                    storage
                        .open_with_size_u64(&manifest_location.path, size)
                        .await
                } else {
                    storage.open(&manifest_location.path).await
                }
                .map_err(|e| match &e {
                    StorageError::NotFound { path: uri, .. } => {
                        Error::dataset_not_found(uri.clone(), box_error(e))
                    }
                    _ => e.into(),
                })?;
                storage_reader = Some(reader);
                storage_reader.as_deref().unwrap()
            };

            let manifest_size = object_reader.size_u64().await.map_err(|err| match err {
                StorageError::NotFound { path, source } => Error::dataset_not_found(path, source),
                _ => Error::io(format!(
                    "failed to read manifest {}: {}",
                    manifest_location.path, err
                )),
            })?;
            let manifest_size = usize::try_from(manifest_size).map_err(|_| {
                Error::invalid_input(format!("manifest size {manifest_size} exceeds usize::MAX"))
            })?;
            if manifest_size < 16 {
                if snapshot_reader.is_none() && manifest_location.size.is_some() {
                    manifest_location.size = None;
                    return Box::pin(Self::load_manifest_sections(
                        storage,
                        manifest_location,
                        uri,
                        session,
                        if tagged {
                            ManifestRead::Tagged(None)
                        } else {
                            ManifestRead::Ordinary(OrdinaryManifestRead::Storage)
                        },
                    ))
                    .await;
                }
                return Err(Error::corrupt_file(
                    manifest_location.path.clone(),
                    format!("Invalid format: manifest is only {manifest_size} bytes (minimum 16)"),
                ));
            }

            let conditional_reader;
            let tail_reader: &dyn Reader = if tagged && let Some(etag) = &manifest_location.e_tag {
                conditional_reader = tagged_reader::TaggedReader::conditional(
                    storage,
                    manifest_location,
                    manifest_size,
                    etag,
                );
                &conditional_reader
            } else {
                object_reader
            };
            // Always read the complete 16-byte footer, even with a smaller I/O hint.
            let tail_start = manifest_size.saturating_sub(tail_reader.block_size().max(16));
            let last_block = tail_reader
                .get_range_u64(tail_start as u64..manifest_size as u64)
                .await
                .map_err(|err| match err {
                    err @ StorageError::NotSupported { .. }
                        if tagged && manifest_location.e_tag.is_some() =>
                    {
                        Error::not_supported_source(box_error(err))
                    }
                    StorageError::Precondition { .. } if tagged => Error::RefConflict {
                        message: format!(
                            "manifest {} changed during tag checkout",
                            manifest_location.path
                        ),
                    },
                    StorageError::NotFound { path, source } => {
                        Error::dataset_not_found(path, source)
                    }
                    _ => Error::io(format!(
                        "failed to read manifest {}: {}",
                        manifest_location.path, err
                    )),
                })?;

            // A stale cached size yields a bogus footer offset. Detect it (the block
            // lacks the trailing magic) and retry with the true size, like
            // read_manifest. At the true size, the file itself is damaged.
            if !last_block.ends_with(MAGIC) {
                if snapshot_reader.is_none() && manifest_location.size.is_some() {
                    manifest_location.size = None;
                    return Box::pin(Self::load_manifest_sections(
                        storage,
                        manifest_location,
                        uri,
                        session,
                        if tagged {
                            ManifestRead::Tagged(None)
                        } else {
                            ManifestRead::Ordinary(OrdinaryManifestRead::Storage)
                        },
                    ))
                    .await;
                }
                return Err(Error::corrupt_file(
                    manifest_location.path.clone(),
                    format!(
                        "Invalid format: magic number does not match, manifest is {manifest_size} bytes"
                    ),
                ));
            }
            (manifest_size, last_block, false)
        };

        let mut offset = read_metadata_offset(&last_block)?;

        // If manifest is in the last block, we can decode directly from memory.
        if offset > manifest_size.saturating_sub(20) {
            return Err(Error::corrupt_file(
                manifest_location.path.clone(),
                format!("invalid manifest offset {offset} for {manifest_size} bytes"),
            ));
        }
        let mut manifest = if manifest_size - offset <= last_block.len() {
            let manifest_len = manifest_size - offset;
            let offset_in_block = last_block.len() - manifest_len;
            read_struct_from_buf::<pb::Manifest, Manifest>(&last_block.slice(offset_in_block..))
        } else if from_prefetched_tail {
            // Large manifest on the fused suffix-GET path: box the retry/fallback
            // future so the common small-manifest path does not inflate the caller's
            // async stack frame. Reads concurrently in chunks via
            // `TaggedReader::conditional_with_tail` + `read_struct` (preserving
            // `if_match`, parallel chunked reads, and `ChunkedBuf` decoding without
            // double-buffering). On `Precondition`, refresh once via suffix GET while
            // enforcing any committed `expected_size` from an external manifest store.
            // If ETag is absent or `if_match` is unsupported, re-read in a single
            // consistent GET and enforce `expected_size` + EOF/footer validation.
            Box::pin(async {
                let mut attempt = 0u8;
                loop {
                    if manifest_size - offset <= last_block.len() {
                        let manifest_len = manifest_size - offset;
                        let offset_in_block = last_block.len() - manifest_len;
                        let mut m: Manifest =
                            read_struct_from_buf(&last_block.slice(offset_in_block..))?;
                        m.detach_sparse_inline_row_ids(manifest_len);
                        break Ok(m);
                    }

                    let mut need_consistent_reread = manifest_location.e_tag.is_none();
                    if let Some(etag) = manifest_location.e_tag.clone() {
                        let reader = tagged_reader::TaggedReader::conditional_with_tail(
                            storage,
                            manifest_location,
                            manifest_size,
                            &etag,
                            last_block.clone(),
                        );
                        match read_struct::<pb::Manifest, Manifest>(&reader, offset).await {
                            Ok(mut m) => {
                                m.detach_sparse_inline_row_ids(manifest_size - offset);
                                break Ok(m);
                            }
                            Err(ref err) if is_precondition_error(err) && attempt == 0 => {
                                attempt += 1;
                                match read_manifest_suffix(storage, &manifest_location.path)
                                    .await?
                                {
                                    ManifestSuffixRead::Ok { meta, bytes } => {
                                        check_expected_manifest_size(
                                            &manifest_location.path,
                                            expected_size,
                                            meta.size,
                                        )?;
                                        let refreshed_size =
                                            usize::try_from(meta.size).map_err(|_| {
                                                Error::invalid_input(format!(
                                                    "manifest size {} exceeds usize::MAX",
                                                    meta.size
                                                ))
                                            })?;
                                        if refreshed_size < 16 {
                                            return Err(Error::corrupt_file(
                                                manifest_location.path.clone(),
                                                format!(
                                                    "Invalid format: manifest is only {refreshed_size} bytes (minimum 16)"
                                                ),
                                            ));
                                        }
                                        if !bytes.ends_with(MAGIC) {
                                            return Err(Error::corrupt_file(
                                                manifest_location.path.clone(),
                                                format!(
                                                    "Invalid format: magic number does not match, manifest is {refreshed_size} bytes"
                                                ),
                                            ));
                                        }
                                        let refreshed_offset = read_metadata_offset(&bytes)?;
                                        if refreshed_offset > refreshed_size.saturating_sub(20) {
                                            return Err(Error::corrupt_file(
                                                manifest_location.path.clone(),
                                                format!(
                                                    "invalid manifest offset {refreshed_offset} for {refreshed_size} bytes"
                                                ),
                                            ));
                                        }
                                        manifest_location.size = Some(meta.size);
                                        manifest_location.e_tag = meta.e_tag;
                                        manifest_size = refreshed_size;
                                        offset = refreshed_offset;
                                        last_block = bytes;
                                        continue;
                                    }
                                    ManifestSuffixRead::NotFound { path, source } => {
                                        return Err(Error::dataset_not_found(path, source));
                                    }
                                    ManifestSuffixRead::Fallback => {
                                        need_consistent_reread = true;
                                    }
                                }
                            }
                            Err(ref err) if is_precondition_error(err) => {
                                return Err(Error::RefConflict {
                                    message: format!(
                                        "manifest {} changed while reading",
                                        manifest_location.path
                                    ),
                                });
                            }
                            Err(ref err) if is_not_supported_error(err) => {
                                need_consistent_reread = true;
                            }
                            Err(err) => return Err(err),
                        }
                    }

                    debug_assert!(need_consistent_reread);
                    let (meta2, _range2, bytes2, offset2) = read_consistent_manifest_from_offset(
                        storage,
                        &manifest_location.path,
                        offset as u64,
                        expected_size,
                    )
                    .await?;
                    manifest_location.size = Some(meta2.size);
                    manifest_location.e_tag = meta2.e_tag;
                    manifest_size = usize::try_from(meta2.size).map_err(|_| {
                        Error::invalid_input(format!(
                            "manifest size {} exceeds usize::MAX",
                            meta2.size
                        ))
                    })?;
                    offset = offset2;
                    last_block = bytes2;
                    let manifest_len = manifest_size - offset;
                    let offset_in_block = last_block.len() - manifest_len;
                    let mut m: Manifest =
                        read_struct_from_buf(&last_block.slice(offset_in_block..))?;
                    m.detach_sparse_inline_row_ids(manifest_len);
                    break Ok(m);
                }
            })
            .await
        } else if tagged && manifest_location.e_tag.is_none() && snapshot_reader.is_none() {
            let frame = tagged_manifest::read_range(
                storage,
                manifest_location,
                offset as u64..manifest_size as u64,
                None,
            )
            .await?;
            if !frame.ends_with(MAGIC) || read_metadata_offset(&frame)? != offset {
                return Err(Error::RefConflict {
                    message: format!(
                        "manifest {} changed during tag checkout",
                        manifest_location.path
                    ),
                });
            }
            let mut manifest: Manifest = read_struct_from_buf(&frame)?;
            manifest.detach_sparse_inline_row_ids(manifest_size - offset);
            Ok(manifest)
        } else {
            let conditional_reader;
            let body_reader: &dyn Reader = if tagged && let Some(etag) = &manifest_location.e_tag {
                conditional_reader = tagged_reader::TaggedReader::conditional(
                    storage,
                    manifest_location,
                    manifest_size,
                    etag,
                );
                &conditional_reader
            } else if let Some(reader) = snapshot_reader {
                reader
            } else {
                storage_reader.as_deref().expect("storage_reader opened")
            };
            let mut manifest: Manifest = read_struct(body_reader, offset).await?;
            manifest.detach_sparse_inline_row_ids(manifest_size - offset);
            Ok(manifest)
        }?;

        // A zeroed length prefix decodes to an empty message without an error, which would
        // open as an empty dataset. Versions start at 1.
        if manifest.version == 0 {
            return Err(Error::corrupt_file(
                manifest_location.path.clone(),
                format!(
                    "Invalid format: manifest at offset {offset} of {manifest_size} bytes has version 0"
                ),
            ));
        }

        let tokenless = tagged && manifest_location.e_tag.is_none() && snapshot_reader.is_none();
        let has_dictionary = |manifest: &Manifest| {
            manifest.data_storage_format.version == ConcreteFileVersion::V1
                && manifest.schema.has_dictionary_types()
        };
        let load_dictionary_snapshot = async |loc: &mut ManifestLocation| {
            let snapshot =
                tagged_reader::dictionary_snapshot(storage, loc, session.spill_store()).await?;
            Box::pin(Self::load_manifest_sections(
                storage,
                loc,
                uri,
                session,
                ManifestRead::Tagged(Some(snapshot.as_ref())),
            ))
            .await
        };
        let load_ordinary_dictionary_snapshot = async |loc: &mut ManifestLocation| {
            let (meta, snapshot) =
                tagged_reader::dictionary_snapshot_with_meta(storage, loc, session.spill_store())
                    .await?;
            check_expected_manifest_size(&loc.path, expected_size, meta.size)?;
            loc.size = Some(meta.size);
            loc.e_tag = meta.e_tag;
            Box::pin(Self::load_manifest_sections(
                storage,
                loc,
                uri,
                session,
                ManifestRead::Ordinary(OrdinaryManifestRead::SpillReader(snapshot.as_ref())),
            ))
            .await
        };
        if tokenless && last_block.len() != manifest_size && has_dictionary(&manifest) {
            return load_dictionary_snapshot(manifest_location).await;
        }
        let mut dictionaries_populated = false;
        if from_prefetched_tail
            && has_dictionary(&manifest)
            && let Some(reloaded) = Box::pin(async {
                if last_block.len() == manifest_size {
                    let complete_reader = tagged_reader::TaggedReader::from_tail(
                        manifest_location,
                        last_block.clone(),
                    );
                    populate_manifest_schema_dictionaries(&mut manifest, &complete_reader).await?;
                    dictionaries_populated = true;
                    Ok(None)
                } else if let Some(etag) = manifest_location.e_tag.clone() {
                    let conditional_reader = tagged_reader::TaggedReader::conditional_with_tail(
                        storage,
                        manifest_location,
                        manifest_size,
                        &etag,
                        last_block.clone(),
                    );
                    match populate_manifest_schema_dictionaries(&mut manifest, &conditional_reader)
                        .await
                    {
                        Ok(()) => {
                            dictionaries_populated = true;
                            Ok(None)
                        }
                        Err(ref err) if is_precondition_error(err) => Err(Error::RefConflict {
                            message: format!(
                                "manifest {} changed while reading dictionary",
                                manifest_location.path
                            ),
                        }),
                        Err(ref err) if is_not_supported_error(err) => {
                            load_ordinary_dictionary_snapshot(manifest_location)
                                .await
                                .map(Some)
                        }
                        Err(err) => Err(err),
                    }
                } else {
                    load_ordinary_dictionary_snapshot(manifest_location)
                        .await
                        .map(Some)
                }
            })
            .await?
        {
            return Ok(reloaded);
        }
        let tagged_manifest = if tagged {
            Some(
                Box::pin(TaggedManifest::capture(
                    storage,
                    manifest_location,
                    &mut manifest,
                    manifest_size,
                    offset,
                    &mut last_block,
                    snapshot_reader,
                ))
                .await?,
            )
        } else {
            None
        };
        ensure_can_read_manifest(&manifest)?;
        check_manifest_storage_version(&mut manifest)?;

        // If indices were also in the last block, we can take the opportunity to
        // decode them now and cache them.
        let mut prefetched_indices: Option<Arc<Vec<IndexMetadata>>> = None;
        // The root index section is not a complete listing once any group may
        // own index metadata. Caching just the root here would make the later
        // `load_all_indices` cache hit miss every group-owned index. Only an
        // explicit `has_indices = Some(false)` proves a group is index-free;
        // `None` is treated conservatively.
        let group_may_own_indices = manifest
            .column_manifests
            .iter()
            .any(|reference| reference.has_indices != Some(false));
        if prefetch_indices
            && !group_may_own_indices
            && let Some(index_offset) = manifest.index_section
            && index_offset <= manifest_size
            && manifest_size - index_offset <= last_block.len()
        {
            let offset_in_block = last_block.len() - (manifest_size - index_offset);
            let section =
                read_message_from_buf::<pb::IndexSection>(&last_block.slice(offset_in_block..))?;
            // Cached unfiltered: this is the same cache the commit path reads
            // from, and an index this build cannot decode still has to survive
            // into the next manifest. Version filtering happens on the way out,
            // when a consumer chooses indices for a query.
            let indices = Arc::new(decode_index_metadata(section, &manifest)?);
            let metadata_key = IndexMetadataKey {
                version: manifest_location.version,
                store_identity: &storage.store_prefix,
                e_tag: manifest_location.e_tag.as_deref(),
            };
            if catch_up {
                prefetched_indices = Some(indices);
            } else if let (Some(_), Some(etag)) = (&tagged_manifest, &manifest_location.e_tag) {
                session.observe_index_metadata(&manifest, &indices);
                TaggedManifest::index_cache(
                    &session.index_cache().with_key_prefix(uri),
                    storage,
                    manifest_location,
                    etag,
                )
                .insert_with_key(&metadata_key, indices)
                .await;
            } else {
                session
                    .cache_index_metadata(uri, &metadata_key, &manifest, indices.clone())
                    .await;
                prefetched_indices = Some(indices);
            }
        }

        // Ordinary reads prefetch only when the location identifies a generation.
        // Catch-up and tagged reads can keep the transaction with their snapshot.
        let transaction_key = ManifestTransactionKey::new(storage, manifest_location);
        let mut transaction = None;
        if (catch_up || tagged_manifest.is_some() || transaction_key.is_some())
            && let Some(transaction_offset) = manifest.transaction_section
            && let Some(distance) = manifest_size.checked_sub(transaction_offset)
            && distance <= last_block.len()
        {
            let frame = &last_block[last_block.len() - distance..];
            if let Some((prefix, payload)) = frame.split_at_checked(4)
                && let Some(message_data) = payload.get(..LittleEndian::read_u32(prefix) as usize)
            {
                transaction = decode_inline_transaction(message_data, manifest_location.version)
                    .map(Arc::new);
            }
        }
        if !catch_up && let Some(transaction) = transaction.take() {
            let metadata_cache = session.metadata_cache().for_dataset(uri);
            if let Some(snapshot) = &tagged_manifest {
                let key = TransactionKey {
                    version: manifest_location.version,
                };
                snapshot
                    .transaction_cache(&metadata_cache, storage, manifest_location)
                    .insert_with_key(&key, transaction)
                    .await;
            } else if let Some(key) = transaction_key {
                metadata_cache.insert_with_key(&key, transaction).await;
            }
        }

        if has_dictionary(&manifest) && !dictionaries_populated {
            if tokenless {
                if last_block.len() != manifest_size {
                    return load_dictionary_snapshot(manifest_location).await;
                }
                let complete_reader =
                    tagged_reader::TaggedReader::from_tail(manifest_location, last_block);
                populate_manifest_schema_dictionaries(&mut manifest, &complete_reader).await?;
            } else if tagged && let Some(etag) = &manifest_location.e_tag {
                let conditional_reader = tagged_reader::TaggedReader::conditional(
                    storage,
                    manifest_location,
                    manifest_size,
                    etag,
                );
                populate_manifest_schema_dictionaries(&mut manifest, &conditional_reader).await?;
            } else if let Some(reader) = snapshot_reader {
                populate_manifest_schema_dictionaries(&mut manifest, reader).await?;
            } else {
                let reader = if let Some(reader) = storage_reader.as_deref() {
                    reader
                } else {
                    let opened = storage
                        .open_with_size_u64(&manifest_location.path, manifest_size as u64)
                        .await
                        .map_err(|e| match &e {
                            StorageError::NotFound { path: uri, .. } => {
                                Error::dataset_not_found(uri.clone(), box_error(e))
                            }
                            _ => e.into(),
                        })?;
                    storage_reader = Some(opened);
                    storage_reader.as_deref().unwrap()
                };
                populate_manifest_schema_dictionaries(&mut manifest, reader).await?;
            }
        }

        Ok(ManifestSections {
            manifest,
            transaction,
            indices: prefetched_indices,
            tagged: tagged_manifest,
        })
    }

    pub(crate) async fn get_manifest_with_tail(
        storage: &TableStorage,
        manifest_location: &mut ManifestLocation,
        session: &TableSession,
        prefetched_tail: Option<PrefetchedManifestTail>,
        on_manifest_open: fn(),
    ) -> Result<(Arc<Manifest>, Option<Arc<Vec<IndexMetadata>>>)> {
        let store = storage.storage.as_ref();
        let uri = storage.uri.as_str();
        // A version and path can be reused after a table is recreated. Only
        // share a load when resolution identified the physical generation.
        if !manifest_location.e_tag.as_deref().is_some_and(strong_etag) {
            return Self::load_and_cache_manifest(
                storage,
                manifest_location,
                session,
                prefetched_tail,
                on_manifest_open,
            )
            .await;
        }

        let mut location = manifest_location.clone();
        let loaded = session
            .manifest_loads
            .load(
                store,
                manifest_location,
                uri,
                prefetched_tail.as_ref(),
                || {
                    let prefetched_tail = prefetched_tail.clone();
                    async move {
                        let (manifest, indices) = Box::pin(Self::load_and_cache_manifest(
                            storage,
                            &mut location,
                            session,
                            prefetched_tail,
                            on_manifest_open,
                        ))
                        .await?;
                        Ok(loads::LoadedManifest {
                            location,
                            manifest,
                            indices,
                        })
                    }
                },
            )
            .await?;
        manifest_location.size = loaded.location.size;
        manifest_location.e_tag = loaded.location.e_tag;
        Ok((loaded.manifest, loaded.indices))
    }

    async fn load_and_cache_manifest(
        storage: &TableStorage,
        manifest_location: &mut ManifestLocation,
        session: &TableSession,
        prefetched_tail: Option<PrefetchedManifestTail>,
        on_manifest_open: fn(),
    ) -> Result<(Arc<Manifest>, Option<Arc<Vec<IndexMetadata>>>)> {
        let store = storage.storage.as_ref();
        let uri = storage.uri.as_str();
        let has_prefetched_tail = prefetched_tail.is_some();
        let read = ManifestRead::Ordinary(prefetched_tail.map_or(
            OrdinaryManifestRead::Storage,
            OrdinaryManifestRead::PrefetchedTail,
        ));
        let load = async |location: &mut ManifestLocation, session: &TableSession| {
            on_manifest_open();
            // A numbered V1 lookup returns only a path. For inline-only commits,
            // pin the generation from the response that actually supplied the bytes.
            if location.naming_scheme == ManifestNamingScheme::V1
                && location.size.is_none()
                && location.e_tag.is_none()
                && location.identity.is_none()
                && !has_prefetched_tail
            {
                let (range, bytes, etag) =
                    Box::pin(tagged_manifest::read_record_tail(store, location, None)).await?;
                let mut observed = location.clone();
                observed.size = Some(range.end);
                observed.e_tag = etag.filter(|tag| strong_etag(tag));
                let read = ManifestRead::Ordinary(OrdinaryManifestRead::PrefetchedTail(
                    PrefetchedManifestTail {
                        bytes,
                        expected_size: None,
                    },
                ));
                // Path-only V1 reads must not populate the shared transaction cache.
                let isolated = session.with_cache_identity(None);
                let sections = Box::pin(Self::load_manifest_sections(
                    store,
                    &mut observed,
                    uri,
                    &isolated,
                    read,
                ))
                .await?;
                // A manifest without a transaction still has the path-only V1
                // cache contract. Only inline commits need this generation.
                if sections.manifest.transaction_section.is_some()
                    && sections.manifest.transaction_file.is_none()
                    && (sections.manifest.branch.is_some()
                        || sections.manifest.table_uuid.is_none())
                    && observed.e_tag.as_deref().is_some_and(strong_etag)
                {
                    *location = observed;
                }
                return Ok(sections);
            }
            Self::load_manifest_sections(store, location, uri, session, read).await
        };
        if (session.require_manifest_etag || manifest_location.identity.is_some())
            && !manifest_location.e_tag.as_deref().is_some_and(strong_etag)
        {
            // Branch recreation and catalog re-registration can both reuse a version.
            // The shared manifest key does not include the registration identity.
            let isolated = session.with_cache_identity(None);
            let sections = load(manifest_location, &isolated).await?;
            let manifest = reassemble_column_groups(storage, sections.manifest).await?;
            return Ok((Arc::new(manifest), None));
        }
        if manifest_location.size.is_none() {
            let sections = load(manifest_location, session).await?;
            let manifest = reassemble_column_groups(storage, sections.manifest).await?;
            return Ok((Arc::new(manifest), sections.indices));
        }
        let metadata_cache = session.metadata_cache().for_dataset(uri);
        if !has_prefetched_tail {
            let manifest_key = ManifestKey {
                version: manifest_location.version,
                e_tag: manifest_location.e_tag.as_deref(),
            };
            if let Some(cached) = metadata_cache.get_with_key(&manifest_key).await {
                ensure_can_read_manifest(&cached)?;
                return Ok((cached, None));
            }
        }
        let sections = load(manifest_location, session).await?;
        let manifest = reassemble_column_groups(storage, sections.manifest).await?;
        let loaded = Arc::new(manifest);
        if manifest_location.size.is_some()
            && (!session.require_manifest_etag || manifest_location.e_tag.is_some())
        {
            let manifest_key = ManifestKey {
                version: manifest_location.version,
                e_tag: manifest_location.e_tag.as_deref(),
            };
            metadata_cache
                .insert_with_key(&manifest_key, loaded.clone())
                .await;
            session.record_cached_manifest_version(uri, manifest_location.version);
        }
        Ok((loaded, sections.indices))
    }

    /// Fetch the manifest for `manifest_location` from the session metadata
    /// cache, loading and caching it on a miss.
    #[doc(hidden)]
    pub async fn get_manifest(
        storage: &TableStorage,
        manifest_location: &ManifestLocation,
        session: &TableSession,
    ) -> Result<Arc<Manifest>> {
        let mut location = manifest_location.clone();
        Self::get_manifest_with_tail(storage, &mut location, session, None, || {})
            .await
            .map(|(manifest, _)| manifest)
    }

    /// Reassemble a projection from this root-only manifest.
    ///
    /// Used by the lazy dataset view: the root is already in memory, so this
    /// loads only the groups that intersect `columns`.
    pub async fn load_projected_manifest(&self, columns: &[String]) -> Result<Manifest> {
        let storage = self.state.to_storage();
        assemble_projected_manifest(&storage, (*self.manifest).clone(), columns).await
    }
}

fn same_transaction_snapshot(held: &Manifest, stored: &Manifest) -> bool {
    use lance_file::datatypes::Fields;

    // Legacy opens load dictionary values separately. The transaction tail
    // contains only field descriptors, so compare those without fetching data.
    if held.data_storage_format.version == ConcreteFileVersion::V1
        && held.schema.has_dictionary_types()
    {
        if Fields::from(&held.schema).0 != Fields::from(&stored.schema).0 {
            return false;
        }
        let mut header = held.clone();
        header.schema.fields = stored.schema.fields.clone();
        return crate::commit::same_read_snapshot(&header, stored);
    }
    crate::commit::same_read_snapshot(held, stored)
}

impl TableView<'_> {
    /// Read the transaction file for this version of the dataset.
    ///
    /// If there was no transaction file written for this version of the dataset
    /// then this will return None.
    pub async fn read_transaction(&self) -> Result<Option<Transaction>> {
        if let Some(snapshot) = self.state.selected_manifest(self.manifest) {
            // A tag pins this publication. A new backend may reuse its ETag.
            if !self.state.is_stored_manifest(self.manifest) {
                return Ok(Box::pin(self.read_held_record()).await?.transaction);
            }
            return Box::pin(snapshot.read_transaction(self.state, self.manifest.version)).await;
        }
        if let Some(snapshot) = self.state.catch_up_snapshot(self.manifest) {
            use crate::table::SnapshotTransaction;
            return match &snapshot.transaction {
                SnapshotTransaction::Loaded(tx) => Ok(Some((**tx).clone())),
                SnapshotTransaction::Inline { reader, position } => {
                    let tx: pb::Transaction = read_message(reader.as_ref(), *position).await?;
                    Transaction::try_from(tx).map(Some)
                }
                SnapshotTransaction::Sidecar(Some(file)) => {
                    self.state.read_transaction_file(file).await.map(Some)
                }
                SnapshotTransaction::Sidecar(None) => Ok(None),
            };
        }
        let state = self.state;
        if self.manifest_generation(&state.manifest_location).is_some()
            && let Some(key) = ManifestTransactionKey::new(&state.storage, &state.manifest_location)
            && let Some(transaction) = state.metadata_cache.get_with_key(&key).await
        {
            return Ok(Some((*transaction).clone()));
        }
        Ok(self
            .load_ordinary_transaction()
            .await?
            .map(Arc::unwrap_or_clone))
    }

    pub(crate) async fn load_ordinary_transaction(&self) -> Result<Option<Arc<Transaction>>> {
        let state = self.state;
        let (record, location) = self.read_transaction_record(self.manifest.version).await?;
        let transaction = record.transaction.map(Arc::new);
        // A numbered lookup on a named branch may have resolved a newer
        // publication of the same version. Cache using the location read.
        if let Some(transaction) = &transaction
            && let Some(location) = location
            && let Some(key) = ManifestTransactionKey::new(&state.storage, &location)
        {
            state
                .metadata_cache
                .insert_with_key(&key, transaction.clone())
                .await;
        }
        Ok(transaction)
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
    /// On a handle opened through a named-branch tag, numbered reads resolve
    /// the current version record in storage. The timestamp and transaction
    /// describe the same publication. Recreating the branch invalidates these reads.
    ///
    /// Returns an error if the version does not exist (for example, if it has
    /// been cleaned up), its table UUID differs, or the branch was recreated.
    /// Without table UUIDs, earlier versions lack this replacement check.
    ///
    pub async fn read_version_transaction(&self, version: u64) -> Result<VersionTransaction> {
        self.read_transaction_record(version)
            .await
            .map(|(record, _)| record)
    }

    async fn read_transaction_record(
        &self,
        version: u64,
    ) -> Result<(VersionTransaction, Option<Cow<'_, ManifestLocation>>)> {
        // Even the held version on a named branch may have been republished.
        let state = self.state;
        let tagged = state.selected_manifest(self.manifest).is_some();
        let held = !tagged && version == self.manifest.version && self.manifest.branch.is_none();
        let location = if held {
            Cow::Borrowed(&state.manifest_location)
        } else {
            self.ensure_branch_exists().await?;
            Cow::Owned(
                state
                    .commit_handler
                    .resolve_version_location(&state.base, version, &state.storage)
                    .await?,
            )
        };
        if location.version != version {
            return Err(Error::corrupt_file(
                location.path.clone(),
                format!("expected version {version}, resolved {}", location.version),
            ));
        }

        let cached = if held {
            (self.manifest_generation(&location).is_some()
                || (state.is_stored_manifest(self.manifest)
                    && self.manifest.transaction_section.is_none()))
            .then(|| self.manifest.clone())
        } else if !tagged
            && location.size.is_some()
            && location.e_tag.as_deref().is_some_and(strong_etag)
        {
            // The held snapshot may retain its original cache across a storage
            // change. A newly resolved version uses the current backend's scope.
            state
                .session
                .metadata_cache()
                .for_dataset(&state.uri)
                .get_with_key(&ManifestKey {
                    version,
                    e_tag: location.e_tag.as_deref(),
                })
                .await
        } else {
            None
        };

        if let Some(manifest) = cached
            && let Some(record) = self.read_cached_record(&manifest, &location).await?
        {
            if !held {
                self.ensure_branch_exists().await?;
            }
            return Ok((record, Some(location)));
        }

        // Without a usable validator, read the record and its manifest together.
        // A fresh response cannot populate a cache key from an earlier listing.
        let record = if held {
            self.read_held_record().await?
        } else {
            let record = read_record_at(state, &location, |manifest, _| {
                validate_history_manifest(self.manifest, &location, manifest)
            })
            .await?;
            self.ensure_branch_exists().await?;
            record
        };
        Ok((record, None))
    }

    async fn read_held_record(&self) -> Result<VersionTransaction> {
        let location = &self.state.manifest_location;
        let selected = self.state.selected_manifest(self.manifest);
        tagged_manifest::read_record_with_selection(
            self.state,
            location,
            selected,
            |manifest, _| {
                validate_history_manifest(self.manifest, location, manifest)?;
                if !same_transaction_snapshot(self.manifest, manifest) {
                    return Err(Error::RefConflict {
                        message: format!("manifest {} changed since it was opened", location.path),
                    });
                }
                Ok(())
            },
        )
        .await
    }

    async fn read_cached_record(
        &self,
        manifest: &Manifest,
        location: &ManifestLocation,
    ) -> Result<Option<VersionTransaction>> {
        validate_history_manifest(self.manifest, location, manifest)?;
        let transaction = if let Some(pos) = manifest.transaction_section {
            // Cached offsets are valid only in the generation that supplied them.
            let Some(tx) =
                read_section_conditional::<pb::Transaction>(&self.state.storage, location, pos)
                    .await?
            else {
                return Ok(None);
            };
            Some(Transaction::try_from(tx)?)
        } else {
            self.state
                .read_transaction_from_storage(manifest, location)
                .await?
        };
        Ok(Some(VersionTransaction {
            version: manifest.version,
            timestamp: manifest.timestamp(),
            transaction,
        }))
    }

    /// Read the transaction file for this version of the dataset.
    ///
    /// If there was no transaction file written for this version of the dataset
    /// then this will return None.
    ///
    /// Does not populate the session caches; see
    /// [`Self::read_version_transaction`].
    ///
    pub async fn read_transaction_by_version(&self, version: u64) -> Result<Option<Transaction>> {
        Ok(self.read_version_transaction(version).await?.transaction)
    }

    pub async fn get_transactions(
        &self,
        recent_transactions: usize,
    ) -> Result<Vec<Option<Transaction>>> {
        let mut transactions = vec![self.read_transaction().await?];
        // Keep the original table identity for every predecessor.
        for version in (1..self.manifest.version)
            .rev()
            .take(recent_transactions.saturating_sub(1))
        {
            match self.read_transaction_by_version(version).await {
                Ok(transaction) => transactions.push(transaction),
                Err(Error::DatasetNotFound { .. }) => break,
                Err(err) => return Err(err),
            }
        }

        Ok(transactions)
    }
}

impl TableState {
    /// Rebind a held snapshot to the new session, retaining its cached tagged
    /// transaction when the new metadata cache admits it.
    #[doc(hidden)]
    pub async fn reconfigure_session(
        &mut self,
        manifest: &Arc<Manifest>,
        session: Arc<TableSession>,
    ) {
        if Arc::ptr_eq(&self.session, &session) {
            return;
        }
        let session = self.session.preserve_storage_scope(session);
        if let Some(snapshot) = self.selected_manifest(manifest) {
            let key = TransactionKey {
                version: manifest.version,
            };
            let previous = snapshot.transaction_cache(
                &self.metadata_cache,
                &self.storage,
                &self.manifest_location,
            );
            if let Some(value) = previous.get_with_key(&key).await {
                let next = session.metadata_cache().for_dataset(&self.uri);
                snapshot
                    .transaction_cache(&next, &self.storage, &self.manifest_location)
                    .insert_with_key(&key, value)
                    .await;
            }
        }
        self.set_session(session);
    }

    /// Read the transaction recorded by `manifest` directly from storage,
    /// without consulting or populating any session cache.
    #[doc(hidden)]
    pub async fn read_transaction_from_storage(
        &self,
        manifest: &Manifest,
        manifest_location: &ManifestLocation,
    ) -> Result<Option<Transaction>> {
        // Prefer inline transaction from manifest when available
        if let Some(pos) = manifest.transaction_section {
            let reader = match manifest_location.size {
                Some(size) => {
                    self.storage
                        .open_with_size_u64(&manifest_location.path, size)
                        .await?
                }
                None => self.storage.open(&manifest_location.path).await?,
            };

            // A concurrent overwrite can leave the listed size too small; retry
            // once with the true size.
            let tx: pb::Transaction = match read_message(reader.as_ref(), pos).await {
                Err(e)
                    if manifest_location.size.is_some()
                        && e.to_string().contains("file size is too small") =>
                {
                    let reader = self.storage.open(&manifest_location.path).await?;
                    read_message(reader.as_ref(), pos).await?
                }
                other => other?,
            };
            Transaction::try_from(tx).map(Some)
        } else if let Some(path) = &manifest.transaction_file {
            // Fallback: read external transaction file if present
            self.read_transaction_file(path).await.map(Some)
        } else {
            Ok(None)
        }
    }

    async fn read_transaction_file(&self, file: &str) -> Result<Transaction> {
        let path = self.transactions_dir().join(file);
        let data = self.storage.read_object(&path).await?.bytes().await?;
        Transaction::try_from(pb::Transaction::decode(data)?)
    }
}

/// Decode an inline transaction section for opportunistic caching.
///
/// Returns `None` instead of failing when the transaction cannot be decoded:
/// the section may have been written by a newer version of Lance with an
/// operation type this version does not know, and that must not prevent
/// opening the dataset. Paths that need the transaction contents surface the
/// error at their call sites instead.
fn decode_inline_transaction(message_data: &[u8], version: u64) -> Option<Transaction> {
    match lance_table::format::pb::Transaction::decode(message_data)
        .map_err(Error::from)
        .and_then(Transaction::try_from)
    {
        Ok(transaction) => Some(transaction),
        Err(err) => {
            log::warn!(
                "Failed to decode the inline transaction of version {}; \
                 it may have been written by a newer version of Lance: {}",
                version,
                err
            );
            None
        }
    }
}

pub fn normalized_etag<'a>(scheme: &str, etag: &'a str) -> &'a str {
    // Azure Blob listings use a bare ETag while GET uses a quoted HTTP validator.
    if matches!(scheme, "az" | "abfss") {
        etag.strip_prefix('"')
            .and_then(|value| value.strip_suffix('"'))
            .unwrap_or(etag)
    } else {
        etag
    }
}

pub fn etags_match(scheme: &str, left: &str, right: &str) -> bool {
    normalized_etag(scheme, left) == normalized_etag(scheme, right)
}

fn catch_up_snapshot_location<'a>(
    scheme: &str,
    listed: &'a ManifestLocation,
    meta: ObjectMeta,
) -> Result<(ManifestLocation, Option<&'a str>)> {
    if listed.size.is_some_and(|size| size != meta.size) {
        return Err(snapshot_conflict(listed));
    }
    let expected = listed.e_tag.as_deref().filter(|etag| strong_etag(etag));
    let observed = meta.e_tag.as_deref().filter(|etag| strong_etag(etag));
    let mut expected_lfs_oid = None;
    let same_etag = match (expected, observed) {
        (Some(expected), Some(observed)) if etags_match(scheme, expected, observed) => true,
        // The Hub lists an LFS SHA-256 OID. Its download can report a Xet hash instead.
        (Some(expected), Some(_))
            if scheme == "hf"
                && expected.len() == 64
                && expected.bytes().all(|byte| byte.is_ascii_hexdigit()) =>
        {
            expected_lfs_oid = Some(expected);
            false
        }
        (Some(_), Some(_)) => return Err(snapshot_conflict(listed)),
        _ => false,
    };
    let mut location = listed.clone();
    location.size = Some(meta.size);
    if same_etag {
        location.e_tag = meta.e_tag;
    } else {
        location.e_tag = None;
        location.last_modified = None;
    }
    Ok((location, expected_lfs_oid))
}

async fn buffer_catch_up_snapshot(
    location: &ManifestLocation,
    size: u64,
    block_size: usize,
    body: ByteStream,
    session: &TableSession,
    expected_lfs_oid: Option<&str>,
) -> Result<Box<dyn Reader>> {
    usize::try_from(size)
        .map_err(|_| Error::invalid_input(format!("manifest size {size} exceeds usize::MAX")))?;
    let mut hasher = expected_lfs_oid.map(|_| Sha256::new());
    let body = body.inspect_ok(|chunk| {
        if let Some(hasher) = &mut hasher {
            hasher.update(chunk);
        }
    });
    let reader: Box<dyn Reader> = if size <= block_size.min(isize::MAX as usize) as u64 {
        let bytes = collect_byte_stream(body, Some(size)).await?;
        Box::new(tagged_reader::TaggedReader::from_tail(location, bytes))
    } else {
        tagged_reader::spill_snapshot(body, session.spill_store()).await?
    };
    if let Some((oid, digest)) = expected_lfs_oid.zip(hasher)
        && !oid.eq_ignore_ascii_case(&format!("{:x}", digest.finalize()))
    {
        return Err(snapshot_conflict(location));
    }
    Ok(reader)
}

fn snapshot_conflict(location: &ManifestLocation) -> Error {
    Error::commit_conflict_source(
        location.version,
        format!("manifest {} changed during commit catch-up", location.path).into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use futures::StreamExt;
    use lance_table::transaction::Operation;

    #[rstest::rstest]
    #[case::azure("az", "0x123", "\"0x123\"", 8, Ok(Some("\"0x123\"")))]
    #[case::adls("abfss", "0x123", "\"0x123\"", 8, Ok(Some("\"0x123\"")))]
    #[case::replaced("az", "0x123", "\"0x456\"", 8, Err(()))]
    #[case::different_size("az", "0x123", "\"0x123\"", 9, Err(()))]
    #[case::other_provider("s3", "0x123", "\"0x123\"", 8, Err(()))]
    #[case::weak("az", "W/\"0x123\"", "\"0x123\"", 8, Ok(None))]
    fn test_catch_up_snapshot_metadata(
        #[case] scheme: &str,
        #[case] listed_etag: &str,
        #[case] get_etag: &str,
        #[case] get_size: u64,
        #[case] expected_etag: std::result::Result<Option<&str>, ()>,
    ) {
        let mut listed =
            ManifestLocation::from_external_path(7, "table/_versions/7.manifest").unwrap();
        let modified = Utc::now();
        listed.size = Some(8);
        listed.e_tag = Some(listed_etag.to_owned());
        listed.last_modified = Some(modified);
        let fetched = ObjectMeta {
            location: listed.path.clone(),
            last_modified: modified,
            size: get_size,
            e_tag: Some(get_etag.to_owned()),
            version: None,
        };
        let result = catch_up_snapshot_location(scheme, &listed, fetched);
        match expected_etag {
            Ok(expected_etag) => {
                let (location, expected_lfs_oid) = result.unwrap();
                assert_eq!(location.e_tag.as_deref(), expected_etag);
                assert_eq!(location.size, Some(get_size));
                assert_eq!(location.last_modified, expected_etag.map(|_| modified));
                assert_eq!(expected_lfs_oid, None);
            }
            Err(()) => {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::CommitConflict { .. }));
                assert!(error.to_string().contains("changed during commit catch-up"));
            }
        }
    }

    #[tokio::test]
    async fn test_catch_up_snapshot_spills_above_maximum_buffer_size() {
        let table = crate::test_util::test_commit_table(4, 2).await;
        let mut location = table.manifest_location().clone();
        let size = isize::MAX as u64 + 1;
        location.size = Some(size);
        let body =
            futures::stream::iter([Ok(Bytes::from_static(b"a")), Ok(Bytes::from_static(b"b"))])
                .boxed();
        let reader = buffer_catch_up_snapshot(
            &location,
            size,
            usize::MAX,
            body,
            &table.state.session,
            None,
        )
        .await
        .unwrap();
        assert_eq!(reader.get_all().await.unwrap(), b"ab".as_slice());
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_catch_up_snapshot_verifies_lfs_oid(
        #[values(4, 64)] block_size: usize,
        #[values(false, true)] replaced: bool,
    ) {
        let table = crate::test_util::test_commit_table(4, 2).await;
        let mut location = table.manifest_location().clone();
        let oid = format!("{:x}", Sha256::digest(b"manifest"));
        let bytes = if replaced { b"maniFEST" } else { b"manifest" };
        let body = futures::stream::iter([
            Ok(Bytes::from_static(&bytes[..4])),
            Ok(Bytes::from_static(&bytes[4..])),
        ])
        .boxed();
        let size = bytes.len() as u64;
        location.size = Some(size);
        let result = buffer_catch_up_snapshot(
            &location,
            size,
            block_size,
            body,
            &table.state.session,
            Some(&oid),
        )
        .await;
        if replaced {
            assert!(matches!(result, Err(Error::CommitConflict { .. })));
        } else {
            assert_eq!(result.unwrap().get_all().await.unwrap(), bytes.as_slice());
        }
    }

    #[test]
    fn test_decode_inline_transaction_tolerates_unknown_operations() {
        // A transaction written by a newer version of Lance may carry an operation
        // this version cannot decode; prost surfaces it as a missing oneof. It
        // decodes as `Operation::Unknown` rather than failing.
        let unknown_operation = pb::Transaction {
            read_version: 1,
            uuid: "test".to_string(),
            ..Default::default()
        };
        let decoded = decode_inline_transaction(&unknown_operation.encode_to_vec(), 42).unwrap();
        assert!(matches!(decoded.operation, Operation::Unknown { .. }));

        // Corrupt bytes are likewise tolerated.
        assert!(decode_inline_transaction(&[0xff, 0xff, 0xff], 42).is_none());

        // A decodable transaction is returned.
        let known = pb::Transaction::try_from(&Transaction::new(
            1,
            Operation::Append { fragments: vec![] },
            None,
        ))
        .unwrap();
        let decoded = decode_inline_transaction(&known.encode_to_vec(), 42).unwrap();
        assert!(matches!(decoded.operation, Operation::Append { .. }));
    }
}
