// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Applying an operation to produce the next manifest.
//!
//! [`Transaction::build_manifest`] is the centre of this module and of the
//! transaction machinery generally: given the current manifest and index list, it
//! decides the new fragment list, the surviving indices and the next row id, then
//! assembles the manifest. Everything else in `super` exists to serve it -- the
//! operation vocabulary it matches on, the index rules it applies, the row version
//! metadata it stamps, the validation that runs before it.

use crate::feature_flags::{
    AUTO_CLEANUP_INTERVAL_KEY, FLAG_COVERED_INDEX_METADATA, FLAG_FRAGMENT_REUSE_INDEX,
    FLAG_INDEPENDENT_COVERING_FIELDS, FLAG_MANAGED_BLOBS, FLAG_NON_REUSABLE_FIELD_IDS,
    INDEX_MINOR_VERSIONS_KEY, ZONE_WRITE_SEEDS_CONFIG_PREFIX, ZONE_WRITE_SEEDS_VERSION_KEY,
    apply_feature_flags, apply_index_minor_versions, apply_index_object_metadata_flag,
    apply_local_fragment_alias_flag, apply_row_addr_index_feature_flag,
    apply_zone_write_seeds_version_config, enable_managed_blobs_for_new_table,
    ensure_can_read_manifest, ensure_can_write_manifest, inherit_sticky_feature_flags,
    managed_blobs_enabled, settings_with_prefix, validate_auto_cleanup_config,
    validate_non_reusable_field_id_flags, validate_written_auto_cleanup_interval,
    validate_zone_write_seeds_config,
};
use crate::format::clustering::{ChangedReferences, validate_clustering_of};

// The clustering object visits the last `build_manifest` performed, so a test
// can assert on the real commit path rather than on the accumulator alone.
#[cfg(test)]
thread_local! {
    static LAST_CLUSTERING_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn record_clustering_visits(visits: usize) {
    LAST_CLUSTERING_VISITS.with(|cell| cell.set(visits));
}
use crate::format::overlay::OverlayCoverage;
use crate::format::overlay::staleness::field_affects_index;
use crate::format::{
    DataFile, DataStorageFormat, Fragment, IndexMetadata, Manifest, ManifestBuildConfig, RowIdMeta,
    overlay::DataOverlayFile,
};
use crate::format::{
    apply_complete_clustering_definitions, refuse_key_fields_that_changed_identity,
};
use crate::io::{
    commit::CommitHandler,
    manifest::{read_manifest, read_manifest_indexes},
};
use crate::rowids::{read_row_ids, write_row_ids};
use crate::system_index::frag_reuse::metadata::{is_tagged, validate_flags};
use crate::system_index::frag_reuse::{FRAG_REUSE_INDEX_NAME, is_frag_reuse_index_entry};
use crate::system_index::is_system_index;
use crate::system_index::mem_wal::{
    CompactedSsTable, IndexCatchupProgress, MEM_WAL_INDEX_NAME, MemWalIndexDetails,
    check_mem_wal_dir_id, check_schema_change, load_mem_wal_for_dir, load_mem_wal_index_details,
    new_mem_wal_index_meta, update_mem_wal_index_compacted_sstables,
};
use crate::transaction::UpdateMode::{RewriteColumns, RewriteRows};
use crate::transaction::action::{ApplyError, refresh_reserved_key_positions};
use crate::transaction::logical::{
    FragmentChanges, ParentHeader, PreparedFragmentChanges, check_build_preconditions,
    contested_claimed_fragment_ids, resolve_row_id_and_migration,
};
use crate::transaction::prepare::{FragReuseUpdate, PreparedIndices};
use crate::transaction::row_version::{
    init_fresh_fragment_row_metadata, resolve_update_version_metadata,
};
use crate::transaction::update_map::apply_update_map;
use crate::transaction::validate::{
    check_field_decoding_unchanged, merge_fragment_physically_rewritten,
};
use crate::transaction::{
    CoverageIdentity, DataReplacementGroup, LogicalIndexSegments, Operation, ReadVersionState,
    RewriteGroup, Transaction, UpdatedFragmentOffsets,
};
use lance_core::datatypes::{
    LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, LANCE_UNENFORCED_PRIMARY_KEY,
    LANCE_UNENFORCED_PRIMARY_KEY_POSITION, Schema,
};
use lance_core::utils::parse::str_is_truthy;
use lance_core::{Error, Result};
use lance_file::version::{ConcreteFileVersion, warn_if_legacy_storage_version};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use roaring::RoaringBitmap;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use uuid::Uuid;

/// Table config key that opts a table into re-encoding its inline row id
/// sequences in the smallest wire form (`RowIdSequence::reencode`), clustered
/// deletions included as `Range` segments (`U64Segment::Ranges`). Set it to
/// `true` with `update_config`.
///
/// Manifests written afterwards re-encode the row ids of every fragment a
/// commit changes where that is smaller. That is the
/// existing wire format, so any version reads the result, but a reader without
/// the compact in-memory form handles thousands of segments per fragment
/// slowly. That is why it is opt-in rather than the default.
///
/// Setting the key back to `false` only stops further conversions. Fragments
/// already written as `Range` segments keep that encoding until something else
/// rewrites their row ids (compaction, for example), so coordinate reader
/// upgrades before enabling it.
pub const RANGE_SEGMENTS_CONFIG_KEY: &str = "lance.row_ids.range_segments";

fn range_segments_enabled(manifest: &Manifest) -> bool {
    manifest
        .config
        .get(RANGE_SEGMENTS_CONFIG_KEY)
        .is_some_and(|value| str_is_truthy(value))
}

/// Reject a Blob v2 field nested in a Map or FixedSizeList, which readers
/// cannot scan. A field `parent` already nested this way may stay, e.g. to be
/// dropped; `parent` is `None` when `manifest` defines a new table.
pub(super) fn check_blob_nesting(manifest: &Manifest, parent: Option<&Manifest>) -> Result<()> {
    check_blob_nesting_schemas(
        &manifest.schema,
        &manifest.data_storage_format,
        parent.map(|parent| (&parent.schema, &parent.data_storage_format)),
    )
}

/// Schema-and-storage-format variant of [`check_blob_nesting`] for callers
/// that validate a candidate schema without constructing a full [`Manifest`].
pub(super) fn check_blob_nesting_schemas(
    schema: &Schema,
    storage_format: &DataStorageFormat,
    parent: Option<(&Schema, &DataStorageFormat)>,
) -> Result<()> {
    let unsupported = |storage_format: &DataStorageFormat, field: &lance_core::datatypes::Field| {
        field.is_blob_v2()
            || matches!(
                storage_format.lance_file_format(),
                ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
            )
    };
    let already_nested: HashSet<i32> = parent
        .map(|(parent_schema, parent_format)| {
            parent_schema
                .nested_blob_fields()
                .filter(|prior| unsupported(parent_format, prior))
                .map(|prior| prior.id)
                .collect()
        })
        .unwrap_or_default();
    schema.check_blob_nesting(|field| {
        unsupported(storage_format, field) && !already_nested.contains(&field.id)
    })
}

fn changes_auto_cleanup_config(operation: &Operation) -> bool {
    let is_auto_cleanup_key = |key: &str| key.starts_with("lance.auto_cleanup.");
    match operation {
        Operation::Overwrite {
            config_upsert_values: Some(values),
            ..
        } => values.keys().any(|key| is_auto_cleanup_key(key)),
        Operation::UpdateConfig {
            config_updates: Some(update),
            ..
        } => {
            update.replace
                || update
                    .update_entries
                    .iter()
                    .any(|entry| is_auto_cleanup_key(&entry.key))
        }
        _ => false,
    }
}

fn writes_zone_write_seeds_version_config(operation: &Operation) -> bool {
    writes_config_key(operation, ZONE_WRITE_SEEDS_VERSION_KEY)
}

/// Whether `operation` itself writes or deletes config `key`.
fn writes_config_key(operation: &Operation, key: &str) -> bool {
    match operation {
        Operation::Overwrite {
            config_upsert_values: Some(values),
            ..
        } => values.contains_key(key),
        Operation::UpdateConfig {
            config_updates: Some(update),
            ..
        } => update.replace || update.update_entries.iter().any(|entry| entry.key == key),
        _ => false,
    }
}

/// Re-encode an inline row id sequence if a smaller wire form exists or if a
/// `Range` run spans a gap.
fn reencode_inline_row_ids(data: &[u8]) -> Result<Option<Vec<u8>>> {
    let sequence = read_row_ids(data)?;
    let encoded = write_row_ids(&sequence.reencode());
    // Smaller wins. So does breaking `Range` runs that a reader would fold
    // across a gap: the row id index then sees one interval covering every
    // piece in between, which cost one table 278 GB of merged map; on that
    // table the fragments concerned grew by 4 MB in all.
    Ok((encoded.len() < data.len() || sequence.range_runs_span_a_gap()).then_some(encoded))
}

/// Re-encode inline row id sequences in their smallest wire form when the
/// table has opted in, preserving cached encodings for untouched fragments.
///
/// Fragments that the previous manifest already re-encoded are left alone
/// (their inline bytes are the very same allocation), so a commit pays only
/// for the fragments it changed; enabling the key re-encodes every fragment
/// once.
pub(super) fn apply_range_segments(
    manifest: &mut Manifest,
    current_manifest: Option<&Manifest>,
) -> Result<()> {
    if !range_segments_enabled(manifest) {
        return Ok(());
    }
    let unchanged: HashMap<u64, *const u8> = current_manifest
        .filter(|current| range_segments_enabled(current))
        .map(|current| {
            current
                .fragments
                .iter()
                .filter_map(|fragment| match &fragment.row_id_meta {
                    Some(RowIdMeta::Inline(data)) => Some((fragment.id, data.as_ptr())),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();

    let mut rewrites = Vec::new();
    for (index, fragment) in manifest.fragments.iter().enumerate() {
        let Some(RowIdMeta::Inline(data)) = &fragment.row_id_meta else {
            continue;
        };
        if unchanged.get(&fragment.id) == Some(&data.as_ptr()) {
            continue;
        }
        if let Some(encoded) = reencode_inline_row_ids(&data[..])? {
            rewrites.push((index, encoded));
        }
    }
    if rewrites.is_empty() {
        return Ok(());
    }

    let mut carried = manifest.take_encoded_fragments();
    let fragments = Arc::make_mut(&mut manifest.fragments);
    for (index, encoded) in rewrites {
        fragments[index].row_id_meta = Some(RowIdMeta::Inline(encoded.into()));
        if let Some((cached, _)) = &mut carried {
            cached[index] = None;
        }
    }
    if let Some((cached, retained_bytes)) = carried {
        manifest.set_encoded_fragments(cached, retained_bytes);
    }
    Ok(())
}

/// Re-encode inline row id sequences in-place for newly prepared fragments
/// when `RANGE_SEGMENTS_CONFIG_KEY` is enabled.
pub(super) fn apply_range_segments_to_fragments(fragments: &mut [Fragment]) -> Result<()> {
    for fragment in fragments.iter_mut() {
        let Some(RowIdMeta::Inline(data)) = &fragment.row_id_meta else {
            continue;
        };
        if let Some(encoded) = reencode_inline_row_ids(&data[..])? {
            fragment.row_id_meta = Some(RowIdMeta::Inline(encoded.into()));
        }
    }
    Ok(())
}

/// Extract the parent header and watermarks needed for pure logical
/// preparation without scanning `manifest.fragments` in the common case.
///
/// Only falls back to `manifest.max_field_id()` when `max_allocated_field_id`
/// is unset AND the schema has a legacy Blob v1 field AND at least one
/// incoming fragment references a 2.2+ file that could trigger promotion.
fn parent_header_from_manifest<'a, 'b>(
    manifest: &'a Manifest,
    incoming_fragments: impl IntoIterator<Item = &'b Fragment>,
) -> ParentHeader<'a> {
    let field_high_water = match manifest.max_allocated_field_id {
        Some(id) => id,
        None => {
            let needs_promotion_watermark = manifest
                .schema
                .fields_pre_order()
                .any(|field| field.is_blob() && !field.is_blob_v2())
                && incoming_fragments
                    .into_iter()
                    .flat_map(|fragment| fragment.referenced_lance_files())
                    .any(|file| {
                        matches!(
                            file.file_version(),
                            Ok(ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3)
                        )
                    });
            if needs_promotion_watermark {
                manifest.max_field_id()
            } else {
                manifest.schema.max_field_id().unwrap_or(-1)
            }
        }
    };
    ParentHeader {
        version: manifest.version,
        schema: &manifest.schema,
        data_storage_format: &manifest.data_storage_format,
        fragment_count: manifest.fragments.len(),
        max_fragment_id: manifest.max_fragment_id(),
        next_row_id: manifest.next_row_id,
        field_high_water,
        uses_stable_row_ids: manifest.uses_stable_row_ids(),
        clustering: &manifest.clustering,
        max_clustering_id: manifest.max_clustering_id,
        range_segments_enabled: range_segments_enabled(manifest),
    }
}

/// Which finalization steps still need to run after operation preparation.
///
/// Feature-flag derivation always runs once inside `assemble_manifest` and
/// `finalize_manifest` via `feature_flags.rs`. Only blob-nesting, range-segment
/// re-encoding, and clustering-reference validation differ because pure
/// logical preparation (`prepare_append`) already executed them on the
/// operation's added fragments.
enum FinalizationScope {
    Full(ChangedReferences),
    Precomputed {
        max_fragment_id: Option<u64>,
        parent_promoted_blob: bool,
    },
}

/// Prepared inputs handed into the shared manifest finalization pipeline.
struct PreparedManifest {
    schema: Schema,
    final_fragments: Vec<Fragment>,
    final_indices: Vec<IndexMetadata>,
    reference_paths: HashMap<u32, crate::format::BasePath>,
    next_row_id: Option<u64>,
    new_version: u64,
    changed_fragment_ids: Option<Vec<u64>>,
    mem_wal_segments_before: Option<LogicalIndexSegments>,
    scope: FinalizationScope,
}

fn manifest_contains_fragment_id(fragments: &[Fragment], is_sorted: bool, id: u64) -> bool {
    if is_sorted {
        fragments.binary_search_by_key(&id, |f| f.id).is_ok()
    } else {
        fragments.iter().any(|f| f.id == id)
    }
}

/// Scoped parent-membership check for pre-reserved non-zero fragment IDs.
///
/// Uses O(log N) binary search on sorted manifests first and falls back to a
/// linear scan only for legacy unsorted manifests, avoiding full-parent
/// `RoaringBitmap` construction.
fn existing_fragment_ids_in_manifest(manifest: &Manifest, claimed_ids: &[u64]) -> RoaringBitmap {
    let mut existing = RoaringBitmap::new();
    if claimed_ids.is_empty() || manifest.fragments.is_empty() {
        return existing;
    }
    let fragments = manifest.fragments.as_slice();
    let is_sorted = fragments.is_sorted_by_key(|f| f.id);
    for &id in claimed_ids {
        let Ok(id_u32) = u32::try_from(id) else {
            continue;
        };
        if manifest_contains_fragment_id(fragments, is_sorted, id) {
            existing.insert(id_u32);
        }
    }
    existing
}

impl Transaction {
    fn set_fragment_id(fragment: &mut Fragment, new_id: u64) -> Result<()> {
        if new_id != fragment.id
            && let Some(deletion_file) = &fragment.deletion_file
            && deletion_file.uses_derived_path()
        {
            return Err(Error::invalid_input(format!(
                "Cannot assign fragment id {new_id} to fragment {} with derived deletion file {}; \
                 set DeletionFile.path or inline the deletion vector",
                fragment.id,
                crate::io::deletion::relative_deletion_file_path(fragment.id, deletion_file),
            )));
        }
        fragment.id = new_id;
        Ok(())
    }

    pub(super) fn assign_fragment_id(
        fragment: &mut Fragment,
        next_fragment_id: &mut u64,
    ) -> Result<()> {
        if fragment.id == 0 {
            Self::set_fragment_id(fragment, *next_fragment_id)?;
            *next_fragment_id += 1;
        }
        Ok(())
    }

    pub(super) fn fragments_with_ids<'a, T>(
        new_fragments: T,
        fragment_id: &'a mut u64,
    ) -> impl Iterator<Item = Result<Fragment>> + 'a
    where
        T: IntoIterator<Item = Fragment> + 'a,
    {
        new_fragments.into_iter().map(move |mut f| {
            Self::assign_fragment_id(&mut f, fragment_id)?;
            Ok(f)
        })
    }

    fn data_storage_format_from_files(
        fragments: &[Fragment],
        user_requested: Option<ConcreteFileVersion>,
    ) -> Result<DataStorageFormat> {
        // Mixed prewritten files cannot imply a default. An explicit default
        // takes precedence; finalization validates the referenced file versions.
        let version = match user_requested {
            Some(ConcreteFileVersion::V1) => {
                // Preserve legacy creation's homogeneous-file contract.
                if let Some(actual) = Fragment::try_infer_version(fragments)?
                    && actual != ConcreteFileVersion::V1
                {
                    return Err(Error::invalid_input(format!(
                        "User requested data storage version ({}) does not match version in data files ({actual})",
                        ConcreteFileVersion::V1
                    )));
                }
                Some(ConcreteFileVersion::V1)
            }
            Some(version) => Some(version),
            None => Fragment::try_infer_version(fragments)?,
        };
        Ok(version.map(DataStorageFormat::new).unwrap_or_default())
    }

    /// Refuse a restore when the target or the current version has a MemWAL.
    ///
    /// A restore rolls back the base table and the MemWAL index but not shard
    /// state (SSTables, WAL entries, MemTables), so the result matches no
    /// point in time. Returns [`Error::NotSupported`].
    async fn refuse_mem_wal_restore(
        storage: &Storage,
        commit_handler: &dyn CommitHandler,
        base_path: &Path,
        version: u64,
        target_indices: &[IndexMetadata],
        current_manifest: &Manifest,
    ) -> Result<()> {
        let has_mem_wal =
            |indices: &[IndexMetadata]| indices.iter().any(|idx| idx.name == MEM_WAL_INDEX_NAME);
        let holder = if has_mem_wal(target_indices) {
            Some("target")
        } else if current_manifest.index_section.is_some() {
            let location = commit_handler
                .resolve_version_location(base_path, current_manifest.version, storage)
                .await?;
            let current_indices =
                read_manifest_indexes(storage, &location, current_manifest).await?;
            has_mem_wal(&current_indices).then_some("current")
        } else {
            None
        };
        match holder {
            Some(holder) => Err(Error::not_supported(format!(
                "Cannot restore version {version}: the {holder} version (current is {}) has a \
                 MemWAL, and restore cannot roll back MemWAL shard state",
                current_manifest.version
            ))),
            None => Ok(()),
        }
    }

    pub async fn restore_old_manifest(
        storage: &Storage,
        commit_handler: &dyn CommitHandler,
        base_path: &Path,
        version: u64,
        config: &ManifestBuildConfig,
        tx_path: &str,
        current_manifest: &Manifest,
    ) -> Result<(Manifest, Vec<IndexMetadata>)> {
        let location = commit_handler
            .resolve_version_location(base_path, version, storage)
            .await?;
        let manifest = read_manifest(storage, &location.path, location.size).await?;
        ensure_can_read_manifest(&manifest)?;
        ensure_can_write_manifest(&manifest)?;
        let indices = read_manifest_indexes(storage, &location, &manifest).await?;
        Self::restore_loaded_manifest(
            storage,
            commit_handler,
            base_path,
            (manifest, indices),
            config,
            tx_path,
            current_manifest,
        )
        .await
    }

    /// Restore a manifest and its indices read together by the commit runtime.
    /// Consume that snapshot directly so a second lookup cannot change the source.
    #[doc(hidden)]
    pub async fn restore_loaded_manifest(
        storage: &Storage,
        commit_handler: &dyn CommitHandler,
        base_path: &Path,
        (mut manifest, indices): (Manifest, Vec<IndexMetadata>),
        config: &ManifestBuildConfig,
        tx_path: &str,
        current_manifest: &Manifest,
    ) -> Result<(Manifest, Vec<IndexMetadata>)> {
        let version = manifest.version;
        // Restore dispatches separately from the prepared build path, and it
        // has no use for a definitions list: ignoring one silently would lose
        // the caller's input.
        if config.clustering_definitions().is_some() {
            return Err(Error::invalid_input(
                "a complete clustering definitions list can only be committed with UpdateConfig",
            ));
        }
        // This read bypasses Dataset's feature gates. Refuse unsupported target
        // manifests before apply_feature_flags can clear their unknown bits and
        // republish the referenced files as legacy-compatible.
        ensure_can_read_manifest(&manifest)?;
        ensure_can_write_manifest(&manifest)?;
        if let Some(target) = manifest.table_uuid
            && current_manifest.table_uuid != Some(target)
        {
            return Err(Error::invalid_input(format!(
                "Cannot restore version {version} with table_uuid {target} into a table with table_uuid {:?}",
                current_manifest.table_uuid
            )));
        }
        manifest.set_timestamp(config.timestamp_nanos().unwrap_or(0));
        manifest.transaction_file = (!tx_path.is_empty()).then(|| tx_path.to_string());
        validate_flags(&manifest, &indices)?;
        Self::refuse_mem_wal_restore(
            storage,
            commit_handler,
            base_path,
            version,
            &indices,
            current_manifest,
        )
        .await?;
        manifest.max_fragment_id = manifest
            .max_fragment_id
            .max(current_manifest.max_fragment_id);
        if current_manifest.uses_non_reusable_field_ids() {
            // Before activation, different fields could share an ID across versions.
            // Keeping today's high-water mark cannot prevent restoring such a collision.
            let Some(restored_max_field_id) = manifest.max_allocated_field_id else {
                return Err(Error::invalid_input(format!(
                    "Cannot restore version {version}: non-reusable field IDs were activated after that version"
                )));
            };
            manifest.max_allocated_field_id =
                Some(restored_max_field_id.max(current_manifest.max_field_id()));
            manifest.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
        }
        // Row ids are a high-water mark like fragment ids: rewinding hands old ids to new rows.
        manifest.next_row_id = manifest.next_row_id.max(current_manifest.next_row_id);
        // So are clustering ids: rewinding would hand an old id to a new definition
        // while objects on other versions still mean the old one by it. The
        // definitions themselves are the target's: a restore brings back that
        // snapshot's definitions, specs, fragments and index segments as they
        // were. A detached restore can use a handle older than the target,
        // so neither counter alone necessarily covers the other's history.
        // Keep their maximum; a mark above every present definition is the
        // normal state after a restore and is never read as a selection.
        manifest.max_clustering_id = manifest
            .max_clustering_id
            .max(current_manifest.max_clustering_id);
        // A restore republishes objects that already existed, so their labels
        // are not new writes: an old label may outlive its definition and must
        // not make the restore fail.
        // Turning stable row ids off would revert `_rowid` to row addresses, whose
        // namespace overlaps the ids this table has already handed out.
        if current_manifest.uses_stable_row_ids() && !manifest.uses_stable_row_ids() {
            return Err(Error::invalid_input(format!(
                "Cannot restore version {version}: stable row ids were enabled \
                 after it, and turning them back off would let row addresses \
                 collide with ids this table has already used"
            )));
        }
        manifest.table_uuid = current_manifest.table_uuid;
        inherit_sticky_feature_flags(&mut manifest, current_manifest)?;
        Ok((manifest, indices))
    }

    /// Every non-system logical index, mapped to what determines its coverage.
    ///
    /// A logical index may be backed by several physical segments, so "did this
    /// index change" is a question about the whole set. Sorted by UUID so the
    /// two sides compare positionally.
    pub fn logical_index_segments(indices: &[IndexMetadata]) -> LogicalIndexSegments {
        let mut by_name: LogicalIndexSegments = BTreeMap::new();
        for idx in indices.iter().filter(|idx| !is_system_index(idx)) {
            by_name
                .entry(idx.name.clone())
                .or_default()
                .push(CoverageIdentity {
                    uuid: idx.uuid,
                    fragment_bitmap: idx.fragment_bitmap.clone(),
                });
        }
        for segments in by_name.values_mut() {
            segments.sort_unstable_by_key(|segment| segment.uuid);
        }
        by_name
    }

    /// Checks a `CreateIndex` writing the MemWAL index: a rewrite must keep the
    /// current `dir_id`; an initialization must find no MemWAL index.
    /// A concurrent projection may have removed a source since planning.
    fn check_mem_wal_create_index(
        schema: &Schema,
        indices: &[IndexMetadata],
        new_indices: &[IndexMetadata],
        removed_indices: &[IndexMetadata],
    ) -> Result<()> {
        let Some(new_mem_wal) = new_indices
            .iter()
            .find(|idx| idx.name == MEM_WAL_INDEX_NAME)
        else {
            return Ok(());
        };
        let details = load_mem_wal_index_details(new_mem_wal.clone())?;
        if removed_indices
            .iter()
            .any(|idx| idx.name == MEM_WAL_INDEX_NAME)
        {
            let current = load_mem_wal_for_dir(indices, &details.dir_id)?;
            if details.preserves_sharding(&current) {
                return Ok(());
            }
        } else if indices.iter().any(|idx| idx.name == MEM_WAL_INDEX_NAME) {
            return Err(Error::invalid_input(
                "MemWAL is already initialized on this dataset.",
            ));
        }
        details.check_sharding_sources(None, schema)
    }

    /// Apply MemWAL index-coverage rules once the final index list is known.
    ///
    /// Coverage records that a base-table index contains the rows a compaction
    /// copied in, and the WAL pod retires SSTables against it.
    ///
    /// It is derived, not reported. An index covering every fragment live at the
    /// transaction's read version holds every row compaction had copied in by
    /// then, so it is caught up to that version's `compacted_sstables`. That is
    /// the only proof available: nothing maps a generation to the fragments its
    /// rows landed in, so covering the table as the transaction read it is how
    /// an index shows it covered those rows. Fragments appended since are a
    /// later gap. Read-version progress counts only under the same `dir_id`.
    ///
    /// Deriving rather than transmitting means no claim can go stale between
    /// inspection and commit, the answer survives rebase (`read_version` is
    /// fixed for a transaction's life), and any operation can earn coverage --
    /// an ordinary reindex that fully covers no longer has to throw its work
    /// away and wait for a repair.
    ///
    /// Only meaningful once catch-up is required, where a missing entry means
    /// "not caught up" and the SSTables stay. A legacy table reads a missing
    /// entry as "fully caught up", so this leaves it untouched rather than
    /// making the table look more covered than it is.
    pub fn apply_mem_wal_index_coverage(
        final_indices: &mut [IndexMetadata],
        segments_before: &LogicalIndexSegments,
        read_version_state: Option<ReadVersionState<'_>>,
        new_version: u64,
    ) -> Result<()> {
        let Some(pos) = final_indices
            .iter()
            .position(|idx| idx.name == MEM_WAL_INDEX_NAME)
        else {
            // The system index went away with this transaction (MemWAL disable,
            // or an overwrite). There is no coverage left to maintain.
            return Ok(());
        };

        let details = load_mem_wal_index_details(final_indices[pos].clone())?;
        if !details.tracks_coverage() {
            return Ok(());
        }
        let read_details = read_version_state
            .map(|state| {
                state
                    .indices
                    .iter()
                    .find(|idx| idx.name == MEM_WAL_INDEX_NAME)
                    .cloned()
                    .map(load_mem_wal_index_details)
                    .transpose()
            })
            .transpose()?
            .flatten();
        Self::rederive_mem_wal_coverage(
            final_indices,
            pos,
            details,
            segments_before,
            read_version_state.map(|state| state.manifest),
            read_details,
            new_version,
        )
    }

    /// The rest of [`Self::apply_mem_wal_index_coverage`], given decoded MemWAL
    /// details that [track coverage](MemWalIndexDetails::tracks_coverage).
    /// Fails only encoding the rewritten details.
    pub(super) fn rederive_mem_wal_coverage(
        final_indices: &mut [IndexMetadata],
        pos: usize,
        mut details: MemWalIndexDetails,
        segments_before: &LogicalIndexSegments,
        read_manifest: Option<&Manifest>,
        read_details: Option<MemWalIndexDetails>,
        new_version: u64,
    ) -> Result<()> {
        let segments_after = Self::logical_index_segments(final_indices);
        let catchup_before = std::mem::take(&mut details.index_catchup);

        // Per shard: the committed generation, and the most the read version may
        // credit. Later generations landed in fragments no index here has seen;
        // capping at the committed value keeps a rolled-back read version from
        // retiring SSTables no live commit copied in.
        // A re-initialized MemWAL can reuse shard ids and generations.
        let read_details = read_details.filter(|read| read.dir_id == details.dir_id);
        let shards: Vec<(Uuid, u64, u64)> = details
            .compacted_sstables
            .iter()
            .map(|committed| {
                let at_read = read_details
                    .as_ref()
                    .and_then(|read| {
                        read.compacted_sstables
                            .iter()
                            .find(|s| s.shard_id == committed.shard_id)
                    })
                    .map_or(0, |s| s.generation);
                (
                    committed.shard_id,
                    committed.generation,
                    at_read.min(committed.generation),
                )
            })
            .collect();

        // Every fragment live when the transaction read the table. An index
        // spanning all of them holds every row compacted by then. An empty
        // table is trivially covered: every compacted row has been deleted.
        let read_fragments: Option<RoaringBitmap> = read_manifest.map(|manifest| {
            manifest
                .fragments
                .iter()
                .map(|fragment| fragment.id as u32)
                .collect()
        });

        let covers_read_version = |segments: &[CoverageIdentity]| -> bool {
            let Some(required) = read_fragments.as_ref() else {
                return false;
            };
            let mut covered = RoaringBitmap::new();
            for segment in segments {
                match segment.fragment_bitmap.as_ref() {
                    Some(bitmap) => covered |= bitmap,
                    // An unknown bitmap cannot be shown to cover anything.
                    None => return false,
                }
            }
            required.is_subset(&covered)
        };

        let mut rebuilt: Vec<IndexCatchupProgress> = Vec::new();
        for (name, after) in segments_after.iter() {
            // Compared by [`CoverageIdentity`], not segment UUID: an Update
            // that touches an indexed field prunes a segment's fragment bitmap
            // in place while keeping its UUID, so a UUID-only comparison would
            // carry a position forward that the index no longer earns.
            let unchanged = segments_before.get(name) == Some(after);
            let carried = unchanged
                .then(|| catchup_before.iter().find(|e| e.index_name == *name))
                .flatten();
            let proven = covers_read_version(after);

            if carried.is_none() && !proven {
                // Changed, and nothing shows the new index covers the read
                // version. No entry: a missing one reads as "not caught up".
                continue;
            }

            let generations = shards
                .iter()
                .map(|&(shard_id, committed, creditable)| {
                    let prior = carried
                        .and_then(|entry| entry.caught_up_generation_for_shard(&shard_id))
                        .unwrap_or(0);
                    let credited = if proven { creditable } else { 0 };
                    // Takes the better of what this commit proves and what an
                    // unchanged index already held, so a commit reading an older
                    // version does not lower a position it cannot re-prove. The
                    // clamp is the exception: a position above what this commit
                    // records as compacted describes rows no live commit copied
                    // in.
                    CompactedSsTable::new(shard_id, prior.max(credited).min(committed))
                })
                .collect::<Vec<_>>();
            if generations.iter().all(|g| g.generation == 0) {
                continue;
            }
            rebuilt.push(IndexCatchupProgress::new(name.clone(), generations));
        }
        rebuilt.sort_by(|a, b| a.index_name.cmp(&b.index_name));

        let mut before_sorted = catchup_before;
        before_sorted.sort_by(|a, b| a.index_name.cmp(&b.index_name));
        if rebuilt == before_sorted {
            return Ok(());
        }

        let dropped: Vec<&str> = before_sorted
            .iter()
            .map(|e| e.index_name.as_str())
            .filter(|name| !rebuilt.iter().any(|kept| kept.index_name == *name))
            .collect();
        if !dropped.is_empty() {
            // The first thing to check when SSTables stop becoming trimmable.
            log::info!(
                "MemWAL index catch-up invalidated at version {new_version} for {dropped:?}: \
                 these indices changed and no longer cover the version this commit read"
            );
        }

        details.index_catchup = rebuilt;
        final_indices[pos] = new_mem_wal_index_meta(new_version, details)?;
        Ok(())
    }

    /// Drop coverage for indices a post-`build_manifest` step narrowed.
    ///
    /// The derivation runs while the manifest is being built, but the index list
    /// is not final there: `migrate_indices` can recalculate a segment's
    /// fragment bitmap and keep its UUID, so an index can narrow after its
    /// position was decided. It reports which ones it touched rather than the
    /// caller re-snapshotting every bitmap to find out. Only ever removes.
    pub fn withdraw_coverage_invalidated_after_build(
        indices: &mut [IndexMetadata],
        changed: &[String],
        new_version: u64,
    ) -> Result<()> {
        if changed.is_empty() {
            return Ok(());
        }
        let Some(pos) = indices
            .iter()
            .position(|idx| idx.name == MEM_WAL_INDEX_NAME)
        else {
            return Ok(());
        };
        let mut details = load_mem_wal_index_details(indices[pos].clone())?;
        let before = details.index_catchup.len();
        details
            .index_catchup
            .retain(|entry| !changed.contains(&entry.index_name));
        if details.index_catchup.len() == before {
            return Ok(());
        }
        log::info!(
            "MemWAL index catch-up withdrawn at version {new_version} for {changed:?}: \
             these indices were recalculated after their coverage was derived"
        );
        indices[pos] = new_mem_wal_index_meta(new_version, details)?;
        Ok(())
    }

    /// Step one of a commit attempt: what the operation settles about the
    /// index list, computed against the manifest current at the attempt.
    ///
    /// Runs the tagged-table write gate (`system_index::frag_reuse::gate`)
    /// before anything is derived, keeps `current_indices` as the original
    /// list, and derives the prepared list: on an in-place column rewrite
    /// (an update with `fields_modified`, a merge swapping a column's data
    /// file, a data replacement that changes data) the coverage it invalidates
    /// is withdrawn along a tagged fragment reuse history or pruned by fragment
    /// id on any other table (`withdraw_in_place_rewrites`). Every other operation
    /// prepares the list unchanged; `Restore` never reaches the builder and
    /// restores its snapshot's list whole.
    ///
    /// `frag_reuse_ledger` is the decoded history of the current entry when
    /// the caller read it (the commit path decodes it once per attempt for
    /// the operations above); without it an inline history is decoded from
    /// the entry and an external one is refused, so a commit never guesses
    /// at the lineage. A history that does not decode is an error, never
    /// treated as "no lineage". `frag_reuse` is what the commit path settled
    /// about the entry itself.
    pub fn prepare_indices(
        &self,
        current_manifest: Option<&Manifest>,
        current_indices: Vec<IndexMetadata>,
        config: &ManifestBuildConfig,
        frag_reuse_ledger: Option<Arc<crate::system_index::frag_reuse::ledger::FragReuseLedger>>,
        frag_reuse: FragReuseUpdate,
    ) -> Result<PreparedIndices> {
        crate::system_index::frag_reuse::gate::classify(
            &self.operation,
            current_manifest,
            &current_indices,
            &frag_reuse,
            config.migration_next_row_id(),
        )?;
        let mut prepared = current_indices.clone();
        if let Some(manifest) = current_manifest {
            let rewrites = Self::rewritten_physical_columns(
                &self.operation,
                &manifest.schema,
                &manifest.fragments,
            );
            if !rewrites.is_empty() {
                // Old user indices can have unknown coverage. There is no safe
                // fragment bitmap to narrow when their indexed values change.
                for index in current_indices
                    .iter()
                    .filter(|index| index.fragment_bitmap.is_none() && !is_system_index(index))
                {
                    for (fragment, fields) in &rewrites {
                        if fields.iter().any(|field| {
                            i32::try_from(*field).is_ok_and(|field| {
                                field_affects_index(
                                    field,
                                    &index.dependency_fields(),
                                    &manifest.schema,
                                )
                            })
                        }) {
                            return Err(Error::invalid_input(format!(
                                "Cannot rewrite indexed columns in fragment {fragment}: index {} \
                                 (segment {}) has unknown fragment coverage. Migrate or rebuild \
                                 the index before rewriting its columns",
                                index.name, index.uuid
                            )));
                        }
                    }
                }
                let lineage =
                    crate::system_index::frag_reuse::lineage::TaggedLineage::from_indices_with_ledger(
                        &current_indices,
                        frag_reuse_ledger.clone(),
                    )?;
                let live = Self::live_fragment_bitmap(manifest);
                Self::withdraw_in_place_rewrites(
                    &mut prepared,
                    rewrites,
                    &manifest.schema,
                    &live,
                    lineage.as_ref(),
                );
            }
            // A deferred compaction leaves every covering segment's retired
            // provenance in place for the reader to translate through the
            // history. A segment whose type cannot do that would be left
            // addressing provenance it can never translate, so its coverage
            // of this compaction's sources is withdrawn in this same commit;
            // the commit layer, which can read the index details, decided
            // which segments those are.
            if let FragReuseUpdate::Rewrite(assembly) = &frag_reuse
                && !assembly.undeferrable_segments.is_empty()
            {
                let lineage =
                    crate::system_index::frag_reuse::lineage::TaggedLineage::from_indices_with_ledger(
                        &current_indices,
                        frag_reuse_ledger,
                    )?;
                let live = Self::live_fragment_bitmap(manifest);
                let rewritten: RoaringBitmap = self
                    .operation
                    .rewritten_source_fragments()
                    .filter_map(|id| u32::try_from(id).ok())
                    .collect();
                Self::withdraw_undeferrable_rewrite_coverage(
                    &mut prepared,
                    lineage.as_ref(),
                    &live,
                    &assembly.undeferrable_segments,
                    &rewritten,
                );
            }
        }
        Ok(PreparedIndices::new(
            current_manifest.map(|manifest| manifest.version),
            current_indices,
            prepared,
            frag_reuse,
        ))
    }

    /// The fragment ids `manifest` lists, as a bitmap.
    fn live_fragment_bitmap(manifest: &Manifest) -> RoaringBitmap {
        manifest
            .fragments
            .iter()
            .filter_map(|fragment| u32::try_from(fragment.id).ok())
            .collect()
    }

    /// Create a new manifest from the current manifest and the transaction.
    ///
    /// `current_manifest` should only be None if the dataset does not yet exist.
    pub fn build_manifest(
        &self,
        current_manifest: Option<&Manifest>,
        current_indices: Vec<IndexMetadata>,
        transaction_file_path: &str,
        config: &ManifestBuildConfig,
    ) -> Result<(Manifest, Vec<IndexMetadata>)> {
        self.build_manifest_with_read_version(
            current_manifest,
            current_indices,
            transaction_file_path,
            config,
            None,
        )
    }

    /// [`Self::build_manifest`] with the version this transaction read.
    ///
    /// Supplied by the commit path, which already materializes that version.
    /// `None` where there is none to read -- dataset creation and detached
    /// commits -- in which case no index can be shown to cover it and coverage
    /// is left as the invalidation rules put it.
    ///
    /// Prepares the index list itself with nothing settled about the
    /// fragment reuse entry and no history read, so it stays safe on its
    /// own: a tagged entry on a `Rewrite` or a `CreateIndex` touching a
    /// tagged entry is refused, an inline history is decoded from the entry
    /// and an external one is refused. The commit path prepares first
    /// (`prepare_indices`) and builds with `build_manifest_prepared`.
    pub fn build_manifest_with_read_version(
        &self,
        current_manifest: Option<&Manifest>,
        current_indices: Vec<IndexMetadata>,
        transaction_file_path: &str,
        config: &ManifestBuildConfig,
        read_version_state: Option<ReadVersionState<'_>>,
    ) -> Result<(Manifest, Vec<IndexMetadata>)> {
        let prepared = self.prepare_indices(
            current_manifest,
            current_indices,
            config,
            None,
            FragReuseUpdate::None,
        )?;
        self.build_manifest_prepared(
            current_manifest,
            prepared,
            transaction_file_path,
            config,
            read_version_state,
        )
    }

    /// Build the next manifest from a prepared index list
    /// (`prepare_indices`): the builder applies the operation to the
    /// prepared list and publishes only the final list; the original list
    /// is what MemWAL coverage is compared against. The prepared result must
    /// have been derived against `current_manifest`.
    pub fn build_manifest_prepared(
        &self,
        current_manifest: Option<&Manifest>,
        prepared: PreparedIndices,
        transaction_file_path: &str,
        config: &ManifestBuildConfig,
        read_version_state: Option<ReadVersionState<'_>>,
    ) -> Result<(Manifest, Vec<IndexMetadata>)> {
        self.build_manifest_prepared_or_apply_error(
            current_manifest,
            prepared,
            transaction_file_path,
            config,
            read_version_state,
        )?
        .map_err(Error::from)
    }

    /// [`Self::build_manifest_prepared`], keeping an action set's apply failure
    /// typed so the commit path can tell a rejection from other failures.
    ///
    /// The inner `Err` is an [`ApplyError`] from applying a
    /// [`Operation::CompositeOperation`]; any other failure is the outer `Err`.
    pub fn build_manifest_prepared_or_apply_error(
        &self,
        current_manifest: Option<&Manifest>,
        prepared: PreparedIndices,
        transaction_file_path: &str,
        config: &ManifestBuildConfig,
        read_version_state: Option<ReadVersionState<'_>>,
    ) -> Result<std::result::Result<(Manifest, Vec<IndexMetadata>), ApplyError>> {
        // Append against an existing manifest runs pure logical preparation
        // once (preconditions, write gate, claim checks, added fragment
        // normalization/carriers/blobs/range-segments, and clustering
        // validation) and then enters the shared manifest finalization
        // pipeline below.
        if matches!(self.operation, Operation::Append { .. })
            && let Some(current_manifest) = current_manifest
        {
            let prepared_manifest =
                self.prepare_fragment_changes_for_manifest(current_manifest, prepared, config)?;
            return Ok(Ok(self.finalize_manifest(
                Some(current_manifest),
                prepared_manifest,
                transaction_file_path,
                config,
                read_version_state,
            )?));
        }

        check_build_preconditions(
            &self.operation,
            current_manifest.map(|manifest| manifest.version),
            current_manifest,
            &prepared,
            config,
        )?;
        let (original_indices, mut final_indices, frag_reuse) = prepared.into_parts();
        if let Operation::CompositeOperation(composite_operation) = &self.operation {
            let current_manifest = current_manifest.ok_or_else(|| {
                Error::invalid_input(
                    "an action-based transaction describes a change to an existing dataset; \
                     it cannot create one",
                )
            })?;
            return Ok(self.build_manifest_from_actions(
                composite_operation,
                current_manifest,
                original_indices,
                transaction_file_path,
                config,
                read_version_state,
                &frag_reuse,
            ));
        }

        let mut next_row_id = resolve_row_id_and_migration(
            current_manifest.map(|m| (m.uses_stable_row_ids(), m.next_row_id)),
            &original_indices,
            &mut final_indices,
            config,
        )?;
        let mut reference_paths = match current_manifest {
            Some(m) => m.base_paths.clone(),
            None => HashMap::new(),
        };

        if let Operation::Overwrite {
            initial_bases: Some(initial_bases),
            ..
        } = &self.operation
        {
            if current_manifest.is_none() {
                // CREATE mode: registering base paths
                // Base IDs should have been assigned during write operation
                // Validate uniqueness and insert them into the manifest
                for base_path in initial_bases.iter() {
                    if reference_paths.contains_key(&base_path.id) {
                        return Err(Error::invalid_input(format!(
                            "Duplicate base path ID {} detected. Base path IDs must be unique.",
                            base_path.id
                        )));
                    }
                    reference_paths.insert(base_path.id, base_path.clone());
                }
            } else {
                // OVERWRITE mode with initial_bases should have been rejected by validation
                // This branch should never be reached
                return Err(Error::invalid_input(
                    "OVERWRITE mode cannot register new bases. This should have been caught by validation.",
                ));
            }
        }

        if let (
            Operation::Merge { schema, .. } | Operation::Project { schema, .. },
            Some(current),
        ) = (&self.operation, current_manifest)
        {
            check_schema_change(&original_indices, &current.schema, schema)?;
        }

        // Get the schema and the final fragment list
        let mut schema = match self.operation {
            Operation::Overwrite { ref schema, .. } => schema.clone(),
            Operation::Merge { ref schema, .. } => schema.clone(),
            Operation::Project { ref schema, .. } => schema.clone(),
            _ => {
                if let Some(current_manifest) = current_manifest {
                    current_manifest.schema.clone()
                } else {
                    return Err(Error::internal(
                        "Cannot create a new dataset without a schema".to_string(),
                    ));
                }
            }
        };

        // Fragment ids are a high water mark for the whole dataset history: an id
        // must never name two different sets of rows, or per-fragment state keyed
        // by id (caches, deletion files, row addresses) can be attributed to the
        // wrong rows.
        let mut fragment_id = current_manifest
            .and_then(|m| m.max_fragment_id())
            .map(|id| id + 1)
            .unwrap_or(0);
        let mut final_fragments = Vec::new();
        // Only the labels this operation introduces or changes; fragments and
        // segments carried over from the current manifest are already valid,
        // so metadata-only commits contribute nothing and do no per-object
        // clustering work.
        let mut changed_clustering_references = ChangedReferences::default();

        // The original list, as read from the current manifest and before
        // any preparation, so coverage can be compared against what each
        // logical index looked like going in. Only tables with a MemWAL
        // index maintain coverage, so every other commit -- and the segment
        // clones this costs -- pays nothing.
        let mem_wal_segments_before = original_indices
            .iter()
            .any(|idx| idx.name == MEM_WAL_INDEX_NAME)
            .then(|| Self::logical_index_segments(&original_indices));

        let maybe_existing_fragments =
            current_manifest
                .map(|m| m.fragments.as_ref())
                .ok_or_else(|| {
                    Error::internal(format!(
                        "No current manifest was provided while building manifest for operation {}",
                        self.operation.name()
                    ))
                });

        let new_version = current_manifest.map_or(1, |m| m.version + 1);

        match &self.operation {
            Operation::Clone { .. } => {
                return Err(Error::internal(
                    "Clone operation should not enter build_manifest.".to_string(),
                ));
            }
            Operation::Unknown { .. } => {
                return Err(Error::not_supported(format!(
                    "Transaction {} has an operation written by a newer version of Lance \
                     and cannot be committed by this version",
                    self.uuid
                )));
            }
            Operation::Append { .. } => {
                // Handled before the operation match by
                // `prepare_fragment_changes_for_manifest` + `finalize_manifest`
                // whenever `current_manifest` is `Some`; `current_manifest == None`
                // already returned an internal error when resolving `schema` above.
                return Err(Error::internal(format!(
                    "No current manifest was provided while building manifest for operation {}",
                    self.operation.name()
                )));
            }
            Operation::Delete {
                updated_fragments,
                deleted_fragment_ids,
                ..
            } => {
                // Remove the deleted fragments
                // Hash lookups keep this linear on tables with many fragments.
                let deleted_ids: HashSet<u64> = deleted_fragment_ids.iter().copied().collect();
                let updated_by_id: HashMap<u64, &Fragment> =
                    updated_fragments.iter().map(|f| (f.id, f)).collect();
                final_fragments.extend(maybe_existing_fragments?.clone());
                final_fragments.retain(|f| !deleted_ids.contains(&f.id));
                final_fragments.iter_mut().for_each(|f| {
                    if let Some(updated) = updated_by_id.get(&f.id) {
                        // The post-image was built at the transaction's read
                        // version. Only its deletion file is new; retain all
                        // other state from the current fragment when rebasing.
                        f.deletion_file = updated.deletion_file.clone();
                    }
                });
                Self::retain_relevant_indices(&mut final_indices, &schema, &final_fragments)
            }
            Operation::Update {
                removed_fragment_ids,
                updated_fragments,
                new_fragments,
                fields_modified,
                compacted_sstables,
                mem_wal_dir_id,
                fields_for_preserving_frag_bitmap,
                update_mode,
                updated_fragment_offsets,
                ..
            } => {
                // Extract existing fragments once for reuse
                let existing_fragments = maybe_existing_fragments?;

                // Apply updates to existing fragments
                // Hash lookups keep this linear on tables with many fragments.
                let removed_ids: HashSet<u64> = removed_fragment_ids.iter().copied().collect();
                let mut updated_by_id: HashMap<u64, &Fragment> =
                    HashMap::with_capacity(updated_fragments.len());
                for fragment in updated_fragments {
                    updated_by_id.entry(fragment.id).or_insert(fragment);
                }
                let live_field_ids = schema
                    .fields_pre_order()
                    .map(|field| field.id)
                    .collect::<HashSet<_>>();
                let off_map = updated_fragment_offsets
                    .as_ref()
                    .filter(|m| {
                        next_row_id.is_some()
                            && matches!(update_mode, Some(RewriteColumns))
                            && !m.0.is_empty()
                    })
                    .map(|m| &m.0);
                let mut existing_by_id =
                    HashMap::with_capacity(off_map.map_or(0, |m| m.len().min(updated_by_id.len())));
                let updated_frags: Vec<Fragment> = existing_fragments
                    .iter()
                    .filter_map(|f| {
                        if removed_ids.contains(&f.id) {
                            return None;
                        }
                        if let Some(&updated) = updated_by_id.get(&f.id) {
                            if off_map.is_some_and(|m| m.contains_key(&f.id)) {
                                existing_by_id.entry(f.id).or_insert(f);
                            }
                            let mut updated = updated.clone();
                            // Carry forward the fragment's current overlays (which
                            // may include ones added by a concurrent commit). An
                            // in-place column rewrite then tombstones the overlaid
                            // fields it rewrote, since the fresh base values
                            // supersede them.
                            updated.overlays = f.overlays.clone();
                            // The post-image describes the same fragment, so its
                            // clustering reference and generic metadata are the
                            // current fragment's, whatever the staged copy carried.
                            updated.clustering_id = f.clustering_id;
                            updated.metadata = f.metadata.clone();
                            // A concurrent Project may have pruned files from the
                            // current fragment after this post-image was staged.
                            // Spilled lineage fields are absent from the schema,
                            // but their carriers must survive just as in Project.
                            let spilled = updated.spilled_row_lineage_field_ids();
                            updated.files.retain(|file| {
                                file.fields.iter().any(|field_id| {
                                    live_field_ids.contains(field_id) || spilled.contains(field_id)
                                })
                            });
                            if matches!(update_mode, Some(RewriteColumns)) {
                                crate::format::overlay::tombstone_overlay_fields(
                                    &mut updated.overlays,
                                    fields_modified,
                                );
                            }
                            Some(updated)
                        } else {
                            Some(f.clone())
                        }
                    })
                    .collect();

                final_fragments.extend(updated_frags);

                if let Some(off_map) = off_map {
                    for fragment in final_fragments.iter_mut() {
                        let Some(bitmap) = off_map.get(&fragment.id) else {
                            continue;
                        };
                        // Defense-in-depth: only stamp fragments that were actually
                        // rewritten. validate_operation enforces this invariant before
                        // build_manifest is called; this guard catches any path that
                        // bypasses validation.
                        if !updated_by_id.contains_key(&fragment.id) {
                            continue;
                        }
                        if bitmap.is_empty() {
                            continue;
                        }
                        let current = existing_by_id.get(&fragment.id).copied();
                        // Use committed lineage instead of the staged version stamps.
                        if let Some(committed) = current {
                            fragment.last_updated_at_version_meta =
                                committed.last_updated_at_version_meta.clone();
                        }
                        let max_allowed = current.and_then(|f| f.physical_rows).unwrap_or(1 << 24);
                        if bitmap.len() as usize > max_allowed {
                            return Err(Error::invalid_input(format!(
                                "updatedFragmentOffsets cardinality {} exceeds fragment {} limit {}",
                                bitmap.len(),
                                fragment.id,
                                max_allowed
                            )));
                        }
                        if let Some(max_off) = bitmap.max()
                            && max_off as usize >= max_allowed
                        {
                            return Err(Error::invalid_input(format!(
                                "updatedFragmentOffsets max offset {} exceeds fragment {} limit {}",
                                max_off, fragment.id, max_allowed
                            )));
                        }
                        let offsets: Vec<usize> = bitmap.iter().map(|o| o as usize).collect();
                        crate::rowids::version::refresh_row_latest_update_meta_for_partial_frag_rewrite_cols(
                            fragment,
                            &offsets,
                            new_version,
                            crate::rowids::version::DEFAULT_ROW_VERSION,
                            config.spilled_row_lineage(),
                        )?;
                    }
                }

                // The fragments whose indexed fields were rewritten were
                // withdrawn from their indices by `prepare_indices`.

                let mut new_fragments =
                    Self::fragments_with_ids(new_fragments.clone(), &mut fragment_id)
                        .collect::<Result<Vec<_>>>()?;
                // New fragments were staged against the same pre-Project schema.
                for fragment in &mut new_fragments {
                    let spilled = fragment.spilled_row_lineage_field_ids();
                    fragment.files.retain(|file| {
                        file.fields.iter().any(|field_id| {
                            live_field_ids.contains(field_id) || spilled.contains(field_id)
                        })
                    });
                }

                // Pure update fragments only have row ids on every row before new row ids are assigned.
                let pure_updated_frag_ids =
                    if config.use_stable_row_ids() && *update_mode == Some(RewriteRows) {
                        Self::collect_pure_rewrite_row_update_frags_ids(&new_fragments)?
                    } else {
                        Vec::new()
                    };

                if let Some(next_row_id) = &mut next_row_id {
                    resolve_update_version_metadata(
                        existing_fragments,
                        new_fragments.as_mut_slice(),
                        new_version,
                        config.spilled_row_lineage(),
                        next_row_id,
                    )?;
                }

                if !pure_updated_frag_ids.is_empty() {
                    // collect all the original frag ids that contains the updated rows
                    let original_fragment_ids: Vec<u64> = removed_fragment_ids
                        .iter()
                        .chain(updated_fragments.iter().map(|f| &f.id))
                        .copied()
                        .collect();

                    // The original fragments that carried an overlay: their moved rows may have a
                    // stale index entry (see `register_pure_rewrite_rows_update_frags_in_indices`).
                    // Reuse the hash lookups built above instead of scanning
                    // `original_fragment_ids` per fragment.
                    let original_overlaid_frags: HashMap<u32, &Fragment> = existing_fragments
                        .iter()
                        .filter(|f| {
                            (removed_ids.contains(&f.id) || updated_by_id.contains_key(&f.id))
                                && !f.overlays.is_empty()
                        })
                        .map(|f| (f.id as u32, f))
                        .collect();

                    Self::register_pure_rewrite_rows_update_frags_in_indices(
                        &mut final_indices,
                        &pure_updated_frag_ids,
                        &original_fragment_ids,
                        fields_for_preserving_frag_bitmap,
                        &original_overlaid_frags,
                        &schema,
                    )?;
                }
                // Identify fragments that were updated or newly created in this update
                let mut target_ids: HashSet<u64> = HashSet::new();
                target_ids.extend(new_fragments.iter().map(|f| f.id));
                for fragment in &new_fragments {
                    changed_clustering_references.fragment(fragment);
                }
                final_fragments.extend(new_fragments);
                Self::retain_relevant_indices(&mut final_indices, &schema, &final_fragments);

                // Checked even without progress: only a compaction's last chunk
                // records any, and earlier chunks must be refused too.
                if let Some(dir_id) = mem_wal_dir_id {
                    check_mem_wal_dir_id(&final_indices, dir_id)?;
                }
                if !compacted_sstables.is_empty() {
                    if mem_wal_dir_id.is_none() {
                        return Err(Error::invalid_input(
                            "an Update recording MemWAL compaction progress must name \
                             the MemWAL it belongs to (mem_wal_dir_id)",
                        ));
                    }
                    update_mem_wal_index_compacted_sstables(
                        &mut final_indices,
                        new_version,
                        compacted_sstables.clone(),
                    )?;
                }
            }
            Operation::Overwrite { fragments, .. } => {
                // Every fragment in an overwrite is newly written, so all of them
                // take fresh ids regardless of the id they arrive with. Fragments
                // carried over from the dataset being replaced are rejected by
                // `validate_operation`, which is what makes ignoring the incoming
                // id safe here.
                let mut new_fragments = fragments.clone();
                for fragment in new_fragments.iter_mut() {
                    Self::set_fragment_id(fragment, fragment_id)?;
                    fragment_id += 1;
                }
                if let Some(next_row_id) = &mut next_row_id {
                    init_fresh_fragment_row_metadata(next_row_id, &mut new_fragments, new_version)?;
                }
                for fragment in &new_fragments {
                    changed_clustering_references.fragment(fragment);
                }
                final_fragments.extend(new_fragments);
                final_indices = Vec::new();
            }
            Operation::Rewrite {
                groups,
                rewritten_indices,
                frag_reuse_index,
            } => {
                final_fragments.extend(maybe_existing_fragments?.clone());
                let current_version = current_manifest.map(|m| m.version).unwrap_or_default();
                Self::handle_rewrite_fragments(
                    &mut final_fragments,
                    groups,
                    &mut fragment_id,
                    current_version,
                    next_row_id.as_ref(),
                    &mut changed_clustering_references,
                )?;

                // Groups covered by the stable-partition transitions
                // redistribute rows across their destinations, so index
                // bitmaps must not follow them: the retired source ids stay
                // in the bitmaps as provenance and the tagged fragment reuse
                // entry records the row-level translation. Only the
                // order-preserving groups take part in bitmap maintenance
                // below.
                let assembly = match &frag_reuse {
                    FragReuseUpdate::Rewrite(assembly) => Some(assembly.as_ref()),
                    _ => None,
                };
                let ordered_groups = Self::ordered_rewrite_groups(
                    groups,
                    assembly.map(|assembly| &assembly.reordered_sources),
                )?;

                if next_row_id.is_some() {
                    // We can re-use indices, but need to rewrite the fragment bitmaps.
                    //
                    // An address-domain index the commit path remapped eagerly (no FRI,
                    // no deferral) is already fully migrated here: its uuid, files and
                    // bitmap were rewritten in place by `handle_rewrite_indices`, below,
                    // exactly as a non-stable-row-id rewrite migrates one. The per-index
                    // loop that follows must not touch those again, so it skips any index
                    // whose uuid is one `handle_rewrite_indices` just produced.
                    let remapped_new_ids: HashSet<Uuid> =
                        rewritten_indices.iter().map(|idx| idx.new_id).collect();
                    if !rewritten_indices.is_empty() {
                        Self::handle_rewrite_indices(
                            &mut final_indices,
                            rewritten_indices,
                            &ordered_groups,
                        )?;
                    }
                    let deferred_remap = frag_reuse_index.is_some() || assembly.is_some();
                    for index in final_indices.iter_mut() {
                        // Its bitmap is lineage, not coverage, and a straddling
                        // group would fail the recalculation.
                        if is_frag_reuse_index_entry(index)
                            || remapped_new_ids.contains(&index.uuid)
                        {
                            continue;
                        }
                        // The files still hold the source addresses. Readers can derive
                        // the new coverage from the FRI for as long as it is retained.
                        if deferred_remap && index.results_are_row_addrs() {
                            continue;
                        }
                        let can_follow_stable_row_ids = index.can_follow_stable_row_ids();
                        if let Some(fragment_bitmap) = &mut index.fragment_bitmap {
                            *fragment_bitmap = if !can_follow_stable_row_ids {
                                // Stable row ids survive a rewrite, so a row-id-domain index
                                // can simply follow its data to the new fragments. An
                                // address-domain index this commit did not remap above
                                // cannot. Neither can a plugin whose identifier domain is
                                // unknown: its stored addresses may point into fragments the
                                // rewrite dropped. Claiming coverage of the new fragments
                                // would make it answer queries with addresses that no longer
                                // resolve, so drop the rewritten fragments from its coverage
                                // instead and let the scanner fall back to a full scan for
                                // them.
                                Self::drop_rewritten_fragments(fragment_bitmap, &ordered_groups)
                            } else {
                                Self::recalculate_fragment_bitmap(fragment_bitmap, &ordered_groups)?
                            };
                        }
                    }
                } else {
                    Self::handle_rewrite_indices(
                        &mut final_indices,
                        rewritten_indices,
                        &ordered_groups,
                    )?;
                }

                // A full compaction materializes a fragment's overlays into fresh
                // base data. Any index older than one of those overlays was built on
                // the pre-overlay values, so drop the rewritten fragment from its
                // coverage to keep it from serving stale values.
                Self::prune_overlay_stale_fields_from_indices(&mut final_indices, groups, &schema);

                match (frag_reuse_index, assembly) {
                    // Tagged history: splice the entry the commit path
                    // assembled against the current manifest, never the
                    // operation's own entry (the caller's intent, which the
                    // assembly merged and validated).
                    (_, Some(assembly)) => {
                        // A consistency check on the assembly, not the
                        // concurrency protection. Concurrent rewrites are
                        // handled by the commit path, which re-assembles the
                        // entry against the latest manifest on every attempt
                        // and commits with compare-and-swap, so an assembly
                        // built on a stale entry never reaches this splice
                        // through that path. What this refuses is an
                        // assembled entry whose recorded base is not the
                        // entry in the manifest being built (an entry
                        // assembled by hand, or carried over from another
                        // base): splicing it would replace the transitions
                        // that entry already holds.
                        let existing_version = final_indices
                            .iter()
                            .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
                            .map(|idx| idx.dataset_version);
                        if existing_version != assembly.base_entry_version {
                            return Err(Error::invalid_input(format!(
                                "the {} index entry in this manifest is at version {:?} but the \
                                 rewrite's entry was assembled against version {:?}; rebuild it \
                                 through the lance commit path, which assembles the entry against \
                                 the manifest it commits to",
                                FRAG_REUSE_INDEX_NAME,
                                existing_version,
                                assembly.base_entry_version,
                            )));
                        }
                        final_indices.retain(|idx| idx.name != assembly.entry.name);
                        changed_clustering_references.index_segment(&assembly.entry);
                        final_indices.push(assembly.entry.clone());
                    }
                    // v0 snapshot: splice verbatim, byte-identical to the
                    // historical behavior. The chokepoint above already
                    // rejected tagged snapshots.
                    (Some(entry), None) => {
                        final_indices.retain(|idx| idx.name != entry.name);
                        changed_clustering_references.index_segment(entry);
                        final_indices.push(entry.clone());
                    }
                    (None, None) => {}
                }
            }
            Operation::CreateIndex {
                new_indices,
                removed_indices,
                ..
            } => {
                Self::check_mem_wal_create_index(
                    &schema,
                    &final_indices,
                    new_indices,
                    removed_indices,
                )?;
                final_fragments.extend(maybe_existing_fragments?.clone());
                let removed_uuids = removed_indices
                    .iter()
                    .map(|old_index| old_index.uuid)
                    .collect::<HashSet<_>>();
                let new_uuids = new_indices
                    .iter()
                    .map(|new_index| new_index.uuid)
                    .collect::<HashSet<_>>();
                final_indices.retain(|existing_index| {
                    !removed_uuids.contains(&existing_index.uuid)
                        && !new_uuids.contains(&existing_index.uuid)
                });
                for new_index in new_indices {
                    new_index.validate_covering_fields()?;
                }
                // Every entry is a segment this commit publishes, whether a new
                // build, a delta, a merge or a remap carrying its source's
                // label; each is checked against the definitions.
                for segment in new_indices.iter() {
                    changed_clustering_references.index_segment(segment);
                }
                final_indices.extend(new_indices.clone());

                // Check the final set, including retained siblings, on every
                // commit attempt. A format migration may change the result
                // domain without changing the index type.
                let changed_names = new_indices
                    .iter()
                    .map(|index| index.name.as_str())
                    .collect::<HashSet<_>>();
                Self::validate_index_segment_result_domains(&final_indices, |name| {
                    changed_names.contains(name)
                })
                .map_err(Error::invalid_input)?;
            }
            Operation::ReserveFragments { .. } | Operation::UpdateConfig { .. } => {
                final_fragments.extend(maybe_existing_fragments?.clone());
            }
            Operation::Merge { fragments, .. } => {
                let existing_fragments = maybe_existing_fragments?;
                let mut merged_fragments = fragments.clone();

                // For each previous id, the first occurrence in the list is the
                // merged existing fragment; everything else is new (staged
                // write_fragments output arrives with placeholder id 0, colliding
                // with real fragment 0). merge_fragments_valid enforces this rule.
                let prev_by_id: HashMap<u64, &Fragment> =
                    existing_fragments.iter().map(|f| (f.id, f)).collect();
                let mut seen_prev_ids = HashSet::new();
                let is_new = merged_fragments
                    .iter()
                    .map(|f| !prev_by_id.contains_key(&f.id) || !seen_prev_ids.insert(f.id))
                    .collect::<Vec<_>>();

                // New fragments get Append's treatment: id assignment (0 means
                // unassigned, non-zero pre-reserved) and, with stable row ids,
                // row ids plus fresh version metadata.
                for (fragment, is_new) in merged_fragments.iter_mut().zip(is_new.iter()) {
                    if !*is_new {
                        // A merged existing fragment is the same fragment with
                        // more columns: it keeps the current clustering reference
                        // and generic metadata, whatever the staged copy carried.
                        if let Some(prev) = prev_by_id.get(&fragment.id) {
                            fragment.clustering_id = prev.clustering_id;
                            fragment.metadata = prev.metadata.clone();
                        }
                        continue;
                    }
                    // Caller-supplied row ids are never checked against live
                    // fragments or next_row_id, so keeping them could commit
                    // duplicate or unallocated stable row ids.
                    if fragment.row_id_meta.is_some() {
                        return Err(Error::invalid_input(format!(
                            "Merge operation includes new fragment (id {}) with row id \
                             metadata. New fragments must not carry row ids; they are \
                             assigned at commit time.",
                            fragment.id
                        )));
                    }
                    Self::assign_fragment_id(fragment, &mut fragment_id)?;
                }

                if let Some(next_row_id) = &mut next_row_id {
                    for (fragment, is_new) in merged_fragments.iter_mut().zip(is_new.iter()) {
                        if *is_new {
                            init_fresh_fragment_row_metadata(
                                next_row_id,
                                std::slice::from_mut(fragment),
                                new_version,
                            )?;
                        } else if let Some(prev) = prev_by_id.get(&fragment.id)
                            && merge_fragment_physically_rewritten(prev, fragment)
                        {
                            crate::rowids::version::refresh_row_latest_update_meta_for_full_frag_rewrite_cols(
                                fragment,
                                new_version,
                            )?;
                        }
                    }
                }
                let remaining_field_ids = schema.field_ids().into_iter().collect::<HashSet<_>>();
                Self::retain_relevant_overlays(&mut merged_fragments, &remaining_field_ids);
                // Only the genuinely new fragments are this commit's writes; a
                // merged existing fragment is the same object with more columns
                // and keeps the label it already had.
                for (fragment, is_new) in merged_fragments.iter().zip(is_new.iter()) {
                    if *is_new {
                        changed_clustering_references.fragment(fragment);
                    }
                }
                final_fragments.extend(merged_fragments);

                // A Merge can rewrite a column's data file in place; the field stays
                // in the schema, so the index is retained. Its now-stale coverage of
                // the rewritten fragments was withdrawn by `prepare_indices`.

                // Some fields that have indices may have been removed, so we should
                // remove those indices as well.
                Self::retain_relevant_indices(&mut final_indices, &schema, &final_fragments)
            }
            Operation::Project { .. } => {
                final_fragments.extend(maybe_existing_fragments?.clone());

                // We might have removed all fields for certain data files, so
                // we should remove the data files that are no longer relevant.
                // A file carrying a spilled row lineage sequence stays: its
                // reserved ids are never in the schema, and it is the only copy.
                let remaining_field_ids = schema
                    .fields_pre_order()
                    .map(|f| f.id)
                    .collect::<HashSet<_>>();
                for fragment in final_fragments.iter_mut() {
                    let spilled = fragment.spilled_row_lineage_field_ids();
                    fragment.files.retain(|file| {
                        file.fields.iter().any(|field_id| {
                            remaining_field_ids.contains(field_id) || spilled.contains(field_id)
                        })
                    });
                }
                Self::retain_relevant_overlays(&mut final_fragments, &remaining_field_ids);

                // Some fields that have indices may have been removed, so we should
                // remove those indices as well.
                Self::retain_relevant_indices(&mut final_indices, &schema, &final_fragments)
            }
            Operation::Restore { .. } => {
                unreachable!()
            }
            Operation::DataReplacement {
                replacements,
                data_change,
            } => {
                let existing_fragments = maybe_existing_fragments?;
                if let Some(rows) = &config.replacement_rows
                    && rows.len() != replacements.len()
                {
                    return Err(Error::invalid_input("Missing replacement file row counts"));
                }

                // Several groups may name the same fragment (one new file
                // each); they apply to it in order.
                let mut new_files_by_fragment: BTreeMap<u64, Vec<DataFile>> = BTreeMap::new();
                for DataReplacementGroup(fragment_id, new_file) in replacements {
                    new_files_by_fragment
                        .entry(*fragment_id)
                        .or_default()
                        .push(new_file.clone());
                }
                let fragments_changed = new_files_by_fragment
                    .keys()
                    .copied()
                    .collect::<HashSet<_>>();
                let mut existing_by_id =
                    HashMap::with_capacity(existing_fragments.len().min(fragments_changed.len()));
                final_fragments.reserve(existing_fragments.len());
                for f in existing_fragments {
                    if fragments_changed.contains(&f.id) {
                        existing_by_id.entry(f.id).or_insert(f);
                    } else {
                        final_fragments.push(f.clone());
                    }
                }
                if let Some(rows) = &config.replacement_rows {
                    for (DataReplacementGroup(id, file), actual) in
                        replacements.iter().zip(rows.iter())
                    {
                        let expected = existing_by_id.get(id).and_then(|f| f.physical_rows);
                        if *actual > u64::from(u32::MAX)
                            || expected.map(|rows| rows as u64) != Some(*actual)
                        {
                            return Err(Error::invalid_input(format!(
                                "Replacement file {} has {actual} physical_rows, fragment {id} has {expected:?}",
                                file.path
                            )));
                        }
                    }
                }

                for (frag_id, new_files) in &new_files_by_fragment {
                    let frag = existing_by_id.get(frag_id).ok_or_else(|| {
                        Error::invalid_input(
                            "Fragment being replaced not found in existing fragments",
                        )
                    })?;
                    let mut new_frag = frag.replace_files(&schema, new_files)?;

                    // New base values supersede any overlay still shadowing
                    // them, so tombstone the overlaid fields. An overlay
                    // committed after this transaction's snapshot is the newer
                    // value though -- the conflict resolver rebases these two
                    // precisely because the overlay wins -- so it stays, and
                    // being newer it stays last, preserving the ordering.
                    // Values that only moved supersede nothing.
                    if *data_change {
                        let replaced_fields: Vec<u32> = new_files
                            .iter()
                            .flat_map(|new_file| new_file.covered_field_ids(&schema))
                            .filter(|&id| id >= 0)
                            .map(|id| id as u32)
                            .collect();
                        let (mut superseded, newer): (Vec<_>, Vec<_>) = new_frag
                            .overlays
                            .drain(..)
                            .partition(|overlay| overlay.committed_version <= self.read_version);
                        crate::format::overlay::tombstone_overlay_fields(
                            &mut superseded,
                            &replaced_fields,
                        );
                        superseded.extend(newer);
                        new_frag.overlays = superseded;
                    }

                    final_fragments.push(new_frag);
                }

                // A replacement that changes data changes what its rows read
                // as, so stamp them updated. Without this, get_updated_rows never reports them and
                // an incremental consumer skips them for good.
                if next_row_id.is_some() && *data_change {
                    let new_version = current_manifest.map_or(1, |m| m.version + 1);
                    for fragment in final_fragments
                        .iter_mut()
                        .filter(|f| fragments_changed.contains(&f.id))
                    {
                        crate::rowids::version::refresh_row_latest_update_meta_for_full_frag_rewrite_cols(
                            fragment,
                            new_version,
                        )?;
                    }
                }

                // When the data changed, the replaced fields' coverage of the
                // modified fragments was withdrawn by `prepare_indices`.
            }
            Operation::DataOverlay { groups } => {
                // Stamp each overlay with the version this commit is producing.
                // build_manifest re-runs on every retry with an updated
                // current_manifest, so this is naturally re-stamped on retry.
                let new_version = current_manifest.map_or(1, |m| m.version + 1);

                let existing_fragments = maybe_existing_fragments?;
                // Multiple groups may target the same fragment; merge them in
                // order rather than letting a HashMap collapse drop all but the
                // last group's overlays.
                let mut overlays_by_fragment: HashMap<u64, Vec<&DataOverlayFile>> = HashMap::new();
                for group in groups {
                    overlays_by_fragment
                        .entry(group.fragment_id)
                        .or_default()
                        .extend(group.overlays.iter());
                }

                // Every group must target an existing fragment. Build a set of
                // existing ids once so this is O(groups + fragments) rather than
                // O(groups * fragments).
                let existing_fragment_ids: HashSet<u64> =
                    existing_fragments.iter().map(|f| f.id).collect();
                for fragment_id in overlays_by_fragment.keys() {
                    if !existing_fragment_ids.contains(fragment_id) {
                        return Err(Error::invalid_input(format!(
                            "DataOverlay targets fragment {fragment_id}, which does not exist"
                        )));
                    }
                }

                for fragment in existing_fragments {
                    let mut fragment = fragment.clone();
                    if let Some(new_overlays) = overlays_by_fragment.get(&fragment.id) {
                        if next_row_id.is_some() {
                            let mut covered_offsets = RoaringBitmap::new();
                            for overlay in new_overlays {
                                match &overlay.coverage {
                                    OverlayCoverage::Shared(bitmap) => {
                                        covered_offsets |= bitmap.as_ref();
                                    }
                                    OverlayCoverage::PerField(bitmaps) => {
                                        for bitmap in bitmaps {
                                            covered_offsets |= bitmap.as_ref();
                                        }
                                    }
                                }
                            }
                            if !covered_offsets.is_empty() {
                                let covered_offsets: Vec<usize> = covered_offsets
                                    .iter()
                                    .map(|offset| offset as usize)
                                    .collect();
                                crate::rowids::version::refresh_row_latest_update_meta_for_partial_frag_rewrite_cols(
                                    &mut fragment,
                                    &covered_offsets,
                                    new_version,
                                    crate::rowids::version::DEFAULT_ROW_VERSION,
                                    config.spilled_row_lineage(),
                                )?;
                            }
                        }
                        // Appended (not replaced) so concurrently-written overlays
                        // survive; later entries are newer.
                        fragment
                            .overlays
                            .extend(new_overlays.iter().map(|&overlay| {
                                let mut overlay = overlay.clone();
                                overlay.committed_version = new_version;
                                overlay
                            }));
                    }
                    final_fragments.push(fragment);
                }
            }
            Operation::UpdateMemWalState {
                compacted_sstables,
                dir_id,
            } => {
                // Checked even when empty: an empty update is the fence that
                // proves the MemWAL is still present.
                check_mem_wal_dir_id(&final_indices, dir_id)?;
                // Updates the MemWAL index only; the fragments are unchanged.
                final_fragments.extend(maybe_existing_fragments?.clone());
                update_mem_wal_index_compacted_sstables(
                    &mut final_indices,
                    new_version,
                    compacted_sstables.clone(),
                )?;
            }
            Operation::UpdateBases { .. } => {
                // UpdateBases operation doesn't modify fragments or indices
                // Base paths are handled in the manifest creation section below
                final_fragments.extend(maybe_existing_fragments?.clone());
            }
            Operation::CompositeOperation(_) => {
                // Handled by build_manifest_from_actions before this match.
                return Err(Error::internal(
                    "an action-based operation reached the legacy manifest build".to_string(),
                ));
            }
        };

        // A removed fragment can remain in a stored index bitmap. Reusing its
        // reserved id would make unrelated new rows appear indexed. Overwrite
        // discards all indices and assigns fresh ids, so it has no such claim.
        if !matches!(self.operation, Operation::Overwrite { .. }) && !original_indices.is_empty() {
            let existing: RoaringBitmap = current_manifest
                .into_iter()
                .flat_map(|manifest| manifest.fragments.iter())
                .filter_map(|fragment| u32::try_from(fragment.id).ok())
                .collect();
            for fragment in &final_fragments {
                let Ok(id) = u32::try_from(fragment.id) else {
                    continue;
                };
                if !existing.contains(id)
                    && let Some(index) = original_indices.iter().find(|index| {
                        index
                            .fragment_bitmap
                            .as_ref()
                            .is_some_and(|bitmap| bitmap.contains(id))
                    })
                {
                    return Err(Error::invalid_input(format!(
                        "Cannot claim fragment id {id}: index {} (segment {}) still records \
                         coverage for that id. Reserve a fresh fragment id",
                        index.name, index.uuid
                    )));
                }
            }
        }
        drop(original_indices);

        let cleaned_fragment_ids = Self::normalize_fragments(&mut final_fragments)?;
        Self::check_row_lineage_carriers(&final_fragments).map_err(|(_, error)| error)?;
        let changed_fragment_ids = self.changed_fragment_ids().map(|mut ids| {
            ids.extend(cleaned_fragment_ids);
            ids
        });

        let blob_v2_fields = Self::legacy_blobs_written_as_v2(&schema, &final_fragments)?;
        if !blob_v2_fields.is_empty() {
            Self::promote_blobs_to_v2(
                &mut schema,
                blob_v2_fields,
                current_manifest.map(Manifest::max_field_id).unwrap_or(-1),
            )?;
        }

        let prepared_manifest = PreparedManifest {
            schema,
            final_fragments,
            final_indices,
            reference_paths,
            next_row_id,
            new_version,
            changed_fragment_ids,
            mem_wal_segments_before,
            scope: FinalizationScope::Full(changed_clustering_references),
        };

        Ok(Ok(self.finalize_manifest(
            current_manifest,
            prepared_manifest,
            transaction_file_path,
            config,
            read_version_state,
        )?))
    }

    /// Run pure logical preparation (`prepare_append`) once and combine its
    /// [`PreparedFragmentChanges`] with the parent manifest's surviving
    /// fragments for the shared manifest finalization pipeline.
    fn prepare_fragment_changes_for_manifest(
        &self,
        current_manifest: &Manifest,
        prepared: PreparedIndices,
        config: &ManifestBuildConfig,
    ) -> Result<PreparedManifest> {
        let mem_wal_segments_before = prepared
            .original()
            .iter()
            .any(|idx| idx.name == MEM_WAL_INDEX_NAME)
            .then(|| Self::logical_index_segments(prepared.original()));
        let prepared_changes = match &self.operation {
            Operation::Append { fragments } => {
                let contested = contested_claimed_fragment_ids(fragments, prepared.original());
                let existing_claimed_ids = if contested.is_empty() {
                    RoaringBitmap::new()
                } else {
                    existing_fragment_ids_in_manifest(current_manifest, &contested)
                };
                let parent = parent_header_from_manifest(current_manifest, fragments);
                self.prepare_append(&parent, prepared, &existing_claimed_ids, config)?
            }
            other => {
                return Err(Error::internal(format!(
                    "prepare_fragment_changes_for_manifest called for unsupported operation {}",
                    other.name()
                )));
            }
        };
        Self::assemble_fragment_changes_for_manifest(
            current_manifest,
            prepared_changes,
            mem_wal_segments_before,
        )
    }

    /// Combine already-normalized [`PreparedFragmentChanges`] with the parent
    /// manifest's surviving carried-over fragments into a [`PreparedManifest`].
    fn assemble_fragment_changes_for_manifest(
        current_manifest: &Manifest,
        prepared_changes: PreparedFragmentChanges,
        mem_wal_segments_before: Option<LogicalIndexSegments>,
    ) -> Result<PreparedManifest> {
        let mut changed_fragment_ids = prepared_changes.changed_fragment_ids();
        let PreparedFragmentChanges {
            version: new_version,
            promoted_schema,
            fragments: FragmentChanges { added },
            final_indices,
            max_fragment_id,
            next_row_id,
        } = prepared_changes;
        let mut schema = promoted_schema.unwrap_or_else(|| current_manifest.schema.clone());

        // Collect, normalize, and carrier-check ONLY surviving carried-over
        // parent fragments; `added` was already normalized, sorted, and
        // checked during logical preparation.
        let mut final_fragments =
            Vec::with_capacity(current_manifest.fragments.len() + added.len());
        final_fragments.extend(current_manifest.fragments.iter().cloned());
        let parent_len = final_fragments.len();
        let cleaned_parent_ids = Self::normalize_fragments(&mut final_fragments)?;
        Self::check_row_lineage_carriers(&final_fragments).map_err(|(_, error)| error)?;
        changed_fragment_ids.extend(cleaned_parent_ids);

        // Preserve legacy behavior if a surviving carried-over parent fragment
        // already referenced a 2.2+ file for an unpromoted legacy Blob v1 field.
        let parent_blob_v2 = Self::legacy_blobs_written_as_v2(&schema, &final_fragments)?;
        let parent_promoted_blob = !parent_blob_v2.is_empty();
        if parent_promoted_blob {
            Self::promote_blobs_to_v2(
                &mut schema,
                parent_blob_v2,
                current_manifest.max_field_id(),
            )?;
        }

        let needs_merge_sort =
            parent_len > 0 && !added.is_empty() && final_fragments[parent_len - 1].id > added[0].id;
        final_fragments.extend(added);
        if needs_merge_sort {
            final_fragments.sort_by_key(|frag| frag.id);
        }

        Ok(PreparedManifest {
            schema,
            final_fragments,
            final_indices,
            reference_paths: current_manifest.base_paths.clone(),
            next_row_id,
            new_version,
            changed_fragment_ids: Some(changed_fragment_ids),
            mem_wal_segments_before,
            scope: FinalizationScope::Precomputed {
                max_fragment_id,
                parent_promoted_blob,
            },
        })
    }

    /// Single shared manifest finalization pipeline used by all operations.
    fn finalize_manifest(
        &self,
        current_manifest: Option<&Manifest>,
        prepared_manifest: PreparedManifest,
        transaction_file_path: &str,
        config: &ManifestBuildConfig,
        read_version_state: Option<ReadVersionState<'_>>,
    ) -> Result<(Manifest, Vec<IndexMetadata>)> {
        let PreparedManifest {
            schema,
            final_fragments,
            mut final_indices,
            reference_paths,
            next_row_id,
            new_version,
            changed_fragment_ids,
            mem_wal_segments_before,
            scope,
        } = prepared_manifest;

        // If this is an overwrite operation and the user has requested a specific
        // version then overwrite with that version. Otherwise, if the user didn't
        // request a specific version, then keep whatever version we had before.
        let overwrite_storage_format = matches!(self.operation, Operation::Overwrite { .. });

        // Applied once the final index list is known, so it sees exactly the
        // indices this commit publishes rather than what any one operation arm
        // intended.
        if let Some(segments_before) = mem_wal_segments_before.as_ref() {
            Self::apply_mem_wal_index_coverage(
                &mut final_indices,
                segments_before,
                read_version_state,
                new_version,
            )?;
        }

        let precomputed_max_fragment_id = match scope {
            FinalizationScope::Precomputed {
                max_fragment_id, ..
            } => Some(max_fragment_id),
            FinalizationScope::Full(_) => None,
        };
        let mut manifest = Self::assemble_manifest_inner(
            self.tag.as_deref(),
            current_manifest,
            schema,
            final_fragments,
            &final_indices,
            reference_paths,
            overwrite_storage_format,
            changed_fragment_ids.as_deref(),
            config,
            precomputed_max_fragment_id,
        )?;

        if let Some(current_manifest) = current_manifest {
            inherit_sticky_feature_flags(&mut manifest, current_manifest)?;
        }

        // Refusing a field metadata update that changes how a field decodes
        // waits for the blob nesting check, which has the more specific error.
        let mut decoding_check = Ok(());
        let mut auto_cleanup_interval_written = false;
        match &self.operation {
            Operation::Overwrite {
                config_upsert_values: Some(tm),
                ..
            } => {
                auto_cleanup_interval_written = tm.contains_key(AUTO_CLEANUP_INTERVAL_KEY);
                manifest.config_mut().extend(tm.clone());
            }
            Operation::UpdateConfig {
                config_updates,
                table_metadata_updates,
                schema_metadata_updates,
                field_metadata_updates,
            } => {
                if let Some(desired) = config.clustering_definitions() {
                    // The definitions the writer planned against: the read
                    // snapshot when the commit path supplied one, else the
                    // landing base, which on a first attempt IS the read
                    // manifest because nothing can have intervened yet.
                    let read_definitions = read_version_state
                        .map(|state| state.manifest.clustering.as_slice())
                        .or_else(|| current_manifest.map(|m| m.clustering.as_slice()))
                        .unwrap_or(&[]);
                    let commit_version = current_manifest.map(|m| m.version + 1).unwrap_or(1);
                    if let Some(state) = read_version_state {
                        refuse_key_fields_that_changed_identity(
                            &state.manifest.schema,
                            &manifest,
                            desired,
                            state.manifest.max_clustering_id,
                            commit_version,
                        )?;
                    }
                    let mark_before = manifest.max_clustering_id;
                    apply_complete_clustering_definitions(
                        &mut manifest,
                        desired,
                        read_definitions,
                        &final_indices,
                        commit_version,
                    )?;
                    if manifest.max_clustering_id > mark_before {
                        Self::activate_field_identity_for_clustering(&mut manifest)?;
                    }
                }
                if let Some(config_updates) = config_updates {
                    auto_cleanup_interval_written = config_updates
                        .update_entries
                        .iter()
                        .any(|entry| entry.key == AUTO_CLEANUP_INTERVAL_KEY);
                    let mut config = manifest.config.clone();
                    apply_update_map(&mut config, config_updates);
                    manifest.config = config;
                }
                if let Some(table_metadata_updates) = table_metadata_updates {
                    let mut table_metadata = manifest.table_metadata.clone();
                    apply_update_map(&mut table_metadata, table_metadata_updates);
                    manifest.table_metadata = table_metadata;
                }
                if let Some(schema_metadata_updates) = schema_metadata_updates {
                    let mut schema_metadata = manifest.schema.metadata.clone();
                    apply_update_map(&mut schema_metadata, schema_metadata_updates);
                    manifest.schema.metadata = schema_metadata;
                }
                // The unenforced primary and clustering keys are reserved
                // schema properties: each is immutable once set, and its
                // reserved metadata keys cannot be written with an invalid
                // value. Capture the prior keys, and whether this transaction
                // writes a reserved key, before applying the updates so
                // violations can be rejected below. This runs on every apply,
                // including conflict-rebase, so it also rejects the
                // concurrent-writer race.
                let primary_key_before: Vec<i32> = manifest
                    .schema
                    .unenforced_primary_key()
                    .iter()
                    .map(|field| field.id)
                    .collect();
                let writes_primary_key = field_metadata_updates.values().any(|update| {
                    update.update_entries.iter().any(|entry| {
                        entry.key == LANCE_UNENFORCED_PRIMARY_KEY
                            || entry.key == LANCE_UNENFORCED_PRIMARY_KEY_POSITION
                    })
                });
                let clustering_key_before: Vec<i32> = manifest
                    .schema
                    .unenforced_clustering_key()
                    .iter()
                    .map(|field| field.id)
                    .collect();
                let writes_clustering_key = field_metadata_updates.values().any(|update| {
                    update
                        .update_entries
                        .iter()
                        .any(|entry| entry.key == LANCE_UNENFORCED_CLUSTERING_KEY_POSITION)
                });
                let schema_before_field_updates =
                    (!field_metadata_updates.is_empty()).then(|| manifest.schema.clone());
                for (field_id, field_metadata_update) in field_metadata_updates {
                    if let Some(field) = manifest.schema.field_by_id_mut(*field_id) {
                        apply_update_map(&mut field.metadata, field_metadata_update);
                        refresh_reserved_key_positions(field);
                    } else {
                        return Err(Error::invalid_input_source(
                            format!("Field with id {} does not exist", field_id).into(),
                        ));
                    }
                }
                if let Some(before) = &schema_before_field_updates {
                    decoding_check = check_field_decoding_unchanged(before, &manifest.schema);
                }
                let primary_key_after: Vec<i32> = manifest
                    .schema
                    .unenforced_primary_key()
                    .iter()
                    .map(|field| field.id)
                    .collect();
                if !primary_key_before.is_empty() {
                    // The primary key is already set: reject any change to it,
                    // and any write that touches a reserved primary key.
                    if writes_primary_key || primary_key_after != primary_key_before {
                        return Err(Error::invalid_input(
                            "the unenforced primary key is a reserved key and cannot be changed once set",
                        ));
                    }
                } else if writes_primary_key && primary_key_after.is_empty() {
                    // A reserved primary key was written but did not install a
                    // valid primary key (e.g. a non-marker flag value or a
                    // non-numeric position).
                    return Err(Error::invalid_input(
                        "the unenforced primary key is a reserved key and cannot be set to an invalid value",
                    ));
                }
                if writes_primary_key {
                    // Installing by field metadata skips the Arrow-schema
                    // conversion that would otherwise validate the key.
                    manifest.schema.verify_primary_key()?;
                }
                let clustering_key_after: Vec<i32> = manifest
                    .schema
                    .unenforced_clustering_key()
                    .iter()
                    .map(|field| field.id)
                    .collect();
                if !clustering_key_before.is_empty() {
                    // The clustering key is already set: reject any change to
                    // it, and any write that touches the reserved key.
                    if writes_clustering_key || clustering_key_after != clustering_key_before {
                        return Err(Error::invalid_input(
                            "the unenforced clustering key is a reserved key and cannot be changed once set",
                        ));
                    }
                } else if writes_clustering_key && clustering_key_after.is_empty() {
                    // The reserved clustering key was written but did not
                    // install a valid clustering key (e.g. a non-numeric
                    // position value).
                    return Err(Error::invalid_input(
                        "the unenforced clustering key is a reserved key and cannot be set to an invalid value",
                    ));
                }
            }
            _ => {}
        }

        // Every schema change lands here: the Blob v2 promotion and the field
        // metadata updates above, which can turn a nested field into a blob.
        // An Overwrite defines a new table, so its schema is checked in full.
        // For Append, pure logical preparation already checked any new-fragment
        // Blob v2 promotion, so finalization only re-checks if the legacy-parent
        // fallback promoted an additional field.
        if matches!(
            scope,
            FinalizationScope::Full(_)
                | FinalizationScope::Precomputed {
                    parent_promoted_blob: true,
                    ..
                }
        ) {
            check_blob_nesting(
                &manifest,
                current_manifest.filter(|_| !matches!(self.operation, Operation::Overwrite { .. })),
            )?;
        }
        decoding_check?;

        if changes_auto_cleanup_config(&self.operation) {
            validate_auto_cleanup_config(&manifest)?;
        }
        let previous_zone_write_seeds = current_manifest
            .map(|m| settings_with_prefix(&m.config, ZONE_WRITE_SEEDS_CONFIG_PREFIX))
            .unwrap_or_default();
        if previous_zone_write_seeds
            != settings_with_prefix(&manifest.config, ZONE_WRITE_SEEDS_CONFIG_PREFIX)
        {
            validate_zone_write_seeds_config(&manifest)?;
        }
        validate_written_auto_cleanup_interval(&manifest, auto_cleanup_interval_written)?;

        // For Append, pure logical preparation already re-encoded added
        // fragments when range segments are enabled, and carried-over parent
        // fragments are unchanged.
        if matches!(scope, FinalizationScope::Full(_)) {
            apply_range_segments(&mut manifest, current_manifest)?;
        }

        // Handle UpdateBases operation to update manifest base_paths
        if let Operation::UpdateBases { new_bases } = &self.operation {
            // Validate and add new base paths to the manifest
            for new_base in new_bases {
                // Check for conflicts with existing base paths
                if let Some(existing_base) = manifest.base_paths.values().find(|bp| {
                    (new_base.name.is_some() && bp.name == new_base.name)
                        || bp.path == new_base.path
                }) {
                    return Err(Error::invalid_input(format!(
                        "Conflict detected: Base path with name '{:?}' or path '{}' already exists. Existing: name='{:?}', path='{}'",
                        new_base.name, new_base.path, existing_base.name, existing_base.path
                    )));
                }

                // Assign a new ID if not already assigned
                let mut base_to_add = new_base.clone();
                if base_to_add.id == 0 {
                    base_to_add.id = crate::format::BasePath::unused_id(
                        manifest
                            .base_paths
                            .keys()
                            .copied()
                            .chain(std::iter::once(0)),
                    )?;
                } else if let Some(existing) = manifest.base_paths.get(&base_to_add.id) {
                    // Files refer to their base by ID, so rebinding an ID would
                    // redirect every file already stored through it.
                    return Err(Error::invalid_input(format!(
                        "Cannot replace base ID {} bound to {:?} with {:?}",
                        base_to_add.id, existing.path, base_to_add.path
                    )));
                }

                manifest.base_paths.insert(base_to_add.id, base_to_add);
            }
        }

        if let Operation::ReserveFragments { num_fragments } = self.operation {
            manifest.max_fragment_id = Some(manifest.max_fragment_id.unwrap_or(0) + num_fragments);
        }

        manifest.transaction_file =
            (!transaction_file_path.is_empty()).then(|| transaction_file_path.to_string());

        if let Some(next_row_id) = next_row_id {
            manifest.next_row_id = next_row_id;
        }

        if final_indices.iter().any(is_tagged) {
            manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
            manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        }

        if current_manifest.is_none() {
            let version = manifest.data_storage_format.lance_file_format();
            enable_managed_blobs_for_new_table(&mut manifest.schema, version)?;
        }

        if managed_blobs_enabled(&manifest.schema)? {
            manifest.reader_feature_flags |= FLAG_MANAGED_BLOBS;
            manifest.writer_feature_flags |= FLAG_MANAGED_BLOBS;
        }

        apply_zone_write_seeds_version_config(
            &mut manifest,
            writes_zone_write_seeds_version_config(&self.operation),
        )?;

        apply_index_object_metadata_flag(&mut manifest, &final_indices);
        apply_index_minor_versions(
            &mut manifest,
            &mut final_indices,
            writes_config_key(&self.operation, INDEX_MINOR_VERSIONS_KEY),
        );
        if let FinalizationScope::Full(changed_clustering_references) = &scope {
            #[cfg(test)]
            record_clustering_visits(changed_clustering_references.visits());
            validate_clustering_of(&manifest, changed_clustering_references)?;
        }

        validate_non_reusable_field_id_flags(&manifest)?;
        Ok((manifest, final_indices))
    }

    /// Definitions key on field ids, so allocating one commits the table to
    /// the non-reusable field-id contract: a dropped id is never handed to a
    /// later column and an overwrite assigns ids above the mark, so a
    /// definition can lose its field but never silently name another. The
    /// activation lands in the same manifest as the allocation, at the mark
    /// the landing candidate actually holds; a table already under the
    /// contract is left alone. Duplicate file field ids are the one state the
    /// explicit migration repairs first and activation would freeze, so they
    /// are refused here rather than activated over.
    pub(super) fn activate_field_identity_for_clustering(manifest: &mut Manifest) -> Result<()> {
        if manifest.uses_non_reusable_field_ids() {
            return Ok(());
        }
        if let Some((fragment, field)) = Self::duplicate_file_field_id(&manifest.fragments) {
            return Err(Error::invalid_input(format!(
                "cannot allocate a clustering definition: fragment {fragment} stores field id \
                 {field} in more than one data file, which must be repaired before field ids \
                 become non-reusable; migrate the dataset to non-reusable field ids first"
            )));
        }
        manifest.activate_non_reusable_field_ids();
        manifest.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
        Ok(())
    }

    /// The first (fragment, field id) whose field id appears in two data files
    /// of the same fragment, if any.
    pub(super) fn duplicate_file_field_id(fragments: &[Fragment]) -> Option<(u64, i32)> {
        let mut seen = HashSet::new();
        for fragment in fragments.iter().filter(|f| f.files.len() > 1) {
            seen.clear();
            for field in fragment.files.iter().flat_map(|file| file.fields.iter()) {
                if *field >= 0 && !seen.insert(*field) {
                    return Some((fragment.id, *field));
                }
            }
        }
        None
    }

    /// Put an assembled fragment list into the shape the manifest requires:
    /// ordered by id, with no data file left holding only tombstoned fields,
    /// and with each fragment's overlays in oldest-to-newest order. Returns the
    /// ids of the fragments that lost a data file.
    ///
    /// Follow with [`Self::check_row_lineage_carriers`], which needs the data
    /// files this leaves.
    pub(super) fn normalize_fragments(fragments: &mut [Fragment]) -> Result<Vec<u64>> {
        // If a fragment was reserved then it may not belong at the end of the list.
        fragments.sort_by_key(|frag| frag.id);

        let cleaned_fragment_ids = Self::remove_tombstoned_data_files(fragments);

        // Enforce the newest-last overlay ordering invariant at the write
        // boundary. Load normalizes with a sort; this rejects any commit path
        // that assembled a fragment's overlays out of order.
        for fragment in fragments.iter() {
            if !fragment.overlays.is_empty() {
                crate::format::overlay::verify_overlays_newest_last(&fragment.overlays)?;
            }
        }
        Ok(cleaned_fragment_ids)
    }

    /// Check that every spilled row lineage sequence is still in its carrier
    /// file, returning the id of the first fragment that lost one.
    pub(super) fn check_row_lineage_carriers(
        fragments: &[Fragment],
    ) -> std::result::Result<(), (u64, Error)> {
        // A spilled row lineage sequence lives only in its carrier file. An
        // operation that dropped or duplicated that file would otherwise go
        // unnoticed until the next read, by which time cleanup may have
        // deleted the only copy. Every fragment is checked, not only the ones
        // this operation touched: the check reads metadata only, skips
        // fragments that spill nothing, and also refuses to build on a
        // manifest that already lost a carrier.
        for fragment in fragments {
            fragment
                .validate_row_lineage_carriers()
                .map_err(|error| (fragment.id, error))?;
        }
        Ok(())
    }
    /// The legacy blob fields that a 2.2+ data file stores, which the commit
    /// publishes as blob v2. Blob is one logical column across file versions,
    /// so the first 2.2+ file publishes the v2 view without rewriting older
    /// files.
    ///
    /// Fails only on a data file whose version this Lance does not know.
    pub(super) fn legacy_blobs_written_as_v2(
        schema: &lance_core::datatypes::Schema,
        fragments: &[Fragment],
    ) -> Result<std::collections::BTreeSet<i32>> {
        let legacy_blob_ids = schema
            .fields_pre_order()
            .filter(|field| field.is_blob() && !field.is_blob_v2())
            .map(|field| field.id)
            .collect::<HashSet<_>>();
        let mut blob_v2_fields = std::collections::BTreeSet::new();
        if legacy_blob_ids.is_empty() {
            return Ok(blob_v2_fields);
        }
        for file in fragments
            .iter()
            .flat_map(|fragment| fragment.referenced_lance_files())
        {
            if matches!(
                file.file_version()?,
                ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
            ) {
                blob_v2_fields.extend(
                    file.fields
                        .iter()
                        .copied()
                        .filter(|id| legacy_blob_ids.contains(id)),
                );
            }
        }
        Ok(blob_v2_fields)
    }

    /// Promotes each field to blob v2. Blob children are not independent
    /// physical columns, so the root keeps its id and the logical children get
    /// fresh ids above the schema and the supplied allocation watermark.
    ///
    /// Returns an error if there are not enough field ids for the children.
    pub(super) fn promote_blobs_to_v2(
        schema: &mut lance_core::datatypes::Schema,
        field_ids: std::collections::BTreeSet<i32>,
        field_high_water: i32,
    ) -> Result<()> {
        if field_ids.is_empty() {
            return Ok(());
        }
        let mut next_field_id =
            i64::from(field_high_water.max(schema.max_field_id().unwrap_or(-1))) + 1;
        for id in field_ids {
            if let Some(field) = schema.mut_field_by_id(id) {
                field.promote_blob_v2()?;
                field.try_set_id(field.parent_id, &mut next_field_id)?;
            }
        }
        Ok(())
    }

    /// Build the manifest itself from an already-decided schema and fragment
    /// list, and apply the settings that every operation shares: blob v2
    /// promotion, the tag, feature flags, timestamp, and the fragment and field
    /// id watermarks.
    ///
    /// `indices` is the index list this commit publishes, which the covered
    /// index fence is derived from. A `Manifest` only points at its index
    /// section, so the list cannot be read back off the manifest and is passed
    /// alongside the schema and fragments.
    ///
    /// `overwrite_storage_format` replaces the inherited storage format with the
    /// user-requested one, for operations that rewrite the whole dataset.
    ///
    /// `changed_fragment_ids` names every fragment that may differ from
    /// `current_manifest`'s; the others reuse their encoded bytes. `None`
    /// re-encodes every fragment.
    // The manifest simply has this many inputs, and threading them through a
    // parameter struct would only move the list.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn assemble_manifest(
        tag: Option<&str>,
        current_manifest: Option<&Manifest>,
        schema: lance_core::datatypes::Schema,
        fragments: Vec<Fragment>,
        indices: &[IndexMetadata],
        reference_paths: HashMap<u32, crate::format::BasePath>,
        overwrite_storage_format: bool,
        changed_fragment_ids: Option<&[u64]>,
        config: &ManifestBuildConfig,
    ) -> Result<Manifest> {
        Self::assemble_manifest_inner(
            tag,
            current_manifest,
            schema,
            fragments,
            indices,
            reference_paths,
            overwrite_storage_format,
            changed_fragment_ids,
            config,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_manifest_inner(
        tag: Option<&str>,
        current_manifest: Option<&Manifest>,
        schema: lance_core::datatypes::Schema,
        fragments: Vec<Fragment>,
        indices: &[IndexMetadata],
        reference_paths: HashMap<u32, crate::format::BasePath>,
        overwrite_storage_format: bool,
        changed_fragment_ids: Option<&[u64]>,
        config: &ManifestBuildConfig,
        precomputed_max_fragment_id: Option<Option<u64>>,
    ) -> Result<Manifest> {
        let user_requested_version = config
            .storage_format()
            .map(DataStorageFormat::lance_file_format);

        let mut manifest = if let Some(current_manifest) = current_manifest {
            // OVERWRITE with initial_bases on existing dataset is not allowed (caught by validation)
            // So we always use new_from_previous which preserves base_paths
            let mut prev_manifest =
                Manifest::new_from_previous(current_manifest, schema, Arc::new(fragments));
            if let Some(changed_fragment_ids) = changed_fragment_ids {
                prev_manifest.reuse_encoded_fragments(current_manifest, changed_fragment_ids);
            }

            if let (true, Some(user_requested_version)) =
                (overwrite_storage_format, user_requested_version)
            {
                prev_manifest.data_storage_format = DataStorageFormat::new(user_requested_version);
            }

            prev_manifest
        } else {
            let data_storage_format =
                Self::data_storage_format_from_files(&fragments, user_requested_version)?;
            warn_if_legacy_storage_version(data_storage_format.lance_file_format());
            Manifest::new(
                schema,
                Arc::new(fragments),
                data_storage_format,
                reference_paths,
            )
        };

        if config.activate_non_reusable_field_ids() {
            let already_active = current_manifest
                .map(|manifest| manifest.uses_non_reusable_field_ids())
                .unwrap_or(false);
            if !already_active {
                manifest.activate_non_reusable_field_ids();
                manifest.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
            }
        }

        manifest.tag = tag.map(str::to_owned);

        if config.auto_set_feature_flags() {
            // Internal operations (e.g. CreateIndex) build with the default config,
            // which has use_stable_row_ids = false. Without inheriting from the previous
            // manifest, apply_feature_flags would clear FLAG_STABLE_ROW_IDS.
            let inherited = current_manifest
                .map(|m| m.uses_stable_row_ids())
                .unwrap_or(false);
            let use_stable_row_ids = config.use_stable_row_ids() || inherited;
            apply_feature_flags(
                &mut manifest,
                use_stable_row_ids,
                config.disable_transaction_file(),
            )?;
        }

        // Set after apply_feature_flags, which resets both flag words -- and a
        // `Manifest` only points at its index section, so the flag cannot be
        // derived there.
        //
        // Derived fresh from the published indices on every commit, never
        // inherited. Every manifest this reaches starts without the covering
        // bit, so there is no stale bit to clear. Dropping the last covering
        // index lifts the fence by simply not setting it again. Inheriting it
        // from the previous manifest instead would make the fence permanent.
        //
        // Both words: a reader that selects a vector index by membership of
        // `fields` would answer a query on a merely-carried column with an index
        // keyed on another one, and a writer that treats every entry of `fields`
        // as keyed would mismaintain it.
        if indices
            .iter()
            .any(|index| !index.covering_fields.is_empty())
        {
            manifest.reader_feature_flags |= FLAG_COVERED_INDEX_METADATA;
            manifest.writer_feature_flags |= FLAG_COVERED_INDEX_METADATA;
        }
        // Derived the same way. Leaving it unset is the atomic reverse
        // conversion the format asks for: every entry left is in the suffix
        // layout, and the manifest writer stores them all that way. A
        // single-key entry the bit once normalized reads back keys-only, so the
        // bit stays until that entry goes too.
        if indices
            .iter()
            .any(IndexMetadata::requires_independent_contract)
        {
            manifest.reader_feature_flags |= FLAG_INDEPENDENT_COVERING_FIELDS;
            manifest.writer_feature_flags |= FLAG_INDEPENDENT_COVERING_FIELDS;
        }
        let uses_stable_row_ids = manifest.uses_stable_row_ids();
        for index in indices {
            index.validate_local_fragment_aliases_for_manifest(uses_stable_row_ids)?;
        }
        apply_row_addr_index_feature_flag(&mut manifest, indices);
        apply_local_fragment_alias_flag(&mut manifest, indices);

        manifest.set_timestamp(config.timestamp_nanos().unwrap_or(0));

        match precomputed_max_fragment_id {
            Some(Some(max_id)) => {
                let max_id_u32 = u32::try_from(max_id).map_err(|_| {
                    Error::invalid_input(format!(
                        "Fragment id {max_id} exceeds the row address limit"
                    ))
                })?;
                manifest.max_fragment_id = Some(
                    manifest
                        .max_fragment_id
                        .map_or(max_id_u32, |existing| existing.max(max_id_u32)),
                );
            }
            Some(None) => {}
            None => manifest.update_max_fragment_id(),
        }
        manifest.update_max_field_id();

        Ok(manifest)
    }

    /// Remove data files whose fields are all tombstoned (-2); they hold no
    /// live data. Returns the ids of the fragments that lost a file.
    fn remove_tombstoned_data_files(fragments: &mut [Fragment]) -> Vec<u64> {
        let mut cleaned_fragment_ids = Vec::new();
        for fragment in fragments {
            let num_files = fragment.files.len();
            fragment.files.retain(|file| {
                // Keep file if it has at least one non-tombstoned field
                file.fields.iter().any(|&field_id| field_id != -2)
            });
            if fragment.files.len() != num_files {
                cleaned_fragment_ids.push(fragment.id);
            }
        }
        cleaned_fragment_ids
    }

    /// Ids of every fragment whose content [`Self::build_manifest`] may change
    /// relative to the manifest it builds on: fragments the operation adds,
    /// replaces, modifies or removes. Every other fragment is carried over
    /// unchanged, so its encoded bytes can be reused.
    ///
    /// New fragments with id 0 are left out: they are assigned fresh ids,
    /// which no fragment of the previous manifest has.
    ///
    /// `None` for operations that may rewrite any fragment; those re-encode
    /// every fragment.
    fn changed_fragment_ids(&self) -> Option<Vec<u64>> {
        let ids = |fragments: &[Fragment]| {
            fragments
                .iter()
                .map(|f| f.id)
                .filter(|&id| id != 0)
                .collect::<Vec<_>>()
        };
        match &self.operation {
            Operation::Delete {
                updated_fragments,
                deleted_fragment_ids,
                ..
            } => {
                let mut changed: Vec<u64> = updated_fragments.iter().map(|f| f.id).collect();
                changed.extend(deleted_fragment_ids);
                Some(changed)
            }
            Operation::Update {
                removed_fragment_ids,
                updated_fragments,
                new_fragments,
                updated_fragment_offsets,
                ..
            } => {
                let mut changed: Vec<u64> = updated_fragments.iter().map(|f| f.id).collect();
                changed.extend(removed_fragment_ids);
                changed.extend(ids(new_fragments));
                if let Some(UpdatedFragmentOffsets(offsets)) = updated_fragment_offsets {
                    changed.extend(offsets.keys());
                }
                Some(changed)
            }
            Operation::Rewrite { groups, .. } => Some(
                groups
                    .iter()
                    .flat_map(|group| {
                        let old = group.old_fragments.iter().map(|f| f.id);
                        old.chain(ids(&group.new_fragments))
                    })
                    .collect(),
            ),
            Operation::DataReplacement { replacements, .. } => Some(
                replacements
                    .iter()
                    .map(|DataReplacementGroup(fragment_id, _)| *fragment_id)
                    .collect(),
            ),
            Operation::DataOverlay { groups } => {
                Some(groups.iter().map(|group| group.fragment_id).collect())
            }
            Operation::CreateIndex { .. }
            | Operation::ReserveFragments { .. }
            | Operation::UpdateConfig { .. }
            | Operation::UpdateBases { .. }
            | Operation::UpdateMemWalState { .. } => Some(vec![]),
            Operation::Append { .. }
            | Operation::Overwrite { .. }
            | Operation::Merge { .. }
            | Operation::Project { .. }
            | Operation::Restore { .. }
            | Operation::Clone { .. }
            | Operation::CompositeOperation(_)
            | Operation::Unknown { .. } => None,
        }
    }

    /// Remove overlays that no longer supply any field in the schema.
    fn retain_relevant_overlays(fragments: &mut [Fragment], remaining_field_ids: &HashSet<i32>) {
        for fragment in fragments {
            fragment.overlays.retain(|overlay| {
                overlay
                    .data_file
                    .fields
                    .iter()
                    .any(|field_id| remaining_field_ids.contains(field_id))
            });
        }
    }

    /// Coverage of an index that a rewrite invalidates: the rewritten fragments are
    /// removed and the fragments they became are *not* added.
    fn drop_rewritten_fragments(old: &RoaringBitmap, groups: &[RewriteGroup]) -> RoaringBitmap {
        let mut new_bitmap = old.clone();
        for group in groups {
            for old_fragment in &group.old_fragments {
                new_bitmap.remove(old_fragment.id as u32);
            }
        }
        new_bitmap
    }
}

#[cfg(test)]
mod tests;
