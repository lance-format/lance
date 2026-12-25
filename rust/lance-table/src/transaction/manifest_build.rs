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
    FLAG_STABLE_ROW_IDS, INDEX_MINOR_VERSIONS_KEY, ZONE_WRITE_SEEDS_CONFIG_PREFIX,
    ZONE_WRITE_SEEDS_VERSION_KEY, apply_feature_flags, apply_index_minor_versions,
    apply_index_object_metadata_flag, apply_local_fragment_alias_flag,
    apply_row_addr_index_feature_flag, apply_zone_write_seeds_version_config,
    enable_managed_blobs_for_new_table, ensure_can_read_manifest, ensure_can_write_manifest,
    inherit_sticky_feature_flags, managed_blobs_enabled, settings_with_prefix,
    validate_auto_cleanup_config, validate_non_reusable_field_id_flags,
    validate_written_auto_cleanup_interval, validate_zone_write_seeds_config,
};
use crate::format::clustering::{ChangedReferences, validate_clustering_of};

// The clustering object visits the last `build_manifest` performed, so a test
// can assert on the real commit path rather than on the accumulator alone.
#[cfg(test)]
thread_local! {
    static LAST_CLUSTERING_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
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
    let unsupported = |manifest: &Manifest, field: &lance_core::datatypes::Field| {
        field.is_blob_v2()
            || matches!(
                manifest.data_storage_format.lance_file_format(),
                ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
            )
    };
    let already_nested: HashSet<i32> = parent
        .map(|parent| {
            parent
                .schema
                .nested_blob_fields()
                .filter(|prior| unsupported(parent, prior))
                .map(|prior| prior.id)
                .collect()
        })
        .unwrap_or_default();
    manifest.schema.check_blob_nesting(|field| {
        unsupported(manifest, field) && !already_nested.contains(&field.id)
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
        let sequence = read_row_ids(&data[..])?;
        let encoded = write_row_ids(&sequence.reencode());
        // Smaller wins. So does breaking `Range` runs that a reader would fold
        // across a gap: the row id index then sees one interval covering every
        // piece in between, which cost one table 278 GB of merged map; on that
        // table the fragments concerned grew by 4 MB in all.
        if encoded.len() < data.len() || sequence.range_runs_span_a_gap() {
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

    fn assign_fragment_id(fragment: &mut Fragment, next_fragment_id: &mut u64) -> Result<()> {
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
        // The production commit loop calls this path directly, so the only
        // operation that applies a definitions list has to be enforced here
        // rather than in the convenience wrapper: anything else would ignore
        // the caller's list and report success.
        if config.clustering_definitions().is_some()
            && !matches!(self.operation, Operation::UpdateConfig { .. })
        {
            return Err(Error::invalid_input(
                "a complete clustering definitions list can only be committed with UpdateConfig",
            ));
        }
        if prepared.manifest_version() != current_manifest.map(|manifest| manifest.version) {
            return Err(Error::invalid_input(format!(
                "the index list was prepared against manifest version {:?} but the manifest \
                 being built on is at version {:?}; every commit attempt prepares against the \
                 manifest it builds on",
                prepared.manifest_version(),
                current_manifest.map(|manifest| manifest.version)
            )));
        }
        // The tagged-table write gate, run again at this chokepoint (it is
        // pure) so a build cannot skip it whatever prepared the list.
        crate::system_index::frag_reuse::gate::classify(
            &self.operation,
            current_manifest,
            prepared.original(),
            prepared.frag_reuse_update(),
            config.migration_next_row_id(),
        )?;
        let (original_indices, prepared_indices, frag_reuse) = prepared.into_parts();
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

        if config.use_stable_row_ids()
            && config.migration_next_row_id().is_none()
            && current_manifest
                .map(|m| !m.uses_stable_row_ids())
                .unwrap_or_default()
        {
            return Err(Error::not_supported_source(
                "This dataset was not created with the stable row ids feature.  Please run `migrate_to_stable_row_ids` before attempting to use stable row ids".into(),
            ));
        }

        // The fragment-reuse index is internal bookkeeping registered by
        // compaction with deferred index remap, not something a user can
        // meaningfully drop and recreate, so it must not gate the migration.
        // It is dropped from the migrated manifest below, which is what makes
        // ignoring it here safe. Every other index, including the MemWAL
        // index, still blocks: only the fragment-reuse index is known to be
        // discardable.
        let blocking_indices: Vec<&str> = original_indices
            .iter()
            .filter(|idx| idx.name != FRAG_REUSE_INDEX_NAME)
            .map(|idx| idx.name.as_str())
            .collect();
        if config.migration_next_row_id().is_some() && !blocking_indices.is_empty() {
            return Err(Error::invalid_input(format!(
                "Cannot migrate to stable row IDs while indexes exist on the dataset. \
                 Drop the following indexes first, then re-run the migration, and \
                 recreate them afterwards: {}",
                blocking_indices.join(", ")
            )));
        }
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
        let mut final_indices = prepared_indices;
        // Only the labels this operation introduces or changes; fragments and
        // segments carried over from the current manifest are already valid,
        // so metadata-only commits contribute nothing and do no per-object
        // clustering work.
        let mut changed_clustering_references = ChangedReferences::default();

        // No index needs the fragment reuse history from before a stable-row-id
        // migration.
        if config.migration_next_row_id().is_some() {
            final_indices.retain(|idx| idx.name != FRAG_REUSE_INDEX_NAME);
        }

        // The original list, as read from the current manifest and before
        // any preparation, so coverage can be compared against what each
        // logical index looked like going in. Only tables with a MemWAL
        // index maintain coverage, so every other commit -- and the segment
        // clones this costs -- pays nothing.
        let mem_wal_segments_before = original_indices
            .iter()
            .any(|idx| idx.name == MEM_WAL_INDEX_NAME)
            .then(|| Self::logical_index_segments(&original_indices));

        let mut next_row_id = {
            // Only use row ids if the feature flag is set already, or this is
            // a migration activation that explicitly provides the next_row_id.
            match (current_manifest, config.use_stable_row_ids()) {
                (Some(manifest), _) if manifest.reader_feature_flags & FLAG_STABLE_ROW_IDS != 0 => {
                    Some(manifest.next_row_id)
                }
                (None, true) => Some(0),
                (_, false) => None,
                (Some(_), true) => {
                    // Migration activation: use the provided next_row_id.
                    if let Some(migration_nri) = config.migration_next_row_id() {
                        Some(migration_nri)
                    } else {
                        return Err(Error::not_supported_source(
                            "This dataset was not created with the stable row ids feature.  Please run `migrate_to_stable_row_ids` before attempting to use stable row ids".into(),
                        ));
                    }
                }
            }
        };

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
            Operation::Append { fragments } => {
                final_fragments.extend(maybe_existing_fragments?.clone());
                let mut new_fragments =
                    Self::fragments_with_ids(fragments.clone(), &mut fragment_id)
                        .collect::<Result<Vec<_>>>()?;
                if let Some(next_row_id) = &mut next_row_id {
                    init_fresh_fragment_row_metadata(next_row_id, &mut new_fragments, new_version)?;
                }
                for fragment in &new_fragments {
                    changed_clustering_references.fragment(fragment);
                }
                final_fragments.extend(new_fragments);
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

        let blob_v2_fields = Self::legacy_blobs_written_as_v2(&schema, &final_fragments)?;
        if !blob_v2_fields.is_empty() {
            Self::promote_blobs_to_v2(
                &mut schema,
                blob_v2_fields,
                current_manifest.map(Manifest::max_field_id).unwrap_or(-1),
            )?;
        }
        let mut manifest = Self::assemble_manifest(
            self.tag.as_deref(),
            current_manifest,
            schema,
            final_fragments,
            &final_indices,
            reference_paths,
            overwrite_storage_format,
            changed_fragment_ids.as_deref(),
            config,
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
        check_blob_nesting(
            &manifest,
            current_manifest.filter(|_| !matches!(self.operation, Operation::Overwrite { .. })),
        )?;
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

        apply_range_segments(&mut manifest, current_manifest)?;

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
        #[cfg(test)]
        LAST_CLUSTERING_VISITS.with(|cell| cell.set(changed_clustering_references.visits()));
        validate_clustering_of(&manifest, &changed_clustering_references)?;

        validate_non_reusable_field_id_flags(&manifest)?;
        Ok(Ok((manifest, final_indices)))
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

        manifest.update_max_fragment_id();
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
            Operation::Append { fragments } => Some(ids(fragments)),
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
            Operation::Overwrite { .. }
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
mod tests {
    use super::*;
    use crate::feature_flags::{FLAG_OBJECT_METADATA, FLAG_ZONE_WRITE_SEEDS};
    use crate::format::overlay::{OverlayCoverage, TOMBSTONE_FIELD_ID};
    use crate::format::pb;
    use crate::format::{
        DeletionFile, DeletionFileType, ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID,
        ROW_LAST_UPDATED_AT_VERSION_FIELD_ID, RowDatasetVersionMeta, RowDatasetVersionSequence,
        RowIdMeta,
    };
    use crate::rowids::{RowIdSequence, write_row_ids};
    use crate::transaction::test_support::{
        created_at_versions, default_build_config, last_updated_at_versions,
        make_stable_row_id_manifest, overlay_with_field, sample_index_metadata, sample_manifest,
        tagged_entry,
    };
    use crate::transaction::{DataOverlayGroup, UpdateMode, validate_operation};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_core::datatypes::Schema as LanceSchema;
    use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
    use lance_io::utils::CachedFileSize;
    use rstest::rstest;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::num::NonZero;
    use std::sync::Arc;
    use uuid::Uuid;

    /// Fragment 0 is the live destination of a rewrite that retired
    /// fragment 5; the entry carries that one transition inline.
    fn tagged_sample_manifest() -> (Manifest, IndexMetadata) {
        let mut manifest = sample_manifest();
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        (manifest, tagged_entry(&[(&[5], &[0])]))
    }

    fn row_mutation(kind: &str) -> Operation {
        match kind {
            "delete" => Operation::Delete {
                updated_fragments: vec![],
                deleted_fragment_ids: vec![0],
                predicate: "true".into(),
            },
            "update" => crate::transaction::test_support::update_txn(vec![]).operation,
            "config" => Operation::UpdateConfig {
                config_updates: None,
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
            _ => unreachable!(),
        }
    }

    /// Deletes, row-rewriting updates, config updates, projections and merges
    /// that rewrite no column touch deletion vectors, new fragments, the
    /// schema or the manifest config only: the tagged entry is carried
    /// through unchanged and the mutation commits.
    #[rstest::rstest]
    #[case::delete("delete")]
    #[case::update("update")]
    #[case::config("config")]
    #[case::project("project")]
    #[case::merge("merge")]
    fn tagged_history_allows_row_mutations(#[case] kind: &str) {
        let (manifest, fri) = tagged_sample_manifest();
        let operation = match kind {
            "project" => Operation::Project {
                schema: manifest.schema.clone(),
                preserves_nullability: true,
            },
            "merge" => Operation::Merge {
                fragments: manifest.fragments.as_ref().clone(),
                schema: manifest.schema.clone(),
                preserves_nullability: true,
            },
            _ => row_mutation(kind),
        };
        let transaction = Transaction::new(manifest.version, operation, None);
        let (_, indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![fri.clone()],
                "txn",
                &default_build_config(),
            )
            .unwrap();
        let carried = indices
            .iter()
            .find(|idx| idx.name == crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
            .expect("the tagged entry is carried through");
        assert_eq!(carried.uuid, fri.uuid);
        assert_eq!(carried.index_version, fri.index_version);
    }

    /// An overwrite replaces every fragment and drops every index, the tagged
    /// entry included; the sticky flag keeps the tagged record form.
    #[test]
    fn tagged_history_overwrite_discards_the_entry() {
        let (manifest, fri) = tagged_sample_manifest();
        let transaction = Transaction::new(
            manifest.version,
            Operation::Overwrite {
                fragments: vec![Fragment::new(0)],
                schema: manifest.schema.clone(),
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        );
        let (new_manifest, indices) = transaction
            .build_manifest(Some(&manifest), vec![fri], "txn", &default_build_config())
            .unwrap();
        assert!(indices.is_empty(), "{indices:?}");
        assert_ne!(
            new_manifest.reader_feature_flags & FLAG_FRAGMENT_REUSE_INDEX,
            0
        );
    }

    /// The stable row id migration commits a `Merge` with the activation
    /// marker; it is refused while a tagged entry exists.
    #[test]
    fn tagged_history_refuses_stable_row_id_migration() {
        let (manifest, fri) = tagged_sample_manifest();
        let transaction = Transaction::new(
            manifest.version,
            Operation::Merge {
                fragments: manifest.fragments.as_ref().clone(),
                schema: manifest.schema.clone(),
                preserves_nullability: true,
            },
            None,
        );
        let config = default_build_config().with_migration_next_row_id(100);
        let error = transaction
            .build_manifest(Some(&manifest), vec![fri], "txn", &config)
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(
            error.to_string().contains("stable row id migration"),
            "{error}"
        );
    }

    /// The manifest's only fragment, 0, carries field 0 in `path`.
    fn manifest_with_file(path: &str) -> Manifest {
        let mut manifest = sample_manifest();
        manifest.fragments = Arc::new(vec![Fragment::new(0).with_file(
            path,
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
        )]);
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest
    }

    /// A user segment on field 0 built from fragment 5, which the rewrite
    /// that produced fragment 0 retired: the entry's history says so, and
    /// the segment covers fragment 0 only through it.
    fn translating_segment_and_entry() -> (IndexMetadata, IndexMetadata) {
        let mut segment = sample_index_metadata("id_idx");
        segment.fragment_bitmap = Some([5u32].into_iter().collect());
        (segment, tagged_entry(&[(&[5], &[0])]))
    }

    fn user_bitmap(indices: &[IndexMetadata]) -> RoaringBitmap {
        indices
            .iter()
            .find(|idx| idx.name == "id_idx")
            .unwrap()
            .fragment_bitmap
            .clone()
            .unwrap()
    }

    /// The three in-place column rewrites of field 0 on fragment 0.
    fn in_place_rewrite(kind: &str, manifest: &Manifest, fields: Vec<u32>) -> Operation {
        match kind {
            "update" => {
                let mut update = crate::transaction::test_support::update_txn(vec![]);
                let Operation::Update {
                    updated_fragments,
                    fields_modified,
                    ..
                } = &mut update.operation
                else {
                    unreachable!()
                };
                *updated_fragments = vec![Fragment::new(0)];
                *fields_modified = fields;
                update.operation
            }
            "merge" => Operation::Merge {
                fragments: vec![Fragment::new(0).with_file(
                    "b.lance",
                    fields.iter().map(|f| *f as i32).collect(),
                    vec![0],
                    ConcreteFileVersion::V2_0,
                    None,
                )],
                schema: manifest.schema.clone(),
                preserves_nullability: true,
            },
            "data_replacement" => Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(
                    0,
                    DataFile::new(
                        "b.lance",
                        fields.iter().map(|f| *f as i32).collect(),
                        vec![0],
                        ConcreteFileVersion::V2_0,
                        None,
                        None,
                    ),
                )],
                data_change: true,
            },
            _ => unreachable!(),
        }
    }

    #[rstest]
    #[case::update("update")]
    #[case::merge("merge")]
    #[case::data_replacement("data_replacement")]
    fn legacy_rewrite_rejects_unknown_index_coverage(
        #[case] kind: &str,
        #[values(false, true)] tagged: bool,
    ) {
        let mut manifest = manifest_with_file("a.lance");
        let mut indices = vec![sample_index_metadata("id_idx")];
        indices[0].fragment_bitmap = None;
        if tagged {
            indices.push(tagged_entry(&[(&[5], &[0])]));
        } else {
            manifest.reader_feature_flags &= !FLAG_FRAGMENT_REUSE_INDEX;
            manifest.writer_feature_flags &= !FLAG_FRAGMENT_REUSE_INDEX;
        }
        let mut operation = in_place_rewrite(kind, &manifest, vec![0]);
        if let Operation::Update { update_mode, .. } = &mut operation {
            *update_mode = Some(UpdateMode::RewriteColumns);
        }
        let transaction = Transaction::new(manifest.version, operation, None);
        let error = transaction
            .build_manifest(Some(&manifest), indices, "txn", &default_build_config())
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        let message = error.to_string();
        assert!(message.contains("id_idx"), "{message}");
        assert!(message.contains("unknown fragment coverage"), "{message}");
        assert!(message.contains("Migrate or rebuild"), "{message}");
    }

    #[rstest]
    #[case::parent_rewritten(0, 1)]
    #[case::child_rewritten(1, 0)]
    fn legacy_rewrite_rejects_unknown_nested_index_coverage(
        #[case] rewritten: u32,
        #[case] indexed: i32,
    ) {
        let mut manifest = sample_manifest();
        manifest.schema = LanceSchema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "s",
            DataType::Struct(vec![ArrowField::new("child", DataType::Int32, true)].into()),
            true,
        )]))
        .unwrap();
        let mut index = sample_index_metadata("nested_idx");
        index.fields = vec![indexed];
        index.fragment_bitmap = None;
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite("update", &manifest, vec![rewritten]),
            None,
        );
        let error = transaction
            .build_manifest(Some(&manifest), vec![index], "txn", &default_build_config())
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("nested_idx"));
        assert!(error.to_string().contains("unknown fragment coverage"));
    }

    /// Only an operation that writes the opt-in key activates minor-version
    /// tracking: a key an older client left behind is not an opt-in.
    #[rstest]
    #[case::inherited(None, 0)]
    #[case::written(Some("true"), crate::feature_flags::FLAG_INDEX_MINOR_VERSIONS)]
    fn index_minor_versions_activate_only_when_written(
        #[case] written: Option<&str>,
        #[case] expected: u64,
    ) {
        use crate::feature_flags::{FLAG_INDEX_MINOR_VERSIONS, INDEX_MINOR_VERSIONS_KEY};
        let mut manifest = sample_manifest();
        manifest
            .config
            .insert(INDEX_MINOR_VERSIONS_KEY.to_string(), "true".to_string());
        let operation = match written {
            None => Operation::ReserveFragments { num_fragments: 1 },
            Some(value) => Operation::UpdateConfig {
                config_updates: Some(crate::transaction::UpdateMap {
                    update_entries: vec![(INDEX_MINOR_VERSIONS_KEY, Some(value)).into()],
                    replace: false,
                }),
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
        };
        let (next, _) = Transaction::new(manifest.version, operation, None)
            .build_manifest(Some(&manifest), Vec::new(), "txn", &default_build_config())
            .unwrap();
        assert_eq!(
            next.writer_feature_flags & FLAG_INDEX_MINOR_VERSIONS,
            expected
        );
    }

    #[rstest]
    #[case::append("append")]
    #[case::update("update")]
    #[case::merge("merge")]
    #[case::rewrite("rewrite")]
    fn legacy_fragment_claim_rejects_stale_index_coverage(#[case] kind: &str) {
        let manifest = sample_manifest_with_fragments(0..3);
        let mut index = sample_index_metadata("id_idx");
        index.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 2]));
        let config = default_build_config();
        let delete = Transaction::new(
            manifest.version,
            Operation::Delete {
                updated_fragments: vec![],
                deleted_fragment_ids: vec![1],
                predicate: "id = 1".into(),
            },
            None,
        );
        let (manifest, indices) = delete
            .build_manifest(Some(&manifest), vec![index], "delete", &config)
            .unwrap();
        assert!(indices[0].fragment_bitmap.as_ref().unwrap().contains(1));
        let reserve = Transaction::new(
            manifest.version,
            Operation::ReserveFragments { num_fragments: 1 },
            None,
        );
        let (manifest, indices) = reserve
            .build_manifest(Some(&manifest), indices, "reserve", &config)
            .unwrap();
        assert_eq!(manifest.max_fragment_id(), Some(3));

        for id in [1, 3] {
            let new_fragments = vec![Fragment::new(id)];
            let operation = match kind {
                "append" => Operation::Append {
                    fragments: new_fragments,
                },
                "update" => crate::transaction::test_support::update_txn(new_fragments).operation,
                "merge" => Operation::Merge {
                    fragments: manifest
                        .fragments
                        .iter()
                        .cloned()
                        .chain(new_fragments)
                        .collect(),
                    schema: manifest.schema.clone(),
                    preserves_nullability: true,
                },
                "rewrite" => Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments: vec![manifest.fragments[0].clone()],
                        new_fragments,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: None,
                },
                _ => unreachable!(),
            };
            let transaction = Transaction::new(manifest.version, operation, None);
            let result =
                transaction.build_manifest(Some(&manifest), indices.clone(), "claim", &config);
            if id == 1 {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }));
                let message = error.to_string();
                assert!(message.contains("Cannot claim fragment id 1"), "{message}");
                assert!(message.contains("id_idx"), "{message}");
            } else {
                let (out, _) = result.unwrap();
                assert!(out.fragments.iter().any(|fragment| fragment.id == 3));
            }
        }
    }

    /// An in-place rewrite of a column that a translating segment indexes,
    /// on a fragment the segment reaches only through the history, is
    /// admitted; the segment cannot withdraw that fragment from its bitmap,
    /// so the whole transition's sources are withdrawn instead and the
    /// segment claims nothing for its destinations (the reader scans them).
    #[rstest::rstest]
    #[case::update("update")]
    #[case::merge("merge")]
    #[case::data_replacement("data_replacement")]
    fn tagged_history_withdraws_in_place_rewrite_covered_only_by_translation(#[case] kind: &str) {
        let manifest = manifest_with_file("a.lance");
        let (segment, fri) = translating_segment_and_entry();
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite(kind, &manifest, vec![0]),
            None,
        );
        let (_, indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![segment, fri.clone()],
                "txn",
                &default_build_config(),
            )
            .unwrap();
        assert!(
            indices.iter().any(|idx| idx.uuid == fri.uuid),
            "entry carried"
        );
        assert!(
            user_bitmap(&indices).is_empty(),
            "{:?}",
            user_bitmap(&indices)
        );
    }

    /// Naming the fragment directly is no way out: a merged segment's bitmap
    /// is the union of its sources' provenance, and pruning the direct id
    /// alone would let the retired sources re-derive the same destination
    /// with the pre-rewrite values inside. Both go.
    #[rstest::rstest]
    #[case::update("update")]
    #[case::merge("merge")]
    #[case::data_replacement("data_replacement")]
    fn tagged_history_withdraws_mixed_provenance_whole(#[case] kind: &str) {
        let manifest = manifest_with_file("a.lance");
        let (mut segment, fri) = translating_segment_and_entry();
        segment.fragment_bitmap = Some([0u32, 5].into_iter().collect());
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite(kind, &manifest, vec![0]),
            None,
        );
        let (_, indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![segment, fri],
                "txn",
                &default_build_config(),
            )
            .unwrap();
        assert!(
            user_bitmap(&indices).is_empty(),
            "{:?}",
            user_bitmap(&indices)
        );
    }

    /// Without a walkable history (a ledger this writer cannot read, or none
    /// at hand) the withdrawal is conservative: every retired fragment of a
    /// segment indexing the rewritten column goes, on the rewritten lineage
    /// or not, and only the live fragments stay. The same rewrite with the
    /// history walkable withdraws just the transition reaching the rewritten
    /// fragment.
    #[test]
    fn tagged_history_without_a_walkable_lineage_withdraws_every_retired_source() {
        use crate::system_index::frag_reuse::lineage::TaggedLineage;
        let entry = tagged_entry(&[(&[5], &[0]), (&[6], &[8])]);
        let mut segment = sample_index_metadata("id_idx");
        segment.fragment_bitmap = Some([0u32, 5, 6, 7].into_iter().collect());
        let live: RoaringBitmap = [0u32, 7, 8].into_iter().collect();

        let unwalkable = TaggedLineage::new(&entry, None);
        assert!(!unwalkable.has_ledger());
        let mut indices = vec![segment.clone()];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&unwalkable),
            &live,
            &[(0, vec![0])],
        );
        assert_eq!(
            user_bitmap(&indices),
            [7u32].into_iter().collect::<RoaringBitmap>(),
            "the rewritten fragment and every retired fragment go"
        );

        let walkable = TaggedLineage::from_indices_with_ledger(&[entry], None)
            .unwrap()
            .unwrap();
        let mut indices = vec![segment];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&walkable),
            &live,
            &[(0, vec![0])],
        );
        assert_eq!(
            user_bitmap(&indices),
            [6u32, 7].into_iter().collect::<RoaringBitmap>(),
            "only the transition reaching fragment 0 is withdrawn"
        );
    }

    /// What a withdrawal leaves, per logical index name: a segment emptied
    /// while a same-name sibling still has coverage leaves the manifest in
    /// the commit; the last segment of a name stays, empty, as the record of
    /// what to rebuild; a segment without a bitmap has unknown coverage and
    /// is neither withdrawn from nor counted as empty.
    #[test]
    fn tagged_history_retires_an_emptied_segment_only_beside_a_serving_sibling() {
        let mut manifest = manifest_with_file("a.lance");
        let mut unrelated_field = manifest.schema.fields[0].clone();
        unrelated_field.id = 1;
        unrelated_field.name = "other".into();
        manifest.schema.fields.push(unrelated_field);
        manifest.fragments = Arc::new(vec![
            Fragment::new(0).with_file(
                "a.lance",
                vec![0],
                vec![0],
                ConcreteFileVersion::V2_0,
                None,
            ),
            Fragment::new(1).with_file(
                "c.lance",
                vec![0],
                vec![0],
                ConcreteFileVersion::V2_0,
                None,
            ),
        ]);
        let (translating, fri) = translating_segment_and_entry();
        let mut sibling = sample_index_metadata("id_idx");
        sibling.uuid = Uuid::new_v4();
        sibling.fragment_bitmap = Some([1u32].into_iter().collect());
        let mut unknown = sample_index_metadata("other_idx");
        unknown.uuid = Uuid::new_v4();
        unknown.fields = vec![1];
        unknown.fragment_bitmap = None;
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite("update", &manifest, vec![0]),
            None,
        );

        // Beside a serving sibling the emptied segment leaves the manifest.
        let (_, indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![
                    translating.clone(),
                    sibling.clone(),
                    unknown.clone(),
                    fri.clone(),
                ],
                "txn",
                &default_build_config(),
            )
            .unwrap();
        let names: Vec<(String, Uuid)> = indices
            .iter()
            .map(|idx| (idx.name.clone(), idx.uuid))
            .collect();
        assert!(
            !names.contains(&("id_idx".to_string(), translating.uuid)),
            "{names:?}"
        );
        assert_eq!(
            indices
                .iter()
                .find(|idx| idx.uuid == sibling.uuid)
                .unwrap()
                .fragment_bitmap,
            sibling.fragment_bitmap,
            "the sibling is untouched"
        );
        assert_eq!(
            indices
                .iter()
                .find(|idx| idx.uuid == unknown.uuid)
                .unwrap()
                .fragment_bitmap,
            None,
            "unknown coverage is neither withdrawn nor emptied"
        );

        // As the last segment of its name it stays, empty.
        let (_, indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![translating.clone(), fri],
                "txn",
                &default_build_config(),
            )
            .unwrap();
        let kept = indices
            .iter()
            .find(|idx| idx.uuid == translating.uuid)
            .expect("the last segment stays");
        assert!(kept.fragment_bitmap.as_ref().unwrap().is_empty());
    }

    /// A segment on an unrelated lineage (fragment 6 rewritten into 8) is
    /// untouched by a rewrite of fragment 0: the history is walked, not
    /// guessed at.
    #[test]
    fn tagged_history_leaves_unrelated_lineage_alone() {
        let manifest = manifest_with_file("a.lance");
        let fri = tagged_entry(&[(&[5], &[0]), (&[6], &[8])]);
        let mut segment = sample_index_metadata("id_idx");
        segment.fragment_bitmap = Some([6u32].into_iter().collect());
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite("update", &manifest, vec![0]),
            None,
        );
        let (_, indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![segment, fri],
                "txn",
                &default_build_config(),
            )
            .unwrap();
        assert_eq!(user_bitmap(&indices), RoaringBitmap::from_iter([6u32]));
    }

    /// Without a supplied ledger an entry whose history is not inline cannot
    /// be walked, and the build refuses rather than guess.
    #[test]
    fn tagged_history_without_readable_history_is_an_error() {
        let manifest = manifest_with_file("a.lance");
        let (segment, mut fri) = translating_segment_and_entry();
        fri.index_details = None;
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite("update", &manifest, vec![0]),
            None,
        );
        let error = transaction
            .build_manifest(
                Some(&manifest),
                vec![segment, fri],
                "txn",
                &default_build_config(),
            )
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("history"), "{error}");
    }

    /// A segment whose bitmap is entirely live has the fragment pruned as on
    /// an untagged table; a translating segment that does not index the
    /// rewritten field, or whose rows the history moves elsewhere, is
    /// untouched. The entry is carried through in every case.
    #[rstest::rstest]
    #[case::update_direct("update", "direct")]
    #[case::merge_direct("merge", "direct")]
    #[case::data_replacement_direct("data_replacement", "direct")]
    #[case::update_unindexed_field("update", "unindexed_field")]
    #[case::merge_unindexed_field("merge", "unindexed_field")]
    #[case::update_off_lineage("update", "off_lineage")]
    fn tagged_history_prunes_or_keeps_what_the_history_says(
        #[case] kind: &str,
        #[case] shape: &str,
    ) {
        let manifest = manifest_with_file("a.lance");
        let (mut segment, mut fri) = translating_segment_and_entry();
        let mut fields = vec![0];
        match shape {
            "direct" => segment.fragment_bitmap = Some([0u32].into_iter().collect()),
            "unindexed_field" => fields = vec![1],
            // Fragment 5 was rewritten into 7, not into the rewritten 0.
            "off_lineage" => fri = tagged_entry(&[(&[5], &[7])]),
            _ => unreachable!(),
        }
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite(kind, &manifest, fields),
            None,
        );
        let (_, indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![segment.clone(), fri.clone()],
                "txn",
                &default_build_config(),
            )
            .unwrap();
        let carried = indices
            .iter()
            .find(|idx| idx.name == crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
            .expect("the tagged entry is carried through");
        assert_eq!(carried.uuid, fri.uuid);
        let user = indices.iter().find(|idx| idx.name == "id_idx").unwrap();
        let expected: RoaringBitmap = if shape == "direct" {
            // Fragment 0 was rewritten: withdrawn from the segment.
            RoaringBitmap::new()
        } else {
            segment.fragment_bitmap.unwrap()
        };
        assert_eq!(user.fragment_bitmap.as_ref().unwrap(), &expected, "{shape}");
    }

    /// A user index is created, replaced or dropped on a tagged table like on
    /// any other: the entry is carried through untouched.
    #[test]
    fn tagged_history_allows_user_index_create_index() {
        let (manifest, fri) = tagged_sample_manifest();
        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![sample_index_metadata("id_idx")],
                removed_indices: vec![],
            },
            None,
        );
        let (_, indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![fri.clone()],
                "txn",
                &default_build_config(),
            )
            .unwrap();
        assert!(indices.iter().any(|idx| idx.name == "id_idx"));
        let carried = indices.iter().find(|idx| idx.uuid == fri.uuid).unwrap();
        assert_eq!(carried.index_details, fri.index_details);
        assert_eq!(carried.fragment_bitmap, fri.fragment_bitmap);
    }

    /// Recording MemWAL compaction progress on a tagged table replaces the
    /// MemWAL entry and carries the history and the user segment through
    /// unchanged.
    #[test]
    fn tagged_history_allows_mem_wal_state_update() {
        let (manifest, fri) = tagged_sample_manifest();
        let user = sample_index_metadata("id_idx");
        let mem_wal = new_mem_wal_index_meta(manifest.version, Default::default()).unwrap();
        let shard = Uuid::new_v4();
        let transaction = Transaction::new(
            manifest.version,
            Operation::UpdateMemWalState {
                dir_id: String::new(),
                compacted_sstables: vec![CompactedSsTable::new(shard, 3)],
            },
            None,
        );
        let (built, indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![fri.clone(), user.clone(), mem_wal.clone()],
                "txn",
                &default_build_config(),
            )
            .unwrap();
        assert_eq!(built.fragments.len(), manifest.fragments.len());
        assert_eq!(indices.len(), 3);
        let carried_fri = indices.iter().find(|idx| idx.uuid == fri.uuid).unwrap();
        assert_eq!(carried_fri.index_details, fri.index_details);
        assert_eq!(carried_fri.fragment_bitmap, fri.fragment_bitmap);
        assert_eq!(carried_fri.index_version, fri.index_version);
        let carried_user = indices.iter().find(|idx| idx.uuid == user.uuid).unwrap();
        assert_eq!(carried_user.fragment_bitmap, user.fragment_bitmap);
        assert_eq!(carried_user.dataset_version, user.dataset_version);
        let updated = indices
            .iter()
            .find(|idx| idx.name == MEM_WAL_INDEX_NAME)
            .unwrap();
        assert_ne!(updated.uuid, mem_wal.uuid);
        assert_eq!(updated.dataset_version, built.version);
        let details = load_mem_wal_index_details(updated.clone()).unwrap();
        assert_eq!(
            details.compacted_sstables,
            vec![CompactedSsTable::new(shard, 3)]
        );
    }

    #[rstest::rstest]
    #[case::bare_rewrite("bare_rewrite")]
    #[case::rewrite_with_v0_entry("rewrite_with_v0_entry")]
    fn tagged_history_rejects_unsupported_transactions(#[case] kind: &str) {
        let (manifest, fri) = tagged_sample_manifest();
        let operation = match kind {
            // A rewrite carrying no entry, or a v0 entry, would splice away
            // the tagged history; only a tagged entry may replace one. The
            // bare rewrite touches fragment 0, which the entry's bitmap
            // covers (a bare rewrite of only uncovered fragments is allowed,
            // see `tagged_history_allows_rewrite_of_uncovered_fragments`).
            "bare_rewrite" => Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: vec![Fragment::new(0)],
                    new_fragments: vec![Fragment::new(10)],
                }],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
            "rewrite_with_v0_entry" => {
                let mut v0_entry = fri.clone();
                v0_entry.index_version = 0;
                Operation::Rewrite {
                    groups: vec![],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(v0_entry),
                }
            }
            _ => unreachable!(),
        };
        let transaction = Transaction::new(manifest.version, operation, None);
        let error = transaction
            .build_manifest(Some(&manifest), vec![fri], "txn", &default_build_config())
            .unwrap_err();
        if kind == "bare_rewrite" {
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("carries no fragment reuse transition"),
                "{error}"
            );
        } else {
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
            assert!(
                error.to_string().contains("Tagged FRI history maintenance"),
                "{error}"
            );
        }
    }

    #[rstest::rstest]
    #[case::untagged_table(false)]
    #[case::tagged_table(true)]
    fn tagged_snapshot_replace_rejected(#[case] table_is_tagged: bool) {
        // A pre-assembled tagged entry that did not come from the commit
        // path's assembly (a `ReplaceEntry` snapshot) has bypassed
        // validation and may be stale; it must be rejected at the manifest
        // chokepoint regardless of the table's current state.
        let mut manifest = sample_manifest();
        let mut current_indices = vec![];
        if table_is_tagged {
            manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
            manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
            let mut current =
                sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
            current.fields.clear();
            current_indices.push(current);
        }
        let mut entry =
            sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
        entry.fields.clear();
        let transaction = Transaction::new(
            manifest.version,
            Operation::Rewrite {
                groups: vec![],
                rewritten_indices: vec![],
                frag_reuse_index: Some(entry),
            },
            None,
        );
        let error = transaction
            .build_manifest(
                Some(&manifest),
                current_indices,
                "txn",
                &default_build_config(),
            )
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("must be assembled"), "{error}");
    }

    #[test]
    fn v0_snapshot_replace_rejected_on_flag_carrying_manifest_without_entry() {
        // The sticky flag alone forbids a v0 snapshot: a trim may have
        // deleted the fully drained tagged entry, but the flag survives and
        // remains the final authority on the record form. Publishing the
        // snapshot would silently downgrade the table to v0.
        let mut manifest = sample_manifest();
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        let mut entry =
            sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
        entry.fields.clear();
        entry.index_version = 0;
        let transaction = Transaction::new(
            manifest.version,
            Operation::Rewrite {
                groups: vec![],
                rewritten_indices: vec![],
                frag_reuse_index: Some(entry),
            },
            None,
        );
        let error = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("sticky feature flag"), "{error}");
    }

    #[test]
    fn tagged_history_allows_rewrite_of_uncovered_fragments() {
        // Deferred compaction of never-covered fragments commits a plain
        // rewrite (no entry, no intent): it cannot invalidate provenance or
        // the recorded lineage, so the tagged gate admits it.
        let mut manifest = sample_manifest_with_fragments(0..6);
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        let mut fri = sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
        fri.fields.clear();
        assert_eq!(
            fri.fragment_bitmap.as_ref().unwrap(),
            &roaring::RoaringBitmap::from_iter([0u32])
        );
        let transaction = Transaction::new(
            manifest.version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: vec![Fragment::new(5)],
                    new_fragments: vec![Fragment::new(10)],
                }],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
            None,
        );
        let (_, final_indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![fri.clone()],
                "txn",
                &default_build_config(),
            )
            .unwrap();
        // The tagged entry rides through untouched.
        assert!(final_indices.iter().any(|idx| idx.uuid == fri.uuid));
    }

    #[test]
    fn out_of_range_transition_source_id_rejected() {
        // Fragment ids in the reuse domain are bounded by the row-address
        // fragment space; an oversized id must error instead of silently
        // truncating into an alias of another fragment.
        let error = crate::transaction::reordered_sources(&[
            crate::format::pb::fragment_reuse_index_details::Transition {
                sources: vec![
                    crate::format::pb::fragment_reuse_index_details::FragmentDigest {
                        id: u64::from(u32::MAX) + 1,
                        physical_rows: 4,
                        num_deleted_rows: 0,
                    },
                ],
                destinations: vec![],
                mapping: None,
            },
        ])
        .unwrap_err();
        assert!(error.to_string().contains("row-address range"), "{error}");
    }

    #[test]
    fn tagged_history_allows_rewrite_appending_tagged_entry() {
        let mut manifest = sample_manifest();
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        let mut current =
            sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
        current.fields.clear();
        current.dataset_version = 7;
        let mut appended =
            sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
        appended.fields.clear();

        let transaction = Transaction::new(
            manifest.version,
            Operation::Rewrite {
                groups: vec![],
                rewritten_indices: vec![],
                frag_reuse_index: Some(appended.clone()),
            },
            None,
        );
        let config = default_build_config();
        let prepared = transaction
            .prepare_indices(
                Some(&manifest),
                vec![current.clone()],
                &config,
                None,
                FragReuseUpdate::Rewrite(Arc::new(crate::transaction::TaggedRewriteAssembly {
                    entry: appended.clone(),
                    base_entry_version: Some(7),
                    reordered_sources: RoaringBitmap::new(),
                    undeferrable_segments: Vec::new(),
                })),
            )
            .unwrap();
        let (new_manifest, final_indices) = transaction
            .build_manifest_prepared(Some(&manifest), prepared, "txn", &config, None)
            .unwrap();
        // The assembled entry replaced the previous one by name.
        let entries: Vec<_> = final_indices
            .iter()
            .filter(|idx| idx.name == crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
            .collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].uuid, appended.uuid);
        assert_ne!(
            new_manifest.reader_feature_flags & FLAG_FRAGMENT_REUSE_INDEX,
            0
        );
    }

    /// A tagged-table fixture for the CreateIndex gate: the manifest carries
    /// the FRI flags and one tagged entry.
    fn tagged_table_fixture() -> (Manifest, IndexMetadata) {
        let mut manifest = sample_manifest();
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        let mut current =
            sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
        current.fields.clear();
        (manifest, current)
    }

    /// Build with the trim intent the maintenance path settles
    /// (`FragReuseUpdate::Trim`), through the prepared entry.
    fn build_trimmed(
        transaction: &Transaction,
        manifest: &Manifest,
        indices: Vec<IndexMetadata>,
    ) -> Result<(Manifest, Vec<IndexMetadata>)> {
        let config = default_build_config();
        let prepared = transaction.prepare_indices(
            Some(manifest),
            indices,
            &config,
            None,
            FragReuseUpdate::Trim,
        )?;
        transaction.build_manifest_prepared(Some(manifest), prepared, "txn", &config, None)
    }

    /// A CreateIndex replacing a tagged entry without the maintenance path's
    /// derivation intent is a hand-built (possibly stale) trim: rejected.
    #[test]
    fn tagged_trim_without_intent_rejected() {
        let (manifest, current) = tagged_table_fixture();
        let mut replacement =
            sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
        replacement.fields.clear();
        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![replacement],
                removed_indices: vec![current.clone()],
            },
            None,
        );
        let error = transaction
            .build_manifest(
                Some(&manifest),
                vec![current],
                "txn",
                &default_build_config(),
            )
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("cleanup_frag_reuse_index"),
            "{error}"
        );
    }

    /// With the intent, exactly two shapes pass: the entry replaced, or the
    /// entry removed outright (everything trimmed away; flags stay sticky).
    #[rstest::rstest]
    #[case::replace(true)]
    #[case::remove(false)]
    fn tagged_trim_with_intent_accepts_the_safe_shapes(#[case] replace: bool) {
        let (manifest, current) = tagged_table_fixture();
        let new_indices = if replace {
            let mut replacement =
                sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
            replacement.fields.clear();
            vec![replacement]
        } else {
            vec![]
        };
        let expected_uuid = new_indices.first().map(|idx| idx.uuid);
        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices,
                removed_indices: vec![current.clone()],
            },
            None,
        );
        let (new_manifest, final_indices) =
            build_trimmed(&transaction, &manifest, vec![current]).unwrap();
        let entries: Vec<_> = final_indices
            .iter()
            .filter(|idx| idx.name == crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
            .collect();
        assert_eq!(entries.first().map(|idx| idx.uuid), expected_uuid);
        // Sticky bits survive even full removal.
        assert_ne!(
            new_manifest.reader_feature_flags & FLAG_FRAGMENT_REUSE_INDEX,
            0
        );
    }

    /// Even with the intent, a trim whose removed identity no longer matches
    /// the current entry was derived against a stale version: rejected, so a
    /// replay cannot splice away a concurrent append.
    #[test]
    fn tagged_trim_with_stale_identity_rejected() {
        let (manifest, current) = tagged_table_fixture();
        let mut stale = current.clone();
        stale.uuid = Uuid::new_v4();
        let mut replacement =
            sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
        replacement.fields.clear();
        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![replacement],
                removed_indices: vec![stale],
            },
            None,
        );
        let error = build_trimmed(&transaction, &manifest, vec![current]).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("stale"), "{error}");
    }

    /// A trim mixing user indices into the same commit is not a shape the
    /// maintenance path produces; rejected even with the intent.
    #[test]
    fn tagged_trim_mixed_with_user_indices_rejected() {
        let (manifest, current) = tagged_table_fixture();
        let mut replacement =
            sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
        replacement.fields.clear();
        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![replacement, sample_index_metadata("id_idx")],
                removed_indices: vec![current.clone()],
            },
            None,
        );
        let error = build_trimmed(&transaction, &manifest, vec![current]).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    }

    #[test]
    fn frag_reuse_rewrite_guards_base_entry_version() {
        let mut manifest = sample_manifest();
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        let mut current =
            sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
        current.fields.clear();
        current.dataset_version = 7;
        let mut appended =
            sample_index_metadata(crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
        appended.fields.clear();

        // Assembled against a different entry (base None while the manifest
        // holds version 7): splicing would replace that entry's transitions.
        let transaction = Transaction::new(
            manifest.version,
            Operation::Rewrite {
                groups: vec![],
                rewritten_indices: vec![],
                frag_reuse_index: Some(appended.clone()),
            },
            None,
        );
        let config = default_build_config();
        let prepared = transaction
            .prepare_indices(
                Some(&manifest),
                vec![current],
                &config,
                None,
                FragReuseUpdate::Rewrite(Arc::new(crate::transaction::TaggedRewriteAssembly {
                    entry: appended.clone(),
                    base_entry_version: None,
                    reordered_sources: RoaringBitmap::new(),
                    undeferrable_segments: Vec::new(),
                })),
            )
            .unwrap();
        let error = transaction
            .build_manifest_prepared(Some(&manifest), prepared, "txn", &config, None)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("rebuild"), "{error}");
    }

    /// The preparation keeps the original list as read and withdraws on the
    /// prepared list only; the build publishes exactly the prepared list.
    #[rstest::rstest]
    #[case::update("update")]
    #[case::merge("merge")]
    #[case::data_replacement("data_replacement")]
    fn prepare_indices_keeps_original_and_withdraws_prepared(#[case] kind: &str) {
        let manifest = manifest_with_file("a.lance");
        let (segment, fri) = translating_segment_and_entry();
        // A segment on the unrelated F6 -> F8 lineage is untouched.
        let fri = {
            let mut merged = fri;
            merged.index_details = tagged_entry(&[(&[5], &[0]), (&[6], &[8])]).index_details;
            merged.fragment_bitmap = Some([0u32, 5, 6, 8].into_iter().collect());
            merged
        };
        let mut unrelated = sample_index_metadata("other_idx");
        unrelated.fragment_bitmap = Some([6u32].into_iter().collect());
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite(kind, &manifest, vec![0]),
            None,
        );
        let config = default_build_config();
        let prepared = transaction
            .prepare_indices(
                Some(&manifest),
                vec![segment.clone(), unrelated.clone(), fri.clone()],
                &config,
                None,
                FragReuseUpdate::None,
            )
            .unwrap();
        assert_eq!(prepared.manifest_version(), Some(manifest.version));
        assert_eq!(
            prepared.original(),
            &[segment.clone(), unrelated.clone(), fri],
            "the original list is what was read"
        );
        let prepared_user = prepared
            .prepared()
            .iter()
            .find(|idx| idx.uuid == segment.uuid)
            .unwrap();
        assert!(prepared_user.fragment_bitmap.as_ref().unwrap().is_empty());
        let prepared_unrelated = prepared
            .prepared()
            .iter()
            .find(|idx| idx.uuid == unrelated.uuid)
            .unwrap();
        assert_eq!(
            prepared_unrelated.fragment_bitmap,
            unrelated.fragment_bitmap
        );
        let (_, indices) = transaction
            .build_manifest_prepared(Some(&manifest), prepared.clone(), "txn", &config, None)
            .unwrap();
        assert_eq!(indices, prepared.prepared());
    }

    /// An ordinary table prepares the same way, pruning by fragment id.
    #[rstest::rstest]
    #[case::update("update")]
    #[case::merge("merge")]
    #[case::data_replacement("data_replacement")]
    fn prepare_indices_prunes_by_id_on_an_untagged_table(#[case] kind: &str) {
        let mut manifest = manifest_with_file("a.lance");
        manifest.reader_feature_flags &= !FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags &= !FLAG_FRAGMENT_REUSE_INDEX;
        let mut segment = sample_index_metadata("id_idx");
        segment.fragment_bitmap = Some([0u32, 3].into_iter().collect());
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite(kind, &manifest, vec![0]),
            None,
        );
        let prepared = transaction
            .prepare_indices(
                Some(&manifest),
                vec![segment.clone()],
                &default_build_config(),
                None,
                FragReuseUpdate::None,
            )
            .unwrap();
        assert_eq!(prepared.original(), &[segment]);
        assert_eq!(
            prepared.prepared()[0].fragment_bitmap,
            Some(RoaringBitmap::from_iter([3u32]))
        );
    }

    /// A replacement whose values only moved to new files keeps every index's
    /// coverage of the replaced fragment.
    #[test]
    fn prepare_indices_keeps_coverage_for_moved_values() {
        let mut manifest = manifest_with_file("a.lance");
        manifest.reader_feature_flags &= !FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags &= !FLAG_FRAGMENT_REUSE_INDEX;
        let mut segment = sample_index_metadata("id_idx");
        segment.fragment_bitmap = Some([0u32, 3].into_iter().collect());
        let mut operation = in_place_rewrite("data_replacement", &manifest, vec![0]);
        let Operation::DataReplacement { data_change, .. } = &mut operation else {
            unreachable!()
        };
        *data_change = false;
        let transaction = Transaction::new(manifest.version, operation, None);
        let prepared = transaction
            .prepare_indices(
                Some(&manifest),
                vec![segment.clone()],
                &default_build_config(),
                None,
                FragReuseUpdate::None,
            )
            .unwrap();
        assert_eq!(prepared.prepared(), &[segment]);
    }

    /// Operations that rewrite no column in place, `Restore` included,
    /// prepare the list unchanged.
    #[test]
    fn prepare_indices_restore_and_non_rewrites_are_identity() {
        let manifest = manifest_with_file("a.lance");
        let (segment, fri) = translating_segment_and_entry();
        for operation in [
            Operation::Restore { version: 1 },
            Operation::Append { fragments: vec![] },
            Operation::Delete {
                updated_fragments: vec![],
                deleted_fragment_ids: vec![0],
                predicate: "true".into(),
            },
            in_place_rewrite("update", &manifest, vec![]),
        ] {
            let transaction = Transaction::new(manifest.version, operation, None);
            let prepared = transaction
                .prepare_indices(
                    Some(&manifest),
                    vec![segment.clone(), fri.clone()],
                    &default_build_config(),
                    None,
                    FragReuseUpdate::None,
                )
                .unwrap();
            assert_eq!(prepared.prepared(), prepared.original());
        }
    }

    /// A history stored externally is walked only when the commit path
    /// supplied the decoded ledger; without it the preparation refuses.
    #[test]
    fn prepare_indices_external_history_needs_the_supplied_ledger() {
        let manifest = manifest_with_file("a.lance");
        let (segment, fri) = translating_segment_and_entry();
        let ledger = crate::system_index::frag_reuse::ledger::FragReuseLedger::decode_inline(
            fri.index_version,
            fri.index_details.as_ref().unwrap(),
        )
        .unwrap()
        .unwrap();
        let mut external = fri;
        external.index_details = None;
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite("update", &manifest, vec![0]),
            None,
        );
        let error = transaction
            .prepare_indices(
                Some(&manifest),
                vec![segment.clone(), external.clone()],
                &default_build_config(),
                None,
                FragReuseUpdate::None,
            )
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let prepared = transaction
            .prepare_indices(
                Some(&manifest),
                vec![segment, external],
                &default_build_config(),
                Some(Arc::new(ledger)),
                FragReuseUpdate::None,
            )
            .unwrap();
        assert!(user_bitmap(prepared.prepared()).is_empty());
    }

    /// Corrupt inline details are an error of their own kind, never
    /// "no lineage" and never a successful build.
    #[test]
    fn prepare_indices_corrupt_inline_details_is_an_error() {
        let manifest = manifest_with_file("a.lance");
        let (segment, mut fri) = translating_segment_and_entry();
        let mut details = fri.index_details.as_ref().unwrap().as_ref().clone();
        details.value = vec![0xff, 0xff, 0xff, 0xff, 0xff];
        fri.index_details = Some(Arc::new(details));
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite("update", &manifest, vec![0]),
            None,
        );
        let error = transaction
            .prepare_indices(
                Some(&manifest),
                vec![segment.clone(), fri.clone()],
                &default_build_config(),
                None,
                FragReuseUpdate::None,
            )
            .unwrap_err();
        assert!(
            matches!(error, Error::CorruptFile { .. }),
            "corrupt history must surface as corruption: {error:?}"
        );
        let error = transaction
            .build_manifest(
                Some(&manifest),
                vec![segment, fri],
                "txn",
                &default_build_config(),
            )
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
    }

    /// A result prepared against one manifest cannot build on another:
    /// every attempt prepares against the manifest it builds on.
    #[test]
    fn build_manifest_prepared_refuses_a_result_prepared_against_another_manifest() {
        let manifest = manifest_with_file("a.lance");
        let (segment, fri) = translating_segment_and_entry();
        let transaction = Transaction::new(
            manifest.version,
            in_place_rewrite("update", &manifest, vec![0]),
            None,
        );
        let prepared = transaction
            .prepare_indices(
                Some(&manifest),
                vec![segment, fri],
                &default_build_config(),
                None,
                FragReuseUpdate::None,
            )
            .unwrap();
        let mut later = manifest;
        later.version += 1;
        let error = transaction
            .build_manifest_prepared(Some(&later), prepared, "txn", &default_build_config(), None)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("prepared against"), "{error}");
    }

    /// The low-level entry cannot skip what the commit path settles: a
    /// tagged rewrite entry is refused without the assembled update, whoever
    /// prepared the list.
    #[test]
    fn build_manifest_prepared_still_runs_the_gate() {
        let manifest = manifest_with_file("a.lance");
        let (_, fri) = translating_segment_and_entry();
        let mut appended = fri.clone();
        appended.uuid = uuid::Uuid::new_v4();
        let transaction = Transaction::new(
            manifest.version,
            Operation::Rewrite {
                groups: vec![],
                rewritten_indices: vec![],
                frag_reuse_index: Some(appended),
            },
            None,
        );
        let error = transaction
            .prepare_indices(
                Some(&manifest),
                vec![fri.clone()],
                &default_build_config(),
                None,
                FragReuseUpdate::None,
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("assembled by the commit path"),
            "{error}"
        );
        let error = transaction
            .build_manifest(Some(&manifest), vec![fri], "txn", &default_build_config())
            .unwrap_err();
        assert!(
            error.to_string().contains("assembled by the commit path"),
            "{error}"
        );
    }

    fn sample_manifest_with_fragments(ids: std::ops::Range<u64>) -> Manifest {
        let schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        Manifest::new(
            LanceSchema::try_from(&schema).unwrap(),
            Arc::new(ids.map(Fragment::new).collect()),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        )
    }

    /// The real commit path must do clustering work proportional to what the
    /// operation changed, not to the table. An UpdateConfig over 10 untouched
    /// fragments and over 10_000 must cost the same: zero. This asserts on
    /// `build_manifest` itself, not on the accumulator in isolation, because
    /// an earlier attempt filtered a full scan and a counter downstream of
    /// the traversal reported one visit while walking both snapshots.
    #[test]
    fn a_metadata_only_commit_does_no_per_object_clustering_work() {
        let mut observed = Vec::new();
        for fragment_count in [10u64, 10_000] {
            let current = sample_manifest_with_fragments(0..fragment_count);
            let transaction = Transaction::new(
                current.version,
                Operation::UpdateConfig {
                    config_updates: None,
                    table_metadata_updates: None,
                    schema_metadata_updates: None,
                    field_metadata_updates: HashMap::new(),
                },
                None,
            );
            transaction
                .build_manifest(
                    Some(&current),
                    Vec::new(),
                    "test.txn",
                    &default_build_config(),
                )
                .unwrap();
            observed.push(LAST_CLUSTERING_VISITS.with(|cell| cell.get()));
        }
        assert_eq!(
            observed,
            vec![0, 0],
            "a metadata-only commit must not visit objects for clustering"
        );
    }

    /// An Append reports exactly its own fragments, whatever the table holds.
    #[test]
    fn an_append_reports_only_the_fragments_it_adds() {
        let mut observed = Vec::new();
        for fragment_count in [10u64, 10_000] {
            let current = sample_manifest_with_fragments(0..fragment_count);
            let transaction = Transaction::new(
                current.version,
                Operation::Append {
                    fragments: vec![Fragment::new(fragment_count + 1)],
                },
                None,
            );
            transaction
                .build_manifest(
                    Some(&current),
                    Vec::new(),
                    "test.txn",
                    &default_build_config(),
                )
                .unwrap();
            observed.push(LAST_CLUSTERING_VISITS.with(|cell| cell.get()));
        }
        assert_eq!(
            observed,
            vec![1, 1],
            "append must cost one visit per appended fragment, regardless of table size"
        );
    }

    #[test]
    fn test_assign_fragment_id_deletion_path() {
        use crate::feature_flags::FLAG_DELETION_FILE_PATHS;

        let explicit = DeletionFile {
            read_version: 1,
            id: 10,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(1),
            base_id: None,
            path: Some("_deletions/ab/0b2f8a3c-6d4e-4f10-9a7b-1c2d3e4f5a6b.arrow".to_string()),
            inline: None,
        };
        let build = |deletion_file: &DeletionFile, existing: std::ops::Range<u64>| {
            let mut fragment = Fragment::new(0).with_physical_rows(10);
            fragment.deletion_file = Some(deletion_file.clone());
            Transaction::new(
                1,
                Operation::Append {
                    fragments: vec![fragment],
                },
                None,
            )
            .build_manifest(
                Some(&sample_manifest_with_fragments(existing)),
                vec![],
                "txn",
                &default_build_config(),
            )
        };

        let mut assigned_ids = Vec::new();
        for existing in [0..42, 0..43] {
            let (new_manifest, _) = build(&explicit, existing).unwrap();
            let fragment = new_manifest.fragments.last().unwrap();
            assigned_ids.push(fragment.id);
            assert_eq!(fragment.deletion_file.as_ref(), Some(&explicit));
            assert_ne!(
                new_manifest.reader_feature_flags & FLAG_DELETION_FILE_PATHS,
                0
            );
            assert_ne!(
                new_manifest.writer_feature_flags & FLAG_DELETION_FILE_PATHS,
                0
            );
        }
        assert_eq!(assigned_ids, vec![42, 43]);

        let inline = DeletionFile {
            file_type: DeletionFileType::Bitmap,
            path: None,
            inline: Some(bytes::Bytes::from_static(&[1, 2, 3])),
            ..explicit
        };
        let (new_manifest, _) = build(&inline, 0..42).unwrap();
        let fragment = new_manifest.fragments.last().unwrap();
        assert_eq!(fragment.id, 42);
        assert_eq!(fragment.deletion_file.as_ref(), Some(&inline));

        let build_merge = |deletion_file: &DeletionFile, existing: std::ops::Range<u64>| {
            let current = sample_manifest_with_fragments(existing.clone());
            let mut fragments: Vec<Fragment> = existing.map(Fragment::new).collect();
            let mut fragment = Fragment::new(0).with_physical_rows(10);
            fragment.deletion_file = Some(deletion_file.clone());
            fragments.push(fragment);
            Transaction::new(
                current.version,
                Operation::Merge {
                    fragments,
                    schema: current.schema.clone(),
                    preserves_nullability: false,
                },
                None,
            )
            .build_manifest(Some(&current), vec![], "txn", &default_build_config())
        };

        let derived = DeletionFile {
            path: None,
            ..explicit.clone()
        };
        let err = build(&derived, 0..42).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains("fragment id 42"), "{err}");

        let err = build_merge(&derived, 0..42).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains("fragment id 42"), "{err}");

        let (merged_manifest, _) = build_merge(&explicit, 0..42).unwrap();
        let fragment = merged_manifest.fragments.last().unwrap();
        assert_eq!(fragment.id, 42);
        assert_eq!(fragment.deletion_file.as_ref(), Some(&explicit));

        let (new_manifest, _) = build(&derived, 0..0).unwrap();
        let fragment = new_manifest.fragments.last().unwrap();
        assert_eq!(fragment.id, 0);
        assert_eq!(fragment.deletion_file.as_ref(), Some(&derived));
    }

    #[rstest]
    #[case::btree("BTreeIndexDetails", 1, true, true, false)]
    #[case::newer_btree("BTreeIndexDetails", 2, true, true, false)]
    #[case::legacy_btree("BTreeIndexDetails", 0, true, false, false)]
    #[case::without_stable_ids("BTreeIndexDetails", 1, false, false, false)]
    #[case::bitmap("BitmapIndexDetails", 1, true, true, false)]
    #[case::legacy_bitmap("BitmapIndexDetails", 0, true, false, false)]
    #[case::label_list("LabelListIndexDetails", 2, true, true, false)]
    #[case::legacy_label_list("LabelListIndexDetails", 1, true, false, false)]
    #[case::row_id_index("InvertedIndexDetails", 0, true, false, false)]
    #[case::row_id_inverted("InvertedIndexDetails", 3, true, false, false)]
    #[case::inverted("InvertedIndexDetails", 4, true, true, true)]
    #[case::inverted_without_stable_ids("InvertedIndexDetails", 4, false, false, false)]
    #[case::row_id_vector("VectorIndexDetails", 3, true, false, false)]
    #[case::vector("VectorIndexDetails", 4, true, true, true)]
    #[case::newer_vector("VectorIndexDetails", 5, true, true, true)]
    #[case::vector_without_stable_ids("VectorIndexDetails", 4, false, false, false)]
    fn row_addr_index_writer_fence_follows_final_indices(
        #[case] details_type: &str,
        #[case] index_version: i32,
        #[case] stable_row_ids: bool,
        #[case] needs_fence: bool,
        #[case] needs_v15_fence: bool,
        #[values(false, true)] has_object_metadata: bool,
    ) {
        let mut manifest = sample_manifest_with_fragments(0..2);
        if stable_row_ids {
            for fragment in Arc::make_mut(&mut manifest.fragments) {
                fragment.row_id_meta = Some(RowIdMeta::Inline(
                    write_row_ids(&RowIdSequence::from(fragment.id..fragment.id + 1)).into(),
                ));
            }
            apply_feature_flags(&mut manifest, true, false).unwrap();
            manifest.next_row_id = 2;
        }
        let mut index = sample_index_metadata("id_idx");
        index.index_version = index_version;
        index.minor_version = 2;
        index.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1]));
        index.index_details = Some(Arc::new(prost_types::Any {
            type_url: format!("type.googleapis.com/lance.index.pb.{details_type}"),
            value: vec![],
        }));
        if has_object_metadata {
            index
                .metadata
                .insert("org.example.test".into(), "opaque".into());
        }
        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![index.clone()],
                removed_indices: vec![],
            },
            None,
        );
        let (manifest, indices) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();
        let flag = crate::feature_flags::FLAG_ROW_ADDR_INDICES;
        let v15_fence = crate::feature_flags::FLAG_INDEX_MINOR_VERSIONS;
        assert_eq!(manifest.reader_feature_flags & v15_fence, 0);
        assert_eq!(
            manifest.writer_feature_flags & v15_fence != 0,
            needs_v15_fence
        );
        // The commit that sets the bit already records minor versions.
        assert_eq!(
            indices[0].minor_version,
            if needs_v15_fence { 2 } else { 0 }
        );
        assert_eq!(manifest.reader_feature_flags & flag, 0);
        assert_eq!(manifest.writer_feature_flags & flag != 0, needs_fence);
        assert_eq!(manifest.reader_feature_flags & FLAG_OBJECT_METADATA, 0);
        assert_eq!(
            manifest.writer_feature_flags & FLAG_OBJECT_METADATA != 0,
            has_object_metadata
        );

        let transaction = Transaction::new(
            manifest.version,
            Operation::Append { fragments: vec![] },
            None,
        );
        let (mut manifest, indices) = transaction
            .build_manifest(Some(&manifest), indices, "txn", &default_build_config())
            .unwrap();
        // The final manifest write applies flags a second time.
        apply_feature_flags(&mut manifest, stable_row_ids, false).unwrap();
        assert_eq!(manifest.writer_feature_flags & flag != 0, needs_fence);
        assert_eq!(
            manifest.writer_feature_flags & v15_fence != 0,
            needs_v15_fence
        );
        assert_eq!(manifest.reader_feature_flags & FLAG_OBJECT_METADATA, 0);
        assert_eq!(
            manifest.writer_feature_flags & FLAG_OBJECT_METADATA != 0,
            has_object_metadata
        );

        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![],
                removed_indices: vec![index],
            },
            None,
        );
        let (manifest, indices) = transaction
            .build_manifest(Some(&manifest), indices, "txn", &default_build_config())
            .unwrap();
        assert!(indices.is_empty());
        assert_eq!(manifest.writer_feature_flags & flag, 0);
        // Unlike the row-address bit, this one is never cleared.
        assert_eq!(
            manifest.writer_feature_flags & v15_fence != 0,
            needs_v15_fence
        );
        assert_eq!(manifest.writer_feature_flags & FLAG_OBJECT_METADATA, 0);
    }

    #[rstest]
    #[case::project(false)]
    #[case::merge(true)]
    fn test_schema_change_prunes_irrelevant_overlays(#[case] is_merge: bool) {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
            ArrowField::new("c", DataType::Int32, false),
        ]);
        let schema = LanceSchema::try_from(&arrow_schema).unwrap();
        let mut projected_schema = schema.clone();
        projected_schema.fields.retain(|field| field.name != "c");

        let overlay = |path: &str, fields: Vec<i32>| DataOverlayFile {
            data_file: DataFile::new_legacy_from_fields(path, fields, None),
            coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
            committed_version: 1,
        };
        let mut fragment0 = Fragment::new(0);
        fragment0.overlays = vec![
            overlay("dropped-0.lance", vec![2]),
            overlay("kept-mixed.lance", vec![0, 2]),
        ];
        let mut fragment1 = Fragment::new(1);
        fragment1.overlays = vec![
            overlay("dropped-1.lance", vec![2]),
            overlay("kept-live.lance", vec![1]),
        ];
        let manifest = Manifest::new(
            schema,
            Arc::new(vec![fragment0, fragment1]),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );

        let operation = if is_merge {
            Operation::Merge {
                fragments: manifest.fragments.as_ref().clone(),
                schema: projected_schema,
                preserves_nullability: true,
            }
        } else {
            Operation::Project {
                schema: projected_schema,
                preserves_nullability: true,
            }
        };
        let transaction = Transaction::new(manifest.version, operation, None);
        let (result, _) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let overlay_paths = result
            .fragments
            .iter()
            .flat_map(|fragment| &fragment.overlays)
            .map(|overlay| overlay.data_file.path.as_str())
            .collect::<Vec<_>>();
        assert_eq!(overlay_paths, ["kept-mixed.lance", "kept-live.lance"]);
    }

    #[test]
    fn activation_sets_writer_gate_when_auto_flags_are_disabled() {
        let manifest = sample_manifest();
        let transaction = Transaction::new(
            manifest.version,
            Operation::UpdateConfig {
                config_updates: None,
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
            None,
        );
        let config = default_build_config()
            .with_auto_set_feature_flags(false)
            .with_activate_non_reusable_field_ids(true);

        let (activated, _) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &config)
            .unwrap();

        assert!(activated.uses_non_reusable_field_ids());
        assert_eq!(
            activated.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
            0
        );
        assert_ne!(
            activated.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
            0
        );
    }

    #[test]
    fn zone_write_seeds_settings_invalid_before_the_commit_do_not_block_it() {
        let mut manifest = sample_manifest();
        manifest.config.insert(
            crate::feature_flags::ZONE_WRITE_SEEDS_ENABLED_KEY.into(),
            "yes".into(),
        );
        assert!(validate_zone_write_seeds_config(&manifest).is_err());
        let transaction = Transaction::new(
            manifest.version,
            Operation::UpdateConfig {
                config_updates: Some(crate::transaction::UpdateMap {
                    update_entries: vec![crate::transaction::update_map::UpdateMapEntry {
                        key: "unrelated".into(),
                        value: Some("1".into()),
                    }],
                    replace: false,
                }),
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
            None,
        );

        transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();
    }

    #[test]
    fn zone_write_seeds_settings_rewritten_unchanged_do_not_block_the_commit() {
        let mut manifest = sample_manifest();
        manifest.config.insert(
            crate::feature_flags::ZONE_WRITE_SEEDS_ENABLED_KEY.into(),
            "yes".into(),
        );
        let make_update = |key: &str, value: &str| {
            Transaction::new(
                manifest.version,
                Operation::UpdateConfig {
                    config_updates: Some(crate::transaction::UpdateMap {
                        update_entries: vec![crate::transaction::update_map::UpdateMapEntry {
                            key: key.into(),
                            value: Some(value.into()),
                        }],
                        replace: false,
                    }),
                    table_metadata_updates: None,
                    schema_metadata_updates: None,
                    field_metadata_updates: HashMap::new(),
                },
                None,
            )
        };

        make_update(crate::feature_flags::ZONE_WRITE_SEEDS_ENABLED_KEY, "yes")
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let error = make_update(
            crate::feature_flags::ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY,
            "8",
        )
        .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains(crate::feature_flags::ZONE_WRITE_SEEDS_ENABLED_KEY),
            "{error}"
        );
    }

    #[test]
    fn zone_write_seeds_enabled_config_does_not_activate_flag() {
        let manifest = sample_manifest();
        let transaction = Transaction::new(
            manifest.version,
            Operation::UpdateConfig {
                config_updates: Some(crate::transaction::UpdateMap {
                    update_entries: vec![crate::transaction::update_map::UpdateMapEntry {
                        key: crate::feature_flags::ZONE_WRITE_SEEDS_ENABLED_KEY.into(),
                        value: Some("true".into()),
                    }],
                    replace: false,
                }),
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
            None,
        );

        let (enabled, _) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();
        assert!(!enabled.has_zone_write_seeds());
        assert_eq!(enabled.reader_feature_flags & FLAG_ZONE_WRITE_SEEDS, 0);
        assert_eq!(enabled.writer_feature_flags & FLAG_ZONE_WRITE_SEEDS, 0);
    }

    #[test]
    fn overwrite_rejects_an_invalid_auto_cleanup_interval_upsert() {
        let manifest = sample_manifest();
        let transaction = Transaction::new(
            manifest.version,
            Operation::Overwrite {
                fragments: vec![Fragment::new(0)],
                schema: manifest.schema.clone(),
                config_upsert_values: Some(HashMap::from([(
                    AUTO_CLEANUP_INTERVAL_KEY.into(),
                    "invalid".into(),
                )])),
                initial_bases: None,
            },
            None,
        );
        let error = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(AUTO_CLEANUP_INTERVAL_KEY));
    }

    #[test]
    fn zone_write_seeds_version_config_validates_and_activates_flag() {
        let manifest = sample_manifest();
        let make_update = |key: &str, value: Option<&str>| {
            Transaction::new(
                manifest.version,
                Operation::UpdateConfig {
                    config_updates: Some(crate::transaction::UpdateMap {
                        update_entries: vec![crate::transaction::update_map::UpdateMapEntry {
                            key: key.to_string(),
                            value: value.map(ToString::to_string),
                        }],
                        replace: false,
                    }),
                    table_metadata_updates: None,
                    schema_metadata_updates: None,
                    field_metadata_updates: HashMap::new(),
                },
                None,
            )
        };

        // Explicit "0" leaves FLAG_ZONE_WRITE_SEEDS clear.
        let (v0_manifest, _) = make_update(ZONE_WRITE_SEEDS_VERSION_KEY, Some("0"))
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();
        assert!(!v0_manifest.has_zone_write_seeds());

        // Invalid value is rejected when modified.
        let error = make_update(ZONE_WRITE_SEEDS_VERSION_KEY, Some("2"))
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains(ZONE_WRITE_SEEDS_VERSION_KEY),
            "{error}"
        );

        // Explicit "1" atomically activates both reader and writer bits.
        let (v1_manifest, _) = make_update(ZONE_WRITE_SEEDS_VERSION_KEY, Some("1"))
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();
        assert!(v1_manifest.has_zone_write_seeds());
        assert_ne!(v1_manifest.reader_feature_flags & FLAG_ZONE_WRITE_SEEDS, 0);
        assert_ne!(v1_manifest.writer_feature_flags & FLAG_ZONE_WRITE_SEEDS, 0);

        // Once activated, resetting back to "0" or deleting the key keeps the flag sticky.
        let (pinned_v0, _) = make_update(ZONE_WRITE_SEEDS_VERSION_KEY, Some("0"))
            .build_manifest(Some(&v1_manifest), vec![], "txn", &default_build_config())
            .unwrap();
        assert!(pinned_v0.has_zone_write_seeds());
        assert!(!crate::feature_flags::write_v1_zone_write_seeds(&pinned_v0));

        // An inherited "1" is not an opt-in: an ordinary Append must not activate
        // the flag for a table a v14 writer configured without knowing it.
        let mut inherited_v1 = sample_manifest();
        inherited_v1
            .config
            .insert(ZONE_WRITE_SEEDS_VERSION_KEY.to_string(), "1".into());
        let (ordinary_manifest, _) = Transaction::new(
            inherited_v1.version,
            Operation::Append { fragments: vec![] },
            None,
        )
        .build_manifest(Some(&inherited_v1), vec![], "txn", &default_build_config())
        .unwrap();
        assert!(
            !ordinary_manifest.has_zone_write_seeds(),
            "inherited config must not activate the flag"
        );

        // Writing the same "1" again is an explicit opt-in.
        let (same_value_manifest, _) = make_update(ZONE_WRITE_SEEDS_VERSION_KEY, Some("1"))
            .build_manifest(Some(&inherited_v1), vec![], "txn", &default_build_config())
            .unwrap();
        assert!(same_value_manifest.has_zone_write_seeds());

        // An explicit attempt to rewrite an inherited invalid value is rejected,
        // even though the value did not change.
        let mut inherited_invalid_for_write = sample_manifest();
        inherited_invalid_for_write
            .config
            .insert(ZONE_WRITE_SEEDS_VERSION_KEY.to_string(), "future".into());
        let error = make_update(ZONE_WRITE_SEEDS_VERSION_KEY, Some("future"))
            .build_manifest(
                Some(&inherited_invalid_for_write),
                vec![],
                "txn",
                &default_build_config(),
            )
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");

        // An inherited invalid value does not block an unrelated config commit.
        let mut legacy_invalid = sample_manifest();
        legacy_invalid
            .config
            .insert(ZONE_WRITE_SEEDS_VERSION_KEY.to_string(), "future".into());
        make_update("unrelated", Some("1"))
            .build_manifest(
                Some(&legacy_invalid),
                vec![],
                "txn",
                &default_build_config(),
            )
            .unwrap();
    }

    fn covered_index(name: &str, fields: Vec<i32>, covering_fields: Vec<i32>) -> IndexMetadata {
        IndexMetadata {
            fields,
            covering_fields,
            ..sample_index_metadata(name)
        }
    }

    /// The commit derives both covering bits from the index list it commits.
    /// A suffix-layout entry needs only the covering bit, so a table with only
    /// those stays readable by builds without the independent layout.
    #[rstest]
    #[case::uncovered(vec![], 0)]
    #[case::suffix_only(vec![(vec![0, 1], vec![1])], FLAG_COVERED_INDEX_METADATA)]
    #[case::independent(vec![(vec![0], vec![0, 1])], FLAG_COVERED_INDEX_METADATA | FLAG_INDEPENDENT_COVERING_FIELDS)]
    #[case::mixed(vec![(vec![0, 1], vec![1]), (vec![0], vec![1])], FLAG_COVERED_INDEX_METADATA | FLAG_INDEPENDENT_COVERING_FIELDS)]
    fn build_manifest_derives_the_covering_bits(
        #[case] declarations: Vec<(Vec<i32>, Vec<i32>)>,
        #[case] expected: u64,
    ) {
        let manifest = sample_manifest();
        let new_indices = declarations
            .into_iter()
            .enumerate()
            .map(|(i, (fields, covering_fields))| {
                covered_index(&format!("idx_{i}"), fields, covering_fields)
            })
            .collect();
        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices,
                removed_indices: vec![],
            },
            None,
        );

        let (built, _) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let covering_flags = FLAG_COVERED_INDEX_METADATA | FLAG_INDEPENDENT_COVERING_FIELDS;
        assert_eq!(built.reader_feature_flags & covering_flags, expected);
        assert_eq!(built.writer_feature_flags & covering_flags, expected);
    }

    /// Dropping the last entry that needs the independent layout clears its
    /// bit, and the covering bit with it unless a covered entry remains. The
    /// remaining entries have the shapes a reader decodes from the manifest:
    /// a single-key suffix entry the flag normalized reads back keys-only and
    /// keeps the bit, while a composite one reads back in the suffix layout.
    #[rstest]
    #[case::last_covered_index(None, 0)]
    #[case::normalized_entry_remains(Some((vec![0], vec![1])), FLAG_COVERED_INDEX_METADATA | FLAG_INDEPENDENT_COVERING_FIELDS)]
    #[case::composite_suffix_entry_remains(Some((vec![0, 1, 1], vec![1])), FLAG_COVERED_INDEX_METADATA)]
    fn dropping_the_last_independent_entry_clears_its_bit(
        #[case] remaining: Option<(Vec<i32>, Vec<i32>)>,
        #[case] expected: u64,
    ) {
        let covering_flags = FLAG_COVERED_INDEX_METADATA | FLAG_INDEPENDENT_COVERING_FIELDS;
        let mut manifest = sample_manifest();
        manifest.reader_feature_flags |= covering_flags;
        manifest.writer_feature_flags |= covering_flags;
        let independent = covered_index("independent", vec![0], vec![0, 1]);
        let keep_remaining = remaining.is_some();
        let mut current_indices = vec![independent.clone()];
        if let Some((fields, covering_fields)) = remaining {
            current_indices.push(covered_index("remaining", fields, covering_fields));
        }
        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![],
                removed_indices: vec![independent],
            },
            None,
        );

        let (built, final_indices) = transaction
            .build_manifest(
                Some(&manifest),
                current_indices,
                "txn",
                &default_build_config(),
            )
            .unwrap();

        assert_eq!(built.reader_feature_flags & covering_flags, expected);
        assert_eq!(built.writer_feature_flags & covering_flags, expected);
        assert_eq!(final_indices.len(), usize::from(keep_remaining));
    }

    #[test]
    fn test_create_index_build_manifest_keeps_unremoved_same_name_indices() {
        let manifest = sample_manifest();
        let first_index = sample_index_metadata("vector_idx");
        let second_index = sample_index_metadata("vector_idx");
        let third_index = sample_index_metadata("vector_idx");

        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![third_index.clone()],
                removed_indices: vec![second_index.clone()],
            },
            None,
        );

        let (_, final_indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![first_index.clone(), second_index.clone()],
                "txn",
                &default_build_config(),
            )
            .unwrap();

        assert_eq!(final_indices.len(), 2);
        assert!(final_indices.iter().any(|idx| idx.uuid == first_index.uuid));
        assert!(final_indices.iter().any(|idx| idx.uuid == third_index.uuid));
        assert!(
            !final_indices
                .iter()
                .any(|idx| idx.uuid == second_index.uuid)
        );
    }

    #[test]
    fn test_create_index_build_manifest_deduplicates_relisted_indices_by_uuid() {
        let manifest = sample_manifest();
        let first_index = sample_index_metadata("vector_idx");
        let second_index = sample_index_metadata("vector_idx");
        let third_index = sample_index_metadata("vector_idx");

        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![first_index.clone(), third_index.clone()],
                removed_indices: vec![second_index.clone()],
            },
            None,
        );

        let (_, final_indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![first_index.clone(), second_index.clone()],
                "txn",
                &default_build_config(),
            )
            .unwrap();

        assert_eq!(final_indices.len(), 2);
        assert_eq!(
            final_indices
                .iter()
                .filter(|idx| idx.uuid == first_index.uuid)
                .count(),
            1
        );
        assert!(final_indices.iter().any(|idx| idx.uuid == third_index.uuid));
        assert!(
            !final_indices
                .iter()
                .any(|idx| idx.uuid == second_index.uuid)
        );
    }

    #[test]
    fn test_update_build_manifest_replaces_and_removes_fragments() {
        let manifest = sample_manifest_with_fragments(0..5);

        let mut updated2 = Fragment::new(2);
        updated2.physical_rows = Some(42);
        let mut updated4 = Fragment::new(4);
        updated4.physical_rows = Some(43);

        let transaction = Transaction::new(
            manifest.version,
            Operation::Update {
                removed_fragment_ids: vec![1],
                // Fragment 99 does not exist in the dataset; it must be ignored,
                // not appended.
                updated_fragments: vec![updated2, updated4, Fragment::new(99)],
                new_fragments: vec![],
                fields_modified: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: None,
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            None,
        );

        let (new_manifest, _) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let ids: Vec<u64> = new_manifest.fragments.iter().map(|f| f.id).collect();
        assert_eq!(ids, vec![0, 2, 3, 4]);
        let rows: Vec<Option<usize>> = new_manifest
            .fragments
            .iter()
            .map(|f| f.physical_rows)
            .collect();
        assert_eq!(rows, vec![None, Some(42), None, Some(43)]);
    }

    #[rstest::rstest]
    #[case::unspecified(None)]
    #[case::rewrite_rows(Some(UpdateMode::RewriteRows))]
    #[case::rewrite_columns(Some(UpdateMode::RewriteColumns))]
    fn test_update_build_manifest_does_not_restore_projected_files(
        #[case] update_mode: Option<UpdateMode>,
        #[values(false, true)] with_spilled_lineage: bool,
    ) {
        let mut manifest = sample_manifest_with_fragments(0..3);
        if with_spilled_lineage {
            manifest.reader_feature_flags = FLAG_STABLE_ROW_IDS;
            manifest.writer_feature_flags = FLAG_STABLE_ROW_IDS;
            manifest.next_row_id = 126;
            for fragment in Arc::make_mut(&mut manifest.fragments) {
                let start = fragment.id * 42;
                fragment.physical_rows = Some(42);
                fragment.row_id_meta = Some(RowIdMeta::Inline(
                    write_row_ids(&RowIdSequence::from(start..start + 42)).into(),
                ));
            }
        }
        let projected_file = DataFile::new(
            "projected.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
            None,
        );
        Arc::make_mut(&mut manifest.fragments)[1].files = vec![projected_file.clone()];

        // Model an update staged before a projection removed field 1's file.
        let mut updated = manifest.fragments[1].clone();
        updated.files.push(DataFile::new(
            "dropped.lance",
            vec![1],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
            None,
        ));
        updated.physical_rows = Some(42);
        let inserted_projected_file = DataFile::new(
            "inserted-projected.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
            None,
        );
        let mut inserted = Fragment::new(0);
        inserted.physical_rows = Some(42);
        inserted.files = vec![
            inserted_projected_file.clone(),
            DataFile::new(
                "inserted-dropped.lance",
                vec![1],
                vec![0],
                ConcreteFileVersion::V2_0,
                None,
                None,
            ),
        ];

        let mut expected_updated_files = vec![projected_file];
        let mut expected_inserted_files = vec![inserted_projected_file];
        if with_spilled_lineage {
            // Separate carriers ensure each lineage kind is retained even when
            // the file has no field from the live schema.
            for (fragment, expected_files) in [
                (&mut updated, &mut expected_updated_files),
                (&mut inserted, &mut expected_inserted_files),
            ] {
                fragment.row_id_meta = Some(RowIdMeta::Column);
                fragment.created_at_version_meta = Some(RowDatasetVersionMeta::Column);
                fragment.last_updated_at_version_meta = Some(RowDatasetVersionMeta::Column);
                for field_id in [
                    ROW_ID_FIELD_ID,
                    ROW_CREATED_AT_VERSION_FIELD_ID,
                    ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
                ] {
                    let file = DataFile::new(
                        format!("lineage-{field_id}.lance"),
                        vec![field_id],
                        vec![0],
                        ConcreteFileVersion::V2_0,
                        None,
                        None,
                    );
                    fragment.files.push(file.clone());
                    expected_files.push(file);
                }
            }
        }

        let transaction = Transaction::new(
            manifest.version,
            Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![updated],
                new_fragments: vec![inserted],
                fields_modified: vec![1],
                mem_wal_dir_id: None,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode,
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            None,
        );

        let (new_manifest, _) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let fragment = &new_manifest.fragments[1];
        assert_eq!(fragment.files, expected_updated_files);
        assert_eq!(fragment.physical_rows, Some(42));
        assert_eq!(new_manifest.fragments[3].files, expected_inserted_files);
        assert_eq!(new_manifest.max_field_id(), 0);
    }

    #[test]
    fn test_delete_build_manifest_applies_deletion_to_current_fragment() {
        let mut manifest = sample_manifest_with_fragments(0..5);
        manifest.version = 2;
        let projected_file = DataFile::new_legacy_from_fields("projected.lance", vec![0], None);
        let current_fragment = &mut Arc::make_mut(&mut manifest.fragments)[2];
        current_fragment.files = vec![projected_file.clone()];
        current_fragment.physical_rows = Some(42);
        current_fragment.overlays = vec![overlay_with_field(0, 2)];
        current_fragment.last_updated_at_version_meta = Some(
            RowDatasetVersionMeta::from_sequence(
                &RowDatasetVersionSequence::from_uniform_row_count(42, 2),
            )
            .unwrap(),
        );

        // Model a delete staged before a projection removed field 1's file.
        let mut updated2 = Fragment::new(2);
        updated2.physical_rows = Some(42);
        updated2.files = vec![
            projected_file.clone(),
            DataFile::new_legacy_from_fields("dropped.lance", vec![1], None),
        ];
        let deletion_file = DeletionFile {
            read_version: 1,
            id: 10,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        };
        updated2.deletion_file = Some(deletion_file.clone());

        let transaction = Transaction::new(
            1,
            Operation::Delete {
                updated_fragments: vec![updated2],
                deleted_fragment_ids: vec![1, 3],
                predicate: "id > 0".to_string(),
            },
            None,
        );

        let (new_manifest, _) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let ids: Vec<u64> = new_manifest.fragments.iter().map(|f| f.id).collect();
        assert_eq!(ids, vec![0, 2, 4]);
        let fragment2 = new_manifest
            .fragments
            .iter()
            .find(|fragment| fragment.id == 2)
            .unwrap();
        assert_eq!(fragment2.files, vec![projected_file]);
        assert_eq!(fragment2.deletion_file, Some(deletion_file));
        assert_eq!(fragment2.overlays.len(), 1);
        assert_eq!(fragment2.overlays[0].committed_version, 2);
        assert_eq!(fragment2.physical_rows, Some(42));
        assert_eq!(new_manifest.max_field_id(), 0);
        assert_eq!(last_updated_at_versions(&new_manifest, 2), vec![2; 42]);
    }

    #[test]
    fn test_remove_tombstoned_data_files() {
        // Create a fragment with mixed data files: some normal, some fully tombstoned
        let mut fragment = Fragment::new(1);

        // Add a normal data file with valid field IDs
        fragment.files.push(DataFile {
            path: "normal.lance".to_string(),
            fields: Arc::from([1, 2, 3]),
            column_indices: Arc::from([]),
            file_major_version: 2,
            file_minor_version: 0,
            file_size_bytes: CachedFileSize::new(1000),
            file_metadata_size_bytes: None,
            base_id: None,
        });

        // Add a data file with all fields tombstoned
        fragment.files.push(DataFile {
            path: "all_tombstoned.lance".to_string(),
            fields: Arc::from([-2, -2, -2]),
            column_indices: Arc::from([]),
            file_major_version: 2,
            file_minor_version: 0,
            file_size_bytes: CachedFileSize::new(500),
            file_metadata_size_bytes: None,
            base_id: None,
        });

        // Add a data file with mixed tombstoned and valid fields
        fragment.files.push(DataFile {
            path: "mixed.lance".to_string(),
            fields: Arc::from([4, -2, 5]),
            column_indices: Arc::from([]),
            file_major_version: 2,
            file_minor_version: 0,
            file_size_bytes: CachedFileSize::new(750),
            file_metadata_size_bytes: None,
            base_id: None,
        });

        // Add another fully tombstoned file
        fragment.files.push(DataFile {
            path: "another_tombstoned.lance".to_string(),
            fields: Arc::from([-2_i32]),
            column_indices: Arc::from([]),
            file_major_version: 2,
            file_minor_version: 0,
            file_size_bytes: CachedFileSize::new(250),
            file_metadata_size_bytes: None,
            base_id: None,
        });

        let mut fragments = vec![fragment];

        // Apply the cleanup
        Transaction::remove_tombstoned_data_files(&mut fragments);

        // Should have removed the two fully tombstoned files
        assert_eq!(fragments[0].files.len(), 2);
        assert_eq!(fragments[0].files[0].path, "normal.lance");
        assert_eq!(fragments[0].files[1].path, "mixed.lance");
    }

    /// The hook takes a re-encoding that is larger when the old bytes hold
    /// `Range` runs a reader folds across a gap: three short runs 1M apart are
    /// 48 bytes of `Range` segments that fold into one `Ranges` spanning 2M
    /// ids, and come back as a `Range` and two hole-free `RangeWithHoles`.
    #[test]
    fn test_range_segments_hook_breaks_wide_folds_even_when_larger() {
        fn inline_bytes(manifest: &Manifest) -> Vec<u8> {
            match &manifest.fragments[0].row_id_meta {
                Some(RowIdMeta::Inline(data)) => data.to_vec(),
                other => panic!("expected inline row ids, got {other:?}"),
            }
        }
        fn wire_kinds(bytes: &[u8]) -> Vec<&'static str> {
            use prost::Message;
            pb::RowIdSequence::decode(bytes)
                .unwrap()
                .segments
                .iter()
                .map(|segment| match segment.segment {
                    Some(pb::u64_segment::Segment::Range(_)) => "range",
                    Some(pb::u64_segment::Segment::RangeWithHoles(_)) => "holes",
                    _ => "other",
                })
                .collect()
        }
        let mut row_ids = RowIdSequence::from(0u64..100);
        row_ids.extend(RowIdSequence::from(1_000_000u64..1_000_100));
        row_ids.extend(RowIdSequence::from(2_000_000u64..2_000_100));
        let mut fragment = Fragment::new(0);
        fragment.row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));
        fragment.physical_rows = Some(300);
        let mut manifest = make_stable_row_id_manifest(vec![fragment]);
        manifest
            .config
            .insert(RANGE_SEGMENTS_CONFIG_KEY.to_string(), "true".to_string());
        let before = inline_bytes(&manifest);
        assert_eq!(wire_kinds(&before), ["range", "range", "range"]);

        apply_range_segments(&mut manifest, None).unwrap();
        let after = inline_bytes(&manifest);
        assert!(
            after.len() > before.len(),
            "{} <= {}",
            after.len(),
            before.len()
        );
        assert_eq!(
            wire_kinds(&after),
            ["range", "holes", "range", "holes", "range"]
        );
        assert_eq!(
            read_row_ids(&after).unwrap().iter().collect::<Vec<_>>(),
            row_ids.iter().collect::<Vec<_>>()
        );

        // Decoded afresh, the result has nothing left to break and is kept.
        let mut again = make_stable_row_id_manifest(vec![manifest.fragments[0].clone()]);
        again.config = manifest.config.clone();
        apply_range_segments(&mut again, None).unwrap();
        assert_eq!(inline_bytes(&again), after);

        // Repairing a gap leaves an unrelated unsorted array as it is: the
        // bytes grow by the breaker alone, not by a `Range` per id.
        let mut row_ids = RowIdSequence::from(0u64..100);
        row_ids.extend(RowIdSequence::from(1_000_000u64..1_000_100));
        let descending: Vec<u64> = (2_000_000..2_020_000u64).rev().collect();
        row_ids.extend(RowIdSequence::from(descending.as_slice()));
        let mut fragment = Fragment::new(0);
        fragment.row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));
        fragment.physical_rows = Some(20_200);
        let mut manifest = make_stable_row_id_manifest(vec![fragment]);
        manifest
            .config
            .insert(RANGE_SEGMENTS_CONFIG_KEY.to_string(), "true".to_string());
        let before = inline_bytes(&manifest);
        apply_range_segments(&mut manifest, None).unwrap();
        let after = inline_bytes(&manifest);
        assert_eq!(wire_kinds(&after), ["range", "holes", "range", "other"]);
        assert!(
            after.len() <= before.len() + 64,
            "repairing one gap expanded unrelated data: {} -> {} bytes",
            before.len(),
            after.len()
        );
        assert!(!read_row_ids(&after).unwrap().range_runs_span_a_gap());
        assert_eq!(
            read_row_ids(&after).unwrap().iter().collect::<Vec<_>>(),
            row_ids.iter().collect::<Vec<_>>()
        );
    }

    #[rstest]
    #[case::no_staged_stamp(false)]
    #[case::writer_prepared_stamp(true)]
    fn test_partial_rewrite_missing_current_version_meta(#[case] has_staged_stamp: bool) {
        let row_ids = RowIdSequence::from([10u64, 11, 12, 13, 14].as_slice());
        let row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));

        let data_file = DataFile::new(
            "data.lance",
            vec![0],
            vec![0],
            LanceFileVersion::Stable.resolve(),
            None,
            None,
        );

        let mut fragment = Fragment {
            id: 1,
            files: vec![data_file],
            overlays: vec![],
            deletion_file: None,
            row_id_meta,
            physical_rows: Some(5),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = make_stable_row_id_manifest(vec![fragment.clone()]);
        if has_staged_stamp {
            fragment.last_updated_at_version_meta = Some(
                RowDatasetVersionMeta::from_sequence(&RowDatasetVersionSequence::from_versions(
                    &[9; 5],
                ))
                .unwrap(),
            );
        }

        // Simulate a RewriteColumns update that matched offsets 1 and 3
        let off_map = HashMap::from([(1u64, RoaringBitmap::from_iter([1u32, 3]))]);
        let tx = Transaction::new(
            manifest.version,
            Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![fragment],
                new_fragments: vec![],
                fields_modified: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: Some(UpdatedFragmentOffsets(off_map)),
            },
            None,
        );

        let (out, _) = tx
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let stamps = out.fragments[0]
            .last_updated_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        assert_eq!(
            stamps.versions().collect::<Vec<_>>(),
            [1, out.version, 1, out.version, 1],
        );
    }

    #[test]
    fn test_bitmap_cardinality_exceeds_physical_rows() {
        let row_ids = RowIdSequence::from([10u64, 11, 12, 13, 14].as_slice());
        let row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));

        let data_file = DataFile::new(
            "data.lance",
            vec![0],
            vec![0],
            LanceFileVersion::Stable.resolve(),
            None,
            None,
        );

        let version_seq = RowDatasetVersionSequence::from_uniform_row_count(5, 1);
        let version_meta = RowDatasetVersionMeta::from_sequence(&version_seq).unwrap();

        let fragment = Fragment {
            id: 1,
            files: vec![data_file],
            overlays: vec![],
            deletion_file: None,
            row_id_meta,
            physical_rows: Some(5),
            last_updated_at_version_meta: Some(version_meta.clone()),
            created_at_version_meta: Some(version_meta),
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = make_stable_row_id_manifest(vec![fragment.clone()]);

        // Bitmap with 10 offsets but fragment only has 5 physical rows.
        let off_map = HashMap::from([(1u64, RoaringBitmap::from_iter(0u32..10))]);
        let tx = Transaction::new(
            manifest.version,
            Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![fragment],
                new_fragments: vec![],
                fields_modified: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: Some(UpdatedFragmentOffsets(off_map)),
            },
            None,
        );

        let result = tx.build_manifest(Some(&manifest), vec![], "txn", &default_build_config());
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("cardinality"),
            "expected cardinality error, got: {msg}"
        );
    }

    #[test]
    fn test_bitmap_max_offset_exceeds_physical_rows() {
        let row_ids = RowIdSequence::from([10u64, 11, 12, 13, 14].as_slice());
        let row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));

        let data_file = DataFile::new(
            "data.lance",
            vec![0],
            vec![0],
            LanceFileVersion::Stable.resolve(),
            None,
            None,
        );

        let version_seq = RowDatasetVersionSequence::from_uniform_row_count(5, 1);
        let version_meta = RowDatasetVersionMeta::from_sequence(&version_seq).unwrap();

        let fragment = Fragment {
            id: 1,
            files: vec![data_file],
            overlays: vec![],
            deletion_file: None,
            row_id_meta,
            physical_rows: Some(5),
            last_updated_at_version_meta: Some(version_meta.clone()),
            created_at_version_meta: Some(version_meta),
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = make_stable_row_id_manifest(vec![fragment.clone()]);

        // Only 2 offsets (within cardinality) but max offset 100 exceeds physical_rows 5.
        let off_map = HashMap::from([(1u64, RoaringBitmap::from_iter([0u32, 100]))]);
        let tx = Transaction::new(
            manifest.version,
            Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![fragment],
                new_fragments: vec![],
                fields_modified: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: Some(UpdatedFragmentOffsets(off_map)),
            },
            None,
        );

        let result = tx.build_manifest(Some(&manifest), vec![], "txn", &default_build_config());
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("max offset"),
            "expected max offset error, got: {msg}"
        );
    }

    #[test]
    fn test_bitmap_at_exact_physical_rows_boundary_succeeds() {
        let row_ids = RowIdSequence::from([10u64, 11, 12, 13, 14].as_slice());
        let row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));

        let data_file = DataFile::new(
            "data.lance",
            vec![0],
            vec![0],
            LanceFileVersion::Stable.resolve(),
            None,
            None,
        );

        let version_seq = RowDatasetVersionSequence::from_uniform_row_count(5, 1);
        let version_meta = RowDatasetVersionMeta::from_sequence(&version_seq).unwrap();

        let fragment = Fragment {
            id: 1,
            files: vec![data_file],
            overlays: vec![],
            deletion_file: None,
            row_id_meta,
            physical_rows: Some(5),
            last_updated_at_version_meta: Some(version_meta.clone()),
            created_at_version_meta: Some(version_meta),
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = make_stable_row_id_manifest(vec![fragment.clone()]);

        // All 5 offsets on a 5-row fragment — exactly at the boundary, should succeed.
        let off_map = HashMap::from([(1u64, RoaringBitmap::from_iter(0u32..5))]);
        let tx = Transaction::new(
            manifest.version,
            Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![fragment],
                new_fragments: vec![],
                fields_modified: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: Some(UpdatedFragmentOffsets(off_map)),
            },
            None,
        );

        tx.build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .expect("bitmap at exact physical_rows boundary should succeed");
    }

    #[test]
    fn test_updated_fragment_offsets_key_not_in_updated_fragments_is_rejected() {
        // Fragment A is being rewritten; fragment B exists in the manifest but is
        // NOT in updated_fragments. Supplying an offset key for B must be rejected
        // so that B's version metadata cannot be stamped by an unrelated commit.
        let make_fragment = |id: u64| {
            let row_ids = RowIdSequence::from([id * 10].as_slice());
            let row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));
            Fragment {
                id,
                files: vec![DataFile::new(
                    format!("{id}.lance"),
                    vec![0],
                    vec![0],
                    LanceFileVersion::Stable.resolve(),
                    None,
                    None,
                )],
                overlays: vec![],
                deletion_file: None,
                row_id_meta,
                physical_rows: Some(5),
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            }
        };

        let frag_a = make_fragment(1);
        let frag_b = make_fragment(2);
        let manifest = make_stable_row_id_manifest(vec![frag_a.clone(), frag_b.clone()]);

        // updated_fragments contains only A; offsets are keyed to B — must fail.
        let off_map = HashMap::from([(frag_b.id, RoaringBitmap::from_iter([0u32, 1, 2]))]);
        let operation = Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![frag_a],
            new_fragments: vec![],
            fields_modified: vec![],
            mem_wal_dir_id: None,
            compacted_sstables: vec![],
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(off_map)),
        };

        let err = validate_operation(Some(&manifest), &operation).unwrap_err();
        assert!(
            err.to_string().contains("not in updated_fragments"),
            "expected key-presence error, got: {err}"
        );
    }

    #[test]
    fn test_proto_round_trip_field_10() {
        let off_map = HashMap::from([
            (1u64, RoaringBitmap::from_iter([1u32, 3, 5])),
            (2u64, RoaringBitmap::from_iter([0u32, 2, 4, 6])),
        ]);
        let tx = Transaction::new(
            1,
            Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![],
                new_fragments: vec![],
                fields_modified: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: Some(UpdatedFragmentOffsets(off_map.clone())),
            },
            None,
        );

        let pb_tx: pb::Transaction = pb::Transaction::try_from(&tx).unwrap();

        // Field 9 must be empty; field 10 must be populated.
        if let Some(pb::transaction::Operation::Update(ref update)) = pb_tx.operation {
            assert!(
                update.updated_fragment_offsets.is_empty(),
                "field 9 should be empty"
            );
            assert_eq!(update.updated_fragment_offset_bitmaps.len(), 2);
        } else {
            panic!("expected Update operation");
        }

        let tx2 = Transaction::try_from(pb_tx).unwrap();
        if let Operation::Update {
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(m)),
            ..
        } = &tx2.operation
        {
            assert_eq!(m.len(), 2);
            assert_eq!(*m.get(&1).unwrap(), off_map[&1]);
            assert_eq!(*m.get(&2).unwrap(), off_map[&2]);
        } else {
            panic!("expected Update with offsets");
        }
    }

    #[test]
    fn test_proto_legacy_field_9_read() {
        // Simulate a manifest written by old Lance: only field 9, no field 10.
        let pb_tx = pb::Transaction {
            read_version: 1,
            uuid: "test".to_string(),
            tag: String::new(),
            transaction_properties: HashMap::new(),
            operation: Some(pb::transaction::Operation::Update(
                pb::transaction::Update {
                    removed_fragment_ids: vec![],
                    updated_fragments: vec![],
                    new_fragments: vec![],
                    fields_modified: vec![],
                    mem_wal_dir_id: None,
                    compacted_sstables: vec![],
                    fields_for_preserving_frag_bitmap: vec![],
                    update_mode: 1,
                    inserted_rows: None,
                    updated_fragment_offsets: HashMap::from([(
                        1u64,
                        pb::transaction::UInt32List {
                            values: vec![1, 3, 5],
                        },
                    )]),
                    updated_fragment_offset_bitmaps: HashMap::new(),
                },
            )),
        };

        let tx = Transaction::try_from(pb_tx).unwrap();
        if let Operation::Update {
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(m)),
            ..
        } = &tx.operation
        {
            assert_eq!(m.len(), 1);
            let bitmap = m.get(&1).unwrap();
            let offsets: Vec<u32> = bitmap.iter().collect();
            assert_eq!(offsets, vec![1, 3, 5]);
        } else {
            panic!("expected Update with offsets from legacy field 9");
        }
    }

    #[test]
    fn test_proto_field_10_takes_precedence_over_field_9() {
        // When both fields present, field 10 wins.
        let mut bitmap_bytes = Vec::new();
        RoaringBitmap::from_iter([10u32, 20, 30])
            .serialize_into(&mut bitmap_bytes)
            .unwrap();

        let pb_tx = pb::Transaction {
            read_version: 1,
            uuid: "test".to_string(),
            tag: String::new(),
            transaction_properties: HashMap::new(),
            operation: Some(pb::transaction::Operation::Update(
                pb::transaction::Update {
                    removed_fragment_ids: vec![],
                    updated_fragments: vec![],
                    new_fragments: vec![],
                    fields_modified: vec![],
                    mem_wal_dir_id: None,
                    compacted_sstables: vec![],
                    fields_for_preserving_frag_bitmap: vec![],
                    update_mode: 1,
                    inserted_rows: None,
                    // Field 9 has different values than field 10.
                    updated_fragment_offsets: HashMap::from([(
                        1u64,
                        pb::transaction::UInt32List {
                            values: vec![99, 100],
                        },
                    )]),
                    updated_fragment_offset_bitmaps: HashMap::from([(1u64, bitmap_bytes)]),
                },
            )),
        };

        let tx = Transaction::try_from(pb_tx).unwrap();
        if let Operation::Update {
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(m)),
            ..
        } = &tx.operation
        {
            let offsets: Vec<u32> = m.get(&1).unwrap().iter().collect();
            assert_eq!(offsets, vec![10, 20, 30], "field 10 should take precedence");
        } else {
            panic!("expected Update with offsets from field 10");
        }
    }

    #[test]
    fn merge_build_manifest_refreshes_last_updated_when_data_files_change_stable_row_ids() {
        use crate::feature_flags::FLAG_STABLE_ROW_IDS;
        use lance_file::version::LanceFileVersion;

        let mk_file = |path: &str| {
            DataFile::new(
                path,
                vec![0],
                vec![0],
                LanceFileVersion::Stable.resolve(),
                None,
                None,
            )
        };

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();

        let row_ids = RowIdSequence::from([100u64, 101, 102, 103, 104].as_slice());
        let row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));

        let prev_fragment = Fragment {
            id: 0,
            files: vec![mk_file("before.lance")],
            overlays: vec![],
            deletion_file: None,
            row_id_meta,
            physical_rows: Some(5),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let mut manifest = Manifest::new(
            lance_schema.clone(),
            Arc::new(vec![prev_fragment.clone()]),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest.next_row_id = 100;

        let merged_fragment = Fragment {
            files: vec![mk_file("after.lance")],
            ..prev_fragment
        };

        let tx = Transaction::new(
            manifest.version,
            Operation::Merge {
                fragments: vec![merged_fragment],
                schema: lance_schema,
                preserves_nullability: true,
            },
            None,
        );

        let (out, _) = tx
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        assert_eq!(out.version, 2);
        let frag = &out.fragments[0];
        let seq = frag
            .last_updated_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        assert_eq!(seq.version_at(0).unwrap(), 2);
        assert_eq!(seq.version_at(4).unwrap(), 2);
    }

    #[test]
    fn merge_build_manifest_skips_refresh_when_carry_forward_stable_row_ids() {
        use crate::feature_flags::FLAG_STABLE_ROW_IDS;
        use crate::rowids::version::{RowDatasetVersionMeta, RowDatasetVersionSequence};
        use lance_file::version::LanceFileVersion;

        let data_file = DataFile::new(
            "same.lance",
            vec![0],
            vec![0],
            LanceFileVersion::Stable.resolve(),
            None,
            None,
        );

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();

        let row_ids = RowIdSequence::from([200u64, 201, 202, 203, 204].as_slice());
        let row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));

        let uniform_v1 = RowDatasetVersionSequence::from_uniform_row_count(5, 1);
        let meta_v1 = RowDatasetVersionMeta::from_sequence(&uniform_v1).unwrap();

        let prev_fragment = Fragment {
            id: 0,
            files: vec![data_file.clone()],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: row_id_meta.clone(),
            physical_rows: Some(5),
            last_updated_at_version_meta: Some(meta_v1.clone()),
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let mut manifest = Manifest::new(
            lance_schema.clone(),
            Arc::new(vec![prev_fragment]),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest.next_row_id = 100;

        let merged_fragment = Fragment {
            id: 0,
            files: vec![data_file],
            overlays: vec![],
            deletion_file: None,
            row_id_meta,
            physical_rows: Some(5),
            last_updated_at_version_meta: Some(meta_v1),
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let tx = Transaction::new(
            manifest.version,
            Operation::Merge {
                fragments: vec![merged_fragment],
                schema: lance_schema,
                preserves_nullability: true,
            },
            None,
        );

        let (out, _) = tx
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let seq = out.fragments[0]
            .last_updated_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        assert_eq!(seq.version_at(0).unwrap(), 1);
        assert_eq!(seq.version_at(4).unwrap(), 1);
    }

    fn merge_test_file(path: &str) -> DataFile {
        DataFile::new(
            path,
            vec![0],
            vec![0],
            LanceFileVersion::Stable.resolve(),
            None,
            None,
        )
    }

    /// Committed fragment carrying `row_ids`.
    fn frag_with_row_ids(id: u64, path: &str, row_ids: &[u64]) -> Fragment {
        Fragment {
            id,
            files: vec![merge_test_file(path)],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(row_ids)).into(),
            )),
            physical_rows: Some(row_ids.len()),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        }
    }

    /// Fragment without row id metadata: staged write_fragments output, or a
    /// committed fragment of a non-stable dataset.
    fn frag_without_row_ids(id: u64, path: &str, physical_rows: usize) -> Fragment {
        Fragment {
            id,
            files: vec![merge_test_file(path)],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            physical_rows: Some(physical_rows),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        }
    }

    /// Single-column manifest over `existing`; stable datasets get row id
    /// flags and `next_row_id` = 100.
    fn merge_test_manifest(existing: Vec<Fragment>, stable: bool) -> (Manifest, LanceSchema) {
        use crate::feature_flags::FLAG_STABLE_ROW_IDS;

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();
        let mut manifest = Manifest::new(
            lance_schema.clone(),
            Arc::new(existing),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        if stable {
            manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
            manifest.next_row_id = 100;
        }
        (manifest, lance_schema)
    }

    /// Validate and build a Merge of `fragments` against `manifest`.
    fn build_merge(
        manifest: &Manifest,
        schema: LanceSchema,
        fragments: Vec<Fragment>,
    ) -> Result<Manifest> {
        let operation = Operation::Merge {
            fragments,
            schema,
            preserves_nullability: true,
        };
        validate_operation(Some(manifest), &operation)?;
        let tx = Transaction::new(manifest.version, operation, None);
        let (out, _) = tx.build_manifest(Some(manifest), vec![], "txn", &default_build_config())?;
        Ok(out)
    }

    #[rstest::rstest]
    #[case::placeholder_id_0(0, vec![0, 1, 2], 2)]
    #[case::pre_reserved_id_7(7, vec![0, 1, 7], 7)]
    fn merge_build_manifest_assigns_ids_and_row_ids_to_staged_fragments(
        #[case] staged_id: u64,
        #[case] expected_ids: Vec<u64>,
        #[case] new_id: u64,
    ) {
        // A placeholder id 0 gets a fresh fragment id; a pre-reserved id is
        // kept. Either way the staged fragment's row ids come from
        // next_row_id at commit time.
        let existing = vec![
            frag_with_row_ids(0, "frag0.lance", &[0, 1, 2]),
            frag_with_row_ids(1, "frag1.lance", &[3, 4]),
        ];
        let (manifest, schema) = merge_test_manifest(existing.clone(), true);

        let mut merge_list = existing.clone();
        merge_list.push(frag_without_row_ids(staged_id, "staged.lance", 4));
        let out = build_merge(&manifest, schema, merge_list).unwrap();

        let ids: Vec<u64> = out.fragments.iter().map(|f| f.id).collect();
        assert_eq!(ids, expected_ids);
        assert_eq!(out.max_fragment_id, Some(new_id.max(1) as u32));

        // Existing fragments keep their row id sequences byte-identical.
        for prev in &existing {
            let frag = out.fragments.iter().find(|f| f.id == prev.id).unwrap();
            assert_eq!(frag.row_id_meta, prev.row_id_meta);
        }

        // The staged fragment was allocated row ids from next_row_id.
        let new_frag = out.fragments.iter().find(|f| f.id == new_id).unwrap();
        let Some(RowIdMeta::Inline(data)) = &new_frag.row_id_meta else {
            panic!("staged fragment must have inline row id metadata");
        };
        let row_ids: Vec<u64> = crate::rowids::read_row_ids(data).unwrap().iter().collect();
        assert_eq!(row_ids, vec![100, 101, 102, 103]);
        assert_eq!(out.next_row_id, 104);

        // Version metadata is stamped like Append.
        assert_eq!(created_at_versions(&out, new_id), vec![2, 2, 2, 2]);
        assert_eq!(last_updated_at_versions(&out, new_id), vec![2, 2, 2, 2]);
    }

    #[test]
    fn merge_build_manifest_assigns_unique_ids_to_staged_fragments_non_stable() {
        // Regression for the duplicate fragment id corruption: a staged
        // fragment with placeholder id 0 must not be committed as-is.
        let existing = vec![
            frag_without_row_ids(0, "frag0.lance", 2),
            frag_without_row_ids(1, "frag1.lance", 2),
        ];
        let (manifest, schema) = merge_test_manifest(existing.clone(), false);

        let mut merge_list = existing;
        merge_list.push(frag_without_row_ids(0, "staged.lance", 2));
        let out = build_merge(&manifest, schema, merge_list).unwrap();

        let ids: Vec<u64> = out.fragments.iter().map(|f| f.id).collect();
        assert_eq!(ids, vec![0, 1, 2]);
        assert!(out.fragments.iter().all(|f| f.row_id_meta.is_none()));
    }

    #[test]
    fn merge_staged_fragment_is_not_a_rewrite_of_fragment_0() {
        // The staged fragment's placeholder id 0 collides with fragment 0;
        // it must not withdraw fragment 0 from index coverage.
        let existing = vec![
            frag_without_row_ids(0, "frag0.lance", 2),
            frag_without_row_ids(1, "frag1.lance", 2),
        ];
        let mut merge_list = existing.clone();
        merge_list.push(frag_without_row_ids(0, "staged.lance", 2));

        assert!(Transaction::merge_rewritten_fields(&existing, &merge_list).is_empty());
    }

    #[rstest::rstest]
    #[case::complete_stable(&[0, 1], true)]
    #[case::partial_stable(&[0], true)]
    #[case::complete_non_stable(&[0, 1], false)]
    fn merge_build_manifest_rejects_row_ids_on_new_fragments(
        #[case] supplied_row_ids: &[u64],
        #[case] stable: bool,
    ) {
        // Supplied row ids duplicate the existing fragment's live ids; keeping
        // them (or filling a partial prefix) would corrupt the row id index.
        let existing = if stable {
            frag_with_row_ids(0, "frag0.lance", &[0, 1])
        } else {
            frag_without_row_ids(0, "frag0.lance", 2)
        };
        let (mut manifest, schema) = merge_test_manifest(vec![existing.clone()], stable);
        if stable {
            manifest.next_row_id = 2;
        }

        let mut staged = frag_with_row_ids(0, "staged.lance", supplied_row_ids);
        staged.physical_rows = Some(2);
        let err = build_merge(&manifest, schema, vec![existing, staged]).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "unexpected error variant: {}",
            err
        );
        assert!(
            err.to_string()
                .contains("new fragment (id 0) with row id metadata"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn merge_validate_rejects_duplicate_nonzero_fragment_ids() {
        let existing = vec![frag_without_row_ids(1, "frag1.lance", 2)];
        let (manifest, schema) = merge_test_manifest(existing.clone(), false);

        let mut merge_list = existing;
        merge_list.push(frag_without_row_ids(1, "other.lance", 2));
        let err = build_merge(&manifest, schema, merge_list).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "unexpected error variant: {}",
            err
        );
        assert!(
            err.to_string().contains("duplicate fragment id 1"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn merge_validate_rejects_staged_fragment_listed_before_existing_non_stable() {
        // With equal row counts and no row id metadata, a misordered staged
        // fragment is indistinguishable by content from the fragment whose id
        // it collides with; the order check must reject it on non-stable
        // datasets too.
        let existing = vec![
            frag_without_row_ids(0, "frag0.lance", 2),
            frag_without_row_ids(1, "frag1.lance", 2),
        ];
        let (manifest, schema) = merge_test_manifest(existing.clone(), false);

        let mut merge_list = vec![frag_without_row_ids(0, "staged.lance", 2)];
        merge_list.extend(existing);
        let err = build_merge(&manifest, schema, merge_list).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "unexpected error variant: {}",
            err
        );
        assert!(
            err.to_string().contains("after a new fragment"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn merge_validate_rejects_staged_fragment_listed_before_existing_stable() {
        // A staged id-0 fragment listed before the real fragment 0 would be
        // taken as the existing one; validation must reject the swap.
        let existing = frag_with_row_ids(0, "frag0.lance", &[0, 1]);
        let (manifest, schema) = merge_test_manifest(vec![existing.clone()], true);

        let staged = frag_without_row_ids(0, "staged.lance", 2);
        let err = build_merge(&manifest, schema, vec![staged, existing]).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "unexpected error variant: {}",
            err
        );
        assert!(
            err.to_string()
                .contains("dropped row id metadata for existing fragment 0"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn merge_build_manifest_no_last_updated_refresh_without_stable_row_ids() {
        use crate::feature_flags::FLAG_STABLE_ROW_IDS;
        use lance_file::version::LanceFileVersion;

        let mk_file = |path: &str| {
            DataFile::new(
                path,
                vec![0],
                vec![0],
                LanceFileVersion::Stable.resolve(),
                None,
                None,
            )
        };

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();

        let prev_fragment = Fragment {
            id: 0,
            files: vec![mk_file("before.lance")],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            physical_rows: Some(5),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = Manifest::new(
            lance_schema.clone(),
            Arc::new(vec![prev_fragment.clone()]),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        assert_eq!(
            manifest.reader_feature_flags & FLAG_STABLE_ROW_IDS,
            0,
            "manifest must not use stable row IDs for this guard test"
        );

        let merged_fragment = Fragment {
            files: vec![mk_file("after.lance")],
            ..prev_fragment
        };

        let tx = Transaction::new(
            manifest.version,
            Operation::Merge {
                fragments: vec![merged_fragment],
                schema: lance_schema,
                preserves_nullability: true,
            },
            None,
        );

        let (out, _) = tx
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        assert!(
            out.fragments[0].last_updated_at_version_meta.is_none(),
            "without stable row IDs, Merge must not populate per-row last_updated metadata"
        );
    }

    #[test]
    fn merge_build_manifest_sets_both_version_meta_for_new_fragment_id_stable_row_ids() {
        use crate::feature_flags::FLAG_STABLE_ROW_IDS;
        use lance_file::version::LanceFileVersion;

        let mk_file = |path: &str| {
            DataFile::new(
                path,
                vec![0],
                vec![0],
                LanceFileVersion::Stable.resolve(),
                None,
                None,
            )
        };

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();

        // Existing fragment (id=0) with stable row IDs
        let row_ids_0 = RowIdSequence::from([10u64, 11, 12].as_slice());
        let existing_fragment = Fragment {
            id: 0,
            files: vec![mk_file("existing.lance")],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&row_ids_0).into())),
            physical_rows: Some(3),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let mut manifest = Manifest::new(
            lance_schema.clone(),
            Arc::new(vec![existing_fragment.clone()]),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest.next_row_id = 100;
        manifest.version = 1;

        // New fragment (id=1) not present in prev manifest; row ids are
        // allocated at commit time.
        let new_fragment = Fragment {
            id: 1,
            files: vec![mk_file("new.lance")],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            physical_rows: Some(4),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let tx = Transaction::new(
            manifest.version,
            Operation::Merge {
                fragments: vec![existing_fragment, new_fragment],
                schema: lance_schema,
                preserves_nullability: true,
            },
            None,
        );

        let (out, _) = tx
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        assert_eq!(out.version, 2);

        let new_frag = out.fragments.iter().find(|f| f.id == 1).unwrap();
        let Some(RowIdMeta::Inline(data)) = &new_frag.row_id_meta else {
            panic!("new fragment must have inline row id metadata");
        };
        let row_ids: Vec<u64> = crate::rowids::read_row_ids(data).unwrap().iter().collect();
        assert_eq!(row_ids, vec![100, 101, 102, 103]);
        assert_eq!(out.next_row_id, 104);

        // last_updated_at_version must be set to the commit version
        let last_updated_seq = new_frag
            .last_updated_at_version_meta
            .as_ref()
            .expect("new fragment must have last_updated_at_version_meta")
            .load_sequence()
            .unwrap();
        assert_eq!(last_updated_seq.version_at(0).unwrap(), 2);
        assert_eq!(last_updated_seq.version_at(3).unwrap(), 2);

        // created_at_version must also be set — must not be None
        let created_seq = new_frag
            .created_at_version_meta
            .as_ref()
            .expect("new fragment must have created_at_version_meta")
            .load_sequence()
            .unwrap();
        assert_eq!(created_seq.version_at(0).unwrap(), 2);
        assert_eq!(created_seq.version_at(3).unwrap(), 2);
    }

    #[test]
    fn test_data_overlay_build_manifest_multi_fragment() {
        // Overlays targeting two distinct fragments are each applied and stamped.
        // A targeted fragment already carrying an overlay (committed at v3) gets
        // the new overlay appended and stamped while its existing overlay is
        // preserved, and a fragment the operation does not target is passed
        // through with its existing overlays untouched.
        let mut frag0 = Fragment::new(0);
        frag0.overlays = vec![overlay_with_field(5, 3)]; // targeted, pre-existing at v3
        let frag1 = Fragment::new(1);
        let mut frag2 = Fragment::new(2);
        frag2.overlays = vec![overlay_with_field(9, 3)]; // untargeted, committed at v3
        let schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        let mut manifest = Manifest::new(
            LanceSchema::try_from(&schema).unwrap(),
            Arc::new(vec![frag0, frag1, frag2]),
            crate::format::DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        // The pre-existing overlays were committed at v3, so the current
        // manifest must be at least that version; the new commit then stamps
        // its overlay at v4, keeping the fragment's overlays newest-last.
        manifest.version = 3;

        let txn = Transaction::new(
            manifest.version,
            Operation::DataOverlay {
                groups: vec![
                    DataOverlayGroup {
                        fragment_id: 0,
                        overlays: vec![overlay_with_field(1, 0)],
                    },
                    DataOverlayGroup {
                        fragment_id: 1,
                        overlays: vec![overlay_with_field(2, 0)],
                    },
                ],
            },
            None,
        );

        let (result, _) = txn
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let frag = |id: u64| {
            result
                .fragments
                .iter()
                .find(|f| f.id == id)
                .unwrap_or_else(|| panic!("fragment {id} missing from result"))
        };
        // The already-overlaid target keeps its v3 overlay and appends the new
        // one, stamped to the new version.
        assert_eq!(frag(0).overlays.len(), 2);
        assert_eq!(frag(0).overlays[0].committed_version, 3);
        assert_eq!(frag(0).overlays[1].committed_version, result.version);
        // The fresh target gets its overlay, stamped to the new version.
        assert_eq!(frag(1).overlays.len(), 1);
        assert_eq!(frag(1).overlays[0].committed_version, result.version);
        // The untargeted fragment is unchanged: same overlay, original version.
        assert_eq!(frag(2).overlays.len(), 1);
        assert_eq!(frag(2).overlays[0].committed_version, 3);
        assert!(result.version > manifest.version);
    }

    #[test]
    fn test_data_overlay_build_manifest_updates_row_lineage() {
        let row_ids = RowIdSequence::from([10u64, 11, 12, 13].as_slice());
        let version_meta = RowDatasetVersionMeta::from_sequence(
            &RowDatasetVersionSequence::from_uniform_row_count(4, 1),
        )
        .unwrap();
        let fragment = Fragment {
            id: 1,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&row_ids).into())),
            physical_rows: Some(4),
            last_updated_at_version_meta: Some(version_meta.clone()),
            created_at_version_meta: Some(version_meta),
            clustering_id: None,
            metadata: Default::default(),
        };
        // Stable-row-id migrations can leave old fragments without explicit
        // lineage metadata; scans expose those rows as version 1.
        let untracked_row_ids = RowIdSequence::from([20u64, 21].as_slice());
        let untracked_fragment = Fragment {
            id: 2,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&untracked_row_ids).into())),
            physical_rows: Some(2),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };
        let manifest = make_stable_row_id_manifest(vec![fragment, untracked_fragment]);
        let txn = Transaction::new(
            manifest.version,
            Operation::DataOverlay {
                groups: vec![
                    DataOverlayGroup {
                        fragment_id: 1,
                        overlays: vec![
                            DataOverlayFile {
                                data_file: DataFile::new_legacy_from_fields(
                                    "dense.lance",
                                    vec![1],
                                    None,
                                ),
                                coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
                                committed_version: 0,
                            },
                            DataOverlayFile {
                                data_file: DataFile::new_legacy_from_fields(
                                    "sparse.lance",
                                    vec![1, 2],
                                    None,
                                ),
                                coverage: OverlayCoverage::sparse(vec![
                                    RoaringBitmap::from_iter([2u32]),
                                    RoaringBitmap::from_iter([3u32]),
                                ]),
                                committed_version: 0,
                            },
                        ],
                    },
                    DataOverlayGroup {
                        fragment_id: 2,
                        overlays: vec![DataOverlayFile {
                            data_file: DataFile::new_legacy_from_fields(
                                "migrated.lance",
                                vec![1],
                                None,
                            ),
                            coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([1u32])),
                            committed_version: 0,
                        }],
                    },
                ],
            },
            None,
        );

        let (result, _) = txn
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        assert_eq!(last_updated_at_versions(&result, 1), vec![5, 1, 5, 5]);
        assert_eq!(last_updated_at_versions(&result, 2), vec![1, 5]);
        assert!(
            result.fragments[0]
                .overlays
                .iter()
                .all(|overlay| overlay.committed_version == result.version)
        );
    }

    #[test]
    fn test_data_replacement_tombstones_overlaid_fields() {
        // Capture only this thread's warnings so parallel tests cannot affect the assertion.
        thread_local! {
            static WARNINGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        }
        struct WarningLogger;
        impl log::Log for WarningLogger {
            fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
                metadata.level() <= log::Level::Warn
            }

            fn log(&self, record: &log::Record<'_>) {
                if self.enabled(record.metadata()) {
                    WARNINGS.with_borrow_mut(|warnings| warnings.push(record.args().to_string()));
                }
            }

            fn flush(&self) {}
        }
        log::set_logger(&WarningLogger).unwrap();
        log::set_max_level(log::LevelFilter::Warn);

        // A DataReplacement writing new base values for field 5 must stop any
        // overlay already shadowing those cells: field 5 is tombstoned in place
        // (preserving the overlay's field 3), and an overlay covering only field
        // 5 is dropped entirely. Both overlays predate the transaction's read
        // version, which is what makes the replacement the newer value.
        let mut fragment = Fragment::new(0);
        fragment.files = vec![
            DataFile::new_legacy_from_fields("f3.lance", vec![3], None),
            DataFile::new_legacy_from_fields("f5.lance", vec![5], None),
        ];
        fragment.overlays = vec![
            DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields("o35.lance", vec![3, 5], None),
                coverage: OverlayCoverage::sparse(vec![
                    roaring::RoaringBitmap::from_iter([0u32]),
                    roaring::RoaringBitmap::from_iter([0u32]),
                ]),
                committed_version: 1,
            },
            DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields("o5.lance", vec![5], None),
                coverage: OverlayCoverage::dense(roaring::RoaringBitmap::from_iter([0u32])),
                committed_version: 1,
            },
        ];

        let schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        let manifest = Manifest::new(
            LanceSchema::try_from(&schema).unwrap(),
            Arc::new(vec![fragment]),
            crate::format::DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );

        let txn = Transaction::new(
            manifest.version,
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(
                    0,
                    DataFile::new_legacy_from_fields("f5-new.lance", vec![5], None),
                )],
                data_change: true,
            },
            None,
        );

        let (result, _) = txn
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        WARNINGS.with_borrow(|warnings| assert!(warnings.is_empty(), "{warnings:?}"));

        let frag = &result.fragments[0];
        // The base data file for field 5 was swapped in.
        assert!(frag.files.iter().any(|f| f.path == "f5-new.lance"));
        // The [3, 5] overlay keeps field 3 and tombstones field 5; the [5]-only
        // overlay is dropped.
        assert_eq!(frag.overlays.len(), 1);
        assert_eq!(frag.overlays[0].data_file.fields.as_ref(), &[3, -2]);
    }

    #[test]
    fn test_data_replacement_without_data_change_keeps_overlays() {
        // Values that only moved to a new file supersede no overlay: both
        // overlays keep shadowing the replaced field.
        let mut fragment = Fragment::new(0);
        fragment.files = vec![
            DataFile::new_legacy_from_fields("f3.lance", vec![3], None),
            DataFile::new_legacy_from_fields("f5.lance", vec![5], None),
        ];
        let overlay = |path: &str, fields: Vec<i32>| DataOverlayFile {
            data_file: DataFile::new_legacy_from_fields(path, fields, None),
            coverage: OverlayCoverage::dense(roaring::RoaringBitmap::from_iter([0u32])),
            committed_version: 1,
        };
        fragment.overlays = vec![overlay("o3.lance", vec![3]), overlay("o5.lance", vec![5])];
        let overlays = fragment.overlays.clone();

        let schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        let manifest = Manifest::new(
            LanceSchema::try_from(&schema).unwrap(),
            Arc::new(vec![fragment]),
            crate::format::DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        let txn = Transaction::new(
            manifest.version,
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(
                    0,
                    DataFile::new_legacy_from_fields("f5-new.lance", vec![5], None),
                )],
                data_change: false,
            },
            None,
        );
        let (result, _) = txn
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let frag = &result.fragments[0];
        assert!(frag.files.iter().any(|f| f.path == "f5-new.lance"));
        assert_eq!(frag.overlays, overlays);
    }

    #[test]
    fn test_data_replacement_applies_several_groups_to_one_fragment() {
        // Two groups repack four single-field files of one fragment into two
        // files. Each group applies to the fragment as the previous one left
        // it, and the files left holding no schema field are dropped.
        let schema = ArrowSchema::new(vec![
            ArrowField::new("x", DataType::Int32, true),
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("v", DataType::Int32, true),
            ArrowField::new("y", DataType::Int32, true),
        ]);
        let lance_schema = LanceSchema::try_from(&schema).unwrap();
        let ids: Vec<i32> = lance_schema.fields.iter().map(|field| field.id).collect();
        let file = |path: &str, fields: Vec<i32>| {
            let indices = (0..fields.len() as i32).collect();
            DataFile::new(path, fields, indices, ConcreteFileVersion::V2_0, None, None)
        };
        let mut fragment = Fragment::new(0).with_physical_rows(10);
        fragment.files = ids
            .iter()
            .map(|id| file(&format!("f{id}.lance"), vec![*id]))
            .collect();
        let manifest = Manifest::new(
            lance_schema,
            Arc::new(vec![fragment, Fragment::new(1)]),
            crate::format::DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );

        let txn = Transaction::new(
            manifest.version,
            Operation::DataReplacement {
                replacements: vec![
                    DataReplacementGroup(0, file("g0.lance", vec![ids[0], ids[1]])),
                    DataReplacementGroup(0, file("g1.lance", vec![ids[2], ids[3]])),
                ],
                data_change: false,
            },
            None,
        );
        let (result, _) = txn
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let err = txn
            .build_manifest(
                Some(&manifest),
                vec![],
                "txn",
                &default_build_config().with_replacement_rows(vec![10, 9]),
            )
            .unwrap_err();
        assert!(err.to_string().contains("9 physical_rows"));
        let overflow = (1_u64 << 32) + 10;
        let err = txn
            .build_manifest(
                Some(&manifest),
                vec![],
                "txn",
                &default_build_config().with_replacement_rows(vec![10, overflow]),
            )
            .unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("{overflow} physical_rows"))
        );
        assert_eq!(result.fragments.len(), 2, "the untouched fragment stays");
        let layout: Vec<(&str, Vec<i32>)> = result.fragments[0]
            .files
            .iter()
            .map(|file| (file.path.as_str(), file.fields.to_vec()))
            .collect();
        assert_eq!(
            layout,
            vec![
                ("g0.lance", vec![ids[0], ids[1]]),
                ("g1.lance", vec![ids[2], ids[3]]),
            ]
        );
    }

    #[rstest]
    #[case::new_file_has_a_hint(NonZero::new(512))]
    #[case::new_file_has_no_hint(None)]
    fn test_data_replacement_takes_metadata_size_hint_from_new_file(
        #[case] new_hint: Option<NonZero<u64>>,
    ) {
        let data_file = |path: &str, hint: Option<NonZero<u64>>| {
            let mut file = DataFile::new(
                path,
                vec![0],
                vec![0],
                ConcreteFileVersion::V2_0,
                None,
                None,
            );
            file.file_metadata_size_bytes = hint;
            file
        };
        let mut fragment = Fragment::new(0);
        fragment.files = vec![data_file("v.lance", NonZero::new(1024))];
        let schema = ArrowSchema::new(vec![ArrowField::new("v", DataType::Int32, true)]);
        let manifest = Manifest::new(
            LanceSchema::try_from(&schema).unwrap(),
            Arc::new(vec![fragment]),
            crate::format::DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        let txn = Transaction::new(
            manifest.version,
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file("v-new.lance", new_hint))],
                data_change: true,
            },
            None,
        );

        let (result, _) = txn
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let files = &result.fragments[0].files;
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path, "v-new.lance");
        assert_eq!(files[0].file_metadata_size_bytes, new_hint);
    }

    /// Replace `fields` in `fragment` at `read_version`, against a manifest
    /// at `manifest_version` whose schema declares field ids 3 ("x"), 4 ("a"),
    /// 5 ("v") and 6 ("y").
    fn replace_fields(
        fragment: Fragment,
        fields: Vec<i32>,
        manifest_version: u64,
        read_version: u64,
    ) -> Result<Fragment> {
        let schema = ArrowSchema::new(vec![
            ArrowField::new("x", DataType::Int32, true),
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("v", DataType::Int32, true),
            ArrowField::new("y", DataType::Int32, true),
        ]);
        let mut lance_schema = LanceSchema::try_from(&schema).unwrap();
        lance_schema.fields[0].id = 3;
        lance_schema.fields[1].id = 4;
        lance_schema.fields[2].id = 5;
        lance_schema.fields[3].id = 6;
        let mut manifest = Manifest::new(
            lance_schema,
            Arc::new(vec![fragment]),
            crate::format::DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        manifest.version = manifest_version;

        let column_indices = (0..fields.len() as i32).collect();
        let txn = Transaction::new(
            read_version,
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(
                    0,
                    DataFile::new(
                        "v-new.lance",
                        fields,
                        column_indices,
                        ConcreteFileVersion::V2_0,
                        None,
                        None,
                    ),
                )],
                data_change: true,
            },
            None,
        );
        txn.build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .map(|(manifest, _)| manifest.fragments[0].clone())
    }

    /// Replace field 5 in `fragment` at `read_version`, against a manifest at
    /// `manifest_version`.
    fn replace_field_5(
        fragment: Fragment,
        manifest_version: u64,
        read_version: u64,
    ) -> Result<Fragment> {
        replace_fields(fragment, vec![5], manifest_version, read_version)
    }

    #[test]
    fn test_data_replacement_rejects_subset_of_legacy_file() {
        // The V1 reader derives its page table offset from the first field in
        // the file metadata, so turning `[4, 5]` into `[-2, 5]` would leave
        // field 4 decoding from field 5's pages. With no exact match to swap,
        // the replacement must be rejected rather than corrupting the sibling.
        let mut fragment = Fragment::new(0);
        fragment.files = vec![DataFile::new_legacy_from_fields(
            "wide.lance",
            vec![4, 5],
            None,
        )];

        let result = replace_field_5(fragment, 1, 1);
        assert!(
            result.is_err(),
            "legacy subset replacement must be rejected, got: {:?}",
            result.map(|fragment| fragment.files)
        );
    }

    #[test]
    fn test_data_replacement_tombstones_fields_spanning_files() {
        // The replaced fields sit in two different wider files. Each file is
        // tombstoned for the field it holds and survives on its remaining
        // live one, with the new file answering for both.
        let mut fragment = Fragment::new(0);
        fragment.files = vec![
            DataFile::new(
                "ab.lance",
                vec![3, 4],
                vec![0, 1],
                ConcreteFileVersion::V2_0,
                None,
                None,
            ),
            DataFile::new(
                "cd.lance",
                vec![5, 6],
                vec![0, 1],
                ConcreteFileVersion::V2_0,
                None,
                None,
            ),
        ];

        let fragment = replace_fields(fragment, vec![4, 5], 1, 1).unwrap();
        let file = |path| {
            fragment
                .files
                .iter()
                .find(|file| file.path == path)
                .unwrap_or_else(|| panic!("{path} survives on its live field"))
        };
        assert_eq!(file("ab.lance").fields.as_ref(), &[3, TOMBSTONE_FIELD_ID]);
        assert_eq!(file("cd.lance").fields.as_ref(), &[TOMBSTONE_FIELD_ID, 6]);
        assert!(fragment.files.iter().any(|file| file.path == "v-new.lance"));
    }

    #[test]
    fn test_data_replacement_rejects_fields_spanning_a_legacy_file() {
        // Spanning is only resolvable while every covering file can be
        // tombstoned. A V1 file holding one of the replaced fields cannot,
        // so the replacement must be rejected rather than half applied.
        let mut fragment = Fragment::new(0);
        fragment.files = vec![
            DataFile::new(
                "ab.lance",
                vec![3, 4],
                vec![0, 1],
                ConcreteFileVersion::V2_0,
                None,
                None,
            ),
            DataFile::new_legacy_from_fields("cd.lance", vec![5, 6], None),
        ];

        let result = replace_fields(fragment, vec![4, 5], 1, 1);
        assert!(
            result.is_err(),
            "spanning a legacy file must be rejected, got: {:?}",
            result.map(|fragment| fragment.files)
        );
    }

    #[test]
    fn test_data_replacement_retombstones_wider_file() {
        // A wider file carrying a tombstone from an earlier round is
        // tombstoned again for the newly replaced field and survives on its
        // remaining live field.
        let mut fragment = Fragment::new(0);
        fragment.files = vec![DataFile::new(
            "wide.lance",
            vec![4, TOMBSTONE_FIELD_ID, 5],
            vec![0, 1, 2],
            ConcreteFileVersion::V2_0,
            None,
            None,
        )];

        let fragment = replace_fields(fragment, vec![5], 1, 1).unwrap();
        let wide = fragment
            .files
            .iter()
            .find(|file| file.path == "wide.lance")
            .expect("wider file survives on its live field");
        assert_eq!(
            wide.fields.as_ref(),
            &[4, TOMBSTONE_FIELD_ID, TOMBSTONE_FIELD_ID]
        );
        assert!(fragment.files.iter().any(|file| file.path == "v-new.lance"));
    }

    #[test]
    fn test_data_replacement_preserves_overlay_newer_than_snapshot() {
        // An overlay committed after this transaction read its snapshot holds
        // the newer value; the conflict resolver rebases the two precisely
        // because the overlay wins. Tombstoning it would discard a committed
        // write, so only overlays the transaction could have seen are superseded.
        let mut fragment = Fragment::new(0);
        // One wider file, so the replacement takes the tombstone-and-append path.
        fragment.files = vec![DataFile::new(
            "wide.lance",
            vec![4, 5],
            vec![0, 1],
            ConcreteFileVersion::V2_0,
            None,
            None,
        )];
        fragment.overlays = vec![DataOverlayFile {
            data_file: DataFile::new(
                "newer.lance",
                vec![5],
                vec![0],
                ConcreteFileVersion::V2_0,
                None,
                None,
            ),
            coverage: OverlayCoverage::dense(roaring::RoaringBitmap::from_iter([0u32])),
            committed_version: 7,
        }];

        // Staged against version 6, i.e. before the overlay landed.
        let fragment = replace_field_5(fragment, 7, 6).unwrap();
        assert!(fragment.files.iter().any(|f| f.path == "v-new.lance"));
        assert_eq!(
            fragment.overlays.len(),
            1,
            "overlay committed after the snapshot must survive"
        );
        assert_eq!(fragment.overlays[0].data_file.fields.as_ref(), &[5]);
    }

    /// A projection keeps only the data files that still share a field with
    /// the schema. The reserved ids of spilled row lineage are never in it, so
    /// without an exception the file carrying them, their only copy, would go.
    #[test]
    fn project_keeps_file_carrying_spilled_row_lineage() {
        let mut fragment = Fragment::new(0);
        fragment.physical_rows = Some(4);
        fragment.row_id_meta = Some(RowIdMeta::Column);
        fragment.created_at_version_meta = Some(RowDatasetVersionMeta::Column);
        fragment.files = vec![
            DataFile::new(
                "d.lance",
                vec![0, 1],
                vec![0, 1],
                ConcreteFileVersion::V2_0,
                None,
                None,
            ),
            DataFile::new(
                "l.lance",
                vec![ROW_ID_FIELD_ID, ROW_CREATED_AT_VERSION_FIELD_ID],
                vec![0, 1],
                ConcreteFileVersion::V2_0,
                None,
                None,
            ),
        ];
        let schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
        ]);
        let mut manifest = Manifest::new(
            LanceSchema::try_from(&schema).unwrap(),
            Arc::new(vec![fragment]),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        manifest.reader_feature_flags = FLAG_STABLE_ROW_IDS;
        manifest.writer_feature_flags = FLAG_STABLE_ROW_IDS;

        // Drop field 1, as `drop_columns(["b"])` would.
        let transaction = Transaction::new(
            manifest.version,
            Operation::Project {
                schema: manifest.schema.project_by_ids(&[0], true),
                preserves_nullability: true,
            },
            None,
        );
        let (result, _) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let fragment = &result.fragments[0];
        let paths = fragment
            .files
            .iter()
            .map(|file| file.path.as_str())
            .collect::<Vec<_>>();
        assert_eq!(paths, ["d.lance", "l.lance"]);
        for field_id in [ROW_ID_FIELD_ID, ROW_CREATED_AT_VERSION_FIELD_ID] {
            assert_eq!(
                fragment
                    .row_lineage_file(field_id)
                    .unwrap()
                    .map(|file| file.path.as_str()),
                Some("l.lance"),
                "field {field_id}"
            );
        }
    }

    /// Replacing part of a wider file tombstones the replaced fields where
    /// they live and drops any file left without a schema field. The file
    /// carrying the fragment's spilled row ids may have none, yet it is their
    /// only copy and must stay next to the new file that answers for the user
    /// fields. The carrier is either a file of its own, as an update writes
    /// it, or a file that also holds user columns, all of which are replaced.
    #[rstest::rstest]
    #[case::lineage_only_file(
        vec![("v.lance", vec![3, 4, 5, 6]), ("l.lance", vec![ROW_ID_FIELD_ID])],
        vec![3, 4],
        vec![
            ("v.lance", vec![TOMBSTONE_FIELD_ID, TOMBSTONE_FIELD_ID, 5, 6]),
            ("l.lance", vec![ROW_ID_FIELD_ID]),
            ("v-new.lance", vec![3, 4]),
        ],
        "l.lance"
    )]
    #[case::in_file_carrier(
        vec![("v.lance", vec![3, 4, 5, 6, ROW_ID_FIELD_ID])],
        vec![3, 4, 5, 6],
        vec![
            (
                "v.lance",
                vec![
                    TOMBSTONE_FIELD_ID,
                    TOMBSTONE_FIELD_ID,
                    TOMBSTONE_FIELD_ID,
                    TOMBSTONE_FIELD_ID,
                    ROW_ID_FIELD_ID,
                ],
            ),
            ("v-new.lance", vec![3, 4, 5, 6]),
        ],
        "v.lance"
    )]
    fn data_replacement_keeps_lineage_carrier(
        #[case] files: Vec<(&str, Vec<i32>)>,
        #[case] replaced_fields: Vec<i32>,
        #[case] expected_files: Vec<(&str, Vec<i32>)>,
        #[case] carrier: &str,
    ) {
        let mut fragment = Fragment::new(0);
        fragment.row_id_meta = Some(RowIdMeta::Column);
        fragment.files = files
            .into_iter()
            .map(|(path, fields)| {
                let column_indices = (0..fields.len() as i32).collect();
                DataFile::new(
                    path,
                    fields,
                    column_indices,
                    ConcreteFileVersion::V2_0,
                    None,
                    None,
                )
            })
            .collect();

        let fragment = replace_fields(fragment, replaced_fields, 1, 1).unwrap();
        let files = fragment
            .files
            .iter()
            .map(|file| (file.path.as_str(), file.fields.to_vec()))
            .collect::<Vec<_>>();
        assert_eq!(files, expected_files);
        assert_eq!(
            fragment
                .row_lineage_file(ROW_ID_FIELD_ID)
                .unwrap()
                .map(|file| file.path.as_str()),
            Some(carrier)
        );
    }

    /// Whatever hands the commit a fragment whose spilled row ids have no v2
    /// carrier -- an operation that dropped the file, or a writer that never
    /// attached it -- the commit refuses it rather than publish lineage that
    /// no reader can load.
    #[rstest::rstest]
    #[case::no_carrier(vec![0], ConcreteFileVersion::V2_0)]
    #[case::v1_carrier(vec![0, ROW_ID_FIELD_ID], ConcreteFileVersion::V1)]
    fn build_manifest_rejects_spilled_arm_without_carrier(
        #[case] fields: Vec<i32>,
        #[case] version: ConcreteFileVersion,
    ) {
        let manifest = sample_manifest();
        let mut fragment = Fragment::new(0);
        fragment.physical_rows = Some(4);
        fragment.row_id_meta = Some(RowIdMeta::Column);
        // Column indices do not matter to the commit, only ids and version.
        let data_file = DataFile::new("d.lance", fields, vec![], version, None, None);
        fragment.files = vec![data_file];
        let transaction = Transaction::new(
            manifest.version,
            Operation::Merge {
                fragments: vec![fragment],
                schema: manifest.schema.clone(),
                preserves_nullability: true,
            },
            None,
        );

        let err = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap_err();
        assert!(matches!(err, Error::Internal { .. }), "{err:?}");
        let message = err.to_string();
        assert!(
            message.contains("fragment 0") && message.contains(&ROW_ID_FIELD_ID.to_string()),
            "{message}"
        );
    }

    #[test]
    fn test_data_overlay_build_manifest_merges_duplicate_groups() {
        // Two groups targeting the same fragment must both survive (a HashMap
        // collapse would have dropped the first).
        let manifest = sample_manifest();
        let txn = Transaction::new(
            manifest.version,
            Operation::DataOverlay {
                groups: vec![
                    DataOverlayGroup {
                        fragment_id: 0,
                        overlays: vec![overlay_with_field(1, 0)],
                    },
                    DataOverlayGroup {
                        fragment_id: 0,
                        overlays: vec![overlay_with_field(2, 0)],
                    },
                ],
            },
            None,
        );

        let (result, _) = txn
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let overlays = &result.fragments[0].overlays;
        assert_eq!(overlays.len(), 2);
        assert_eq!(overlays[0].data_file.fields.as_ref(), [1i32].as_slice());
        assert_eq!(overlays[1].data_file.fields.as_ref(), [2i32].as_slice());
    }

    #[test]
    fn test_data_overlay_build_manifest_rejects_unknown_fragment() {
        let manifest = sample_manifest();
        let txn = Transaction::new(
            manifest.version,
            Operation::DataOverlay {
                groups: vec![DataOverlayGroup {
                    fragment_id: 99,
                    overlays: vec![overlay_with_field(1, 0)],
                }],
            },
            None,
        );
        let err = txn
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap_err();
        assert!(err.to_string().contains("does not exist"), "{err}");
    }

    #[test]
    fn test_nullability_assertion_defaults_conservative() {
        // A writer that predates the field encodes nothing, which decodes as
        // false: no assertion, so a legacy tightening or required-field merge
        // still conflicts. Only an explicit true skips the barrier.
        for encoded in [false, true] {
            let txn = Transaction::try_from(pb::Transaction {
                read_version: 1,
                uuid: "test".to_string(),
                operation: Some(pb::transaction::Operation::Project(
                    pb::transaction::Project {
                        schema: vec![],
                        preserves_nullability: encoded,
                    },
                )),
                ..Default::default()
            })
            .unwrap();
            assert!(
                matches!(txn.operation, Operation::Project { preserves_nullability, .. } if preserves_nullability == encoded),
                "encoded={encoded:?}"
            );

            let txn = Transaction::try_from(pb::Transaction {
                read_version: 1,
                uuid: "test".to_string(),
                operation: Some(pb::transaction::Operation::Merge(pb::transaction::Merge {
                    fragments: vec![],
                    schema: vec![],
                    schema_metadata: Default::default(),
                    preserves_nullability: encoded,
                })),
                ..Default::default()
            })
            .unwrap();
            assert!(
                matches!(txn.operation, Operation::Merge { preserves_nullability, .. } if preserves_nullability == encoded),
                "encoded={encoded:?}"
            );
        }
    }

    mod mem_wal_index_coverage {
        use super::*;
        use crate::system_index::mem_wal::{
            CompactedSsTable, IndexCatchupProgress, MEM_WAL_INDEX_NAME, MemWalIndexDetails,
        };

        fn user_index(name: &str, uuid: Uuid, frags: &[u32]) -> IndexMetadata {
            IndexMetadata {
                uuid,
                name: name.to_string(),
                fields: vec![0],
                covering_fields: vec![],
                dataset_version: 1,
                fragment_bitmap: Some(RoaringBitmap::from_iter(frags.iter().copied())),
                index_details: None,
                index_version: 0,
                created_at: None,
                base_id: None,
                files: None,
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
            }
        }

        fn mem_wal_index(details: MemWalIndexDetails) -> IndexMetadata {
            crate::system_index::mem_wal::new_mem_wal_index_meta(1, details).unwrap()
        }

        fn coverage_for(indices: &[IndexMetadata], name: &str) -> Option<Vec<CompactedSsTable>> {
            let meta = indices
                .iter()
                .find(|idx| idx.name == MEM_WAL_INDEX_NAME)
                .expect("mem wal index present");
            load_mem_wal_index_details(meta.clone())
                .unwrap()
                .index_catchup
                .into_iter()
                .find(|entry| entry.index_name == name)
                .map(|entry| entry.caught_up_generations)
        }

        fn compacted(shard: Uuid, generation: u64) -> Vec<CompactedSsTable> {
            vec![CompactedSsTable::new(shard, generation)]
        }

        /// A manifest carrying exactly `frags`, standing in for the version a
        /// transaction read.
        fn manifest_with(frags: &[u32]) -> Manifest {
            let fragments: Vec<Fragment> =
                frags.iter().map(|id| Fragment::new(*id as u64)).collect();
            Manifest::new(
                LanceSchema::default(),
                Arc::new(fragments),
                DataStorageFormat::default(),
                Default::default(),
            )
        }

        /// Drives the production path, so these exercise the real derivation.
        fn apply(
            after: &mut [IndexMetadata],
            before: &[IndexMetadata],
            read_frags: &[u32],
            read_indices: &[IndexMetadata],
        ) -> Result<()> {
            let manifest = manifest_with(read_frags);
            let segments_before = Transaction::logical_index_segments(before);
            Transaction::apply_mem_wal_index_coverage(
                after,
                &segments_before,
                Some(ReadVersionState {
                    manifest: &manifest,
                    indices: read_indices,
                }),
                2,
            )
        }

        fn table(idx_frags: &[u32], uuid: Uuid, details: MemWalIndexDetails) -> Vec<IndexMetadata> {
            vec![user_index("idx", uuid, idx_frags), mem_wal_index(details)]
        }

        fn progress(shard: Uuid, generation: u64) -> MemWalIndexDetails {
            MemWalIndexDetails {
                compacted_sstables: compacted(shard, generation),
                ..Default::default()
            }
        }

        fn progress_with_catchup(shard: Uuid, generation: u64, caught: u64) -> MemWalIndexDetails {
            MemWalIndexDetails {
                compacted_sstables: compacted(shard, generation),
                index_catchup: vec![IndexCatchupProgress::new(
                    "idx".to_string(),
                    compacted(shard, caught),
                )],
                ..Default::default()
            }
        }

        /// Through the builder, the "before" side of the coverage comparison
        /// is the original list as read from the manifest, never the
        /// prepared one: an in-place rewrite that narrows an index's
        /// coverage in preparation withdraws its catch-up record instead of
        /// carrying it over as if nothing changed.
        #[test]
        fn a_withdrawal_in_preparation_withdraws_the_catch_up_record() {
            let shard = Uuid::new_v4();
            let uuid = Uuid::new_v4();
            let read = table(&[0, 1], uuid, progress_with_catchup(shard, 5, 5));
            // A schema with field 0, so the index on it is retained.
            let mut manifest = crate::transaction::test_support::sample_manifest();
            manifest.fragments = Arc::new(vec![Fragment::new(0), Fragment::new(1)]);
            let mut update = crate::transaction::test_support::update_txn(vec![]);
            let Operation::Update {
                updated_fragments,
                fields_modified,
                ..
            } = &mut update.operation
            else {
                unreachable!()
            };
            *updated_fragments = vec![Fragment::new(0)];
            *fields_modified = vec![0];
            let transaction = Transaction::new(manifest.version, update.operation, None);
            let (_, after) = transaction
                .build_manifest_with_read_version(
                    Some(&manifest),
                    read.clone(),
                    "txn",
                    &default_build_config(),
                    Some(ReadVersionState {
                        manifest: &manifest,
                        indices: &read,
                    }),
                )
                .unwrap();
            let idx = after.iter().find(|idx| idx.name == "idx").unwrap();
            assert_eq!(
                idx.fragment_bitmap,
                Some(RoaringBitmap::from_iter([1u32])),
                "the rewritten fragment left the coverage in preparation"
            );
            assert_eq!(
                coverage_for(&after, "idx"),
                None,
                "a record derived over the original coverage is not carried"
            );
        }

        /// An index spanning every fragment the transaction read is credited
        /// with what that version had compacted.
        #[test]
        fn an_index_covering_the_read_version_is_credited() {
            let shard = Uuid::new_v4();
            let read = table(&[0, 1], Uuid::new_v4(), progress(shard, 5));
            let mut after = table(&[0, 1], Uuid::new_v4(), progress(shard, 5));
            apply(&mut after, &read, &[0, 1], &read).unwrap();
            assert_eq!(coverage_for(&after, "idx"), Some(compacted(shard, 5)));
        }

        /// An index short of the read version proves nothing, so it gets no
        /// entry -- absence reads as "not caught up".
        #[test]
        fn an_index_short_of_the_read_version_is_not_credited() {
            let shard = Uuid::new_v4();
            let read = table(&[0], Uuid::new_v4(), progress(shard, 5));
            let mut after = table(&[0], Uuid::new_v4(), progress(shard, 5));
            apply(&mut after, &read, &[0, 1], &read).unwrap();
            assert_eq!(coverage_for(&after, "idx"), None);
        }

        /// The hazard that makes the comparison use whole metadata.
        ///
        /// `Operation::Update` prunes a segment's fragment bitmap in place when
        /// it touches an indexed field, keeping the same UUID. A UUID-only
        /// "unchanged" test carries the old position forward while the index
        /// covers fewer fragments, and the WAL pod then trims on a position the
        /// index no longer earns. Reachable from the ordinary SSTable merge.
        #[test]
        fn a_bitmap_pruned_in_place_does_not_keep_its_position() {
            let shard = Uuid::new_v4();
            let uuid = Uuid::new_v4();
            let before = table(&[0, 1], uuid, progress_with_catchup(shard, 5, 5));
            // Same UUID, fragment 1 pruned away.
            let mut after = table(&[0], uuid, progress_with_catchup(shard, 5, 5));
            apply(&mut after, &before, &[0, 1], &before).unwrap();
            assert_eq!(
                coverage_for(&after, "idx"),
                None,
                "a shrunken index kept a position it no longer earns"
            );
        }

        /// Carrying a position forward is not the same as extending it. An
        /// index that has not moved still only holds the generations it caught
        /// up to; the compaction that has landed since is in fragments it does
        /// not span.
        #[test]
        fn an_unchanged_index_is_not_raised_beyond_what_it_proves() {
            let shard = Uuid::new_v4();
            let uuid = Uuid::new_v4();
            // Recorded at generation 2; generation 5 has since been folded in.
            let before = table(&[0], uuid, progress_with_catchup(shard, 5, 2));
            let mut after = before.clone();
            // Fragment 1 arrived with that compaction and this index lacks it.
            apply(&mut after, &before, &[0, 1], &before).unwrap();
            assert_eq!(coverage_for(&after, "idx"), Some(compacted(shard, 2)));
        }

        /// A recorded position above what this commit says was compacted is
        /// clamped down. Nothing should produce one, but a position the base
        /// table cannot back would retire SSTables whose rows are nowhere.
        #[test]
        fn a_carried_position_cannot_exceed_the_committed_progress() {
            let shard = Uuid::new_v4();
            let uuid = Uuid::new_v4();
            let before = table(&[0], uuid, progress_with_catchup(shard, 3, 9));
            let mut after = before.clone();
            apply(&mut after, &before, &[0], &before).unwrap();
            assert_eq!(coverage_for(&after, "idx"), Some(compacted(shard, 3)));
        }

        /// An unchanged index keeps what it recorded even when this commit's
        /// own snapshot cannot prove as much.
        #[test]
        fn an_unchanged_index_is_never_lowered() {
            let shard = Uuid::new_v4();
            let uuid = Uuid::new_v4();
            let before = table(&[0], uuid, progress_with_catchup(shard, 9, 9));
            let mut after = before.clone();
            apply(&mut after, &before, &[0, 1], &before).unwrap();
            assert_eq!(coverage_for(&after, "idx"), Some(compacted(shard, 9)));
        }

        /// Credit never exceeds what this commit records as compacted, so a
        /// read version since rolled back cannot retire SSTables no live commit
        /// copied in.
        #[test]
        fn credit_is_capped_by_the_committed_progress() {
            let shard = Uuid::new_v4();
            let read = table(&[0], Uuid::new_v4(), progress(shard, 9));
            let mut after = table(&[0], Uuid::new_v4(), progress(shard, 3));
            apply(&mut after, &read, &[0], &read).unwrap();
            assert_eq!(coverage_for(&after, "idx"), Some(compacted(shard, 3)));
        }

        /// The cap is the read version's progress, not this commit's. A
        /// compaction that landed while the index was being built put its rows
        /// in fragments this transaction never inspected, so covering
        /// everything it *did* read earns only what had been folded in by then.
        #[test]
        fn credit_never_reaches_past_the_read_version() {
            let shard = Uuid::new_v4();
            // Read at generation 2; generation 5 landed while this ran.
            let read = table(&[0], Uuid::new_v4(), progress(shard, 2));
            let mut after = table(&[0], Uuid::new_v4(), progress(shard, 5));
            apply(&mut after, &read, &[0], &read).unwrap();
            assert_eq!(coverage_for(&after, "idx"), Some(compacted(shard, 2)));
        }

        /// One segment with an unknown bitmap makes the whole index unproven,
        /// even when its siblings happen to span everything. Coverage that
        /// cannot be read is not coverage that can be relied on.
        #[test]
        fn an_index_with_an_unknown_segment_is_not_credited() {
            let shard = Uuid::new_v4();
            let mut unknown = user_index("idx", Uuid::new_v4(), &[]);
            unknown.fragment_bitmap = None;
            let read = vec![
                user_index("idx", Uuid::new_v4(), &[0, 1]),
                unknown,
                mem_wal_index(progress(shard, 5)),
            ];
            let mut after = read.clone();
            apply(&mut after, &read, &[0, 1], &read).unwrap();
            assert_eq!(coverage_for(&after, "idx"), None);
        }

        /// A dropped index has no coverage left to gate anything.
        #[test]
        fn a_dropped_index_loses_its_entry() {
            let shard = Uuid::new_v4();
            let before = table(&[0], Uuid::new_v4(), progress_with_catchup(shard, 5, 5));
            let mut after = vec![mem_wal_index(progress_with_catchup(shard, 5, 5))];
            apply(&mut after, &before, &[0], &before).unwrap();
            assert_eq!(coverage_for(&after, "idx"), None);
        }

        /// An index created by this commit is credited if it spans the read
        /// version -- it was built over those fragments, so it holds their
        /// rows. This is what the advance model could not express: an ordinary
        /// build that fully covers had to throw its work away and wait.
        #[test]
        fn a_new_index_covering_the_read_version_is_credited() {
            let shard = Uuid::new_v4();
            let before = vec![mem_wal_index(progress(shard, 5))];
            let mut after = table(&[0], Uuid::new_v4(), progress(shard, 5));
            // Covers the read version, but was not there when it was read.
            apply(&mut after, &before, &[0], &before).unwrap();
            assert_eq!(coverage_for(&after, "idx"), Some(compacted(shard, 5)));
        }

        /// A table carrying compaction progress but no catch-up entry earns one
        /// from an ordinary commit. This is how a table written before catch-up
        /// was maintained heals itself: nothing has to be run against it.
        #[test]
        fn a_table_with_no_catchup_entry_earns_one() {
            let shard = Uuid::new_v4();
            let before = table(&[0], Uuid::new_v4(), progress(shard, 5));
            let mut after = before.clone();
            apply(&mut after, &before, &[0], &before).unwrap();
            assert_eq!(coverage_for(&after, "idx"), Some(compacted(shard, 5)));
        }

        /// Two shards, only one of them compacted.
        #[test]
        fn each_shard_is_credited_independently() {
            let merged = Uuid::new_v4();
            let idle = Uuid::new_v4();
            let details = MemWalIndexDetails {
                compacted_sstables: vec![
                    CompactedSsTable::new(merged, 4),
                    CompactedSsTable::new(idle, 0),
                ],
                ..Default::default()
            };
            let read = table(&[0], Uuid::new_v4(), details.clone());
            let mut after = table(&[0], Uuid::new_v4(), details);
            apply(&mut after, &read, &[0], &read).unwrap();
            let coverage = coverage_for(&after, "idx").expect("credited");
            assert_eq!(
                coverage
                    .iter()
                    .find(|g| g.shard_id == merged)
                    .map(|g| g.generation),
                Some(4)
            );
            assert_eq!(
                coverage
                    .iter()
                    .find(|g| g.shard_id == idle)
                    .map(|g| g.generation),
                Some(0)
            );
        }

        /// Two indexes advance independently: one covering, one behind.
        #[test]
        fn indexes_are_credited_independently() {
            let shard = Uuid::new_v4();
            let read = vec![
                user_index("fast", Uuid::new_v4(), &[0, 1]),
                user_index("slow", Uuid::new_v4(), &[0]),
                mem_wal_index(progress(shard, 6)),
            ];
            let mut after = read.clone();
            apply(&mut after, &read, &[0, 1], &read).unwrap();
            assert_eq!(coverage_for(&after, "fast"), Some(compacted(shard, 6)));
            assert_eq!(coverage_for(&after, "slow"), None);
        }

        /// An index whose coverage is unknown cannot be shown to cover anything.
        #[test]
        fn an_index_without_a_bitmap_is_not_credited() {
            let shard = Uuid::new_v4();
            let mut idx = user_index("idx", Uuid::new_v4(), &[0]);
            idx.fragment_bitmap = None;
            let read = vec![idx, mem_wal_index(progress(shard, 5))];
            let mut after = read.clone();
            apply(&mut after, &read, &[0], &read).unwrap();
            assert_eq!(coverage_for(&after, "idx"), None);
        }

        /// Nothing compacted means nothing to be behind on.
        #[test]
        fn no_compaction_progress_writes_no_entries() {
            let before = table(&[0], Uuid::new_v4(), MemWalIndexDetails::default());
            let mut after = before.clone();
            let untouched = after.clone();
            apply(&mut after, &before, &[0], &before).unwrap();
            assert_eq!(after, untouched);
        }

        /// No MemWAL system index: nothing to maintain, and no error.
        #[test]
        fn a_table_without_mem_wal_is_a_no_op() {
            let before = vec![user_index("idx", Uuid::new_v4(), &[0])];
            let mut after = before.clone();
            let untouched = after.clone();
            apply(&mut after, &before, &[0], &before).unwrap();
            assert_eq!(after, untouched);
        }

        /// No read version -- dataset creation, detached commits -- credits
        /// nothing and lowers nothing.
        #[test]
        fn without_a_read_version_nothing_changes() {
            let shard = Uuid::new_v4();
            let uuid = Uuid::new_v4();
            let before = table(&[0], uuid, progress_with_catchup(shard, 5, 5));
            let mut after = before.clone();
            let segments_before = Transaction::logical_index_segments(&before);
            Transaction::apply_mem_wal_index_coverage(&mut after, &segments_before, None, 2)
                .unwrap();
            assert_eq!(coverage_for(&after, "idx"), Some(compacted(shard, 5)));
        }

        /// An untrained index covers nothing that exists, so a sibling's work
        /// is no evidence for it.
        #[test]
        fn an_untrained_index_earns_nothing() {
            let shard = Uuid::new_v4();
            let read = vec![
                user_index("untrained", Uuid::new_v4(), &[]),
                user_index("trained", Uuid::new_v4(), &[0]),
                mem_wal_index(progress(shard, 10)),
            ];
            let mut after = read.clone();
            apply(&mut after, &read, &[0], &read).unwrap();
            assert_eq!(coverage_for(&after, "untrained"), None);
            assert_eq!(coverage_for(&after, "trained"), Some(compacted(shard, 10)));
        }

        /// Every row deleted leaves no fragments. Refusing to credit that
        /// retained the SSTables forever, so a checkpoint never returned.
        #[test]
        fn an_emptied_table_is_credited() {
            let shard = Uuid::new_v4();
            let read = table(&[], Uuid::new_v4(), progress(shard, 5));
            let mut after = read.clone();
            apply(&mut after, &read, &[], &read).unwrap();
            assert_eq!(coverage_for(&after, "idx"), Some(compacted(shard, 5)));
        }

        /// Progress read under a replaced MemWAL credits nothing, even with a
        /// matching shard and generation.
        #[test]
        fn progress_read_from_another_mem_wal_is_not_credited() {
            let shard = Uuid::new_v4();
            let uuid = Uuid::new_v4();
            let mut old = progress(shard, 5);
            old.dir_id = "old".into();
            let mut new = progress(shard, 5);
            new.dir_id = "new".into();
            let read = table(&[0], uuid, old);
            let head = table(&[0], uuid, new);
            let mut after = head.clone();
            apply(&mut after, &head, &[0], &read).unwrap();
            assert_eq!(coverage_for(&after, "idx"), None);
        }

        /// Shards move independently within one index: one advances on this
        /// commit's proof while another keeps the position it already had.
        #[test]
        fn a_shard_keeps_its_position_while_another_advances() {
            let (advancing, quiet) = (Uuid::new_v4(), Uuid::new_v4());
            let uuid = Uuid::new_v4();
            let details = |advancing_gen: u64| MemWalIndexDetails {
                compacted_sstables: vec![
                    CompactedSsTable::new(advancing, advancing_gen),
                    CompactedSsTable::new(quiet, 10),
                ],
                index_catchup: vec![IndexCatchupProgress::new(
                    "idx".to_string(),
                    vec![CompactedSsTable::new(quiet, 7)],
                )],
                ..Default::default()
            };
            // The quiet shard was never compacted as of the read, so nothing
            // this commit proves reaches it -- it keeps its recorded 7.
            let read = vec![
                user_index("idx", uuid, &[0]),
                mem_wal_index(MemWalIndexDetails {
                    compacted_sstables: vec![CompactedSsTable::new(advancing, 9)],
                    ..details(9)
                }),
            ];
            let mut after = vec![user_index("idx", uuid, &[0]), mem_wal_index(details(10))];
            apply(&mut after, &read, &[0], &read).unwrap();

            let mut coverage = coverage_for(&after, "idx").expect("credited");
            coverage.sort_unstable_by_key(|sstable| sstable.shard_id);
            let mut expected = vec![
                CompactedSsTable::new(advancing, 9),
                CompactedSsTable::new(quiet, 7),
            ];
            expected.sort_unstable_by_key(|sstable| sstable.shard_id);
            assert_eq!(coverage, expected);
        }

        /// The derivation drops coverage an index no longer earns, but it never
        /// rejects the commit -- an ordinary index job must not be blocked by
        /// a protocol it knows nothing about.
        #[test]
        fn an_ordinary_index_job_is_never_blocked() {
            let shard = Uuid::new_v4();
            let before = table(&[0, 1], Uuid::new_v4(), progress_with_catchup(shard, 5, 5));
            // Rebuilt over a subset -- the shape a partial reindex leaves.
            let mut after = table(&[0], Uuid::new_v4(), progress_with_catchup(shard, 5, 5));
            apply(&mut after, &before, &[0, 1], &before).unwrap();
            assert_eq!(coverage_for(&after, "idx"), None);
        }

        /// A reader's rule is that a missing entry means "not caught up", so an
        /// index caught up to nothing must be absent rather than present at
        /// generation zero -- otherwise it reads as known-and-covered.
        #[test]
        fn an_index_caught_up_to_nothing_gets_no_entry() {
            let shard = Uuid::new_v4();
            let uuid = Uuid::new_v4();
            let before = table(&[0], uuid, progress_with_catchup(shard, 5, 0));
            let mut after = before.clone();
            // Does not span the read version, so nothing lifts it off zero.
            apply(&mut after, &before, &[0, 1], &before).unwrap();
            assert_eq!(coverage_for(&after, "idx"), None);
        }

        /// Each shard carries its own position. Collapsing them to one value
        /// would credit a lagging shard with a busier shard's progress.
        #[test]
        fn carried_positions_do_not_leak_between_shards() {
            let (ahead, behind) = (Uuid::new_v4(), Uuid::new_v4());
            let uuid = Uuid::new_v4();
            let details = MemWalIndexDetails {
                compacted_sstables: vec![
                    CompactedSsTable::new(ahead, 10),
                    CompactedSsTable::new(behind, 10),
                ],
                index_catchup: vec![IndexCatchupProgress::new(
                    "idx".to_string(),
                    vec![
                        CompactedSsTable::new(ahead, 8),
                        CompactedSsTable::new(behind, 2),
                    ],
                )],
                ..Default::default()
            };
            let before = vec![user_index("idx", uuid, &[0]), mem_wal_index(details)];
            let mut after = before.clone();
            // Unchanged and unproven: both shards keep exactly what they had.
            apply(&mut after, &before, &[0, 1], &before).unwrap();

            let mut coverage = coverage_for(&after, "idx").expect("carried");
            coverage.sort_unstable_by_key(|sstable| sstable.shard_id);
            let mut expected = vec![
                CompactedSsTable::new(ahead, 8),
                CompactedSsTable::new(behind, 2),
            ];
            expected.sort_unstable_by_key(|sstable| sstable.shard_id);
            assert_eq!(coverage, expected);
        }

        /// The derivation runs while the manifest is being built, but the
        /// index list is not final there: `migrate_indices` recalculates a
        /// segment's fragment bitmap and keeps its UUID. A position decided
        /// before that must not survive the narrowing, or the WAL pod trims
        /// against an index that no longer covers those rows.
        #[test]
        fn a_bitmap_narrowed_after_the_build_loses_its_position() {
            let shard = Uuid::new_v4();
            let uuid = Uuid::new_v4();
            // What migrate_indices leaves behind: same UUID, fewer fragments,
            // and it says so.
            let mut migrated = table(&[0], uuid, progress_with_catchup(shard, 5, 5));

            Transaction::withdraw_coverage_invalidated_after_build(
                &mut migrated,
                &["idx".to_string()],
                3,
            )
            .unwrap();

            assert_eq!(coverage_for(&migrated, "idx"), None);
        }

        /// Migration routinely fills in file lists and inferred details. Those
        /// do not change which rows an index answers for, so withdrawing on
        /// them would drop coverage every commit for no reason.
        #[test]
        fn metadata_migration_that_does_not_narrow_keeps_its_position() {
            let shard = Uuid::new_v4();
            let uuid = Uuid::new_v4();
            let mut migrated = table(&[0, 1], uuid, progress_with_catchup(shard, 5, 5));
            migrated[0].files = Some(Vec::new());
            migrated[0].created_at = Some(chrono::Utc::now());

            // Nothing narrowed, so migration reports nothing.
            Transaction::withdraw_coverage_invalidated_after_build(&mut migrated, &[], 3).unwrap();

            assert_eq!(coverage_for(&migrated, "idx"), Some(compacted(shard, 5)));
        }

        /// A commit that changes nothing must not churn the system index: a new
        /// UUID on every append would invalidate its cache entry fleet-wide.
        #[test]
        fn an_unchanged_commit_does_not_rewrite_the_system_index() {
            let shard = Uuid::new_v4();
            let uuid = Uuid::new_v4();
            let before = table(&[0], uuid, progress_with_catchup(shard, 5, 5));
            let mut after = before.clone();
            apply(&mut after, &before, &[0], &before).unwrap();

            let system_uuid = |indices: &[IndexMetadata]| {
                indices
                    .iter()
                    .find(|idx| idx.name == MEM_WAL_INDEX_NAME)
                    .unwrap()
                    .uuid
            };
            assert_eq!(system_uuid(&after), system_uuid(&before));
        }

        /// A commit with no read version still withdraws. It can prove nothing,
        /// so an index it changed keeps no position -- the alternative leaves a
        /// position describing an index that no longer exists.
        #[test]
        fn without_a_read_version_a_changed_index_still_loses_its_position() {
            let shard = Uuid::new_v4();
            let before = table(&[0, 1], Uuid::new_v4(), progress_with_catchup(shard, 5, 5));
            let mut after = table(&[0], Uuid::new_v4(), progress_with_catchup(shard, 5, 5));
            let segments_before = Transaction::logical_index_segments(&before);
            Transaction::apply_mem_wal_index_coverage(&mut after, &segments_before, None, 2)
                .unwrap();
            assert_eq!(coverage_for(&after, "idx"), None);
        }

        /// Two attempts against the same read version agree, which is what makes
        /// a rebase safe: `read_version` is fixed for a transaction's life.
        #[test]
        fn the_derivation_is_stable_across_attempts() {
            let shard = Uuid::new_v4();
            let read = table(&[0, 1], Uuid::new_v4(), progress(shard, 5));
            let mut first = table(&[0, 1], Uuid::new_v4(), progress(shard, 5));
            let mut second = first.clone();
            apply(&mut first, &read, &[0, 1], &read).unwrap();
            apply(&mut second, &read, &[0, 1], &read).unwrap();
            assert_eq!(coverage_for(&first, "idx"), coverage_for(&second, "idx"));
        }
    }

    /// Object metadata on fragment 0 of `sample_manifest`: a clustering
    /// reference plus one entry this build understands and one it does not.
    fn manifest_with_object_metadata() -> (Manifest, HashMap<String, String>) {
        let mut manifest = sample_manifest();
        let metadata = HashMap::from([
            ("org.example.cluster.bucket".to_string(), "3".to_string()),
            ("org.example.unknown".to_string(), "opaque".to_string()),
        ]);
        manifest.clustering = vec![crate::format::ClusteringDefinition {
            id: 2,
            columns: vec![0],
            provider: "org.example.cluster".into(),
            version: 1,
        }];
        manifest.max_clustering_id = 2;
        let fragment = &mut Arc::make_mut(&mut manifest.fragments)[0];
        fragment.clustering_id = Some(2);
        fragment.metadata = metadata.clone();
        fragment.physical_rows = Some(10);
        (manifest, metadata)
    }

    /// Every operation that changes fragment 0 in place keeps its clustering
    /// reference and generic metadata, even when the staged post-image (built
    /// by a caller that knows nothing about either) carries neither.
    #[rstest]
    #[case::delete("delete")]
    #[case::update_rewrite_columns("update")]
    #[case::merge("merge")]
    #[case::data_replacement("data_replacement")]
    #[case::data_overlay("data_overlay")]
    fn same_object_operations_preserve_fragment_object_metadata(#[case] kind: &str) {
        let (manifest, metadata) = manifest_with_object_metadata();
        let staged = Fragment::new(0).with_file(
            "b.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
        );
        let operation = match kind {
            "delete" => {
                let mut deleted = staged;
                deleted.deletion_file = Some(DeletionFile {
                    read_version: manifest.version,
                    id: 7,
                    file_type: DeletionFileType::Array,
                    num_deleted_rows: Some(1),
                    base_id: None,
                    path: None,
                    inline: None,
                });
                Operation::Delete {
                    updated_fragments: vec![deleted],
                    deleted_fragment_ids: vec![],
                    predicate: "id = 1".to_string(),
                }
            }
            "update" => Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![staged],
                new_fragments: vec![],
                fields_modified: vec![0],
                mem_wal_dir_id: None,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            "merge" => Operation::Merge {
                fragments: vec![staged],
                schema: manifest.schema.clone(),
                preserves_nullability: true,
            },
            "data_replacement" => Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(
                    0,
                    DataFile::new(
                        "b.lance",
                        vec![0],
                        vec![0],
                        ConcreteFileVersion::V2_0,
                        None,
                        None,
                    ),
                )],
                data_change: true,
            },
            "data_overlay" => Operation::DataOverlay {
                groups: vec![DataOverlayGroup {
                    fragment_id: 0,
                    overlays: vec![overlay_with_field(0, 0)],
                }],
            },
            _ => unreachable!(),
        };
        let transaction = Transaction::new(manifest.version, operation, None);
        let (result, _) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();
        let fragment = result
            .fragments
            .iter()
            .find(|fragment| fragment.id == 0)
            .expect("fragment 0 survives a same-object operation");
        assert_eq!(fragment.clustering_id, Some(2), "{kind}");
        assert_eq!(fragment.metadata, metadata, "{kind}");
    }

    /// Fragments written by a rewrite are new objects: they carry exactly
    /// what their writer set, never the inputs' metadata.
    #[test]
    fn rewrite_outputs_carry_only_writer_object_metadata() {
        let (manifest, _) = manifest_with_object_metadata();
        let mut stamped = Fragment::new(11);
        stamped.clustering_id = Some(2);
        stamped.metadata =
            HashMap::from([("org.example.cluster.bucket".to_string(), "5".to_string())]);
        let transaction = Transaction::new(
            manifest.version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: manifest.fragments.as_ref().clone(),
                    new_fragments: vec![Fragment::new(10), stamped.clone()],
                }],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
            None,
        );
        let (result, _) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();
        let by_id = |id: u64| result.fragments.iter().find(|f| f.id == id).unwrap();
        assert!(result.fragments.iter().all(|f| f.id != 0));
        assert_eq!(by_id(10).clustering_id, None);
        assert!(by_id(10).metadata.is_empty());
        assert_eq!(by_id(11).clustering_id, Some(2));
        assert_eq!(by_id(11).metadata, stamped.metadata);
    }

    /// Definitions attached to anything but UpdateConfig must be refused, not
    /// silently ignored. The production commit loop calls the prepared path
    /// directly, so the check has to live where that path sees it.
    #[test]
    fn the_prepared_path_refuses_definitions_on_an_unsupported_operation() {
        let manifest = sample_manifest();
        let transaction = Transaction::new(
            manifest.version,
            Operation::Append {
                fragments: vec![Fragment::new(0)],
            },
            None,
        );
        let config = default_build_config().with_clustering_definitions(vec![]);
        let prepared = transaction
            .prepare_indices(
                Some(&manifest),
                Vec::new(),
                &config,
                None,
                FragReuseUpdate::None,
            )
            .unwrap();
        let error = transaction
            .build_manifest_prepared(Some(&manifest), prepared, "txn", &config, None)
            .unwrap_err();
        assert!(
            error.to_string().contains("UpdateConfig"),
            "definitions on an Append must be refused: {error}"
        );
    }

    /// Rewrite work must track its outputs, not the table. Holding the group
    /// fixed while growing the untouched input set must not change the count.
    #[test]
    fn rewrite_clustering_work_tracks_outputs_not_table_size() {
        let mut observed = Vec::new();
        for untouched in [4u64, 2_000] {
            let current = sample_manifest_with_fragments(0..untouched);
            let transaction = Transaction::new(
                current.version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments: vec![Fragment::new(0)],
                        new_fragments: vec![Fragment::new(untouched + 1)],
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: None,
                },
                None,
            );
            transaction
                .build_manifest(Some(&current), vec![], "txn", &default_build_config())
                .unwrap();
            observed.push(LAST_CLUSTERING_VISITS.with(|cell| cell.get()));
        }
        assert_eq!(
            observed,
            vec![1, 1],
            "rewrite must cost one visit per output fragment, whatever the table holds"
        );
    }

    /// An overlay attaches to fragments the table already holds. It introduces
    /// no object, so it reports none, however many fragments the table has
    /// and whatever labels they carry.
    #[test]
    fn data_overlay_does_no_per_object_clustering_work() {
        let mut observed = Vec::new();
        for untouched in [4u64, 2_000] {
            let current = sample_manifest_with_fragments(0..untouched);
            let transaction = Transaction::new(
                current.version,
                Operation::DataOverlay {
                    groups: vec![DataOverlayGroup {
                        fragment_id: 0,
                        overlays: vec![overlay_with_field(1, 0)],
                    }],
                },
                None,
            );
            transaction
                .build_manifest(Some(&current), vec![], "txn", &default_build_config())
                .unwrap();
            observed.push(LAST_CLUSTERING_VISITS.with(|cell| cell.get()));
        }
        assert_eq!(
            observed,
            vec![0, 0],
            "an overlay must not visit fragments for clustering"
        );
    }

    /// A data replacement swaps files inside an existing fragment. The object
    /// and its label are retained, so nothing is reported.
    #[test]
    fn data_replacement_does_no_per_object_clustering_work() {
        let mut observed = Vec::new();
        for untouched in [4u64, 2_000] {
            let mut current = sample_manifest_with_fragments(0..untouched);
            Arc::make_mut(&mut current.fragments)[0].files =
                vec![DataFile::new_legacy_from_fields("f.lance", vec![0], None)];
            let transaction = Transaction::new(
                current.version,
                Operation::DataReplacement {
                    replacements: vec![DataReplacementGroup(
                        0,
                        DataFile::new_legacy_from_fields("f-new.lance", vec![0], None),
                    )],
                    data_change: true,
                },
                None,
            );
            transaction
                .build_manifest(Some(&current), vec![], "txn", &default_build_config())
                .unwrap();
            observed.push(LAST_CLUSTERING_VISITS.with(|cell| cell.get()));
        }
        assert_eq!(
            observed,
            vec![0, 0],
            "a replacement must not visit fragments for clustering"
        );
    }

    /// Every segment a CreateIndex publishes is checked, a remap carrying its
    /// source's label included: with removal refused while referenced, such
    /// a label always resolves, and a segment labelled with an undefined id
    /// is refused whatever it replaces.
    #[test]
    fn create_index_checks_every_segment_it_publishes() {
        let (manifest, _) = manifest_with_object_metadata();
        let mut old = sample_index_metadata("idx");
        old.clustering_id = Some(2);

        let mut remapped = sample_index_metadata("idx");
        remapped.clustering_id = Some(2);
        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![remapped.clone()],
                removed_indices: vec![old.clone()],
            },
            None,
        );
        let (_, indices) = transaction
            .build_manifest(
                Some(&manifest),
                vec![old.clone()],
                "txn",
                &default_build_config(),
            )
            .unwrap();
        assert_eq!(LAST_CLUSTERING_VISITS.with(|cell| cell.get()), 1);
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].uuid, remapped.uuid);
        assert_eq!(indices[0].clustering_id, Some(2));

        let mut dangling = sample_index_metadata("idx");
        dangling.clustering_id = Some(7);
        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![dangling],
                removed_indices: vec![old.clone()],
            },
            None,
        );
        let error = transaction
            .build_manifest(Some(&manifest), vec![old], "txn", &default_build_config())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("references clustering definition 7"),
            "{error}"
        );
    }

    fn definitions_update(
        current: &Manifest,
        desired: Vec<crate::format::ClusteringDefinition>,
    ) -> (Transaction, ManifestBuildConfig) {
        let transaction = Transaction::new(
            current.version,
            Operation::UpdateConfig {
                config_updates: None,
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
            None,
        );
        let config = default_build_config().with_clustering_definitions(desired);
        (transaction, config)
    }

    /// On the real build path a target that removes a referenced definition
    /// is refused, naming the object and the id.
    #[test]
    fn a_referenced_removal_is_refused_on_the_build_path() {
        let (manifest, _) = manifest_with_object_metadata();
        let (transaction, config) = definitions_update(&manifest, vec![]);
        let error = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &config)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot remove clustering definition 2: fragment 0"),
            "{error}"
        );
    }

    /// The removal check is the only per-object work a definitions update
    /// does, and it happens once per collection per attempt: an addition over
    /// a large table walks nothing, and removing three ids costs the same
    /// single pass as removing one.
    #[test]
    fn a_definitions_update_walks_the_table_only_to_check_a_removal() {
        let definition = |id: u32| crate::format::ClusteringDefinition {
            id,
            columns: vec![0],
            provider: "org.example.cluster".into(),
            version: 1,
        };
        let mut current = sample_manifest_with_fragments(0..2_000);
        current.clustering = vec![definition(1), definition(2), definition(3)];
        current.max_clustering_id = 3;
        let segments = vec![sample_index_metadata("a"), sample_index_metadata("b")];

        let mut observed = Vec::new();
        for desired in [
            vec![definition(1), definition(2), definition(3), definition(4)],
            vec![definition(2), definition(3)],
            vec![],
        ] {
            crate::format::clustering::reset_removal_scan_visits();
            let (transaction, config) = definitions_update(&current, desired);
            transaction
                .build_manifest(Some(&current), segments.clone(), "txn", &config)
                .unwrap();
            observed.push((
                LAST_CLUSTERING_VISITS.with(|cell| cell.get()),
                crate::format::clustering::last_removal_scan_visits(),
            ));
        }
        assert_eq!(
            observed,
            vec![(0, 0), (0, 2_002), (0, 2_002)],
            "(introduced references, objects walked for the removal check)"
        );
    }

    /// Allocating the first definition on a reusable-id table activates the
    /// non-reusable field-id contract in the same candidate, at the mark the
    /// candidate holds, and carries the writer bit even with automatic flag
    /// derivation off. Removal-only and empty targets do not activate it.
    #[test]
    fn allocating_a_definition_activates_non_reusable_field_ids_in_the_same_candidate() {
        let definition = |id: u32| crate::format::ClusteringDefinition {
            id,
            columns: vec![0],
            provider: "org.example.cluster".into(),
            version: 1,
        };
        let current = sample_manifest();
        assert!(!current.uses_non_reusable_field_ids());
        let (transaction, config) = definitions_update(&current, vec![definition(1)]);
        let config = config.with_auto_set_feature_flags(false);
        let (activated, _) = transaction
            .build_manifest(Some(&current), vec![], "txn", &config)
            .unwrap();
        assert_eq!(activated.clustering, vec![definition(1)]);
        assert_eq!(activated.max_allocated_field_id, Some(0));
        assert_ne!(
            activated.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
            0
        );
        assert_eq!(
            activated.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
            0
        );

        // A table already under the contract keeps its own mark.
        let mut active = sample_manifest();
        active.max_allocated_field_id = Some(7);
        active.writer_feature_flags |= FLAG_NON_REUSABLE_FIELD_IDS;
        let (transaction, config) = definitions_update(&active, vec![definition(1)]);
        let (result, _) = transaction
            .build_manifest(Some(&active), vec![], "txn", &config)
            .unwrap();
        assert_eq!(result.max_allocated_field_id, Some(7));

        // Removing, or an empty target on an unconfigured table, activates nothing.
        let mut configured = sample_manifest();
        configured.clustering = vec![definition(1)];
        configured.max_clustering_id = 1;
        for (base, desired) in [(&configured, vec![]), (&current, vec![])] {
            let (transaction, config) = definitions_update(base, desired);
            let (result, _) = transaction
                .build_manifest(Some(base), vec![], "txn", &config)
                .unwrap();
            assert!(!result.uses_non_reusable_field_ids());
            assert_eq!(result.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS, 0);
        }
    }

    /// A fragment storing one field id in two data files is the state the
    /// explicit migration repairs first; activating over it would freeze the
    /// duplicate, so the allocation is refused instead.
    #[test]
    fn allocation_is_refused_over_duplicate_file_field_ids() {
        let mut current = sample_manifest();
        Arc::make_mut(&mut current.fragments)[0].files = vec![
            DataFile::new_legacy_from_fields("a.lance", vec![0], None),
            DataFile::new_legacy_from_fields("b.lance", vec![0], None),
        ];
        let (transaction, config) = definitions_update(
            &current,
            vec![crate::format::ClusteringDefinition {
                id: 1,
                columns: vec![0],
                provider: "org.example.cluster".into(),
                version: 1,
            }],
        );
        let error = transaction
            .build_manifest(Some(&current), vec![], "txn", &config)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("fragment 0 stores field id 0 in more than one data file"),
            "{error}"
        );
    }

    /// On the build path a rebased submission is checked against the landing
    /// schema from its read schema: an allocation whose key was retyped is
    /// refused, one whose key was renamed lands, an unchanged list carried
    /// over a retained key's rename or retype lands too, and of several
    /// allocations in one submission a retyped key on any refuses them all.
    #[test]
    fn a_rebased_submission_is_refused_only_when_an_allocated_key_changed_type() {
        let definition = crate::format::ClusteringDefinition {
            id: 1,
            columns: vec![0],
            provider: "org.example.cluster".into(),
            version: 1,
        };
        let schema_of = |name: &str, data_type: DataType| {
            LanceSchema::try_from(&ArrowSchema::new(vec![ArrowField::new(
                name, data_type, false,
            )]))
            .unwrap()
        };
        let mut read = sample_manifest();
        read.schema = schema_of("region", DataType::Int32);
        let mut landing = sample_manifest();
        landing.version = read.version + 1;
        let build = |transaction: &Transaction,
                     config: &ManifestBuildConfig,
                     read: &Manifest,
                     landing: &Manifest| {
            transaction.build_manifest_with_read_version(
                Some(landing),
                vec![],
                "txn",
                config,
                Some(ReadVersionState {
                    manifest: read,
                    indices: &[],
                }),
            )
        };

        // A new allocation over a retyped key is refused; over a rename it lands.
        landing.schema = schema_of("region", DataType::Int64);
        let (transaction, config) = definitions_update(&read, vec![definition.clone()]);
        let error = build(&transaction, &config, &read, &landing).unwrap_err();
        assert!(matches!(error, Error::CommitConflict { .. }), "{error:?}");
        assert!(
            error.to_string().contains("changed type or shape"),
            "{error}"
        );
        landing.schema = schema_of("user_id", DataType::Int32);
        let (result, _) = build(&transaction, &config, &read, &landing).unwrap();
        assert_eq!(result.clustering, vec![definition.clone()]);

        // An unchanged list carried over a retained key's rename or retype
        // lands: the retained definition is not this submission's dependency.
        read.clustering = vec![definition.clone()];
        read.max_clustering_id = 1;
        landing.clustering = vec![definition.clone()];
        landing.max_clustering_id = 1;
        let (transaction, config) = definitions_update(&read, vec![definition.clone()]);
        for schema in [
            schema_of("user_id", DataType::Int32),
            schema_of("region", DataType::Int64),
        ] {
            landing.schema = schema;
            let (result, _) = build(&transaction, &config, &read, &landing).unwrap();
            assert_eq!(result.clustering, vec![definition.clone()]);
        }

        // Two allocations at once over the retyped key: the lower one is
        // keyed on it, and its conflict refuses the whole submission even
        // though the higher one's key is untouched.
        let two_fields = |region: DataType| {
            LanceSchema::try_from(&ArrowSchema::new(vec![
                ArrowField::new("region", region, false),
                ArrowField::new("amount", DataType::Int32, false),
            ]))
            .unwrap()
        };
        read.schema = two_fields(DataType::Int32);
        landing.schema = two_fields(DataType::Int64);
        let on_amount = crate::format::ClusteringDefinition {
            id: 3,
            columns: vec![1],
            ..definition.clone()
        };
        let (transaction, config) = definitions_update(
            &read,
            vec![
                definition.clone(),
                crate::format::ClusteringDefinition {
                    id: 2,
                    ..definition.clone()
                },
                on_amount,
            ],
        );
        let error = build(&transaction, &config, &read, &landing).unwrap_err();
        assert!(matches!(error, Error::CommitConflict { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("definition 2 is keyed on field id 0"),
            "{error}"
        );
        assert_eq!(landing.clustering, vec![definition], "nothing landed");
    }

    /// The non-contiguous path appends its outputs instead of splicing them;
    /// it must report them just the same.
    #[test]
    fn rejects_a_noncontiguous_rewrite_output_with_an_undefined_definition() {
        let current = sample_manifest_with_fragments(0..4);
        let mut dangling = Fragment::new(99);
        dangling.clustering_id = Some(7);
        let transaction = Transaction::new(
            current.version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    // Non-adjacent old fragments force the appended path.
                    old_fragments: vec![Fragment::new(0), Fragment::new(2)],
                    new_fragments: vec![dangling],
                }],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
            None,
        );
        let error = transaction
            .build_manifest(Some(&current), vec![], "txn", &default_build_config())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("which the manifest does not define"),
            "{error}"
        );
    }

    /// A Rewrite output carrying an undefined label must be refused. The
    /// accumulator only sees what the builder reports, so an operation that
    /// introduces fragments without reporting them would silently lose this
    /// rejection.
    #[test]
    fn rejects_rewrite_output_referencing_an_undefined_clustering_definition() {
        let (manifest, _) = manifest_with_object_metadata();
        let mut dangling = Fragment::new(11);
        dangling.clustering_id = Some(9);
        let transaction = Transaction::new(
            manifest.version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: manifest.fragments.as_ref().clone(),
                    new_fragments: vec![Fragment::new(10), dangling],
                }],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
            None,
        );
        let error = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("which the manifest does not define"),
            "{error}"
        );
    }

    #[test]
    fn rejects_fragment_referencing_an_undefined_clustering_definition() {
        let manifest = sample_manifest();
        let mut appended = Fragment::new(0);
        appended.clustering_id = Some(9);
        let transaction = Transaction::new(
            manifest.version,
            Operation::Append {
                fragments: vec![appended],
            },
            None,
        );
        let error = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("references clustering definition 9"),
            "{error}"
        );
    }

    /// Metadata only on an index segment, with no definition and no fragment
    /// metadata, still fences old writers: the bit comes from the index section.
    #[test]
    fn index_segment_metadata_alone_sets_the_writer_flag() {
        let manifest = sample_manifest();
        let mut segment = sample_index_metadata("idx");
        segment
            .metadata
            .insert("org.example.unknown".into(), "opaque".into());
        let transaction = Transaction::new(
            manifest.version,
            Operation::CreateIndex {
                new_indices: vec![segment],
                removed_indices: vec![],
            },
            None,
        );
        let (result, indices) = transaction
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();
        assert_ne!(result.writer_feature_flags & FLAG_OBJECT_METADATA, 0);
        assert_eq!(result.reader_feature_flags & FLAG_OBJECT_METADATA, 0);
        assert_eq!(indices[0].metadata["org.example.unknown"], "opaque");

        // Nothing clustering-related: the bit is not inherited from anywhere.
        let (plain, _) = Transaction::new(
            manifest.version,
            Operation::Append {
                fragments: vec![Fragment::new(0)],
            },
            None,
        )
        .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
        .unwrap();
        assert_eq!(plain.writer_feature_flags & FLAG_OBJECT_METADATA, 0);
    }

    /// A fragment with two data files of known size, as current writers produce.
    fn sized_fragment(id: u64) -> Fragment {
        let mut fragment = Fragment::new(id).with_physical_rows(100);
        for field_id in 0..2 {
            fragment.add_file(
                format!("{id}-{field_id}.lance"),
                vec![field_id],
                vec![field_id],
                ConcreteFileVersion::V2_0,
                std::num::NonZero::new(1000 + id),
            );
        }
        fragment
    }

    fn manifest_with_sized_fragments(ids: std::ops::Range<u64>) -> Manifest {
        let schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
        ]);
        Manifest::new(
            LanceSchema::try_from(&schema).unwrap(),
            Arc::new(ids.map(sized_fragment).collect()),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        )
    }

    /// Write `manifest` as a manifest file and return the manifest message in
    /// it, without its length prefix.
    async fn write_manifest_message(manifest: &mut Manifest) -> Vec<u8> {
        use lance_file::format::{MAJOR_VERSION, MINOR_VERSION};
        use lance_io::storage::Path;
        use lance_io::storage::Storage;
        use lance_io::traits::{WriteExt, Writer};

        let store = Storage::memory();
        let path = Path::from("manifest");
        let mut writer = store.create(&path).await.unwrap();
        let pos = crate::io::manifest::write_manifest(writer.as_mut(), manifest, None, None)
            .await
            .unwrap();
        writer
            .write_magics(pos, MAJOR_VERSION, MINOR_VERSION, crate::format::MAGIC)
            .await
            .unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();

        let file = store.read_one_all(&path).await.unwrap();
        let footer = file.len() - 16;
        let len = u32::from_le_bytes(file[pos..pos + 4].try_into().unwrap()) as usize;
        assert_eq!(pos + 4 + len, footer);
        file[pos + 4..footer].to_vec()
    }

    /// Ids of the fragments of `manifest` that carry reusable encoded bytes.
    fn cached_fragment_ids(manifest: &Manifest) -> Vec<u64> {
        let Some(encoded) = manifest.encoded_fragments() else {
            return vec![];
        };
        manifest
            .fragments
            .iter()
            .zip(encoded)
            .filter(|(_, encoded)| encoded.is_some())
            .map(|(fragment, _)| fragment.id)
            .collect()
    }

    /// Build the next manifest, check which fragments it reuses encoded bytes
    /// for, and check that the message written for it is byte-identical to
    /// encoding the whole manifest from scratch.
    async fn apply_and_check(
        manifest: &Manifest,
        operation: Operation,
        expected_reused: &[u64],
    ) -> Manifest {
        use prost::Message;

        let transaction = Transaction::new(manifest.version, operation, None);
        let (mut next, _) = transaction
            .build_manifest(Some(manifest), vec![], "txn", &default_build_config())
            .unwrap();
        assert_eq!(cached_fragment_ids(&next), expected_reused);

        let written = write_manifest_message(&mut next).await;
        assert_eq!(written, pb::Manifest::from(&next).encode_to_vec());
        next
    }

    fn deletion_file(read_version: u64, id: u64) -> DeletionFile {
        DeletionFile {
            read_version,
            id,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(10),
            base_id: None,
            path: None,
            inline: None,
        }
    }

    #[tokio::test]
    async fn test_build_manifest_reuses_encoded_bytes_of_unchanged_fragments() {
        use prost::Message;

        // Cold start: nothing is cached, so every fragment is encoded.
        let mut manifest = manifest_with_sized_fragments(0..6);
        assert!(manifest.encoded_fragments().is_none());
        assert_eq!(
            write_manifest_message(&mut manifest).await,
            pb::Manifest::from(&manifest).encode_to_vec()
        );
        assert_eq!(cached_fragment_ids(&manifest), (0..6).collect::<Vec<_>>());

        // Append: every existing fragment is reused; the new one (id 6) is not.
        let manifest = apply_and_check(
            &manifest,
            Operation::Append {
                fragments: vec![sized_fragment(0)],
            },
            &[0, 1, 2, 3, 4, 5],
        )
        .await;
        assert_eq!(cached_fragment_ids(&manifest), (0..7).collect::<Vec<_>>());

        // Update: fragment 1 removed, fragment 2 updated, fragment 7 added.
        let mut updated = manifest.fragments[2].clone();
        updated.deletion_file = Some(deletion_file(manifest.version, 1));
        let manifest = apply_and_check(
            &manifest,
            Operation::Update {
                removed_fragment_ids: vec![1],
                updated_fragments: vec![updated],
                new_fragments: vec![sized_fragment(0)],
                fields_modified: vec![],
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(UpdateMode::RewriteRows),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
                mem_wal_dir_id: None,
            },
            &[0, 3, 4, 5, 6],
        )
        .await;
        assert_eq!(cached_fragment_ids(&manifest), vec![0, 2, 3, 4, 5, 6, 7]);

        // Delete: fragment 3 deleted, fragment 4 updated.
        let mut updated = manifest.fragments[3].clone();
        assert_eq!(updated.id, 4);
        updated.deletion_file = Some(deletion_file(manifest.version, 2));
        let manifest = apply_and_check(
            &manifest,
            Operation::Delete {
                updated_fragments: vec![updated],
                deleted_fragment_ids: vec![3],
                predicate: "a < 0".to_string(),
            },
            &[0, 2, 5, 6, 7],
        )
        .await;
        assert_eq!(cached_fragment_ids(&manifest), vec![0, 2, 4, 5, 6, 7]);

        // Rewrite: fragments 5 and 6 compacted into a new fragment (id 8).
        let manifest = apply_and_check(
            &manifest,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: manifest.fragments[3..5].to_vec(),
                    new_fragments: vec![sized_fragment(0)],
                }],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
            &[0, 2, 4, 7],
        )
        .await;
        assert_eq!(cached_fragment_ids(&manifest), vec![0, 2, 4, 7, 8]);

        // A fragment with a file of unknown size is encoded on every write,
        // since the size may be filled in later without the list changing.
        let mut unsized_fragment = Fragment::new(0).with_physical_rows(100);
        unsized_fragment.add_file(
            "unsized.lance",
            vec![0, 1],
            vec![0, 1],
            ConcreteFileVersion::V2_0,
            None,
        );
        let manifest = apply_and_check(
            &manifest,
            Operation::Append {
                fragments: vec![unsized_fragment],
            },
            &[0, 2, 4, 7, 8],
        )
        .await;
        assert_eq!(cached_fragment_ids(&manifest), vec![0, 2, 4, 7, 8]);

        // Operations that can rewrite any fragment carry nothing over.
        let project_schema = manifest.schema.project(&["a"]).unwrap();
        apply_and_check(
            &manifest,
            Operation::Project {
                schema: project_schema,
                preserves_nullability: true,
            },
            &[],
        )
        .await;
    }

    /// A fragment that loses a data file to tombstone cleanup is re-encoded
    /// even when the operation did not name it.
    #[tokio::test]
    async fn test_build_manifest_reencodes_fragments_cleaned_of_tombstoned_files() {
        let mut manifest = manifest_with_sized_fragments(0..3);
        let mut fragments = manifest.fragments.as_ref().clone();
        fragments[1].files[1].fields = vec![-2].into();
        manifest.fragments = Arc::new(fragments);
        write_manifest_message(&mut manifest).await;
        assert_eq!(cached_fragment_ids(&manifest), vec![0, 1, 2]);

        let next = apply_and_check(
            &manifest,
            Operation::UpdateConfig {
                config_updates: None,
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
            &[0, 2],
        )
        .await;
        assert_eq!(next.fragments[1].files.len(), 1);
    }

    fn inline_row_id_fragment(id: u64, physical_rows: usize, ids: &RowIdSequence) -> Fragment {
        let mut fragment = Fragment::new(id).with_physical_rows(physical_rows);
        fragment.add_file(
            format!("{id}.lance"),
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            std::num::NonZero::new(1000 + id),
        );
        fragment.row_id_meta = Some(RowIdMeta::Inline(write_row_ids(ids).into()));
        fragment
    }

    #[tokio::test]
    async fn test_append_with_range_segments_preserves_encoded_cache() {
        let fragments = (0..8u64)
            .map(|id| {
                inline_row_id_fragment(id, 100, &RowIdSequence::from(id * 100..id * 100 + 100))
            })
            .collect();
        let mut base = make_stable_row_id_manifest(fragments);
        base.writer_feature_flags = FLAG_STABLE_ROW_IDS;
        base.next_row_id = 800;
        base.config
            .insert(RANGE_SEGMENTS_CONFIG_KEY.to_string(), "true".to_string());
        base.update_max_fragment_id();
        write_manifest_message(&mut base).await;
        assert_eq!(cached_fragment_ids(&base), (0..8).collect::<Vec<_>>());

        let added = inline_row_id_fragment(0, 100, &RowIdSequence::from(800u64..900));
        let next = apply_and_check(
            &base,
            Operation::Append {
                fragments: vec![added],
            },
            &(0..8).collect::<Vec<_>>(),
        )
        .await;
        assert_eq!(next.fragments.len(), 9);
    }

    #[tokio::test]
    async fn test_enabling_range_segments_reencodes_only_rewritten_fragments() {
        let mut gapped_ids = RowIdSequence::from(0u64..100);
        gapped_ids.extend(RowIdSequence::from(1_000_000u64..1_000_100));

        let mut base = make_stable_row_id_manifest(vec![
            inline_row_id_fragment(0, 100, &RowIdSequence::from(0u64..100)),
            inline_row_id_fragment(1, 200, &gapped_ids),
        ]);
        base.writer_feature_flags = FLAG_STABLE_ROW_IDS;
        base.next_row_id = 1_000_100;
        base.update_max_fragment_id();
        write_manifest_message(&mut base).await;
        assert_eq!(cached_fragment_ids(&base), vec![0, 1]);

        let next = apply_and_check(
            &base,
            Operation::UpdateConfig {
                config_updates: Some(crate::transaction::UpdateMap {
                    update_entries: vec![(RANGE_SEGMENTS_CONFIG_KEY, Some("true")).into()],
                    replace: false,
                }),
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
            &[0],
        )
        .await;
        assert_ne!(base.fragments[1].row_id_meta, next.fragments[1].row_id_meta);
    }

    #[test]
    fn test_update_rewrite_rows_only_registers_pure_update_fragments_in_indices() {
        let make_frag = |id: u64, name: &str, rows: usize, row_ids: Option<RowIdSequence>| {
            let mut f = Fragment::new(id).with_physical_rows(rows);
            f.add_file(
                name,
                vec![0, 1],
                vec![0, 1],
                ConcreteFileVersion::V2_0,
                None,
            );
            if let Some(seq) = row_ids {
                f.row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&seq).into()));
            }
            f
        };

        let orig = make_frag(0, "orig.lance", 4, Some(RowIdSequence::from(0..4)));
        let mut manifest = make_stable_row_id_manifest(vec![orig]);
        manifest.next_row_id = 4;
        let arrow_schema = arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("a", arrow_schema::DataType::Int32, false),
            arrow_schema::Field::new("b", arrow_schema::DataType::Int32, false),
        ]);
        manifest.schema = lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap();

        let mut idx = sample_index_metadata("b_idx");
        idx.fields = vec![1];
        idx.index_version = 0;
        idx.index_details = Some(Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/lance.table.BTreeIndexDetails".to_string(),
            value: Vec::new(),
        }));
        idx.fragment_bitmap = Some(RoaringBitmap::from_iter([0]));
        assert!(idx.can_follow_stable_row_ids());

        let pure_update = make_frag(0, "pure_update.lance", 2, Some(RowIdSequence::from(0..2)));
        let mixed = make_frag(0, "mixed.lance", 3, Some(RowIdSequence::from(2..3)));
        let pure_insert = make_frag(0, "pure_insert.lance", 2, None);

        let txn = Transaction::new(
            manifest.version,
            Operation::Update {
                removed_fragment_ids: vec![0],
                updated_fragments: vec![],
                new_fragments: vec![pure_update, mixed, pure_insert],
                fields_modified: vec![0],
                fields_for_preserving_frag_bitmap: vec![0],
                update_mode: Some(RewriteRows),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
                compacted_sstables: vec![],
                mem_wal_dir_id: None,
            },
            None,
        );
        let config = ManifestBuildConfig::new().with_use_stable_row_ids(true);
        let (next, next_indices) = txn
            .build_manifest(Some(&manifest), vec![idx], "upd.txn", &config)
            .unwrap();

        assert_eq!(next.fragments.len(), 3);
        let bm = next_indices[0].fragment_bitmap.as_ref().unwrap();
        assert!(bm.contains(1), "pure-update fragment 1 must be indexed");
        assert!(
            !bm.contains(2),
            "mixed update+insert fragment 2 MUST NOT be registered as indexed"
        );
        assert!(
            !bm.contains(3),
            "pure-insert fragment 3 MUST NOT be registered as indexed"
        );
    }

    #[rstest]
    #[case::with_stable_row_ids(true)]
    #[case::without_stable_row_ids(false)]
    fn shared_fresh_row_init_across_append_overwrite_and_merge(#[case] stable: bool) {
        let make_file = |path: &str| {
            DataFile::new(
                path,
                vec![0],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                None,
            )
        };
        let existing_meta = RowDatasetVersionMeta::from_sequence(
            &RowDatasetVersionSequence::from_uniform_row_count(2, 1),
        )
        .unwrap();
        let make_existing = |id: u64, rows: usize, row_ids: &[u64]| {
            let mut frag = Fragment::new(id).with_physical_rows(rows);
            frag.files = vec![make_file(&format!("existing_{id}.lance"))];
            if stable {
                frag.row_id_meta = Some(RowIdMeta::Inline(
                    write_row_ids(&RowIdSequence::from(row_ids)).into(),
                ));
                if rows == 2 {
                    frag.created_at_version_meta = Some(existing_meta.clone());
                    frag.last_updated_at_version_meta = Some(existing_meta.clone());
                }
            }
            frag
        };
        let stale_meta = RowDatasetVersionMeta::from_sequence(
            &RowDatasetVersionSequence::from_uniform_row_count(2, 999),
        )
        .unwrap();
        let make_fresh = |path: &str, rows: usize, with_stale_meta: bool| {
            let mut frag = Fragment::new(0).with_physical_rows(rows);
            frag.files = vec![make_file(path)];
            if with_stale_meta {
                frag.created_at_version_meta = Some(stale_meta.clone());
                frag.last_updated_at_version_meta = Some(stale_meta.clone());
            }
            frag
        };

        let existing = vec![
            make_existing(0, 2, &[10, 11]),
            make_existing(1, 3, &[12, 13, 14]),
        ];
        let mut base = if stable {
            let mut m = make_stable_row_id_manifest(existing.clone());
            m.next_row_id = 100;
            m.version = 3;
            m.update_max_fragment_id();
            m
        } else {
            let mut m = sample_manifest();
            m.fragments = Arc::new(existing.clone());
            m.version = 3;
            m.update_max_fragment_id();
            m
        };
        base.writer_feature_flags = base.reader_feature_flags;

        let extract_row_ids = |frag: &Fragment| match frag.row_id_meta.as_ref().unwrap() {
            RowIdMeta::Inline(bytes) => read_row_ids(bytes).unwrap().iter().collect::<Vec<_>>(),
            RowIdMeta::Column => panic!("expected inline row ids"),
        };

        let (append_out, _) = Transaction::new(
            base.version,
            Operation::Append {
                fragments: vec![
                    make_fresh("app_a.lance", 2, stable),
                    make_fresh("app_b.lance", 3, false),
                ],
            },
            None,
        )
        .build_manifest(Some(&base), vec![], "append.txn", &default_build_config())
        .unwrap();

        let (overwrite_out, _) = Transaction::new(
            base.version,
            Operation::Overwrite {
                fragments: vec![
                    make_fresh("ov_a.lance", 2, stable),
                    make_fresh("ov_b.lance", 3, false),
                ],
                schema: base.schema.clone(),
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        )
        .build_manifest(
            Some(&base),
            vec![],
            "overwrite.txn",
            &default_build_config(),
        )
        .unwrap();

        let mut merge_frags = existing;
        merge_frags.push(make_fresh("mg_a.lance", 2, stable));
        merge_frags.push(make_fresh("mg_b.lance", 3, false));
        let (merge_out, _) = Transaction::new(
            base.version,
            Operation::Merge {
                fragments: merge_frags,
                schema: base.schema.clone(),
                preserves_nullability: true,
            },
            None,
        )
        .build_manifest(Some(&base), vec![], "merge.txn", &default_build_config())
        .unwrap();

        if stable {
            // Merge preserves existing fragment version metadata while stamping new fragments.
            assert_eq!(created_at_versions(&merge_out, 0), vec![1, 1]);
            assert_eq!(last_updated_at_versions(&merge_out, 0), vec![1, 1]);
        }

        for (label, manifest, expected_ids) in [
            ("append", &append_out, vec![0, 1, 2, 3]),
            ("overwrite", &overwrite_out, vec![2, 3]),
            ("merge", &merge_out, vec![0, 1, 2, 3]),
        ] {
            assert_eq!(manifest.version, 4, "{label}");
            assert_eq!(
                manifest.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
                expected_ids,
                "{label}"
            );
            let f2 = manifest.fragments.iter().find(|f| f.id == 2).unwrap();
            let f3 = manifest.fragments.iter().find(|f| f.id == 3).unwrap();
            if stable {
                assert_eq!(manifest.next_row_id, 105, "{label} next_row_id");
                assert_eq!(extract_row_ids(f2), vec![100, 101], "{label} f2 row_ids");
                assert_eq!(
                    extract_row_ids(f3),
                    vec![102, 103, 104],
                    "{label} f3 row_ids"
                );
                assert_eq!(
                    created_at_versions(manifest, 2),
                    vec![4, 4],
                    "{label} f2 created"
                );
                assert_eq!(
                    last_updated_at_versions(manifest, 2),
                    vec![4, 4],
                    "{label} f2 updated"
                );
                assert_eq!(
                    created_at_versions(manifest, 3),
                    vec![4, 4, 4],
                    "{label} f3 created"
                );
                assert_eq!(
                    last_updated_at_versions(manifest, 3),
                    vec![4, 4, 4],
                    "{label} f3 updated"
                );
            } else {
                assert_eq!(
                    manifest.next_row_id, base.next_row_id,
                    "{label} next_row_id"
                );
                assert!(f2.row_id_meta.is_none(), "{label} f2 row_id_meta");
                assert!(f3.row_id_meta.is_none(), "{label} f3 row_id_meta");
                assert!(f2.created_at_version_meta.is_none(), "{label} f2 created");
                assert!(
                    f2.last_updated_at_version_meta.is_none(),
                    "{label} f2 updated"
                );
                assert!(f3.created_at_version_meta.is_none(), "{label} f3 created");
                assert!(
                    f3.last_updated_at_version_meta.is_none(),
                    "{label} f3 updated"
                );
            }
        }
    }
}
