// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Row ids and the per-row version metadata that travels with them.
//!
//! Under stable row ids each fragment carries two run-length encoded sequences:
//! `created_at_version`, stamped once when a row first appears, and
//! `last_updated_at_version`, refreshed whenever a row's values change. Keeping
//! `created_at` correct across an update means tracing each new row back to the
//! fragment and offset it came from, which is what most of this module does.

use crate::format::{Fragment, RowDatasetVersionMeta, RowDatasetVersionSequence, RowIdMeta};
use crate::rowids::version::{DEFAULT_ROW_VERSION, SpilledRowLineage, build_version_meta};
use crate::rowids::{RowIdSequence, read_row_ids, write_row_ids};
use crate::transaction::Transaction;
use lance_core::{Error, Result};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

/// Fallback version for rows whose original creation version cannot be determined.
/// Version 1 is the initial dataset version in the Lance format.
const UNKNOWN_CREATED_AT_VERSION: u64 = DEFAULT_ROW_VERSION;

/// Look up the `created_at` version for a single UPDATE-branch row ID.
///
/// Callers must only call this for row IDs that are confirmed to be present in
/// `row_id_to_source` (i.e. UPDATE branch rows whose source exists in an existing
/// fragment).  INSERT branch rows (no source) must use `new_version` directly and
/// must not call this function.
///
/// Uses `row_id_to_source` to find the originating fragment and row offset, then
/// performs a O(K) random-access lookup via [`RowDatasetVersionSequence::version_at`]
/// on the pre-decoded sequence in `version_cache` (keyed by fragment ID).
///
/// Returns [`UNKNOWN_CREATED_AT_VERSION`] if the source fragment has no
/// `created_at_version_meta` (missing or failed to decode) or the offset is
/// out of range.
fn resolve_created_at_version(
    row_id: u64,
    row_id_to_source: &HashMap<u64, (&Fragment, usize)>,
    version_cache: &HashMap<u64, RowDatasetVersionSequence>,
) -> u64 {
    let Some((orig_frag, row_offset)) = row_id_to_source.get(&row_id) else {
        return UNKNOWN_CREATED_AT_VERSION;
    };
    let Some(seq) = version_cache.get(&orig_frag.id) else {
        return UNKNOWN_CREATED_AT_VERSION;
    };
    seq.version_at(*row_offset)
        .unwrap_or(UNKNOWN_CREATED_AT_VERSION)
}

/// Whether an update's new `fragment` carries row lineage its writer placed
/// outside the manifest, which the commit keeps instead of resolving.
///
/// That is spilled row ids or spilled created-at versions. The commit cannot
/// read either back, and only a writer carrying the lineage of rows it read
/// over into the fragment produces them. Inline created-at versions next to
/// inline row ids do not count: the commit resolves those again from the row
/// ids, whatever the caller supplied, so a hand-built transaction cannot
/// commit stale ones.
///
/// ```
/// use lance_table::format::{Fragment, RowIdMeta};
/// use lance_table::transaction::has_writer_placed_lineage;
///
/// let mut fragment = Fragment::new(0);
/// assert!(!has_writer_placed_lineage(&fragment));
/// fragment.row_id_meta = Some(RowIdMeta::Column);
/// assert!(has_writer_placed_lineage(&fragment));
/// ```
pub fn has_writer_placed_lineage(fragment: &Fragment) -> bool {
    matches!(fragment.row_id_meta, Some(RowIdMeta::Column))
        || matches!(
            fragment.created_at_version_meta,
            Some(RowDatasetVersionMeta::Column)
        )
}

/// For each new fragment produced by an update, set `created_at_version_meta`
/// (preserved from the original rows) and `last_updated_at_version_meta`.
///
/// A fragment with writer-placed lineage (see [`has_writer_placed_lineage`])
/// keeps its created-at versions and only has its last-updated-at versions
/// stamped.
///
/// `spilled` supplies the row ids and created-at versions of existing
/// fragments that keep them outside the manifest; see
/// [`SpilledRowLineage`].
fn needs_resolved_created_at(fragment: &Fragment) -> bool {
    !has_writer_placed_lineage(fragment)
        && matches!(fragment.row_id_meta, Some(RowIdMeta::Inline(_)))
}

fn collect_needed_row_ids(new_fragments: &[Fragment]) -> Result<HashSet<u64>> {
    let mut needed_row_ids = HashSet::new();
    for fragment in new_fragments
        .iter()
        .filter(|fragment| needs_resolved_created_at(fragment))
    {
        if let Some(RowIdMeta::Inline(data)) = &fragment.row_id_meta {
            let seq = read_row_ids(data)?;
            needed_row_ids.extend(seq.iter());
        }
    }
    Ok(needed_row_ids)
}

struct CreatedAtLookup<'a> {
    row_id_to_source: HashMap<u64, (&'a Fragment, usize)>,
    version_cache: HashMap<u64, RowDatasetVersionSequence>,
}

fn build_created_at_lookup<'a>(
    existing_fragments: &'a [Fragment],
    needed_row_ids: &HashSet<u64>,
    spilled: &SpilledRowLineage,
) -> Result<CreatedAtLookup<'a>> {
    let mut row_id_to_source: HashMap<u64, (&'a Fragment, usize)> = HashMap::new();

    if let (Some(&needed_min), Some(&needed_max)) =
        (needed_row_ids.iter().min(), needed_row_ids.iter().max())
    {
        // Compute the bounding range of the needed set once.  Any fragment whose
        // entire row-id range lies outside [needed_min, needed_max] cannot contain
        // any needed ID and can be skipped before the inner per-row loop.
        // Stable row IDs must be globally unique among *live* rows, but after a rewrite-style
        // update the same stable ID can appear twice in `existing_fragments`: once in an older
        // fragment's inline `row_id_meta` at the original row offset (rows may be soft-deleted
        // via a deletion vector) and again in a newer fragment holding rewritten data. For
        // `created_at` we need the mapping from the original fragment/offset; that is always the
        // first occurrence when fragments are processed in ascending `id` order.
        let mut sorted_frags: Vec<&Fragment> = existing_fragments.iter().collect();
        sorted_frags.sort_by_key(|f| f.id);
        let no_deletions = existing_fragments.iter().all(|f| f.deletion_file.is_none());
        let mut missing_spilled = None;
        for frag in sorted_frags {
            let seq = match &frag.row_id_meta {
                Some(RowIdMeta::Inline(data)) => Some(Cow::Owned(read_row_ids(data)?)),
                Some(RowIdMeta::Column) => {
                    let Some(sequence) = spilled
                        .get(&frag.id)
                        .and_then(|lineage| lineage.row_ids.as_deref())
                    else {
                        missing_spilled.get_or_insert(frag.id);
                        // With tombstones, this unread fragment may hold the first
                        // physical copy of any ID still being resolved.
                        if !no_deletions {
                            break;
                        }
                        continue;
                    };
                    Some(Cow::Borrowed(sequence))
                }
                None => None,
            };
            if let Some(seq) = seq {
                // Range pre-filter: skip the per-row inner loop when the fragment's
                // bounding row-id range has no overlap with [needed_min, needed_max].
                // row_id_range() returns None for empty sequences, which are also skipped.
                // This is a conservative check (may produce false positives for sparse
                // segments) but never skips a fragment that actually contains a needed ID.
                if seq
                    .row_id_range()
                    .is_none_or(|r| *r.end() < needed_min || *r.start() > needed_max)
                {
                    continue;
                }

                for (offset, rid) in seq.iter().enumerate() {
                    if needed_row_ids.contains(&rid) {
                        row_id_to_source.entry(rid).or_insert((frag, offset));
                    }
                }
                if row_id_to_source.len() == needed_row_ids.len() {
                    break;
                }
            }
        }
        // In a deletion-free parent, all physical IDs are unique. If any
        // needed ID is still unresolved, unread fragments could hold its row.
        if let Some(id) = missing_spilled
            && row_id_to_source.len() != needed_row_ids.len()
        {
            return Err(Error::not_supported(format!(
                "fragment {id} stores its row ids outside the manifest and they \
                 were not loaded ahead of the commit; cannot resolve which rows \
                 this update rewrote"
            )));
        }
    }

    // Pre-decode the `created_at` version sequence for each source fragment exactly
    // once.  Without this cache, resolve_created_at_version would call load_sequence()
    // (a protobuf decode) for every single updated row, even when many rows originate
    // from the same fragment.
    let source_frag_ids: HashSet<u64> = row_id_to_source.values().map(|(f, _)| f.id).collect();
    let mut version_cache: HashMap<u64, RowDatasetVersionSequence> = HashMap::new();
    for frag in existing_fragments
        .iter()
        .filter(|f| source_frag_ids.contains(&f.id))
    {
        let Some(meta) = &frag.created_at_version_meta else {
            continue;
        };
        if matches!(meta, RowDatasetVersionMeta::Column) {
            // The rewritten rows' original created-at versions live in a data
            // file, which this path cannot read. Defaulting them would silently
            // rewrite their lineage, so the caller has to have read them.
            let loaded = spilled
                .get(&frag.id)
                .and_then(|lineage| lineage.created_at.clone())
                .ok_or_else(|| {
                    Error::not_supported(format!(
                        "fragment {} stores its created-at versions outside the manifest \
                         and they were not loaded ahead of the commit",
                        frag.id
                    ))
                })?;
            version_cache.insert(frag.id, loaded.as_ref().clone());
        } else if let Ok(seq) = meta.load_sequence() {
            version_cache.insert(frag.id, seq);
        }
    }

    Ok(CreatedAtLookup {
        row_id_to_source,
        version_cache,
    })
}

fn stamp_created_at_from_row_ids(
    fragment: &mut Fragment,
    row_ids: &RowIdSequence,
    new_version: u64,
    lookup: &CreatedAtLookup<'_>,
) -> Result<()> {
    let physical_rows = fragment.physical_rows.unwrap_or(0);
    let created_at_versions: Vec<u64> = row_ids
        .iter()
        .map(|rid| {
            if lookup.row_id_to_source.contains_key(&rid) {
                // UPDATE branch: stable row ID resolves to a source row in an
                // existing fragment.  Copy created_at from the original row so
                // the row's first-appearance version is preserved across rewrites.
                resolve_created_at_version(rid, &lookup.row_id_to_source, &lookup.version_cache)
            } else {
                // INSERT branch: stable row ID has no source in existing fragments
                // (e.g. NOT MATCHED arm of MERGE INTO).  The row first appears in
                // this commit, so created_at equals the new commit version.
                new_version
            }
        })
        .collect();
    debug_assert_eq!(created_at_versions.len(), physical_rows);

    let created_at_seq = RowDatasetVersionSequence::from_versions(&created_at_versions);
    fragment.created_at_version_meta = Some(
        RowDatasetVersionMeta::from_sequence(&created_at_seq).map_err(|e| {
            Error::internal(format!(
                "Failed to create created_at version metadata: {}",
                e
            ))
        })?,
    );
    Ok(())
}

/// Stamp `created_at_version_meta` on rewritten fragments carrying inline row ids,
/// preserving each existing row's original creation version and leaving
/// `last_updated_at_version_meta` unset so commit/rebase assigns the commit version.
pub(super) fn resolve_rewritten_created_at_versions(
    existing_fragments: &[Fragment],
    new_fragments: &mut [Fragment],
    new_version: u64,
    spilled: &SpilledRowLineage,
) -> Result<()> {
    let needed_row_ids = collect_needed_row_ids(new_fragments)?;
    if needed_row_ids.is_empty() {
        return Ok(());
    }
    let lookup = build_created_at_lookup(existing_fragments, &needed_row_ids, spilled)?;

    for fragment in new_fragments.iter_mut() {
        if has_writer_placed_lineage(fragment) {
            continue;
        }
        let Some(RowIdMeta::Inline(data)) = &fragment.row_id_meta else {
            continue;
        };
        let row_ids = read_row_ids(data)?;
        if row_ids.is_empty() {
            continue;
        }
        let physical_rows = fragment.physical_rows.ok_or_else(|| {
            Error::invalid_input(format!(
                "fragment {} carries {} supplied row ids without recording physical_rows",
                fragment.id,
                row_ids.len()
            ))
        })?;
        if row_ids.len() != physical_rows as u64 {
            return Err(Error::invalid_input(format!(
                "fragment {} mixes {} supplied row ids with {} physical rows; rewritten \
                 fragments must either supply all row ids or omit them",
                fragment.id,
                row_ids.len(),
                physical_rows
            )));
        }
        stamp_created_at_from_row_ids(fragment, &row_ids, new_version, &lookup)?;
    }
    Ok(())
}

/// For each new fragment produced by an update, set `created_at_version_meta`
/// (preserved from the original rows) and `last_updated_at_version_meta`.
///
/// A fragment with writer-placed lineage (see [`has_writer_placed_lineage`])
/// keeps its created-at versions and only has its last-updated-at versions
/// stamped.
///
/// `spilled` supplies the row ids and created-at versions of existing
/// fragments that keep them outside the manifest; see
/// [`SpilledRowLineage`].
fn stamp_created_at_from_versions(
    fragment: &mut Fragment,
    row_ids: &RowIdSequence,
    new_version: u64,
    created_at_by_row_id: &HashMap<u64, u64>,
) -> Result<()> {
    let physical_rows = fragment.physical_rows.unwrap_or(0);
    let created_at_versions: Vec<u64> = row_ids
        .iter()
        .map(|rid| {
            created_at_by_row_id
                .get(&rid)
                .copied()
                .unwrap_or(new_version)
        })
        .collect();
    debug_assert_eq!(created_at_versions.len(), physical_rows);

    let created_at_seq = RowDatasetVersionSequence::from_versions(&created_at_versions);
    fragment.created_at_version_meta = Some(
        RowDatasetVersionMeta::from_sequence(&created_at_seq).map_err(|e| {
            Error::internal(format!(
                "Failed to create created_at version metadata: {}",
                e
            ))
        })?,
    );
    Ok(())
}

/// Resolve original `created_at` versions for `needed_row_ids` against
/// `existing_fragments` and any preloaded spilled row lineage.
///
/// Returned map contains only row IDs found in `existing_fragments`; absent
/// IDs represent newly inserted rows (`new_version`).
pub(super) fn resolve_created_at_versions_from_fragments(
    existing_fragments: &[Fragment],
    needed_row_ids: &HashSet<u64>,
    spilled: &SpilledRowLineage,
) -> Result<HashMap<u64, u64>> {
    let lookup = build_created_at_lookup(existing_fragments, needed_row_ids, spilled)?;
    Ok(lookup
        .row_id_to_source
        .keys()
        .map(|&rid| {
            (
                rid,
                resolve_created_at_version(rid, &lookup.row_id_to_source, &lookup.version_cache),
            )
        })
        .collect())
}

/// For each new fragment produced by an update, set `created_at_version_meta`
/// (preserved from the original rows) and `last_updated_at_version_meta`.
///
/// `resolve_created_at` is invoked ONLY when at least one new fragment carries
/// inline row IDs without writer-placed lineage (`has_writer_placed_lineage`).
pub(super) fn resolve_update_version_metadata_with(
    new_fragments: &mut [Fragment],
    new_version: u64,
    next_row_id: &mut u64,
    resolve_created_at: impl FnOnce(&HashSet<u64>) -> Result<HashMap<u64, u64>>,
) -> Result<()> {
    // Collect only the row IDs we actually need to resolve, those appearing in new_fragments
    // with inline metadata. This bounds the lookup map to O(updated rows) instead of O(all dataset rows)
    // A fragment with writer-placed lineage needs no lookup; when every new
    // fragment has it, the set stays empty and `resolve_created_at` is never called.
    let needed_row_ids = collect_needed_row_ids(new_fragments)?;

    // Only explicitly carried IDs can have a source. Allocate the fresh
    // suffix afterwards so the lookup cannot mistake inserts for rewrites.
    Transaction::assign_row_ids(next_row_id, new_fragments)?;

    let created_at_by_row_id = if needed_row_ids.is_empty() {
        HashMap::new()
    } else {
        resolve_created_at(&needed_row_ids)?
    };

    for fragment in new_fragments.iter_mut() {
        let row_ids = match (&fragment.row_id_meta, &fragment.created_at_version_meta) {
            // Writer-placed lineage (see `has_writer_placed_lineage`): the
            // writer read the rewritten rows and placed their created-at
            // versions itself. The last-updated-at version is this commit's,
            // which only the commit knows (a conflict retry moves it), so it
            // is stamped here whatever the writer left.
            (_, Some(RowDatasetVersionMeta::Column)) => {
                fragment.last_updated_at_version_meta = build_version_meta(fragment, new_version);
                continue;
            }
            (Some(RowIdMeta::Column), Some(created_at)) => {
                // Unlike a spilled sequence, an inline one can be checked
                // against the fragment here without IO.
                let placed_rows = created_at
                    .load_sequence()
                    .map_err(|error| {
                        Error::invalid_input(format!(
                            "fragment {} carries created-at version metadata that does not \
                             decode: {error}",
                            fragment.id
                        ))
                    })?
                    .len();
                let physical_rows = fragment.physical_rows.unwrap_or(0) as u64;
                if placed_rows != physical_rows {
                    return Err(Error::invalid_input(format!(
                        "fragment {} carries {placed_rows} created-at versions for \
                         {physical_rows} physical rows",
                        fragment.id
                    )));
                }
                fragment.last_updated_at_version_meta = build_version_meta(fragment, new_version);
                continue;
            }
            (Some(RowIdMeta::Column), None) => {
                // Resolving the versions needs the row ids, which this
                // commit-time path cannot read back from a data file; a writer
                // that spills them has to place the created-at versions too.
                return Err(Error::not_supported(format!(
                    "fragment {} stores its row ids outside the manifest but carries no \
                     created-at version metadata; a writer that spills row ids must place \
                     the created-at versions with them",
                    fragment.id
                )));
            }
            // Inline created-at versions next to inline row ids are resolved
            // again below, overwriting whatever the caller supplied.
            (Some(RowIdMeta::Inline(data)), _) => Some(read_row_ids(data)?),
            (None, _) => None,
        };

        if let Some(row_ids) = row_ids {
            stamp_created_at_from_versions(fragment, &row_ids, new_version, &created_at_by_row_id)?;
            fragment.last_updated_at_version_meta = build_version_meta(fragment, new_version);
        } else {
            let version_meta = build_version_meta(fragment, new_version);
            fragment.last_updated_at_version_meta = version_meta.clone();
            fragment.created_at_version_meta = version_meta;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn resolve_update_version_metadata(
    existing_fragments: &[Fragment],
    new_fragments: &mut [Fragment],
    new_version: u64,
    spilled: &SpilledRowLineage,
    next_row_id: &mut u64,
) -> Result<()> {
    resolve_update_version_metadata_with(new_fragments, new_version, next_row_id, |needed| {
        resolve_created_at_versions_from_fragments(existing_fragments, needed, spilled)
    })
}

impl Transaction {
    /// collect the pure(the num of row IDs are equal to the physical rows) "rewrite rows" updated fragment ids
    pub(super) fn collect_pure_rewrite_row_update_frags_ids(
        fragments: &[Fragment],
    ) -> Result<Vec<u64>> {
        let mut pure_update_frag_ids = Vec::new();

        for fragment in fragments {
            let physical_rows = fragment
                .physical_rows
                .ok_or_else(|| Error::internal("Fragment does not have physical rows"))?
                as u64;

            if let Some(row_id_meta) = &fragment.row_id_meta {
                let existing_row_count = match row_id_meta {
                    RowIdMeta::Inline(data) => {
                        let sequence = read_row_ids(data)?;
                        sequence.len() as u64
                    }
                    // A spilled sequence always covers every physical row.
                    RowIdMeta::Column => physical_rows,
                };

                // only filter the fragments that match: all the rows have row id,
                // which means it does not contain inserted rows in this fragment
                if existing_row_count == physical_rows {
                    pure_update_frag_ids.push(fragment.id);
                }
            }
        }

        Ok(pure_update_frag_ids)
    }

    pub(super) fn assign_row_ids(next_row_id: &mut u64, fragments: &mut [Fragment]) -> Result<()> {
        for fragment in fragments {
            let physical_rows = fragment
                .physical_rows
                .ok_or_else(|| Error::internal("Fragment does not have physical rows"))?
                as u64;

            if fragment.row_id_meta.is_some() {
                // we may meet merge insert case, it only has partial row ids.
                // so here, we need to check if the row ids match the physical rows
                // if yes, continue
                // if not, fill the remaining row ids to the physical rows, then update row_id_meta

                // Check if existing row IDs match the physical rows count
                let existing_row_count = match &fragment.row_id_meta {
                    Some(RowIdMeta::Inline(data)) => {
                        // Parse the serialized row ID sequence to get the count
                        let sequence = read_row_ids(data)?;
                        sequence.len() as u64
                    }
                    // A spilled sequence always covers every physical row.
                    Some(RowIdMeta::Column) => physical_rows,
                    _ => 0,
                };

                match existing_row_count.cmp(&physical_rows) {
                    Ordering::Equal => {
                        // Row IDs already match physical rows, continue to next fragment
                        continue;
                    }
                    Ordering::Less => {
                        // Partial row IDs - need to fill the remaining ones
                        let remaining_rows = physical_rows - existing_row_count;
                        let end = advance_row_id_counter(*next_row_id, remaining_rows)?;
                        let new_row_ids = *next_row_id..end;

                        // Merge existing and new row IDs
                        let combined_sequence = match &fragment.row_id_meta {
                            Some(RowIdMeta::Inline(data)) => read_row_ids(data)?,
                            _ => {
                                return Err(Error::internal(
                                    "Failed to deserialize existing row ID sequence",
                                ));
                            }
                        };

                        let mut row_ids: Vec<u64> = combined_sequence.iter().collect();
                        for row_id in new_row_ids {
                            row_ids.push(row_id);
                        }
                        let combined_sequence = RowIdSequence::from(row_ids.as_slice());

                        let serialized = write_row_ids(&combined_sequence);
                        fragment.row_id_meta = Some(RowIdMeta::Inline(serialized.into()));
                        *next_row_id = end;
                    }
                    Ordering::Greater => {
                        // More row IDs than physical rows - this shouldn't happen
                        return Err(Error::internal(format!(
                            "Fragment has more row IDs ({}) than physical rows ({})",
                            existing_row_count, physical_rows
                        )));
                    }
                }
            } else {
                let end = advance_row_id_counter(*next_row_id, physical_rows)?;
                let row_ids = *next_row_id..end;
                let sequence = RowIdSequence::from(row_ids);
                // TODO: write to a separate file if large. Possibly share a file with other fragments.
                let serialized = write_row_ids(&sequence);
                fragment.row_id_meta = Some(RowIdMeta::Inline(serialized.into()));
                *next_row_id = end;
            }
        }
        Ok(())
    }
}

/// Initialize stable row IDs and per-row version metadata for freshly added
/// fragments in [`Operation::Append`], [`Operation::Overwrite`], and genuinely
/// new fragments of [`Operation::Merge`].
///
/// Assigns monotonic row IDs via [`Transaction::assign_row_ids`] and
/// unconditionally stamps both `created_at_version_meta` and
/// `last_updated_at_version_meta` with `new_version`.
///
/// Staged [`WorkingManifest::assign_row_ids_to_new_fragments`] deliberately
/// differs: it preserves caller-supplied version metadata (`if is_none()`) and
/// advances `next_row_id` across removed staged slots, so it must not share
/// this helper.
pub(super) fn init_fresh_fragment_row_metadata(
    next_row_id: &mut u64,
    fragments: &mut [Fragment],
    new_version: u64,
) -> Result<()> {
    Transaction::assign_row_ids(next_row_id, fragments)?;
    for fragment in fragments.iter_mut() {
        let version_meta = build_version_meta(fragment, new_version);
        fragment.last_updated_at_version_meta = version_meta.clone();
        fragment.created_at_version_meta = version_meta;
    }
    Ok(())
}

/// Where the row id counter stands after handing out `count` ids from
/// `next_row_id`, or an error once the counter is spent.
pub(super) fn advance_row_id_counter(next_row_id: u64, count: u64) -> Result<u64> {
    next_row_id.checked_add(count).ok_or_else(|| {
        Error::invalid_input(format!(
            "the row id counter is exhausted: assigning {count} row ids from {next_row_id} \
             overflows it"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::RowDatasetVersionRun;
    use crate::rowids::segment::U64Segment;
    use crate::transaction::test_support::{
        created_at_versions, default_build_config, last_updated_at_versions,
        make_stable_row_id_manifest, update_txn,
    };
    use rstest::rstest;
    use std::sync::Arc;

    #[test]
    fn test_assign_row_ids_new_fragment() {
        // Test assigning row IDs to a fragment without existing row IDs
        let mut fragments = vec![Fragment {
            id: 1,
            physical_rows: Some(100),
            row_id_meta: None,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        }];
        let mut next_row_id = 0;

        Transaction::assign_row_ids(&mut next_row_id, &mut fragments).unwrap();

        assert_eq!(next_row_id, 100);
        assert!(fragments[0].row_id_meta.is_some());

        if let Some(RowIdMeta::Inline(data)) = &fragments[0].row_id_meta {
            let sequence = read_row_ids(data).unwrap();
            assert_eq!(sequence.len(), 100);
            let row_ids: Vec<u64> = sequence.iter().collect();
            assert_eq!(row_ids, (0..100).collect::<Vec<u64>>());
        } else {
            panic!("Expected inline row ID metadata");
        }
    }

    fn inline_versions(rows: u64, version: u64) -> RowDatasetVersionMeta {
        RowDatasetVersionMeta::from_sequence(&RowDatasetVersionSequence::from_uniform_row_count(
            rows, version,
        ))
        .unwrap()
    }

    #[test]
    fn test_assign_row_ids_spilled_is_complete() {
        // A spilled sequence covers every physical row, so the commit must not
        // top it up with fresh ids the way it does for a partial inline one.
        let spilled = RowIdMeta::Column;
        let mut fragments = vec![Fragment {
            id: 1,
            physical_rows: Some(50),
            row_id_meta: Some(spilled.clone()),
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        }];
        let mut next_row_id = 100;

        Transaction::assign_row_ids(&mut next_row_id, &mut fragments).unwrap();

        assert_eq!(next_row_id, 100);
        assert_eq!(fragments[0].row_id_meta, Some(spilled));
    }

    #[test]
    fn test_resolve_update_versions_keeps_writer_placed_created_at() {
        // A writer that placed a new fragment's lineage outside the manifest
        // keeps its created-at versions; the commit only stamps
        // last-updated-at with its own version, which the writer could not
        // know.
        let mut new_fragments = vec![Fragment {
            id: 1,
            physical_rows: Some(50),
            row_id_meta: Some(RowIdMeta::Column),
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: Some(inline_versions(50, 7)),
            created_at_version_meta: Some(RowDatasetVersionMeta::Column),
            clustering_id: None,
            metadata: Default::default(),
        }];

        resolve_update_version_metadata(&[], &mut new_fragments, 9, &Default::default(), &mut 0)
            .unwrap();
        assert_eq!(
            new_fragments[0].created_at_version_meta,
            Some(RowDatasetVersionMeta::Column)
        );
        assert_eq!(
            new_fragments[0].last_updated_at_version_meta,
            Some(inline_versions(50, 9))
        );
    }

    #[test]
    fn test_resolve_update_versions_skips_source_scan_for_spilled_new_fragments() {
        // A new fragment whose writer spilled its created-at versions needs no
        // lookup, so the commit does not scan the existing fragments' row ids
        // at all: a spilled source that was not loaded ahead is no obstacle.
        let existing = vec![Fragment {
            id: 1,
            physical_rows: Some(50),
            row_id_meta: Some(RowIdMeta::Column),
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: Some(inline_versions(50, 2)),
            created_at_version_meta: Some(RowDatasetVersionMeta::Column),
            clustering_id: None,
            metadata: Default::default(),
        }];
        let mut new_fragments = vec![Fragment {
            id: 2,
            physical_rows: Some(2),
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(10..12)).into(),
            )),
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: Some(RowDatasetVersionMeta::Column),
            clustering_id: None,
            metadata: Default::default(),
        }];

        resolve_update_version_metadata(
            &existing,
            &mut new_fragments,
            9,
            &Default::default(),
            &mut 0,
        )
        .unwrap();
        assert_eq!(
            new_fragments[0].created_at_version_meta,
            Some(RowDatasetVersionMeta::Column)
        );
        assert_eq!(
            new_fragments[0].last_updated_at_version_meta,
            Some(inline_versions(2, 9))
        );
    }

    #[test]
    fn test_resolve_update_versions_recomputes_inline_created_at() {
        // Inline created-at versions next to inline row ids are not
        // writer-placed: the commit resolves them from the row ids again, so a
        // hand-built transaction cannot commit stale ones.
        let row_ids = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(0..10)).into(),
        ));
        let existing = vec![Fragment {
            id: 1,
            physical_rows: Some(10),
            row_id_meta: row_ids.clone(),
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: Some(inline_versions(10, 3)),
            created_at_version_meta: Some(inline_versions(10, 3)),
            clustering_id: None,
            metadata: Default::default(),
        }];
        let mut new_fragments = vec![Fragment {
            id: 2,
            physical_rows: Some(10),
            row_id_meta: row_ids,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: Some(inline_versions(10, 7)),
            clustering_id: None,
            metadata: Default::default(),
        }];

        resolve_update_version_metadata(
            &existing,
            &mut new_fragments,
            9,
            &Default::default(),
            &mut 0,
        )
        .unwrap();
        assert_eq!(
            new_fragments[0].created_at_version_meta,
            Some(inline_versions(10, 3))
        );
        assert_eq!(
            new_fragments[0].last_updated_at_version_meta,
            Some(inline_versions(10, 9))
        );
    }

    #[rstest]
    #[case::covers_every_row(50)]
    #[case::too_short(40)]
    fn test_resolve_update_versions_checks_placed_inline_created_at(#[case] placed_rows: u64) {
        // Inline created-at versions next to spilled row ids are writer-placed
        // and kept as they are, so they have to cover every row.
        let mut fragments = vec![Fragment {
            id: 1,
            physical_rows: Some(50),
            row_id_meta: Some(RowIdMeta::Column),
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: Some(inline_versions(placed_rows, 3)),
            clustering_id: None,
            metadata: Default::default(),
        }];

        let result =
            resolve_update_version_metadata(&[], &mut fragments, 9, &Default::default(), &mut 0);
        if placed_rows == 50 {
            result.unwrap();
            assert_eq!(
                fragments[0].created_at_version_meta,
                Some(inline_versions(50, 3))
            );
            assert_eq!(
                fragments[0].last_updated_at_version_meta,
                Some(inline_versions(50, 9))
            );
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(
                error
                    .to_string()
                    .contains("40 created-at versions for 50 physical rows"),
                "{error}"
            );
        }
    }

    #[test]
    fn test_resolve_update_versions_reads_spilled_source_lineage_from_config() {
        // The rewritten rows' sources are found by scanning existing row ids,
        // which a spilled fragment does not expose here: the commit's caller
        // reads them ahead of time. Without that, skipping the fragment would
        // make its rows look freshly inserted, so it is an error instead.
        let existing = vec![Fragment {
            id: 1,
            physical_rows: Some(50),
            row_id_meta: Some(RowIdMeta::Column),
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: Some(inline_versions(50, 2)),
            created_at_version_meta: Some(RowDatasetVersionMeta::Column),
            clustering_id: None,
            metadata: Default::default(),
        }];
        let new_fragment = |ids: std::ops::Range<u64>| Fragment {
            id: 2,
            physical_rows: Some(2),
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(ids)).into(),
            )),
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let mut new_fragments = vec![new_fragment(10..12)];
        let error = resolve_update_version_metadata(
            &existing,
            &mut new_fragments,
            9,
            &Default::default(),
            &mut 0,
        )
        .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");

        // A new fragment whose own row ids are spilled cannot be resolved.
        let mut spilled_new = vec![Fragment {
            row_id_meta: Some(RowIdMeta::Column),
            ..new_fragment(0..2)
        }];
        let error =
            resolve_update_version_metadata(&[], &mut spilled_new, 9, &Default::default(), &mut 0)
                .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");

        // Fragment 1 holds ids 100..150 and rows 10 and 11 were created at
        // versions 3 and 4 respectively; that is what the rewrite must keep.
        let mut created_at_versions = vec![2; 50];
        created_at_versions[10] = 3;
        created_at_versions[11] = 4;
        let spilled = SpilledRowLineage::from([(
            1,
            crate::rowids::version::LoadedRowLineage {
                row_ids: Some(Arc::new(RowIdSequence::from(100..150))),
                created_at: Some(Arc::new(RowDatasetVersionSequence::from_versions(
                    &created_at_versions,
                ))),
                last_updated_at: None,
            },
        )]);
        let mut new_fragments = vec![
            Fragment {
                physical_rows: Some(3),
                ..new_fragment(110..112)
            },
            Fragment {
                physical_rows: Some(1),
                row_id_meta: None,
                ..new_fragment(0..1)
            },
        ];
        let mut next_row_id = 150;
        resolve_update_version_metadata(
            &existing,
            &mut new_fragments,
            9,
            &spilled,
            &mut next_row_id,
        )
        .unwrap();
        assert_eq!(next_row_id, 152);
        let versions = |meta: &Option<RowDatasetVersionMeta>| {
            meta.as_ref()
                .unwrap()
                .load_sequence()
                .unwrap()
                .versions()
                .collect::<Vec<_>>()
        };
        assert_eq!(
            versions(&new_fragments[0].created_at_version_meta),
            [3, 4, 9]
        );
        assert_eq!(
            versions(&new_fragments[0].last_updated_at_version_meta),
            [9, 9, 9]
        );
        assert_eq!(versions(&new_fragments[1].created_at_version_meta), [9]);
        assert_eq!(
            versions(&new_fragments[1].last_updated_at_version_meta),
            [9]
        );
    }

    #[test]
    fn test_assign_row_ids_existing_complete() {
        // Test with fragment that already has complete row IDs
        let existing_sequence = RowIdSequence::from(0..50);
        let serialized = write_row_ids(&existing_sequence);

        let mut fragments = vec![Fragment {
            id: 1,
            physical_rows: Some(50),
            row_id_meta: Some(RowIdMeta::Inline(serialized.into())),
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        }];
        let mut next_row_id = 100;

        Transaction::assign_row_ids(&mut next_row_id, &mut fragments).unwrap();

        // next_row_id should not change
        assert_eq!(next_row_id, 100);

        if let Some(RowIdMeta::Inline(data)) = &fragments[0].row_id_meta {
            let sequence = read_row_ids(data).unwrap();
            assert_eq!(sequence.len(), 50);
            let row_ids: Vec<u64> = sequence.iter().collect();
            assert_eq!(row_ids, (0..50).collect::<Vec<u64>>());
        } else {
            panic!("Expected inline row ID metadata");
        }
    }

    #[test]
    fn test_assign_row_ids_partial_existing() {
        // Test with fragment that has partial row IDs (merge insert case)
        let existing_sequence = RowIdSequence::from(0..30);
        let serialized = write_row_ids(&existing_sequence);

        let mut fragments = vec![Fragment {
            id: 1,
            physical_rows: Some(50), // More physical rows than existing row IDs
            row_id_meta: Some(RowIdMeta::Inline(serialized.into())),
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        }];
        let mut next_row_id = 100;

        Transaction::assign_row_ids(&mut next_row_id, &mut fragments).unwrap();

        // next_row_id should advance by 20 (50 - 30)
        assert_eq!(next_row_id, 120);

        if let Some(RowIdMeta::Inline(data)) = &fragments[0].row_id_meta {
            let sequence = read_row_ids(data).unwrap();
            assert_eq!(sequence.len(), 50);
            let row_ids: Vec<u64> = sequence.iter().collect();
            // Should contain original 0-29 plus new 100-119
            let mut expected = (0..30).collect::<Vec<u64>>();
            expected.extend(100..120);
            assert_eq!(row_ids, expected);
        } else {
            panic!("Expected inline row ID metadata");
        }
    }

    #[test]
    fn test_assign_row_ids_excess_row_ids() {
        // Test error case where fragment has more row IDs than physical rows
        let existing_sequence = RowIdSequence::from(0..60);
        let serialized = write_row_ids(&existing_sequence);

        let mut fragments = vec![Fragment {
            id: 1,
            physical_rows: Some(50), // Less physical rows than existing row IDs
            row_id_meta: Some(RowIdMeta::Inline(serialized.into())),
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        }];
        let mut next_row_id = 100;

        let result = Transaction::assign_row_ids(&mut next_row_id, &mut fragments);

        assert!(result.is_err());
        if let Err(Error::Internal { message, .. }) = result {
            assert!(message.contains("more row IDs (60) than physical rows (50)"));
        } else {
            panic!("Expected Internal error about excess row IDs");
        }
    }

    #[test]
    fn test_assign_row_ids_multiple_fragments() {
        // Test with multiple fragments, some with existing row IDs, some without
        let existing_sequence = RowIdSequence::from(500..520);
        let serialized = write_row_ids(&existing_sequence);

        let mut fragments = vec![
            Fragment {
                id: 1,
                physical_rows: Some(30), // No existing row IDs
                row_id_meta: None,
                files: vec![],
                overlays: vec![],
                deletion_file: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
            Fragment {
                id: 2,
                physical_rows: Some(25), // Partial existing row IDs
                row_id_meta: Some(RowIdMeta::Inline(serialized.into())),
                files: vec![],
                overlays: vec![],
                deletion_file: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
        ];
        let mut next_row_id = 1000;

        Transaction::assign_row_ids(&mut next_row_id, &mut fragments).unwrap();

        // Should advance by 30 (first fragment) + 5 (second fragment partial)
        assert_eq!(next_row_id, 1035);

        // Check first fragment
        if let Some(RowIdMeta::Inline(data)) = &fragments[0].row_id_meta {
            let sequence = read_row_ids(data).unwrap();
            assert_eq!(sequence.len(), 30);
            let row_ids: Vec<u64> = sequence.iter().collect();
            assert_eq!(row_ids, (1000..1030).collect::<Vec<u64>>());
        } else {
            panic!("Expected inline row ID metadata for first fragment");
        }

        // Check second fragment
        if let Some(RowIdMeta::Inline(data)) = &fragments[1].row_id_meta {
            let sequence = read_row_ids(data).unwrap();
            assert_eq!(sequence.len(), 25);
            let row_ids: Vec<u64> = sequence.iter().collect();
            // Should contain original 500-519 plus new 1030-1034
            let mut expected = (500..520).collect::<Vec<u64>>();
            expected.extend(1030..1035);
            assert_eq!(row_ids, expected);
        } else {
            panic!("Expected inline row ID metadata for second fragment");
        }
    }

    #[test]
    fn test_assign_row_ids_missing_physical_rows() {
        // Test error case where fragment doesn't have physical_rows set
        let mut fragments = vec![Fragment {
            id: 1,
            physical_rows: None,
            row_id_meta: None,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        }];
        let mut next_row_id = 0;

        let result = Transaction::assign_row_ids(&mut next_row_id, &mut fragments);

        assert!(result.is_err());
        if let Err(Error::Internal { message, .. }) = result {
            assert!(message.contains("Fragment does not have physical rows"));
        } else {
            panic!("Expected Internal error about missing physical rows");
        }
    }

    #[test]
    fn test_update_version_tracking_preserves_created_at() {
        let existing_seq = RowIdSequence::from([100u64, 101, 102].as_slice());
        let created_at_seq = RowDatasetVersionSequence {
            runs: vec![RowDatasetVersionRun {
                span: U64Segment::Range(0..3),
                version: 5,
            }],
        };
        let existing_fragment = Fragment {
            id: 1,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&existing_seq).into())),
            physical_rows: Some(3),
            created_at_version_meta: Some(
                RowDatasetVersionMeta::from_sequence(&created_at_seq).unwrap(),
            ),
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let new_seq = RowIdSequence::from([100u64, 102].as_slice());
        let new_fragment = Fragment {
            id: 10,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&new_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = make_stable_row_id_manifest(vec![existing_fragment]);
        let (result, _) = update_txn(vec![new_fragment])
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        assert_eq!(created_at_versions(&result, 10), vec![5, 5]);
        assert_eq!(last_updated_at_versions(&result, 10), vec![5, 5]);
    }

    #[test]
    fn test_update_version_tracking_mixed_origins() {
        let frag_a_seq = RowIdSequence::from([10u64, 11].as_slice());
        let frag_a_created = RowDatasetVersionSequence {
            runs: vec![RowDatasetVersionRun {
                span: U64Segment::Range(0..2),
                version: 2,
            }],
        };
        let frag_b_seq = RowIdSequence::from([20u64, 21, 22].as_slice());
        let frag_b_created = RowDatasetVersionSequence {
            runs: vec![RowDatasetVersionRun {
                span: U64Segment::Range(0..3),
                version: 3,
            }],
        };

        let manifest = make_stable_row_id_manifest(vec![
            Fragment {
                id: 1,
                files: vec![],
                overlays: vec![],
                deletion_file: None,
                row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&frag_a_seq).into())),
                physical_rows: Some(2),
                created_at_version_meta: Some(
                    RowDatasetVersionMeta::from_sequence(&frag_a_created).unwrap(),
                ),
                last_updated_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
            Fragment {
                id: 2,
                files: vec![],
                overlays: vec![],
                deletion_file: None,
                row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&frag_b_seq).into())),
                physical_rows: Some(3),
                created_at_version_meta: Some(
                    RowDatasetVersionMeta::from_sequence(&frag_b_created).unwrap(),
                ),
                last_updated_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
        ]);

        // New fragment has rows from both original fragments: row 11 from frag_a, row 20 from frag_b
        let new_seq = RowIdSequence::from([11u64, 20].as_slice());
        let new_fragment = Fragment {
            id: 10,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&new_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let (result, _) = update_txn(vec![new_fragment])
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        // Row 11 came from frag_a (offset 1, version 2), row 20 came from frag_b (offset 0, version 3)
        assert_eq!(created_at_versions(&result, 10), vec![2, 3]);
        assert_eq!(last_updated_at_versions(&result, 10), vec![5, 5]);
    }

    #[test]
    fn test_update_version_tracking_insert_branch_gets_new_version() {
        // Simulates the INSERT branch (NOT MATCHED) of a MERGE INTO commit:
        // the new fragment contains a mix of rewritten rows (UPDATE branch, row ID
        // present in existing fragments) and freshly inserted rows (INSERT branch,
        // row ID not present in any existing fragment).
        //
        // UPDATE branch row (10): created_at must be copied from the source fragment.
        // INSERT branch row (999): created_at must equal new_version (the merge commit
        // version), because the row first appeared in this commit.
        let existing_seq = RowIdSequence::from([10u64, 11].as_slice());
        let existing_created = RowDatasetVersionSequence {
            runs: vec![RowDatasetVersionRun {
                span: U64Segment::Range(0..2),
                version: 5,
            }],
        };
        let existing_fragment = Fragment {
            id: 1,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&existing_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: Some(
                RowDatasetVersionMeta::from_sequence(&existing_created).unwrap(),
            ),
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        // New fragment has row 10 (UPDATE branch) and row 999 (INSERT branch)
        let new_seq = RowIdSequence::from([10u64, 999].as_slice());
        let new_fragment = Fragment {
            id: 10,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&new_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        // update_txn uses read_version 4 → new_version is 5
        let manifest = make_stable_row_id_manifest(vec![existing_fragment]);
        let (result, _) = update_txn(vec![new_fragment])
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        // Row 10 (UPDATE branch): created_at copied from source (version 5).
        // Row 999 (INSERT branch): created_at == new_version (5).
        assert_eq!(created_at_versions(&result, 10), vec![5, 5]);
        assert_eq!(last_updated_at_versions(&result, 10), vec![5, 5]);
    }

    #[test]
    fn test_update_version_tracking_merge_into_distinguishes_insert_and_update_branch() {
        // Verifies the MERGE INTO correctness contract when UPDATE branch rows and INSERT
        // branch rows have *different* source created_at values, so we can distinguish
        // which row got which value.
        //
        // Existing fragment (id=1): row IDs [10, 11], created_at = version 3.
        // New fragment (id=20): row IDs [10, 500, 11, 501].
        //   - Rows 10 and 11: UPDATE branch (present in existing fragment) → created_at = 3.
        //   - Rows 500 and 501: INSERT branch (no source) → created_at = new_version = 5.
        let existing_seq = RowIdSequence::from([10u64, 11].as_slice());
        let existing_created = RowDatasetVersionSequence {
            runs: vec![RowDatasetVersionRun {
                span: U64Segment::Range(0..2),
                version: 3,
            }],
        };
        let existing_fragment = Fragment {
            id: 1,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&existing_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: Some(
                RowDatasetVersionMeta::from_sequence(&existing_created).unwrap(),
            ),
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let new_seq = RowIdSequence::from([10u64, 500, 11, 501].as_slice());
        let new_fragment = Fragment {
            id: 20,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&new_seq).into())),
            physical_rows: Some(4),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        // update_txn uses read_version 4 → new_version is 5
        let manifest = make_stable_row_id_manifest(vec![existing_fragment]);
        let (result, _) = update_txn(vec![new_fragment])
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        // UPDATE branch rows (10, 11): created_at preserved from source (version 3).
        // INSERT branch rows (500, 501): created_at == new_version (5).
        assert_eq!(created_at_versions(&result, 20), vec![3, 5, 3, 5]);
        // All rows in the new fragment get last_updated == new_version.
        assert_eq!(last_updated_at_versions(&result, 20), vec![5, 5, 5, 5]);
    }

    #[test]
    fn test_update_version_tracking_source_fragment_no_created_at_defaults_to_1() {
        // Source fragment has row_id_meta but no created_at_version_meta.
        // The row IS found in the lookup, but the version defaults to 1.
        let existing_seq = RowIdSequence::from([50u64, 51].as_slice());
        let existing_fragment = Fragment {
            id: 1,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&existing_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let new_seq = RowIdSequence::from([50u64].as_slice());
        let new_fragment = Fragment {
            id: 10,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&new_seq).into())),
            physical_rows: Some(1),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = make_stable_row_id_manifest(vec![existing_fragment]);
        let (result, _) = update_txn(vec![new_fragment])
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        // Row 50 is found in source but source has no created_at_version_meta → default 1
        assert_eq!(created_at_versions(&result, 10), vec![1]);
        assert_eq!(last_updated_at_versions(&result, 10), vec![5]);
    }

    #[test]
    fn test_update_version_tracking_no_row_id_meta_fallback() {
        let existing_seq = RowIdSequence::from([10u64, 11].as_slice());
        let existing_fragment = Fragment {
            id: 1,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&existing_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let new_fragment = Fragment {
            id: 10,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            physical_rows: Some(3),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = make_stable_row_id_manifest(vec![existing_fragment]);
        let (result, _) = update_txn(vec![new_fragment])
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        // Fragment starts with no row_id_meta → assign_row_ids gives it fresh IDs →
        // those IDs have no source in existing fragments (INSERT branch) →
        // created_at == new_version (5) for each row.
        assert_eq!(created_at_versions(&result, 10), vec![5, 5, 5]);
        assert_eq!(last_updated_at_versions(&result, 10), vec![5, 5, 5]);
    }

    #[test]
    fn test_update_version_tracking_corrupt_created_at_defaults_to_1() {
        let existing_seq = RowIdSequence::from([10u64, 11].as_slice());
        let existing_fragment = Fragment {
            id: 1,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&existing_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: Some(RowDatasetVersionMeta::Inline(Arc::from(
                vec![0xFFu8; 8].as_slice(),
            ))),
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let new_seq = RowIdSequence::from([10u64].as_slice());
        let new_fragment = Fragment {
            id: 10,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&new_seq).into())),
            physical_rows: Some(1),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = make_stable_row_id_manifest(vec![existing_fragment]);
        let (result, _) = update_txn(vec![new_fragment])
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        // Corrupt metadata causes decode to fail → falls back to UNKNOWN_CREATED_AT_VERSION (1)
        assert_eq!(created_at_versions(&result, 10), vec![1]);
        assert_eq!(last_updated_at_versions(&result, 10), vec![5]);
    }

    /// Fragments whose row-ID range lies entirely outside the needed set must not
    /// affect the result.  Here fragment 1 has IDs [1000, 1001] which are far above
    /// the needed range [10, 11]; it is skipped by the range pre-filter and its
    /// created_at version (version 99) must never appear in the output.
    #[test]
    fn test_update_version_tracking_range_filter_skips_non_overlapping_fragment() {
        // Fragment in range – IDs [10, 11], created_at = 5
        let in_range_seq = RowIdSequence::from([10u64, 11].as_slice());
        let in_range_created = RowDatasetVersionSequence {
            runs: vec![RowDatasetVersionRun {
                span: U64Segment::Range(0..2),
                version: 5,
            }],
        };
        let in_range_frag = Fragment {
            id: 1,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&in_range_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: Some(
                RowDatasetVersionMeta::from_sequence(&in_range_created).unwrap(),
            ),
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        // Fragment outside range – IDs [1000, 1001], created_at = 99 (must never appear)
        let out_of_range_seq = RowIdSequence::from([1000u64, 1001].as_slice());
        let out_of_range_created = RowDatasetVersionSequence {
            runs: vec![RowDatasetVersionRun {
                span: U64Segment::Range(0..2),
                version: 99,
            }],
        };
        let out_of_range_frag = Fragment {
            id: 2,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&out_of_range_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: Some(
                RowDatasetVersionMeta::from_sequence(&out_of_range_created).unwrap(),
            ),
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        // New fragment rewrites both rows from the in-range fragment
        let new_seq = RowIdSequence::from([10u64, 11].as_slice());
        let new_frag = Fragment {
            id: 10,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&new_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = make_stable_row_id_manifest(vec![in_range_frag, out_of_range_frag]);
        let (result, _) = update_txn(vec![new_frag])
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        // Both rows originate from the in-range fragment (version 5).
        // The out-of-range fragment's version 99 must not appear.
        assert_eq!(created_at_versions(&result, 10), vec![5, 5]);
        assert_eq!(last_updated_at_versions(&result, 10), vec![5, 5]);
    }

    /// When the needed row IDs fall exactly at the boundary of a fragment's range,
    /// the range pre-filter must NOT skip the fragment (boundary values are inclusive).
    #[test]
    fn test_update_version_tracking_range_filter_boundary_inclusive() {
        // Fragment IDs [10, 11, 12], created_at = 7
        let seq = RowIdSequence::from([10u64, 11, 12].as_slice());
        let created = RowDatasetVersionSequence {
            runs: vec![RowDatasetVersionRun {
                span: U64Segment::Range(0..3),
                version: 7,
            }],
        };
        let existing = Fragment {
            id: 1,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&seq).into())),
            physical_rows: Some(3),
            created_at_version_meta: Some(RowDatasetVersionMeta::from_sequence(&created).unwrap()),
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        // New fragment takes the boundary IDs: 10 (min) and 12 (max)
        let new_seq = RowIdSequence::from([10u64, 12].as_slice());
        let new_frag = Fragment {
            id: 10,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&new_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = make_stable_row_id_manifest(vec![existing]);
        let (result, _) = update_txn(vec![new_frag])
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        // Boundary IDs must be found and resolved correctly
        assert_eq!(created_at_versions(&result, 10), vec![7, 7]);
    }

    /// When multiple updated rows all originate from the same source fragment,
    /// the created_at version sequence for that fragment must be decoded exactly
    /// once (not once per row).  The observable correctness requirement is that
    /// all rows get the right version regardless of how many there are.
    #[test]
    fn test_update_version_tracking_many_rows_same_source_fragment() {
        // Source fragment: 100 rows with IDs 0..100, mixed versions (2 runs).
        // First 50 rows at version 3, next 50 rows at version 4.
        let src_ids: Vec<u64> = (0u64..100).collect();
        let src_seq = RowIdSequence::from(src_ids.as_slice());
        let src_created = RowDatasetVersionSequence {
            runs: vec![
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..50),
                    version: 3,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..50),
                    version: 4,
                },
            ],
        };
        let src_frag = Fragment {
            id: 1,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&src_seq).into())),
            physical_rows: Some(100),
            created_at_version_meta: Some(
                RowDatasetVersionMeta::from_sequence(&src_created).unwrap(),
            ),
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        // New fragment rewrites all 100 rows preserving their stable IDs.
        let new_seq = RowIdSequence::from(src_ids.as_slice());
        let new_frag = Fragment {
            id: 10,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&new_seq).into())),
            physical_rows: Some(100),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let manifest = make_stable_row_id_manifest(vec![src_frag]);
        let (result, _) = update_txn(vec![new_frag])
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        let versions = created_at_versions(&result, 10);
        assert_eq!(versions.len(), 100);
        // First 50 rows came from version 3, next 50 from version 4
        assert!(versions[..50].iter().all(|&v| v == 3));
        assert!(versions[50..].iter().all(|&v| v == 4));
    }

    /// Rows originating from multiple distinct source fragments must each get
    /// the version from their own source, even when all cached together.
    #[test]
    fn test_update_version_tracking_cache_multiple_source_fragments() {
        let seq_a = RowIdSequence::from([10u64, 11, 12].as_slice());
        let created_a = RowDatasetVersionSequence {
            runs: vec![RowDatasetVersionRun {
                span: U64Segment::Range(0..3),
                version: 2,
            }],
        };
        let seq_b = RowIdSequence::from([20u64, 21, 22].as_slice());
        let created_b = RowDatasetVersionSequence {
            runs: vec![RowDatasetVersionRun {
                span: U64Segment::Range(0..3),
                version: 8,
            }],
        };

        let manifest = make_stable_row_id_manifest(vec![
            Fragment {
                id: 1,
                files: vec![],
                overlays: vec![],
                deletion_file: None,
                row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&seq_a).into())),
                physical_rows: Some(3),
                created_at_version_meta: Some(
                    RowDatasetVersionMeta::from_sequence(&created_a).unwrap(),
                ),
                last_updated_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
            Fragment {
                id: 2,
                files: vec![],
                overlays: vec![],
                deletion_file: None,
                row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&seq_b).into())),
                physical_rows: Some(3),
                created_at_version_meta: Some(
                    RowDatasetVersionMeta::from_sequence(&created_b).unwrap(),
                ),
                last_updated_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
            },
        ]);

        // New fragment takes rows from both sources: 12 (frag A, offset 2) and 20 (frag B, offset 0)
        let new_seq = RowIdSequence::from([12u64, 20].as_slice());
        let new_frag = Fragment {
            id: 10,
            files: vec![],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&new_seq).into())),
            physical_rows: Some(2),
            created_at_version_meta: None,
            last_updated_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let (result, _) = update_txn(vec![new_frag])
            .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
            .unwrap();

        // Row 12 → frag A offset 2 → version 2; row 20 → frag B offset 0 → version 8
        assert_eq!(created_at_versions(&result, 10), vec![2, 8]);
    }

    #[test]
    fn test_init_fresh_fragment_row_metadata_assigns_ids_and_overwrites_version_meta() {
        let stale = RowDatasetVersionMeta::from_sequence(
            &RowDatasetVersionSequence::from_uniform_row_count(3, 999),
        )
        .unwrap();

        let mut fresh = Fragment::new(0).with_physical_rows(3);
        fresh.created_at_version_meta = Some(stale.clone());
        fresh.last_updated_at_version_meta = Some(stale.clone());

        let mut partial = Fragment::new(1).with_physical_rows(4);
        partial.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from([50u64, 51].as_slice())).into(),
        ));
        partial.created_at_version_meta = Some(stale.clone());
        partial.last_updated_at_version_meta = Some(stale.clone());

        let mut complete = Fragment::new(2).with_physical_rows(2);
        complete.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from([60u64, 61].as_slice())).into(),
        ));
        complete.created_at_version_meta = Some(stale.clone());
        complete.last_updated_at_version_meta = Some(stale);

        let mut spilled = Fragment::new(3).with_physical_rows(2);
        spilled.row_id_meta = Some(RowIdMeta::Column);

        let mut fragments = vec![fresh, partial, complete, spilled];
        let mut next_row_id = 100u64;
        init_fresh_fragment_row_metadata(&mut next_row_id, &mut fragments, 7).unwrap();

        // 3 fresh rows (100..103) + 2 remaining partial rows (103..105) + 0 + 0
        assert_eq!(next_row_id, 105);

        let row_ids = |frag: &Fragment| match frag.row_id_meta.as_ref().unwrap() {
            RowIdMeta::Inline(bytes) => read_row_ids(bytes).unwrap().iter().collect::<Vec<_>>(),
            RowIdMeta::Column => panic!("expected inline row ids"),
        };
        assert_eq!(row_ids(&fragments[0]), vec![100, 101, 102]);
        assert_eq!(row_ids(&fragments[1]), vec![50, 51, 103, 104]);
        assert_eq!(row_ids(&fragments[2]), vec![60, 61]);
        assert!(matches!(fragments[3].row_id_meta, Some(RowIdMeta::Column)));

        for (frag, expected_rows) in [
            (&fragments[0], 3),
            (&fragments[1], 4),
            (&fragments[2], 2),
            (&fragments[3], 2),
        ] {
            let created: Vec<u64> = frag
                .created_at_version_meta
                .as_ref()
                .unwrap()
                .load_sequence()
                .unwrap()
                .versions()
                .collect();
            let updated: Vec<u64> = frag
                .last_updated_at_version_meta
                .as_ref()
                .unwrap()
                .load_sequence()
                .unwrap()
                .versions()
                .collect();
            assert_eq!(created, vec![7; expected_rows]);
            assert_eq!(updated, vec![7; expected_rows]);
        }
    }

    #[test]
    fn test_init_fresh_fragment_row_metadata_errors_on_overflow_and_missing_rows() {
        let mut fragments = vec![Fragment::new(0).with_physical_rows(5)];
        let mut next_row_id = u64::MAX - 2;
        let err =
            init_fresh_fragment_row_metadata(&mut next_row_id, &mut fragments, 2).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string().contains("row id counter is exhausted"),
            "{err}"
        );

        let mut missing_rows = vec![Fragment::new(0)];
        let mut next_row_id = 0;
        let err =
            init_fresh_fragment_row_metadata(&mut next_row_id, &mut missing_rows, 2).unwrap_err();
        assert!(matches!(err, Error::Internal { .. }), "{err:?}");
        assert!(
            err.to_string()
                .contains("Fragment does not have physical rows"),
            "{err}"
        );
    }
}
