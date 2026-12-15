// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The lineage predicates every fragment reuse format's retention shares:
//! whether an index was built after a compaction version, and which versions
//! an index's fragments reach.
//!
//! Which records a history still needs is decided per format by
//! [`FragReuseHistory::retention`](super::history::FragReuseHistory::retention).

use std::collections::HashMap;

use lance_core::{Error, Result};
use log::warn;
use prost::Message;
use roaring::RoaringBitmap;

use super::FragReuseVersion;
use super::history::Record;
use crate::format::IndexMetadata;
use crate::format::pb::fragment_reuse_index_details as pb_fri;
use crate::system_index::is_system_index;

/// Every fragment the reuse chain touches (old + new) across all versions.
///
/// Prefer [`ReuseVersionReachIndex::versions_overlapping_bitmap`] or
/// [`FragReuseHistory::retention`](super::history::FragReuseHistory::retention)
/// when checking retention, so an index rebuilt after an earlier version does
/// not falsely pin later disjoint versions.
pub fn reuse_chain_frag_bitmap(versions: &[FragReuseVersion]) -> RoaringBitmap {
    let mut bitmap = RoaringBitmap::new();
    for version in versions {
        bitmap.extend(version.old_frag_ids().iter().map(|&id| id as u32));
        bitmap.extend(version.new_frag_ids().iter().map(|&id| id as u32));
    }
    bitmap
}

/// Pre-indexed view of a fragment reuse history for reach-overlap queries.
///
/// Building the index sorts the versions stably by `dataset_version` and
/// indexes consumer rewrite groups by their `old_frags` without cloning
/// version payloads. [`Self::versions_overlapping_bitmap`] evaluates every
/// version's overlap against a fragment bitmap in a single reverse-topological
/// boolean pass without materializing per-version reach bitmaps.
///
/// # Example
///
/// ```
/// use lance_table::system_index::frag_reuse::{
///     FragDigest, FragReuseGroup, FragReuseVersion,
///     retention::ReuseVersionReachIndex,
/// };
/// use roaring::RoaringBitmap;
///
/// # fn digest(id: u64) -> FragDigest {
/// #     FragDigest { id, physical_rows: 10, num_deleted_rows: 0 }
/// # }
/// # fn version(dataset_version: u64, old: &[u64], new: &[u64]) -> FragReuseVersion {
/// #     FragReuseVersion {
/// #         dataset_version,
/// #         groups: vec![FragReuseGroup {
/// #             changed_row_addrs: Vec::new(),
/// #             old_frags: old.iter().copied().map(digest).collect(),
/// #             new_frags: new.iter().copied().map(digest).collect(),
/// #         }],
/// #     }
/// # }
/// let versions = [version(10, &[1, 2], &[3]), version(20, &[3], &[4])];
/// let index = ReuseVersionReachIndex::new(versions.iter());
/// assert_eq!(
///     index.versions_overlapping_bitmap(&RoaringBitmap::from_iter([4])),
///     vec![true, true],
/// );
/// assert_eq!(
///     index.versions_overlapping_bitmap(&RoaringBitmap::from_iter([1])),
///     vec![true, false],
/// );
/// ```
pub struct ReuseVersionReachIndex<'a> {
    versions: Vec<&'a FragReuseVersion>,
    /// Input indices sorted stably by `dataset_version`.
    pub(super) order: Vec<usize>,
    /// `rank_of[input_idx]` is the position of `input_idx` in `order`.
    pub(super) rank_of: Vec<usize>,
    /// For each `old_frag.id`, the `(rank, group_idx)` pairs of groups that
    /// consume it, sorted by `(rank, group_idx)`.
    pub(super) consumers_by_old_frag: HashMap<u64, Vec<(usize, usize)>>,
}

impl<'a> ReuseVersionReachIndex<'a> {
    /// Build a reach index borrowing `versions`.
    pub fn new(versions: impl IntoIterator<Item = &'a FragReuseVersion>) -> Self {
        let versions: Vec<&'a FragReuseVersion> = versions.into_iter().collect();
        let mut order: Vec<usize> = (0..versions.len()).collect();
        order.sort_by_key(|&i| versions[i].dataset_version);

        let mut rank_of = vec![0; versions.len()];
        let mut consumers_by_old_frag: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();
        for (rank, &input_idx) in order.iter().enumerate() {
            rank_of[input_idx] = rank;
            for (group_idx, group) in versions[input_idx].groups.iter().enumerate() {
                for old_frag in &group.old_frags {
                    consumers_by_old_frag
                        .entry(old_frag.id)
                        .or_default()
                        .push((rank, group_idx));
                }
            }
        }

        Self {
            versions,
            order,
            rank_of,
            consumers_by_old_frag,
        }
    }

    /// Whether each indexed version's reach intersects `bitmap`, aligned with
    /// input positions, computed via reverse-topological boolean propagation
    /// without materializing per-version reach bitmaps.
    ///
    /// # Example
    ///
    /// ```
    /// use lance_table::system_index::frag_reuse::{
    ///     FragDigest, FragReuseGroup, FragReuseVersion,
    ///     retention::ReuseVersionReachIndex,
    /// };
    /// use roaring::RoaringBitmap;
    ///
    /// # fn digest(id: u64) -> FragDigest {
    /// #     FragDigest { id, physical_rows: 10, num_deleted_rows: 0 }
    /// # }
    /// # fn version(dataset_version: u64, old: &[u64], new: &[u64]) -> FragReuseVersion {
    /// #     FragReuseVersion {
    /// #         dataset_version,
    /// #         groups: vec![FragReuseGroup {
    /// #             changed_row_addrs: Vec::new(),
    /// #             old_frags: old.iter().copied().map(digest).collect(),
    /// #             new_frags: new.iter().copied().map(digest).collect(),
    /// #         }],
    /// #     }
    /// # }
    /// let versions = [
    ///     version(10, &[1], &[2]),
    ///     version(20, &[2], &[3]),
    ///     version(30, &[8], &[9]),
    /// ];
    /// let index = ReuseVersionReachIndex::new(versions.iter());
    /// assert_eq!(
    ///     index.versions_overlapping_bitmap(&RoaringBitmap::from_iter([3])),
    ///     vec![true, true, false],
    /// );
    /// ```
    pub fn versions_overlapping_bitmap(&self, bitmap: &RoaringBitmap) -> Vec<bool> {
        self.versions_overlapping_bitmap_with_work(bitmap).0
    }

    fn versions_overlapping_bitmap_with_work(
        &self,
        bitmap: &RoaringBitmap,
    ) -> (Vec<bool>, usize, usize) {
        if bitmap.is_empty() {
            return (vec![false; self.versions.len()], 0, 0);
        }

        let mut group_hits: Vec<Vec<bool>> = self
            .order
            .iter()
            .map(|&input_idx| vec![false; self.versions[input_idx].groups.len()])
            .collect();
        let mut overlaps = vec![false; self.versions.len()];
        let mut visited_groups = 0usize;
        let mut downstream_edges = 0usize;

        for rank in (0..self.order.len()).rev() {
            let input_idx = self.order[rank];
            let version = self.versions[input_idx];
            for (group_idx, group) in version.groups.iter().enumerate().rev() {
                visited_groups += 1;
                let mut hit = false;
                for new_frag in &group.new_frags {
                    if bitmap_contains(bitmap, new_frag.id) {
                        hit = true;
                        break;
                    }
                    if let Some(consumers) = self.consumers_by_old_frag.get(&new_frag.id) {
                        let pos = consumers.partition_point(|&entry| entry <= (rank, group_idx));
                        for &(consumer_rank, consumer_group_idx) in &consumers[pos..] {
                            downstream_edges += 1;
                            if group_hits[consumer_rank][consumer_group_idx] {
                                hit = true;
                                break;
                            }
                        }
                        if hit {
                            break;
                        }
                    }
                }
                group_hits[rank][group_idx] = hit;
            }

            let mut version_hit = false;
            'version_check: for group in &version.groups {
                for old_frag in &group.old_frags {
                    if bitmap_contains(bitmap, old_frag.id) {
                        version_hit = true;
                        break 'version_check;
                    }
                }
                for new_frag in &group.new_frags {
                    if bitmap_contains(bitmap, new_frag.id) {
                        version_hit = true;
                        break 'version_check;
                    }
                    if let Some(consumers) = self.consumers_by_old_frag.get(&new_frag.id) {
                        let pos = consumers.partition_point(|&(r, _)| r <= rank);
                        for &(consumer_rank, consumer_group_idx) in &consumers[pos..] {
                            if group_hits[consumer_rank][consumer_group_idx] {
                                version_hit = true;
                                break 'version_check;
                            }
                        }
                    }
                }
            }
            overlaps[input_idx] = version_hit;
        }

        (overlaps, visited_groups, downstream_edges)
    }
}

pub fn is_index_remap_caught_up(
    frag_reuse_version: &FragReuseVersion,
    index_meta: &IndexMetadata,
    version_reach: &RoaringBitmap,
) -> Result<bool> {
    if is_system_index(index_meta) {
        return Ok(true);
    }

    // Disjoint coverage => caught up regardless of dataset_version, bypassing the
    // stale-version gate below. `version_reach` includes this version's NEW
    // fragments and their forward closure through later rewrites deliberately:
    // a deferred-remap commit advances a covering index's bitmap onto new
    // fragments before its data is remapped, so an old-frag-only check would
    // clear a still-stale index and trim a version it needs.
    if let Some(index_frag_bitmap) = &index_meta.fragment_bitmap
        && index_frag_bitmap.is_disjoint(version_reach)
    {
        return Ok(true);
    }

    index_postdates_rewrite(frag_reuse_version, index_meta)
}

/// Built after the rewrite and covering none of its sources. No disjoint
/// shortcut: coverage can be withdrawn while the index data keeps the rows.
pub fn index_postdates_rewrite(
    frag_reuse_version: &FragReuseVersion,
    index_meta: &IndexMetadata,
) -> Result<bool> {
    // Inclusive: an index built at dataset_version predates the rewrite.
    if index_meta.dataset_version <= frag_reuse_version.dataset_version {
        return Ok(false);
    }

    match &index_meta.fragment_bitmap {
        Some(index_frag_bitmap) => {
            for group in frag_reuse_version.groups.iter() {
                let mut old_frag_in_index = 0;
                for old_frag in group.old_frags.iter() {
                    if bitmap_contains(index_frag_bitmap, old_frag.id) {
                        old_frag_in_index += 1;
                    }
                }

                if old_frag_in_index > 0 {
                    if old_frag_in_index != group.old_frags.len() {
                        // This should never happen because we always commit a full rewrite group
                        // and we always reindex either the entire group or nothing.
                        // We use invalid input to be consistent with
                        // dataset::transaction::recalculate_fragment_bitmap
                        return Err(Error::invalid_input(format!(
                            "The compaction plan included a rewrite group that was a split of indexed and non-indexed data: {:?}",
                            group.old_frags
                        )));
                    }
                    return Ok(false);
                }
            }
            Ok(true)
        }
        None => {
            warn!(
                "Index {} ({}) missing fragment bitmap, cannot determine if it is caught up with the fragment reuse version, consider retraining the index",
                index_meta.name, index_meta.uuid
            );
            Ok(true)
        }
    }
}

/// One splice unit of the entry's content: a legacy version (field 1) or a
/// transition (field 2), kept with its exact wire form so retained records
/// are carried forward verbatim.
#[deprecated(
    since = "16.0.0",
    note = "use `FragReuseHistory::decode`, whose `StoredRecord`s keep each record's bytes"
)]
pub enum TrimRecord {
    LegacyVersion(FragReuseVersion),
    Transition(pb_fri::Transition),
}

#[deprecated(
    since = "16.0.0",
    note = "use `FragReuseHistory::decode`, whose `StoredRecord`s keep each record's bytes"
)]
#[allow(deprecated)]
pub struct TrimElement {
    pub raw: Vec<u8>,
    pub record: TrimRecord,
}

#[deprecated(
    since = "16.0.0",
    note = "use `FragReuseHistory::decode`, whose `StoredRecord`s keep each record's bytes"
)]
#[allow(deprecated)]
pub fn split_trim_elements(content: &[u8]) -> Result<Vec<TrimElement>> {
    use bytes::Buf;
    use prost::encoding::{WireType, decode_key, decode_varint};

    let corrupt = |message: String| Error::corrupt_file_named("FRI details", message);
    let total = content.len();
    let mut buf = bytes::Bytes::copy_from_slice(content);
    let mut elements = Vec::new();
    while buf.has_remaining() {
        let start = total - buf.remaining();
        let (tag, wire_type) = decode_key(&mut buf).map_err(|e| corrupt(e.to_string()))?;
        // Fields 1 and 2 are the only known records and both are messages. An
        // unknown record may participate in lineage in ways this client cannot
        // reason about, so refuse to trim rather than silently dropping or
        // blindly retaining it.
        if wire_type != WireType::LengthDelimited || !matches!(tag, 1 | 2) {
            return Err(Error::not_supported(format!(
                "the tagged FRI history carries an unknown record (field {tag}); \
                 upgrade to a newer version of Lance before trimming"
            )));
        }
        let length = decode_varint(&mut buf).map_err(|e| corrupt(e.to_string()))?;
        if length > buf.remaining() as u64 {
            return Err(corrupt(format!(
                "field {tag} length {length} exceeds remaining {} bytes",
                buf.remaining()
            )));
        }
        let payload = buf.split_to(length as usize);
        let end = total - buf.remaining();
        let record = match tag {
            1 => TrimRecord::LegacyVersion(
                pb_fri::Version::decode(payload)
                    .map_err(|e| corrupt(e.to_string()))?
                    .try_into()?,
            ),
            _ => TrimRecord::Transition(
                pb_fri::Transition::decode(payload).map_err(|e| corrupt(e.to_string()))?,
            ),
        };
        elements.push(TrimElement {
            raw: content[start..end].to_vec(),
            record,
        });
    }
    Ok(elements)
}

/// Bitmaps hold u32 ids, so an id outside that range is in none of them.
pub(super) fn bitmap_contains(bitmap: &RoaringBitmap, fragment: u64) -> bool {
    u32::try_from(fragment).is_ok_and(|id| bitmap.contains(id))
}

/// Which elements of a tagged history are still needed.
#[deprecated(
    since = "16.0.0",
    note = "use `FragReuseHistory::retention` or `FragReuseHistory::trim`, which apply the \
            rules of the history's format"
)]
#[allow(deprecated)]
pub fn compute_tagged_retention(
    elements: &[TrimElement],
    indices: &[IndexMetadata],
    live_fragments: &RoaringBitmap,
    is_usable: impl Fn(&IndexMetadata) -> bool,
) -> Vec<bool> {
    let records: Vec<Record> = elements
        .iter()
        .map(|element| match &element.record {
            TrimRecord::LegacyVersion(version) => Record::LegacyVersion(version.clone()),
            TrimRecord::Transition(transition) => Record::Transition(transition.clone()),
        })
        .collect();
    let records: Vec<&Record> = records.iter().collect();
    super::impls::tagged::tagged_retention(&records, indices, live_fragments, &is_usable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system_index::frag_reuse::impls::legacy::compute_v0_retention;
    use crate::system_index::frag_reuse::impls::tagged::tagged_retention;
    use crate::system_index::frag_reuse::{FragDigest, FragReuseGroup};
    use uuid::Uuid;

    fn v0_retention(versions: &[FragReuseVersion], indices: &[IndexMetadata]) -> Vec<bool> {
        let versions: Vec<&FragReuseVersion> = versions.iter().collect();
        compute_v0_retention(&versions, indices)
    }

    fn all_usable(_: &IndexMetadata) -> bool {
        true
    }

    fn frag_digest(id: u64) -> FragDigest {
        FragDigest {
            id,
            physical_rows: 100,
            num_deleted_rows: 0,
        }
    }

    fn pb_frag_digest(id: u64) -> pb_fri::FragmentDigest {
        pb_fri::FragmentDigest {
            id,
            physical_rows: 100,
            num_deleted_rows: 0,
        }
    }

    fn user_index(name: &str, dataset_version: u64, fragments: &[u32]) -> IndexMetadata {
        IndexMetadata {
            uuid: Uuid::new_v4(),
            fields: vec![0],
            covering_fields: Vec::new(),
            name: name.to_string(),
            dataset_version,
            fragment_bitmap: Some(fragments.iter().copied().collect()),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: HashMap::new(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        }
    }

    fn reuse_group(old: &[u64], new: &[u64]) -> super::super::FragReuseGroup {
        super::super::FragReuseGroup {
            changed_row_addrs: Vec::new(),
            old_frags: old.iter().copied().map(frag_digest).collect(),
            new_frags: new.iter().copied().map(frag_digest).collect(),
        }
    }

    fn reuse_version(dataset_version: u64, old: &[u64], new: &[u64]) -> FragReuseVersion {
        FragReuseVersion {
            dataset_version,
            groups: vec![reuse_group(old, new)],
        }
    }

    fn index_meta(name: &str, dataset_version: u64, frags: &[u32]) -> IndexMetadata {
        IndexMetadata {
            uuid: uuid::Uuid::new_v4(),
            name: name.to_string(),
            fields: vec![0],
            covering_fields: vec![],
            dataset_version,
            fragment_bitmap: Some(frags.iter().copied().collect()),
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

    /// Small test-only reference implementation that materializes each
    /// version's reach bitmap via forward closure in `dataset_version` order
    /// (preserving input order on ties).
    fn reference_version_reaches(versions: &[FragReuseVersion]) -> Vec<RoaringBitmap> {
        let mut order: Vec<usize> = (0..versions.len()).collect();
        order.sort_by_key(|&i| versions[i].dataset_version);

        let mut reaches = vec![RoaringBitmap::new(); versions.len()];
        for (rank, &input_idx) in order.iter().enumerate() {
            let mut reachable = std::collections::HashSet::new();
            let mut bitmap = RoaringBitmap::new();
            for group in &versions[input_idx].groups {
                for old_frag in &group.old_frags {
                    if let Ok(id) = u32::try_from(old_frag.id) {
                        bitmap.insert(id);
                    }
                }
                for new_frag in &group.new_frags {
                    reachable.insert(new_frag.id);
                    if let Ok(id) = u32::try_from(new_frag.id) {
                        bitmap.insert(id);
                    }
                }
            }
            for &later_idx in &order[rank + 1..] {
                for group in &versions[later_idx].groups {
                    if group.old_frags.iter().any(|f| reachable.contains(&f.id)) {
                        for new_frag in &group.new_frags {
                            reachable.insert(new_frag.id);
                            if let Ok(id) = u32::try_from(new_frag.id) {
                                bitmap.insert(id);
                            }
                        }
                    }
                }
            }
            reaches[input_idx] = bitmap;
        }
        reaches
    }

    #[test]
    fn test_caught_up_is_judged_per_version() {
        let v1 = reuse_version(10, &[4, 5], &[6]);
        let v2 = reuse_version(20, &[8, 9], &[10]);
        let versions = [v1.clone(), v2.clone()];
        let reaches = reference_version_reaches(&versions);
        let reach_index = ReuseVersionReachIndex::new(versions.iter());

        assert_eq!(reaches[0], RoaringBitmap::from_iter([4, 5, 6]));
        assert_eq!(reaches[1], RoaringBitmap::from_iter([8, 9, 10]));
        assert_eq!(
            reach_index.versions_overlapping_bitmap(&RoaringBitmap::from_iter([6])),
            vec![true, false]
        );
        assert_eq!(
            reach_index.versions_overlapping_bitmap(&RoaringBitmap::from_iter([10])),
            vec![false, true]
        );

        // Rebuilt after v1 over v1's output [6]: caught up with v1 AND v2
        // despite dataset_version 15 <= 20, because v2's reach is disjoint.
        let idx_a = index_meta("a", 15, &[6]);
        assert!(is_index_remap_caught_up(&v1, &idx_a, &reaches[0]).unwrap());
        assert!(is_index_remap_caught_up(&v2, &idx_a, &reaches[1]).unwrap());

        // Stale index still behind v1 does not pin unrelated v2.
        let idx_f = index_meta("f", 5, &[6]);
        assert!(!is_index_remap_caught_up(&v1, &idx_f, &reaches[0]).unwrap());
        assert!(is_index_remap_caught_up(&v2, &idx_f, &reaches[1]).unwrap());

        // Index covering v2's output pins v2, not v1.
        let idx_c = index_meta("c", 15, &[10]);
        assert!(is_index_remap_caught_up(&v1, &idx_c, &reaches[0]).unwrap());
        assert!(!is_index_remap_caught_up(&v2, &idx_c, &reaches[1]).unwrap());
    }

    #[test]
    fn test_reuse_version_reaches_follows_group_closure_and_order() {
        let v1 = reuse_version(10, &[1, 2], &[3]);
        // Two groups in v2: only [3, 4] -> [5] connects to v1's output [3].
        let v2 = FragReuseVersion {
            dataset_version: 20,
            groups: vec![reuse_group(&[3, 4], &[5]), reuse_group(&[10, 11], &[12])],
        };
        let v3 = reuse_version(30, &[5], &[6]);

        // Unsorted input order must still follow dataset_version order and
        // return overlap results aligned with input indices.
        let versions = [v3, v1.clone(), v2.clone()];
        let reaches = reference_version_reaches(&versions);
        let reach_index = ReuseVersionReachIndex::new(versions.iter());
        assert_eq!(reaches[0], RoaringBitmap::from_iter([5, 6]));
        assert_eq!(reaches[1], RoaringBitmap::from_iter([1, 2, 3, 5, 6]));
        assert_eq!(
            reaches[2],
            RoaringBitmap::from_iter([3, 4, 5, 6, 10, 11, 12])
        );
        for probe in [1u32, 2, 3, 4, 5, 6, 10, 12, 99] {
            let bitmap = RoaringBitmap::from_iter([probe]);
            let expected: Vec<bool> = reaches.iter().map(|r| !r.is_disjoint(&bitmap)).collect();
            assert_eq!(reach_index.versions_overlapping_bitmap(&bitmap), expected);
        }

        // Stale index advanced along v1 -> v2 -> v3 onto [6] is still behind v1.
        let stale = index_meta("stale", 5, &[6]);
        assert!(!is_index_remap_caught_up(&v1, &stale, &reaches[1]).unwrap());

        // Stale index on unrelated group's output [12] is disjoint from v1's reach.
        let unrelated = index_meta("unrelated", 5, &[12]);
        assert!(is_index_remap_caught_up(&v1, &unrelated, &reaches[1]).unwrap());
        assert!(!is_index_remap_caught_up(&v2, &unrelated, &reaches[2]).unwrap());
    }

    #[test]
    fn test_tagged_retention_legacy_branch_uses_per_version_reach() {
        let v1 = reuse_version(10, &[4, 5], &[6]);
        let v2 = reuse_version(20, &[8, 9], &[10]);
        let elements = vec![Record::LegacyVersion(v1), Record::LegacyVersion(v2)];
        // `f` still pins v1; `a` was rebuilt after v1 over [6]. Neither touches v2.
        let indices = vec![index_meta("a", 15, &[6]), index_meta("f", 5, &[6])];
        let live: RoaringBitmap = [6, 10].into_iter().collect();

        let retained = tagged_retention(
            &elements.iter().collect::<Vec<_>>(),
            &indices,
            &live,
            &all_usable,
        );
        assert_eq!(retained, vec![true, false]);
    }

    #[rstest::rstest]
    #[case::same_stamp_preserves_input_order(
        vec![reuse_version(10, &[1], &[2]), reuse_version(10, &[2], &[3])],
        vec![vec![1, 2, 3], vec![2, 3]],
    )]
    #[case::same_stamp_does_not_flow_backwards(
        vec![reuse_version(10, &[2], &[3]), reuse_version(10, &[1], &[2])],
        vec![vec![2, 3], vec![1, 2]],
    )]
    #[case::whole_fragment_removal_does_not_propagate(
        vec![reuse_version(10, &[7], &[]), reuse_version(20, &[7], &[8])],
        vec![vec![7], vec![7, 8]],
    )]
    #[case::u32_max_and_overflow_id_do_not_alias(
        vec![
            reuse_version(10, &[u64::from(u32::MAX)], &[u64::from(u32::MAX) + 1]),
            reuse_version(20, &[0], &[99]),
        ],
        vec![vec![u32::MAX], vec![0, 99]],
    )]
    fn test_reuse_version_reaches_boundaries(
        #[case] versions: Vec<FragReuseVersion>,
        #[case] expected: Vec<Vec<u32>>,
    ) {
        let reaches = reference_version_reaches(&versions);
        let expected: Vec<RoaringBitmap> = expected
            .into_iter()
            .map(|ids| ids.into_iter().collect())
            .collect();
        assert_eq!(reaches, expected);

        let reach_index = ReuseVersionReachIndex::new(versions.iter());
        let mut probes: Vec<u32> = expected.iter().flat_map(|b| b.iter()).collect();
        probes.extend([0, 999]);
        for probe in probes {
            let bitmap = RoaringBitmap::from_iter([probe]);
            let want: Vec<bool> = expected.iter().map(|r| !r.is_disjoint(&bitmap)).collect();
            assert_eq!(reach_index.versions_overlapping_bitmap(&bitmap), want);
        }
    }

    #[test]
    fn test_compute_v0_retention_preserves_downstream_hops_and_drops_disjoint() {
        let v1 = reuse_version(10, &[1, 2], &[3]);
        let v2 = reuse_version(20, &[3], &[4]);
        let v3 = reuse_version(30, &[8, 9], &[10]);

        // Index committed from a pre-v1 snapshot still holding raw {1, 2}:
        // v1 is seeded directly, v2 is retained by forward closure, disjoint v3 is dropped.
        let stale_raw = index_meta("stale_raw", 5, &[1, 2]);
        assert_eq!(
            v0_retention(&[v1.clone(), v2.clone(), v3.clone()], &[stale_raw]),
            vec![true, true, false]
        );

        // Index rebuilt after v1 over [3] needs v2 (stamp 20 >= 15) but neither v1 nor disjoint v3.
        let rebuilt_after_v1 = index_meta("rebuilt", 15, &[3]);
        assert_eq!(
            v0_retention(&[v1.clone(), v2.clone(), v3.clone()], &[rebuilt_after_v1]),
            vec![false, true, false]
        );

        // Unsorted input order still propagates forward in dataset_version order and
        // returns retention aligned with input positions.
        let stale_raw_unsorted = index_meta("stale_raw", 5, &[1, 2]);
        assert_eq!(
            v0_retention(&[v3, v2, v1], &[stale_raw_unsorted]),
            vec![false, true, true]
        );
    }

    #[test]
    fn test_reach_index_avoids_quadratic_work_on_disjoint_and_chained_histories() {
        // 2,000 disjoint single-group versions: boolean propagation visits every
        // group once with zero downstream edges.
        const DISJOINT: usize = 2_000;
        let disjoint: Vec<FragReuseVersion> = (0..DISJOINT)
            .map(|i| {
                let base = (i as u64) * 2;
                reuse_version(i as u64 + 1, &[base], &[base + 1])
            })
            .collect();
        let disjoint_index = ReuseVersionReachIndex::new(disjoint.iter());
        let (hits, visited, edges) =
            disjoint_index.versions_overlapping_bitmap_with_work(&RoaringBitmap::from_iter([1]));
        assert_eq!(visited, DISJOINT);
        assert_eq!(edges, 0);
        assert!(hits[0]);
        assert!(hits[1..].iter().all(|&hit| !hit));

        // A 500-hop linear chain alongside 1,000 unrelated disjoint versions:
        // boolean propagation visits every group once and traverses only the
        // 499 chain edges.
        const HOPS: usize = 500;
        let mut mixed: Vec<FragReuseVersion> = (0..HOPS)
            .map(|i| reuse_version(i as u64 + 1, &[i as u64], &[i as u64 + 1]))
            .collect();
        for i in 0..1_000usize {
            let base = 100_000 + (i as u64) * 2;
            mixed.push(reuse_version((HOPS + i + 1) as u64, &[base], &[base + 1]));
        }
        let mixed_index = ReuseVersionReachIndex::new(mixed.iter());
        let (mixed_hits, mixed_visited, mixed_edges) = mixed_index
            .versions_overlapping_bitmap_with_work(&RoaringBitmap::from_iter([HOPS as u32]));
        assert_eq!(mixed_visited, mixed.len());
        assert_eq!(mixed_edges, HOPS - 1);
        assert!(mixed_hits[..HOPS].iter().all(|&hit| hit));
        assert!(mixed_hits[HOPS..].iter().all(|&hit| !hit));

        // Multi-container chain (every hop in its own Roaring container):
        // boolean reach propagation evaluates every version in O(V + E)
        // without materializing per-version suffix bitmaps.
        const MULTI_HOPS: usize = 500;
        let multi_chain: Vec<FragReuseVersion> = (0..MULTI_HOPS)
            .map(|i| {
                let src = ((i as u64) + 1) * 100_000;
                let dst = ((i as u64) + 2) * 100_000;
                reuse_version(i as u64 + 1, &[src], &[dst])
            })
            .collect();
        let multi_index = ReuseVersionReachIndex::new(multi_chain.iter());
        let leaf_bitmap = RoaringBitmap::from_iter([((MULTI_HOPS as u32) + 1) * 100_000]);
        let (overlaps, prop_groups, prop_edges) =
            multi_index.versions_overlapping_bitmap_with_work(&leaf_bitmap);
        assert_eq!(prop_groups, MULTI_HOPS);
        assert_eq!(prop_edges, MULTI_HOPS - 1);
        assert!(overlaps.iter().all(|&hit| hit));
        let stale_leaf = index_meta("stale_leaf", 0, &[((MULTI_HOPS as u32) + 1) * 100_000]);
        assert_eq!(
            v0_retention(&multi_chain, &[stale_leaf]),
            vec![true; MULTI_HOPS]
        );
    }

    #[test]
    fn test_overflow_old_frag_id_does_not_alias_in_postdate_check() {
        // Output fragment 0 prevents the disjoint shortcut from firing for an
        // index covering {0}; the out-of-range old_frag `u32::MAX + 1` must
        // not truncate to 0 and trigger a spurious partial-group InvalidInput.
        let version = reuse_version(10, &[u64::from(u32::MAX) + 1, 7], &[0]);
        let reach = &reference_version_reaches(std::slice::from_ref(&version))[0];
        let post_index = index_meta("post", 11, &[0]);

        assert!(is_index_remap_caught_up(&version, &post_index, reach).unwrap());
        assert_eq!(v0_retention(&[version], &[post_index]), vec![false]);
    }

    #[test]
    fn test_compute_v0_retention_straddled_version_retains_downstream_and_drops_disjoint() {
        let v1 = reuse_version(10, &[1], &[2]);
        let v2 = reuse_version(20, &[2, 3], &[4]);
        let v3 = reuse_version(30, &[4], &[5]);
        let v4 = reuse_version(40, &[8], &[9]);
        // Post-v2 index straddles v2's old_frags [2, 3] (covers only [2]),
        // causing `is_index_remap_caught_up` on v2 to return `InvalidInput`.
        let straddling = index_meta("straddling", 25, &[2]);

        // Straddled v2 is retained on its own and forward closure retains
        // downstream v3, while caught-up v1 and disjoint v4 are dropped.
        assert_eq!(
            v0_retention(
                &[v1.clone(), v2.clone(), v3.clone(), v4.clone()],
                std::slice::from_ref(&straddling),
            ),
            vec![false, true, true, false]
        );

        // When a stale index also pins v1 on raw [1], v1..=v3 are retained
        // while disjoint v4 still drops.
        let stale_raw = index_meta("stale_raw", 5, &[1]);
        assert_eq!(
            v0_retention(&[v1, v2, v3, v4], &[straddling, stale_raw]),
            vec![true, true, true, false]
        );
    }

    #[test]
    fn straddling_legacy_version_is_retained_with_downstream_transition() {
        let legacy = FragReuseVersion {
            dataset_version: 5,
            groups: vec![
                FragReuseGroup {
                    changed_row_addrs: Vec::new(),
                    old_frags: vec![frag_digest(1), frag_digest(2)],
                    new_frags: vec![frag_digest(10)],
                },
                FragReuseGroup {
                    changed_row_addrs: Vec::new(),
                    old_frags: vec![frag_digest(3)],
                    new_frags: vec![frag_digest(11)],
                },
            ],
        };
        let downstream = pb_fri::Transition {
            sources: vec![pb_frag_digest(11)],
            destinations: vec![pb_frag_digest(21)],
            mapping: None,
        };
        let elements = vec![
            Record::LegacyVersion(legacy.clone()),
            Record::Transition(downstream),
        ];
        let live_fragments: RoaringBitmap = [10u32, 21u32].into_iter().collect();

        // Covers only fragment 1 of Group A's [1, 2] rewrite at a newer dataset version,
        // so it straddles without touching Group B's source 3.
        let straddling = user_index("i_idx", 6, &[1]);
        let chain = reuse_chain_frag_bitmap(std::slice::from_ref(&legacy));
        assert!(matches!(
            is_index_remap_caught_up(&legacy, &straddling, &chain),
            Err(Error::InvalidInput { .. })
        ));
        assert_eq!(
            tagged_retention(
                &elements.iter().collect::<Vec<_>>(),
                &[straddling],
                &live_fragments,
                &all_usable
            ),
            vec![true, true]
        );

        let caught_up = user_index("i_idx", 6, &[10, 21]);
        assert!(matches!(
            is_index_remap_caught_up(&legacy, &caught_up, &chain),
            Ok(true)
        ));
        assert_eq!(
            tagged_retention(
                &elements.iter().collect::<Vec<_>>(),
                &[caught_up],
                &live_fragments,
                &all_usable
            ),
            vec![false, false]
        );
    }
}
