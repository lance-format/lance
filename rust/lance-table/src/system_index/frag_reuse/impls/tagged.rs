// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The tagged (`index_version` 1) history: compaction versions and tagged
//! transitions.
//!
//! A transition is needed when some logical index still translates through
//! it: walking back from each live fragment the index does not cover
//! directly, through the records that produced it, reaches a source the
//! index was built over. Compaction versions keep the legacy rule. A needed
//! record keeps every record downstream of it.

use std::collections::{HashMap, VecDeque};

use lance_core::Error;
use log::warn;
use roaring::RoaringBitmap;

use super::FriImpl;
use crate::format::IndexMetadata;
use crate::system_index::frag_reuse::FragReuseVersion;
use crate::system_index::frag_reuse::history::{
    HistoryFormat, Record, RetentionContext, StoredRecord,
};
use crate::system_index::frag_reuse::retention::{
    ReuseVersionReachIndex, bitmap_contains, index_postdates_rewrite,
};
use crate::system_index::is_system_index;

#[derive(Debug)]
pub(in crate::system_index::frag_reuse) struct TaggedHistory {
    records: Vec<StoredRecord>,
}

impl TaggedHistory {
    pub fn new(records: Vec<StoredRecord>) -> Self {
        Self { records }
    }
}

impl FriImpl for TaggedHistory {
    fn format(&self) -> HistoryFormat {
        HistoryFormat::Tagged
    }

    fn records(&self) -> &[StoredRecord] {
        &self.records
    }

    fn retention(&self, context: &RetentionContext) -> Vec<bool> {
        let records: Vec<&Record> = self.records.iter().map(StoredRecord::record).collect();
        tagged_retention(
            &records,
            context.indices,
            context.live_fragments,
            context.is_usable,
        )
    }
}

/// One record's lineage edge as the trim walks it: a transition, or one group
/// of a lifted legacy version.
struct Node {
    element: usize,
    sources: Vec<u64>,
    destinations: Vec<u64>,
}

/// One logical index's coverage as the trim sees it: provenance is the union
/// of every stored segment bitmap (any segment, usable by this build or not,
/// pins the records its addresses need), while direct coverage counts only
/// segments this build can actually serve (`index_is_usable`) -- an unusable
/// segment answers no query, so its bitmap must not mask anyone's need for a
/// translation.
#[derive(Default)]
struct IndexGroupCoverage {
    provenance: RoaringBitmap,
    direct: RoaringBitmap,
}

/// Every record naming each fragment as a destination. A valid history has
/// one producer per fragment, but only tagged transitions are checked for a
/// duplicate producer (`order_lineage`); lifted legacy groups are not, so
/// every producer is kept and walked.
fn producers_of(nodes: &[Node]) -> HashMap<u64, Vec<usize>> {
    let mut producer_of: HashMap<u64, Vec<usize>> = HashMap::new();
    for (node_index, node) in nodes.iter().enumerate() {
        for destination in &node.destinations {
            producer_of
                .entry(*destination)
                .or_default()
                .push(node_index);
        }
    }
    producer_of
}

/// The producers the walk follows out of `fragment`: none once it is directly
/// covered.
fn upstream_producers<'a>(
    fragment: u64,
    direct: &RoaringBitmap,
    producer_of: &'a HashMap<u64, Vec<usize>>,
) -> &'a [usize] {
    if bitmap_contains(direct, fragment) {
        return &[];
    }
    producer_of
        .get(&fragment)
        .map(Vec::as_slice)
        .unwrap_or_default()
}

/// One node's verdict in the walk of one logical index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    InProgress,
    Pinned,
    NotPinned,
}

struct IndexWalk {
    /// `None` for a node the walk did not reach.
    verdicts: Vec<Option<Verdict>>,
    /// Node resolutions performed, so tests can check the memoisation.
    #[cfg(test)]
    resolutions: usize,
}

/// Which records lie on a translation path one logical index still needs,
/// and whether that index pins them.
///
/// The walk starts at every live fragment that some record produces and the
/// index does not cover directly, visits its producers, and from each visited
/// record continues to the producers of its sources outside direct coverage;
/// it never crosses a directly covered fragment. A visited record is pinned
/// when one of its sources is in the index's provenance, or a source outside
/// direct coverage has a pinned producer. Every such producer is visited even
/// once the record is known pinned, since upstream records need their own
/// verdict.
///
/// This mirrors the reader's `FragmentReuseIndex::segment_plans` (per index,
/// direct coverage first, otherwise back through producers) with two
/// differences: every stored bitmap pins, while only usable segments stop the
/// walk.
///
/// Post-order with an explicit stack so long chains cannot overflow, and
/// memoised so each node is resolved at most once per index. A node reached
/// again while in progress (a cycle, which a valid history cannot hold) counts
/// as pinned, so every node on the cycle resolves pinned and the trim retains.
fn walk_index(
    nodes: &[Node],
    producer_of: &HashMap<u64, Vec<usize>>,
    coverage: &IndexGroupCoverage,
    live_fragments: &RoaringBitmap,
) -> IndexWalk {
    struct Frame {
        node: usize,
        next_source: usize,
        next_producer: usize,
        pinned: bool,
    }
    let open = |node: usize| Frame {
        node,
        next_source: 0,
        next_producer: 0,
        pinned: nodes[node]
            .sources
            .iter()
            .any(|&source| bitmap_contains(&coverage.provenance, source)),
    };

    let mut verdicts: Vec<Option<Verdict>> = vec![None; nodes.len()];
    #[cfg(test)]
    let mut resolutions = 0usize;
    let mut stack: Vec<Frame> = Vec::new();
    for (&fragment, producers) in producer_of {
        if bitmap_contains(&coverage.direct, fragment) || !bitmap_contains(live_fragments, fragment)
        {
            continue;
        }
        for &root in producers {
            if verdicts[root].is_some() {
                continue;
            }
            verdicts[root] = Some(Verdict::InProgress);
            stack.push(open(root));
            while let Some(frame) = stack.last_mut() {
                let sources = &nodes[frame.node].sources;
                let mut descend = None;
                while let Some(&source) = sources.get(frame.next_source) {
                    let producers = upstream_producers(source, &coverage.direct, producer_of);
                    let Some(&producer) = producers.get(frame.next_producer) else {
                        frame.next_source += 1;
                        frame.next_producer = 0;
                        continue;
                    };
                    frame.next_producer += 1;
                    match verdicts[producer] {
                        None => {
                            descend = Some(producer);
                            break;
                        }
                        Some(Verdict::Pinned | Verdict::InProgress) => frame.pinned = true,
                        Some(Verdict::NotPinned) => {}
                    }
                }
                if let Some(child) = descend {
                    verdicts[child] = Some(Verdict::InProgress);
                    stack.push(open(child));
                    continue;
                }
                let (node, pinned) = (frame.node, frame.pinned);
                stack.pop();
                verdicts[node] = Some(if pinned {
                    Verdict::Pinned
                } else {
                    Verdict::NotPinned
                });
                #[cfg(test)]
                {
                    resolutions += 1;
                }
                if pinned && let Some(parent) = stack.last_mut() {
                    parent.pinned = true;
                }
            }
        }
    }
    IndexWalk {
        verdicts,
        #[cfg(test)]
        resolutions,
    }
}

/// Which elements of a tagged history are still needed, from the entry's
/// digests, the stored index metadata and the live fragment set alone (zero
/// payload IO). `live_fragments` must be the fragments of the same manifest
/// `indices` was read from.
///
/// Seeds. Legacy versions keep the exact v0 caught-up predicate. A tagged
/// transition is a seed when, for some logical index (its stored segments
/// grouped by name, system indices exempt), the producer walk of
/// `walk_index` visits it and finds it pinned: every stored segment bitmap
/// of the index pins (a segment without a bitmap imposes nothing, mirroring
/// the v0 leniency), and only the bitmaps of usable segments stop the walk.
/// Only an index's own direct coverage stops its walk: the reader gives direct
/// coverage precedence per logical index, so another index's segments never
/// stand in for its translation. Lifted legacy groups pass pins through the
/// walk but their verdict does not decide a legacy version.
///
/// A transition none of whose destinations leads to a live fragment outside
/// direct coverage is released: a retired destination that no record
/// consumes had its rows deleted, since the trim does not run on a history
/// with unsupported transitions, and the forward closure never releases a
/// consumer before the record producing its sources. A fan-in whose sources
/// are only partly in provenance stays retained, since a later segment over
/// the other sources may complete it.
///
/// Final retention is the forward closure of all seeds: a retained record's
/// translation path walks through every downstream consumer of its
/// destinations, so those records survive too, and legacy versions retain at
/// whole-version granularity (their groups stand or fall together, as in
/// v0). A record can therefore be retained although no walk visited or pinned
/// it. Each index's walk resolves every node at most once.
pub(in crate::system_index::frag_reuse) fn tagged_retention(
    elements: &[&Record],
    indices: &[IndexMetadata],
    live_fragments: &RoaringBitmap,
    is_usable: &dyn Fn(&IndexMetadata) -> bool,
) -> Vec<bool> {
    // The v0 predicate's disjointness rule is scoped to each version's reach
    // within the legacy chain: an index touching only tagged-transition
    // fragments or disjoint legacy versions holds nothing this version remaps.
    let legacy_entries: Vec<(usize, &FragReuseVersion)> = elements
        .iter()
        .enumerate()
        .filter_map(|(position, element)| match element {
            Record::LegacyVersion(version) => Some((position, version)),
            _ => None,
        })
        .collect();
    let legacy_reach_index =
        ReuseVersionReachIndex::new(legacy_entries.iter().map(|&(_, version)| version));

    // Stored segments grouped by logical index name. Every segment's bitmap
    // counts as provenance (pinning); only usable segments' bitmaps count as
    // direct coverage (masking).
    let mut index_groups: HashMap<&str, IndexGroupCoverage> = HashMap::new();
    for index in indices.iter() {
        if is_system_index(index) {
            continue;
        }
        let group = index_groups.entry(index.name.as_str()).or_default();
        match &index.fragment_bitmap {
            Some(bitmap) => {
                group.provenance |= bitmap;
                if is_usable(index) {
                    group.direct |= bitmap;
                }
            }
            None => warn!(
                "Index {} ({}) missing fragment bitmap, it cannot pin tagged fragment reuse records, consider retraining the index",
                index.name, index.uuid
            ),
        }
    }

    // Lineage edges, shared by the producer walk and the forward closure.
    let mut nodes = Vec::new();
    for (position, element) in elements.iter().enumerate() {
        match element {
            Record::LegacyVersion(version) => {
                for group in version.groups.iter() {
                    nodes.push(Node {
                        element: position,
                        sources: group.old_frags.iter().map(|f| f.id).collect(),
                        destinations: group.new_frags.iter().map(|f| f.id).collect(),
                    });
                }
            }
            Record::Transition(transition) => nodes.push(Node {
                element: position,
                sources: transition.sources.iter().map(|d| d.id).collect(),
                destinations: transition.destinations.iter().map(|d| d.id).collect(),
            }),
            // `FragReuseHistory::retention` refuses such a history first.
            Record::Uninterpretable { .. } => {}
        }
    }
    // Relies on each fragment being consumed by at most one record; a repeated
    // source would be last-wins. The ledger rejects duplicate consumers among
    // tagged transitions (`order_lineage`); lifted legacy groups are not
    // checked there.
    let mut consumer_of: HashMap<u64, usize> = HashMap::new();
    let mut element_nodes: HashMap<usize, Vec<usize>> = HashMap::new();
    for (node_index, node) in nodes.iter().enumerate() {
        for source in &node.sources {
            consumer_of.insert(*source, node_index);
        }
        element_nodes
            .entry(node.element)
            .or_default()
            .push(node_index);
    }

    let producer_of = producers_of(&nodes);

    let mut retained = vec![false; elements.len()];
    if !legacy_entries.is_empty() {
        for index in indices {
            if is_system_index(index) {
                continue;
            }
            let overlaps = index
                .fragment_bitmap
                .as_ref()
                .map(|bitmap| legacy_reach_index.versions_overlapping_bitmap(bitmap));
            for (legacy_idx, &(position, version)) in legacy_entries.iter().enumerate() {
                if retained[position] {
                    continue;
                }
                if overlaps.as_ref().is_some_and(|hits| !hits[legacy_idx]) {
                    continue;
                }
                match index_postdates_rewrite(version, index) {
                    Ok(true) => {}
                    // A straddling index is tolerated and recovered on load, so
                    // keep the legacy version rather than dropping history that
                    // this or another index may still need.
                    Ok(false) | Err(Error::InvalidInput { .. }) => retained[position] = true,
                    Err(_) => unreachable!("index_postdates_rewrite only returns InvalidInput"),
                }
            }
        }
    }
    for coverage in index_groups.values() {
        let walk = walk_index(&nodes, &producer_of, coverage, live_fragments);
        for (node, verdict) in nodes.iter().zip(walk.verdicts) {
            if verdict == Some(Verdict::Pinned)
                && matches!(elements[node.element], Record::Transition(_))
            {
                retained[node.element] = true;
            }
        }
    }

    // Transitive chain retention (forward closure over producer->consumer
    // edges).
    let mut node_retained = vec![false; nodes.len()];
    let mut queue: VecDeque<usize> = VecDeque::new();
    for (node_index, node) in nodes.iter().enumerate() {
        if retained[node.element] {
            node_retained[node_index] = true;
            queue.push_back(node_index);
        }
    }
    while let Some(node_index) = queue.pop_front() {
        for destination in nodes[node_index].destinations.clone() {
            let Some(&consumer) = consumer_of.get(&destination) else {
                continue;
            };
            if node_retained[consumer] {
                continue;
            }
            node_retained[consumer] = true;
            queue.push_back(consumer);
            let element = nodes[consumer].element;
            if !retained[element] {
                retained[element] = true;
                for &sibling in element_nodes[&element].iter() {
                    if !node_retained[sibling] {
                        node_retained[sibling] = true;
                        queue.push_back(sibling);
                    }
                }
            }
        }
    }

    retained
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use uuid::Uuid;

    use super::*;
    use crate::format::pb::fragment_reuse_index_details as pb_fri;
    use crate::system_index::FRAG_REUSE_INDEX_NAME;
    use crate::system_index::frag_reuse::history::{
        FragReuseHistory, LEGACY_VERSION_FIELD, Record as HistoryRecord, TRANSITION_FIELD,
    };
    use crate::system_index::frag_reuse::{FragDigest, FragReuseGroup, FragReuseVersion};

    fn node(
        sources: impl IntoIterator<Item = u64>,
        destinations: impl IntoIterator<Item = u64>,
    ) -> Node {
        Node {
            element: 0,
            sources: sources.into_iter().collect(),
            destinations: destinations.into_iter().collect(),
        }
    }

    fn pinning(fragments: &[u32]) -> IndexGroupCoverage {
        IndexGroupCoverage {
            provenance: fragments.iter().copied().collect(),
            direct: RoaringBitmap::new(),
        }
    }

    /// Every destination of a wide transition is a root, yet the transition
    /// is resolved once.
    #[test]
    fn wide_transition_is_resolved_once() {
        const SOURCES: u64 = 4_096;
        const DESTINATIONS: u64 = 2_048;
        let nodes = vec![node(1..=SOURCES, SOURCES + 1..=SOURCES + DESTINATIONS)];
        let live: RoaringBitmap = (SOURCES as u32 + 1..=(SOURCES + DESTINATIONS) as u32).collect();
        let walk = walk_index(&nodes, &producers_of(&nodes), &pinning(&[1]), &live);
        assert_eq!(walk.resolutions, 1);
        assert_eq!(walk.verdicts, vec![Some(Verdict::Pinned)]);
    }

    /// Many roots behind one shared upstream chain: each reachable node is
    /// resolved once, not once per root.
    #[test]
    fn shared_upstream_chain_is_resolved_once_per_node() {
        const HOPS: u64 = 1_000;
        const ROOTS: u64 = 500;
        // Chain `k -> k + 1` for k in 1..=HOPS, a split of HOPS + 1 into
        // ROOTS fragments, and one hop from each of them onto a live root.
        let mut nodes: Vec<Node> = (1..=HOPS).map(|hop| node([hop], [hop + 1])).collect();
        let split_base = HOPS + 2;
        nodes.push(node([HOPS + 1], split_base..split_base + ROOTS));
        let root_base = split_base + ROOTS;
        nodes.extend((0..ROOTS).map(|i| node([split_base + i], [root_base + i])));
        let live: RoaringBitmap = (root_base as u32..(root_base + ROOTS) as u32).collect();

        let walk = walk_index(&nodes, &producers_of(&nodes), &pinning(&[1]), &live);
        assert_eq!(walk.resolutions, nodes.len());
        assert!(
            walk.verdicts
                .iter()
                .all(|verdict| *verdict == Some(Verdict::Pinned))
        );
    }

    /// A cycle (which a valid history cannot hold) resolves every node on it
    /// pinned, even without any provenance.
    #[test]
    fn cycle_resolves_pinned() {
        let nodes = vec![node([2], [1]), node([1], [2]), node([1], [3])];
        let live: RoaringBitmap = [3u32].into_iter().collect();
        let walk = walk_index(&nodes, &producers_of(&nodes), &pinning(&[]), &live);
        assert_eq!(walk.resolutions, 3);
        assert!(
            walk.verdicts
                .iter()
                .all(|verdict| *verdict == Some(Verdict::Pinned))
        );
    }

    /// Stands in for the dataset's segment usability: these fixtures mark a
    /// segment unusable by giving it details of a type no build reads.
    fn is_usable(index: &IndexMetadata) -> bool {
        index.index_details.is_none()
    }

    fn digest(id: u64) -> pb_fri::FragmentDigest {
        pb_fri::FragmentDigest {
            id,
            physical_rows: 4,
            num_deleted_rows: 0,
        }
    }

    fn reuse_version(dataset_version: u64, old: &[u64], new: &[u64]) -> FragReuseVersion {
        let frag_digest = |id| FragDigest {
            id,
            physical_rows: 100,
            num_deleted_rows: 0,
        };
        FragReuseVersion {
            dataset_version,
            groups: vec![FragReuseGroup {
                changed_row_addrs: Vec::new(),
                old_frags: old.iter().copied().map(frag_digest).collect(),
                new_frags: new.iter().copied().map(frag_digest).collect(),
            }],
        }
    }

    fn index_covering(dataset_version: u64, covered: &[u32]) -> IndexMetadata {
        IndexMetadata {
            uuid: Uuid::new_v4(),
            fields: vec![0],
            covering_fields: vec![],
            name: "test_idx".into(),
            dataset_version,
            fragment_bitmap: Some(RoaringBitmap::from_iter(covered.iter().copied())),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
            column_group_id: None,
            content_digest: None,
        }
    }

    fn transition_element(sources: &[u64], destinations: &[u64]) -> HistoryRecord {
        HistoryRecord::Transition(pb_fri::Transition {
            sources: sources.iter().copied().map(digest).collect(),
            destinations: destinations.iter().copied().map(digest).collect(),
            mapping: Some(pb_fri::transition::Mapping::StablePartition(
                pb_fri::StablePartition {
                    map_id: Uuid::new_v4().to_string(),
                    map_size_bytes: 1,
                    base_id: None,
                },
            )),
        })
    }

    fn legacy_element(dataset_version: u64, old: &[u64], new: &[u64]) -> HistoryRecord {
        HistoryRecord::LegacyVersion(reuse_version(dataset_version, old, new))
    }

    /// Which of `elements` a tagged history holding them retains, judged
    /// with the fixtures' [`is_usable`].
    fn tagged_retention(
        elements: &[HistoryRecord],
        indices: &[IndexMetadata],
        live_fragments: &RoaringBitmap,
    ) -> Vec<bool> {
        let mut content = Vec::new();
        for element in elements {
            match element {
                HistoryRecord::LegacyVersion(version) => prost::encoding::message::encode(
                    LEGACY_VERSION_FIELD,
                    &pb_fri::Version::from(version),
                    &mut content,
                ),
                HistoryRecord::Transition(transition) => {
                    prost::encoding::message::encode(TRANSITION_FIELD, transition, &mut content)
                }
                HistoryRecord::Uninterpretable { .. } => {
                    unreachable!("test histories hold only interpretable records")
                }
            }
        }
        FragReuseHistory::decode(HistoryFormat::Tagged, content.into())
            .unwrap()
            .retention(&RetentionContext::new(indices, live_fragments).with_usability(&is_usable))
            .unwrap()
    }

    fn named_index(name: &str, dataset_version: u64, covered: &[u32]) -> IndexMetadata {
        let mut index = index_covering(dataset_version, covered);
        index.name = name.into();
        index
    }

    fn live(fragments: &[u32]) -> RoaringBitmap {
        fragments.iter().copied().collect()
    }

    /// The per-transition retention rule (B1-B5, B7-B9): retain iff some
    /// logical index still derives coverage from the transition's sources
    /// while not directly covering every destination.
    #[test]
    fn transition_retention_rules() {
        let elements = vec![transition_element(&[1, 2], &[5, 6])];
        let retain = |indices: &[IndexMetadata]| {
            tagged_retention(&elements, indices, &live(&[3, 4, 5, 6]))[0]
        };

        // B1: a disjoint index does not block the trim.
        assert!(!retain(&[named_index("a_idx", 1, &[3, 4])]));
        // B2: still deriving from the sources, destinations uncovered.
        assert!(retain(&[named_index("a_idx", 1, &[1, 2])]));
        // B3: partial drain (one destination still uncovered) retains.
        assert!(retain(&[named_index("a_idx", 1, &[1, 5])]));
        // B4: full direct coverage across the index's segments trims,
        // even while another segment still lists the sources.
        assert!(!retain(&[
            named_index("a_idx", 1, &[1, 2]),
            named_index("a_idx", 2, &[5, 6]),
        ]));
        // B5: segments rebuilt onto the destinations (sources gone) trim.
        assert!(!retain(&[named_index("a_idx", 2, &[5, 6])]));
        // B7: one index caught up, another still hanging off the sources.
        assert!(retain(&[
            named_index("a_idx", 2, &[5, 6]),
            named_index("b_idx", 1, &[1]),
        ]));
        // B8/B9: no indices left, nothing pins the record.
        assert!(!retain(&[]));
        // A missing bitmap imposes no constraint (v0 leniency).
        let mut no_bitmap = named_index("a_idx", 1, &[]);
        no_bitmap.fragment_bitmap = None;
        assert!(!retain(std::slice::from_ref(&no_bitmap)));
        // ... but a sibling segment with a bitmap still pins it.
        assert!(retain(&[no_bitmap, named_index("a_idx", 1, &[1])]));
        // System indices are exempt.
        assert!(!retain(&[named_index(FRAG_REUSE_INDEX_NAME, 1, &[1, 2])]));
    }

    /// B6: chain retention. A segment hanging off the head of a chain
    /// pins every downstream hop its translation path traverses; hops
    /// upstream of where the segment enters are not needed.
    #[test]
    fn chain_retention_closes_forward() {
        let elements = vec![
            transition_element(&[1], &[2]),
            transition_element(&[2], &[3]),
        ];
        // Enters at the head: both hops retained.
        assert_eq!(
            tagged_retention(&elements, &[named_index("a_idx", 1, &[1])], &live(&[3])),
            vec![true, true]
        );
        // Enters mid-chain: only the downstream hop retained.
        assert_eq!(
            tagged_retention(&elements, &[named_index("a_idx", 1, &[2])], &live(&[3])),
            vec![false, true]
        );
        // Fully retired: both trim together.
        assert_eq!(
            tagged_retention(&elements, &[named_index("a_idx", 2, &[3])], &live(&[3])),
            vec![false, false]
        );
    }

    /// Chain retention traverses lifted legacy groups too, and a legacy
    /// version retains at whole-version granularity.
    #[test]
    fn chain_retention_spans_legacy_versions() {
        let elements = vec![
            legacy_element(10, &[1], &[2]),
            transition_element(&[2], &[3]),
        ];
        // A stale index over the legacy sources pins the version (exact
        // v0 predicate) and, transitively, the downstream transition.
        assert_eq!(
            tagged_retention(&elements, &[named_index("a_idx", 5, &[1])], &live(&[3])),
            vec![true, true]
        );
        // Caught up past the legacy version and rebuilt onto the final
        // fragments: everything trims.
        assert_eq!(
            tagged_retention(&elements, &[named_index("a_idx", 11, &[3])], &live(&[3])),
            vec![false, false]
        );

        // Whole-version granularity: a version with two groups where a
        // transition consumes the second group's output. An index pinning
        // the FIRST group pins the version, whose second group then pins
        // the downstream transition.
        let elements = vec![
            legacy_element(10, &[1, 5], &[2, 6]),
            transition_element(&[6], &[7]),
        ];
        assert_eq!(
            tagged_retention(&elements, &[named_index("a_idx", 5, &[1])], &live(&[2, 7])),
            vec![true, true]
        );
    }

    /// A retired destination is settled for an index once every
    /// destination of the record consuming it is settled, so a stable
    /// partition followed by a compaction onto a directly covered fragment
    /// releases both. Settlement is per index and counts only usable
    /// segments.
    #[rstest::rstest]
    #[case::chain_settled_by_direct_coverage(
        vec![
            named_index("a_idx", 1, &[1, 3]),
            named_index("a_idx", 1, &[2, 4]),
            named_index("a_idx", 3, &[30]),
        ],
        &[3, 4, 30],
        vec![false, false]
    )]
    #[case::other_index_lacks_final_coverage(
        vec![
            named_index("a_idx", 1, &[1, 3]),
            named_index("a_idx", 1, &[2, 4]),
            named_index("a_idx", 3, &[30]),
            named_index("b_idx", 1, &[1, 2]),
        ],
        &[3, 4, 30],
        vec![true, true]
    )]
    #[case::final_coverage_unusable(
        vec![
            named_index("a_idx", 1, &[1, 3]),
            named_index("a_idx", 1, &[2, 4]),
            {
                let mut unusable = named_index("a_idx", 3, &[30]);
                unusable.index_details = unusable_details();
                unusable
            },
        ],
        &[3, 4, 30],
        vec![true, true]
    )]
    #[case::final_destination_live_and_uncovered(
        vec![named_index("a_idx", 1, &[1, 3]), named_index("a_idx", 1, &[2, 4])],
        &[3, 4, 30],
        vec![true, true]
    )]
    fn chain_retention_settles_retired_destinations(
        #[case] indices: Vec<IndexMetadata>,
        #[case] live_fragments: &[u32],
        #[case] expected: Vec<bool>,
    ) {
        let elements = vec![
            transition_element(&[1, 2], &[10]),
            transition_element(&[10], &[30]),
        ];
        assert_eq!(
            tagged_retention(&elements, &indices, &live(live_fragments)),
            expected
        );
    }

    /// A sibling destination that is live and not directly covered keeps
    /// the transition, and the forward closure keeps the settled branch's
    /// consumer with it.
    #[test]
    fn live_uncovered_sibling_destination_retains_chain() {
        let elements = vec![
            transition_element(&[1, 2], &[10, 11]),
            transition_element(&[10], &[30]),
        ];
        assert_eq!(
            tagged_retention(
                &elements,
                &[
                    named_index("a_idx", 1, &[1, 3]),
                    named_index("a_idx", 1, &[2, 4]),
                    named_index("a_idx", 3, &[30]),
                ],
                &live(&[3, 4, 11, 30])
            ),
            vec![true, true]
        );
    }

    /// A retired destination that no record consumes had its rows
    /// deleted, so it leads to no live fragment and the transition is
    /// released.
    #[test]
    fn retired_destination_without_consumer_is_released() {
        let elements = vec![transition_element(&[1, 2], &[10])];
        assert_eq!(
            tagged_retention(
                &elements,
                &[
                    named_index("a_idx", 1, &[1, 3]),
                    named_index("a_idx", 1, &[2, 4]),
                ],
                &live(&[3, 4])
            ),
            vec![false]
        );
    }

    /// The settledness walk treats a lifted legacy group like any other
    /// consumer, while the legacy version itself keeps the v0 predicate.
    #[test]
    fn settled_chain_passes_through_legacy_group() {
        let elements = vec![
            transition_element(&[1], &[2]),
            legacy_element(10, &[2], &[3]),
        ];
        // Rebuilt past the legacy version onto its output: settled.
        assert_eq!(
            tagged_retention(&elements, &[named_index("a_idx", 11, &[1, 3])], &live(&[3])),
            vec![false, false]
        );
        // The legacy output is live and uncovered: the transition stays
        // and the forward closure keeps the legacy version it feeds.
        assert_eq!(
            tagged_retention(&elements, &[named_index("a_idx", 11, &[1])], &live(&[3])),
            vec![true, true]
        );
    }

    /// Three hops fanning out to two leaves: every hop is released once
    /// both leaves are covered, and one live uncovered leaf retains all of
    /// them (the settled branch through the forward closure).
    #[test]
    fn three_hop_chain_settles_only_when_every_leaf_is_covered() {
        let elements = vec![
            transition_element(&[1], &[2]),
            transition_element(&[2], &[3, 4]),
            transition_element(&[3], &[5]),
        ];
        let retain = |covered_leaves: &[u32]| {
            tagged_retention(
                &elements,
                &[
                    named_index("a_idx", 1, &[1]),
                    named_index("a_idx", 2, covered_leaves),
                ],
                &live(&[4, 5]),
            )
        };
        assert_eq!(retain(&[4, 5]), vec![false, false, false]);
        assert_eq!(retain(&[5]), vec![true, true, true]);
    }

    /// A consumer whose rows were all deleted has no destinations and is
    /// settled, so it does not pin the transition producing its source.
    #[test]
    fn consumer_without_destinations_is_settled() {
        let elements = vec![
            transition_element(&[1, 2], &[10, 11]),
            transition_element(&[11], &[]),
            transition_element(&[10], &[30]),
        ];
        let retain = |indices: &[IndexMetadata]| tagged_retention(&elements, indices, &live(&[30]));
        assert_eq!(
            retain(&[
                named_index("a_idx", 1, &[1, 2]),
                named_index("a_idx", 3, &[30]),
            ]),
            vec![false, false, false]
        );
        assert_eq!(
            retain(&[named_index("a_idx", 1, &[1, 2])]),
            vec![true, true, true]
        );
    }

    /// A segment storing only fragment 1 forces transition `1 -> 2` to walk
    /// the retired descendants through all hops to the live leaf, on the
    /// heap rather than the call stack. With a second segment storing the
    /// leaf every transition is released; without it the first transition
    /// is needed and its forward closure retains all of them.
    #[test]
    fn long_chain_settles_without_deep_recursion() {
        const HOPS: u64 = 5_000;
        let elements: Vec<HistoryRecord> = (1..=HOPS)
            .map(|hop| transition_element(&[hop], &[hop + 1]))
            .collect();
        let leaf = (HOPS + 1) as u32;
        let pinner = named_index("a_idx", 1, &[1]);
        let retain =
            |indices: &[IndexMetadata]| tagged_retention(&elements, indices, &live(&[leaf]));
        assert!(
            retain(&[pinner.clone(), named_index("a_idx", 2, &[leaf])])
                .iter()
                .all(|kept| !kept)
        );
        assert!(retain(&[pinner]).iter().all(|kept| *kept));
    }

    /// A destination deleted outright releases its transition, while a
    /// live sibling destination outside direct coverage keeps it.
    #[test]
    fn deleted_destination_releases_unless_sibling_is_live() {
        let elements = vec![transition_element(&[1, 2], &[10, 11])];
        let indices = [named_index("a_idx", 1, &[1]), named_index("a_idx", 1, &[2])];
        let retain =
            |live_fragments: &[u32]| tagged_retention(&elements, &indices, &live(live_fragments));
        assert_eq!(retain(&[]), vec![false]);
        assert_eq!(retain(&[11]), vec![true]);
    }

    /// A fan-in with only some sources in provenance stays retained: a
    /// later segment over the other sources may complete it.
    #[test]
    fn fan_in_with_partial_provenance_retains() {
        let elements = vec![transition_element(&[1, 2], &[3])];
        assert_eq!(
            tagged_retention(&elements, &[named_index("a_idx", 1, &[1])], &live(&[3])),
            vec![true]
        );
    }

    /// The walk stops at a usable segment's retired fragment, so the hop
    /// upstream of it is released; an unusable segment does not stop it.
    #[test]
    fn walk_stops_at_directly_covered_retired_fragment() {
        let elements = vec![
            transition_element(&[1], &[2]),
            transition_element(&[2], &[3]),
        ];
        let mut unusable = named_index("a_idx", 2, &[2]);
        unusable.index_details = unusable_details();
        let retain = |indices: &[IndexMetadata]| tagged_retention(&elements, indices, &live(&[3]));
        assert_eq!(
            retain(&[named_index("a_idx", 1, &[1]), named_index("a_idx", 2, &[2])]),
            vec![false, true]
        );
        assert_eq!(
            retain(&[named_index("a_idx", 1, &[1]), unusable]),
            vec![true, true]
        );
    }

    /// A pin several hops upstream of the live fragment retains every hop
    /// between them; direct coverage of the live fragment releases all.
    #[test]
    fn upstream_pin_retains_every_hop_to_the_live_fragment() {
        let elements = vec![
            transition_element(&[1], &[2]),
            transition_element(&[2], &[3]),
            transition_element(&[3], &[4]),
        ];
        let retain = |indices: &[IndexMetadata]| tagged_retention(&elements, indices, &live(&[4]));
        assert_eq!(
            retain(&[named_index("a_idx", 1, &[1])]),
            vec![true, true, true]
        );
        assert_eq!(
            retain(&[named_index("a_idx", 1, &[1]), named_index("a_idx", 2, &[4])]),
            vec![false, false, false]
        );
    }

    /// A wide transition whose destinations are all live and directly
    /// covered is released; one uncovered destination retains it.
    #[test]
    fn wide_transition_releases_only_when_every_destination_is_covered() {
        const WIDTH: u64 = 32_768;
        let sources: Vec<u64> = (1..=WIDTH).collect();
        let destinations: Vec<u64> = (WIDTH + 1..=2 * WIDTH).collect();
        let elements = vec![transition_element(&sources, &destinations)];
        let source_ids: Vec<u32> = sources.iter().map(|&id| id as u32).collect();
        let destination_ids: Vec<u32> = destinations.iter().map(|&id| id as u32).collect();
        let live_fragments = live(&destination_ids);
        let retain = |covered: &[u32]| {
            tagged_retention(
                &elements,
                &[
                    named_index("a_idx", 1, &source_ids),
                    named_index("a_idx", 2, covered),
                ],
                &live_fragments,
            )
        };
        assert_eq!(retain(&destination_ids), vec![false]);
        assert_eq!(
            retain(&destination_ids[..destination_ids.len() - 1]),
            vec![true]
        );
    }

    /// Two records naming the same destination are both walked; only the
    /// one with a pin behind it is retained.
    #[test]
    fn duplicate_producers_are_both_walked() {
        let elements = vec![
            transition_element(&[1], &[5]),
            transition_element(&[2], &[5]),
        ];
        let retain = |covered: &[u32]| {
            tagged_retention(&elements, &[named_index("a_idx", 1, covered)], &live(&[5]))
        };
        assert_eq!(retain(&[1]), vec![true, false]);
        assert_eq!(retain(&[2]), vec![false, true]);
        assert_eq!(retain(&[1, 2]), vec![true, true]);
    }

    /// Deterministic linear congruential generator for generated histories.
    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, bound: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % bound
        }

        fn chance(&mut self, numerator: u64, denominator: u64) -> bool {
            self.below(denominator) < numerator
        }
    }

    struct GeneratedHistory {
        elements: Vec<HistoryRecord>,
        indices: Vec<IndexMetadata>,
        live: RoaringBitmap,
    }

    /// A valid history: acyclic, each fragment produced at most once and
    /// consumed at most once, ids never reused. Lifted legacy versions
    /// come first; segments are random subsets of every fragment ever
    /// named (so fan-ins get partial provenance), some unusable, some
    /// without a bitmap.
    fn generate_history(rng: &mut Lcg) -> GeneratedHistory {
        let originals = 2 + rng.below(4);
        let mut next_id = originals + 1;
        let mut available: Vec<u64> = (1..next_id).collect();
        let mut elements = Vec::new();
        let mut tagged = false;
        for position in 0..1 + rng.below(6) {
            if available.is_empty() {
                break;
            }
            let source_count = 1 + rng.below(available.len().min(3) as u64);
            let sources: Vec<u64> = (0..source_count)
                .map(|_| available.swap_remove(rng.below(available.len() as u64) as usize))
                .collect();
            let destination_count = if rng.chance(1, 8) {
                0
            } else {
                1 + rng.below(3)
            };
            let destinations: Vec<u64> = (next_id..next_id + destination_count).collect();
            next_id += destination_count;
            available.extend(&destinations);
            tagged |= rng.chance(3, 4);
            elements.push(if tagged {
                transition_element(&sources, &destinations)
            } else {
                legacy_element(10 * (position + 1), &sources, &destinations)
            });
        }
        let live = available
            .iter()
            .filter(|_| rng.chance(3, 4))
            .map(|&id| id as u32)
            .collect();
        let indices = (0..rng.below(5))
            .map(|_| {
                let name = if rng.chance(1, 3) { "b_idx" } else { "a_idx" };
                let covered: Vec<u32> = (1..next_id)
                    .filter(|_| rng.chance(1, 3))
                    .map(|id| id as u32)
                    .collect();
                let mut index = named_index(name, 1 + rng.below(80), &covered);
                if rng.chance(1, 4) {
                    index.index_details = unusable_details();
                }
                if rng.chance(1, 10) {
                    index.fragment_bitmap = None;
                }
                index
            })
            .collect();
        GeneratedHistory {
            elements,
            indices,
            live,
        }
    }

    /// The retention rule written independently of the production walk:
    /// a record reaches a live fragment when one of its destinations
    /// outside direct coverage is live or consumed by a reaching record;
    /// it is pinned when a source is in provenance or a source outside
    /// direct coverage has a pinned producer. Seeds are the legacy
    /// versions failing the v0 predicate and the reaching, pinned
    /// transitions; retention is their forward closure at element
    /// granularity.
    fn reference_retention(
        elements: &[HistoryRecord],
        indices: &[IndexMetadata],
        live_fragments: &RoaringBitmap,
    ) -> Vec<bool> {
        struct Record {
            element: usize,
            tagged: bool,
            sources: Vec<u64>,
            destinations: Vec<u64>,
        }
        let mut records = Vec::new();
        let mut legacy_versions = Vec::new();
        for (element, trim_element) in elements.iter().enumerate() {
            match trim_element {
                HistoryRecord::LegacyVersion(version) => {
                    legacy_versions.push((element, version.clone()));
                    for group in &version.groups {
                        records.push(Record {
                            element,
                            tagged: false,
                            sources: group.old_frags.iter().map(|f| f.id).collect(),
                            destinations: group.new_frags.iter().map(|f| f.id).collect(),
                        });
                    }
                }
                HistoryRecord::Transition(transition) => records.push(Record {
                    element,
                    tagged: true,
                    sources: transition.sources.iter().map(|d| d.id).collect(),
                    destinations: transition.destinations.iter().map(|d| d.id).collect(),
                }),
                HistoryRecord::Uninterpretable { .. } => {
                    unreachable!("generated histories are interpretable")
                }
            }
        }
        let contains =
            |bitmap: &RoaringBitmap, id: u64| u32::try_from(id).is_ok_and(|id| bitmap.contains(id));

        let mut retained = vec![false; elements.len()];
        // Independent oracle for legacy seeds: sort legacy versions stably by
        // dataset_version, compute each version's reach via direct set closure,
        // and evaluate the caught-up rule without calling production helpers.
        let mut legacy_order: Vec<usize> = (0..legacy_versions.len()).collect();
        legacy_order.sort_by_key(|&i| legacy_versions[i].1.dataset_version);
        for (pos, &i) in legacy_order.iter().enumerate() {
            let (element, version) = &legacy_versions[i];
            let mut frontier: std::collections::HashSet<u64> =
                version.new_frag_ids().into_iter().collect();
            let mut reach: std::collections::HashSet<u64> =
                version.old_frag_ids().into_iter().collect();
            reach.extend(frontier.iter().copied());
            for &later_i in &legacy_order[pos + 1..] {
                for group in &legacy_versions[later_i].1.groups {
                    if group.old_frags.iter().any(|f| frontier.contains(&f.id)) {
                        for f in &group.new_frags {
                            frontier.insert(f.id);
                            reach.insert(f.id);
                        }
                    }
                }
            }

            let mut needs_version = false;
            for index in indices {
                if is_system_index(index) {
                    continue;
                }
                if let Some(bitmap) = &index.fragment_bitmap
                    && reach.iter().all(|&id| !contains(bitmap, id))
                {
                    continue;
                }
                if index.dataset_version <= version.dataset_version {
                    needs_version = true;
                    break;
                }
                let Some(bitmap) = &index.fragment_bitmap else {
                    continue;
                };
                // Both full and straddling old-fragment overlap retain the
                // legacy version (the load path tolerates and heals
                // straddling groups).
                if version
                    .groups
                    .iter()
                    .any(|group| group.old_frags.iter().any(|f| contains(bitmap, f.id)))
                {
                    needs_version = true;
                    break;
                }
            }
            if needs_version {
                retained[*element] = true;
            }
        }

        let mut groups: HashMap<&str, (RoaringBitmap, RoaringBitmap)> = HashMap::new();
        for index in indices {
            let group = groups.entry(index.name.as_str()).or_default();
            if let Some(bitmap) = &index.fragment_bitmap {
                group.0 |= bitmap;
                if is_usable(index) {
                    group.1 |= bitmap;
                }
            }
        }
        fn reaches(
            record: usize,
            records: &[Record],
            direct: &RoaringBitmap,
            live: &RoaringBitmap,
            contains: &dyn Fn(&RoaringBitmap, u64) -> bool,
        ) -> bool {
            records[record].destinations.iter().any(|&d| {
                !contains(direct, d)
                    && (contains(live, d)
                        || (0..records.len()).any(|other| {
                            records[other].sources.contains(&d)
                                && reaches(other, records, direct, live, contains)
                        }))
            })
        }
        fn pinned(
            record: usize,
            records: &[Record],
            provenance: &RoaringBitmap,
            direct: &RoaringBitmap,
            contains: &dyn Fn(&RoaringBitmap, u64) -> bool,
        ) -> bool {
            records[record].sources.iter().any(|&s| {
                contains(provenance, s)
                    || (!contains(direct, s)
                        && (0..records.len()).any(|other| {
                            records[other].destinations.contains(&s)
                                && pinned(other, records, provenance, direct, contains)
                        }))
            })
        }
        for (provenance, direct) in groups.values() {
            for (index, record) in records.iter().enumerate() {
                if record.tagged
                    && reaches(index, &records, direct, live_fragments, &contains)
                    && pinned(index, &records, provenance, direct, &contains)
                {
                    retained[record.element] = true;
                }
            }
        }

        loop {
            let mut changed = false;
            for record in &records {
                if !retained[record.element] {
                    continue;
                }
                for consumer in &records {
                    if !retained[consumer.element]
                        && consumer
                            .sources
                            .iter()
                            .any(|s| record.destinations.contains(s))
                    {
                        retained[consumer.element] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                return retained;
            }
        }
    }

    /// The production walk agrees with the independent reference on
    /// generated valid histories.
    #[test]
    fn retention_matches_reference_on_generated_histories() {
        let mut rng = Lcg(0x5eed_f00d);
        for case in 0..400 {
            let history = generate_history(&mut rng);
            assert_eq!(
                tagged_retention(&history.elements, &history.indices, &history.live),
                reference_retention(&history.elements, &history.indices, &history.live),
                "case {case}"
            );
        }
    }

    fn unusable_details() -> Option<Arc<prost_types::Any>> {
        Some(Arc::new(prost_types::Any {
            type_url: "/lance.index.FutureIndexDetails".into(),
            value: vec![],
        }))
    }

    /// Direct coverage from a segment this build cannot serve must not
    /// mask a transition: only usable segments count as taking over a
    /// destination, while any segment's provenance still pins.
    #[test]
    fn unusable_segments_do_not_mask_transition_coverage() {
        let elements = vec![transition_element(&[1, 2], &[5, 6])];
        let pinner = named_index("a_idx", 1, &[1, 2]);
        let mut unusable_taker = named_index("a_idx", 2, &[5, 6]);
        unusable_taker.index_details = unusable_details();
        assert_eq!(
            tagged_retention(&elements, &[pinner.clone(), unusable_taker], &live(&[5, 6])),
            vec![true],
            "an unusable segment's bitmap must not stand in as direct coverage"
        );
        // The same takeover by a usable segment releases the transition.
        assert_eq!(
            tagged_retention(
                &elements,
                &[pinner, named_index("a_idx", 2, &[5, 6])],
                &live(&[5, 6])
            ),
            vec![false]
        );
    }
}
